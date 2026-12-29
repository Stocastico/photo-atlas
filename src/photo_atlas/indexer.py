"""Ingest a directory tree of photos into the catalog.

For every supported image the indexer:

1. reads metadata (dimensions, capture time, camera, GPS),
2. reverse-geocodes GPS into a city / country label,
3. generates a thumbnail,
4. detects faces, stores crops + embeddings, and auto-recognises people that
   have already been named,
5. derives a coarse scene tag,
6. upserts everything into SQLite.

A second pass, :func:`cluster_library`, groups the still-unnamed faces into
clusters so the user can name a whole group at once.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import cast

import numpy as np
from PIL import Image, ImageOps

from . import db, video
from .classify import Tagger, ZeroShotSceneTagger, get_tagger
from .config import AtlasConfig
from .embed import SigLipImageEncoder
from .faces import (
    Enrollment,
    FaceBackend,
    cap_confidence_for_quality,
    face_quality,
    get_backend,
    knn_person_match,
    pil_to_bgr,
)
from .filename_date import parse_filename_date
from .folder_meta import extract_folder_meta
from .geocode import Geocoder
from .maintenance import exclusive
from .metadata import (
    dhash,
    extract_meta_from_image,
    is_supported,
    is_video,
    make_thumbnail_from_image,
    sha1_of,
    tint_of,
)
from .models import scene_model_id
from .textutil import nfc


@dataclass
class IndexStats:
    scanned: int = 0
    indexed: int = 0
    skipped: int = 0
    failed: int = 0
    faces: int = 0
    recognized: int = 0
    #: Video files seen during the walk. Not indexed (no still-image pipeline),
    #: but counted so they're reported instead of silently dropped.
    videos: int = 0
    videos_indexed: int = 0
    #: Files skipped because a byte-identical copy (same SHA-1) was already
    #: indexed under a different path.
    duplicates: int = 0
    #: First few "<path>: <error>" strings for files that failed to index, so a
    #: bad file is diagnosable instead of vanishing into the ``failed`` count.
    #: Capped (see ``_MAX_ERRORS``) to stay bounded on huge libraries.
    errors: list[str] = field(default_factory=list)
    #: Every failure (uncapped), for the CLI's ``index_errors.log``.
    error_log: list[str] = field(default_factory=list)

    def add_error(self, path: Path | str, exc: BaseException) -> None:
        """Count a failed file and record why (preview is capped, log is not)."""

        self.add_error_text(path, f"{type(exc).__name__}: {exc}")

    def add_error_text(self, path: Path | str, message: str) -> None:
        self.failed += 1
        line = f"{path}: {message}"
        self.error_log.append(line)
        if len(self.errors) < _MAX_ERRORS:
            self.errors.append(line)


_MAX_ERRORS = 50

#: Builtin ``bytes`` under an alias, so ``_PreparedPhoto``'s ``bytes`` field (the
#: file size) doesn't shadow the type in that dataclass's annotations.
_Bytes = bytes


def _load_enrollment(conn: sqlite3.Connection, min_quality: float = 0.0) -> Enrollment:
    """Collect every human-confirmed named face for k-NN auto-recognition.

    Unlike the old per-person centroid, this keeps each enrolled face as its own
    vector, so recognition matches the nearest individual examples rather than an
    average that blurs a person's look across years.
    """

    # Only faces a human assigned or confirmed (confidence 1.0) are ground truth. Enrolling
    # unconfirmed auto-tags too would let one wrong guess attract more wrong guesses.
    rows = conn.execute(
        "SELECT person_id, embedding FROM faces "
        "WHERE person_id IS NOT NULL AND confidence >= 1.0 AND embedding IS NOT NULL "
        "AND (quality IS NULL OR quality >= ?)",
        (min_quality,),
    ).fetchall()
    pairs: list[tuple[int, np.ndarray]] = []
    for row in rows:
        vec = db.blob_to_embedding(row["embedding"])
        if vec is not None:
            pairs.append((int(row["person_id"]), vec))
    # "Not this person" negatives from active learning penalise the k-NN vote.
    return Enrollment.from_pairs(pairs, db.load_negatives(conn))


def thumb_path_for(config: AtlasConfig, sha1: str) -> Path:
    """Content-addressed thumbnail path.

    Deriving the name from the file's SHA-1 (not ``hash()``, which is salted per
    process) keeps it stable across runs, so re-indexing reuses the same file
    instead of orphaning the previous thumbnail.
    """

    return config.thumbs_dir / sha1[:2] / f"{sha1}.jpg"


def poster_path_for(config: AtlasConfig, sha1: str) -> Path:
    """Content-addressed full-resolution video poster-frame path."""

    return config.posters_dir / sha1[:2] / f"{sha1}.jpg"


@dataclass
class _PreparedFace:
    """A detected face reduced to picklable, DB-ready primitives."""

    bbox: tuple[int, int, int, int]
    dim: int
    embedding_blob: bytes | None
    #: The cropped face encoded as JPEG bytes. Carried in-memory (not written to
    #: disk yet) because its final path depends on the photo id, which only the
    #: main process knows after the DB insert.
    crop_jpeg: bytes | None
    person_id: int | None
    confidence: float
    #: SigLIP embedding of the *region* around the face (for per-person grounding),
    #: as raw float32 bytes so it crosses a process boundary. ``None`` unless
    #: embeddings were requested (the same ``image_encoder`` that embeds the photo).
    region_embedding_blob: bytes | None = None
    region_dim: int | None = None
    #: 0-1 recognition usefulness (``faces.face_quality``); ``None`` if unscorable.
    quality: float | None = None


@dataclass
class _PreparedPhoto:
    """Everything derived from one decoded image, ready to persist.

    Holds only picklable primitives/bytes — no open :class:`PIL.Image.Image`, no
    numpy arrays, no SQLite handle — so it can cross a process boundary when
    indexing in parallel. The thumbnail is already written to its content-addressed
    path (safe across processes: the name is the file's SHA-1); face crops travel
    as encoded bytes and are written by the main process once the photo id exists.
    """

    path: str
    filename: str
    sha1: str
    width: int | None
    height: int | None
    bytes: int
    taken_at: str | None
    taken_source: str
    camera_make: str | None
    camera_model: str | None
    lat: float | None
    lon: float | None
    folder_place: str | None
    scene_type: str
    scene_scores: dict
    thumb_path: str
    faces: list[_PreparedFace]
    #: SigLIP image embedding bytes for semantic search (``None`` unless embeddings
    #: were requested). Carried as raw float32 bytes so it crosses a process boundary.
    #: ``_Bytes`` is the builtin ``bytes`` aliased so the ``bytes`` field above
    #: doesn't shadow it as a type within this class body.
    detection_ran: bool = True
    embedding_blob: _Bytes | None = None
    embed_dim: int | None = None
    #: Perceptual hash (dHash, hex) for near-duplicate / burst grouping. Always
    #: computed (it's cheap), so even non-embedded libraries get duplicate detection.
    phash: str | None = None
    tint: str | None = None


# Per-person grounding crops a *region* around each face (not the tight face box)
# so the SigLIP embedding captures what the person is doing / surrounded by — the
# context a query like "eating food" keys on. The face box is grown sideways and,
# more, downward to take in the torso; everything is clamped to the image.
_REGION_SIDE = 0.5   # grow left/right by this fraction of the face width each
_REGION_UP = 0.3     # grow up by this fraction of the face height (a little headroom)
_REGION_DOWN = 1.5   # grow down by this fraction of the face height (the torso)


def region_box(
    bbox: tuple[int, int, int, int], img_w: int, img_h: int
) -> tuple[int, int, int, int]:
    """Expand a face ``bbox`` into a person-region box, clamped to the image.

    Returns ``(x, y, w, h)`` ints. The box is grown sideways by
    :data:`_REGION_SIDE` of the face width and biased downward
    (:data:`_REGION_UP` / :data:`_REGION_DOWN` of the face height) so it captures
    the torso/surroundings the SigLIP grounding query keys on, then clamped so it
    never leaves the ``img_w``×``img_h`` frame. A face filling the frame yields the
    whole image.
    """

    x, y, w, h = bbox
    left = x - _REGION_SIDE * w
    right = x + w + _REGION_SIDE * w
    top = y - _REGION_UP * h
    bottom = y + h + _REGION_DOWN * h
    nx = max(0, int(round(left)))
    ny = max(0, int(round(top)))
    nr = min(img_w, int(round(right)))
    nb = min(img_h, int(round(bottom)))
    return nx, ny, max(1, nr - nx), max(1, nb - ny)


def _encode_face_crop(img: Image.Image, bbox: tuple[int, int, int, int]) -> bytes | None:
    """Crop ``bbox`` from the open image and return JPEG bytes (or ``None``)."""

    x, y, w, h = bbox
    try:
        # Detection runs on the non-transposed image, so crop without transpose.
        crop = img.convert("RGB").crop((x, y, x + w, y + h))
        buf = BytesIO()
        crop.save(buf, "JPEG", quality=85)
        return buf.getvalue()
    except Exception:
        return None


def regenerate_face_crop(
    conn: sqlite3.Connection, config: AtlasConfig, face_id: int
) -> str | None:
    """Re-create a face's crop JPEG from its source photo and persist the path.

    This is the retry path for a crop that failed to write at index time (the
    face row keeps its embedding + bbox but ``crop_path`` is ``NULL``, so
    ``/api/face/{id}`` 404s forever otherwise) or whose file was later deleted.
    Returns the new crop path on success, or ``None`` if the face/source is gone
    or the crop still can't be written.
    """

    row = conn.execute(
        "SELECT f.photo_id, f.bbox_x, f.bbox_y, f.bbox_w, f.bbox_h, p.path "
        "FROM faces f JOIN photos p ON p.id = f.photo_id WHERE f.id=?",
        (face_id,),
    ).fetchone()
    if row is None:
        return None
    src = row["path"]
    bbox = (row["bbox_x"], row["bbox_y"], row["bbox_w"], row["bbox_h"])
    if not src or not Path(src).exists() or any(v is None for v in bbox):
        return None
    try:
        with Image.open(src) as raw:
            raw.load()
            # Match the index-time pixels: detection ran on the EXIF-transposed
            # (upright) image, so the stored bbox indexes the upright frame.
            img = ImageOps.exif_transpose(raw) or raw
            crop_jpeg = _encode_face_crop(img, cast(tuple[int, int, int, int], bbox))
    except Exception:
        return None
    if crop_jpeg is None:
        return None
    crop_path = config.faces_dir / str(row["photo_id"]) / f"face_{face_id}.jpg"
    try:
        crop_path.parent.mkdir(parents=True, exist_ok=True)
        crop_path.write_bytes(crop_jpeg)
    except Exception:
        return None
    conn.execute("UPDATE faces SET crop_path=? WHERE id=?", (str(crop_path), face_id))
    conn.commit()
    return str(crop_path)


def _build_encoders(
    config: AtlasConfig, *, embed: bool
) -> tuple[SigLipImageEncoder | None, Tagger]:
    """Return ``(image_encoder, tagger)`` for one index/embed run.

    The SigLIP zero-shot tagger already holds the vision encoder, so when semantic
    embeddings are requested it's reused for them — one ONNX session, one inference
    per photo, both jobs done. ``image_encoder`` is ``None`` when ``embed`` is off.
    """

    tagger = get_tagger(config)
    image_encoder: SigLipImageEncoder | None = None
    if embed:
        # The tagger is always the zero-shot one in production; a test may inject a
        # stub tagger without an encoder, in which case load a standalone one.
        image_encoder = (
            tagger.encoder
            if isinstance(tagger, ZeroShotSceneTagger)
            else SigLipImageEncoder.from_config(config)
        )
    return image_encoder, tagger


def _prepare_photo(
    config: AtlasConfig,
    path: Path,
    *,
    backend: FaceBackend | None,
    tagger: Tagger,
    enrollment: Enrollment | None,
    sha1: str,
    image_encoder: SigLipImageEncoder | None = None,
) -> _PreparedPhoto:
    """Decode one image exactly once and derive everything but the DB write.

    Geocoding and persistence are left to the caller so this can run in a worker
    process (it touches neither the SQLite handle nor a shared geocoder table) and
    is reused unchanged by the serial path. Decoding the file a single time and
    reusing the one Pillow image across metadata, faces, thumbnail and scene tag
    (was 4+ decodes per file) is the core per-file speed-up.
    """

    path = Path(path)
    with Image.open(path) as raw:
        raw.load()
        # Read EXIF (capture time, camera, GPS) from the raw image, then bake in
        # the EXIF orientation once so every derived artefact — face detection,
        # crops, thumbnail and scene tag — works on the same *upright* pixels.
        # Previously the thumbnail was transposed but detection + crops used the
        # raw image, so face crops from portrait-orientation photos came out
        # rotated. ``exif_transpose`` drops the orientation tag, so downstream
        # transposes (e.g. in ``resize_image_to``) become no-ops.
        meta = extract_meta_from_image(raw, path)
        img = ImageOps.exif_transpose(raw) or raw
        # Width/height describe the displayed (upright) image, so the grid's
        # intrinsic-size hints match the transposed thumbnail.
        meta.width, meta.height = img.size

        # Folder names (e.g. 2012/2012_05_Sardegna) often carry a year/month/place
        # the file's EXIF lacks. Use them only to fill gaps: a folder date replaces
        # the filesystem-mtime fallback but never a real EXIF capture time *or* a
        # filename-mined date (both are at least as precise as a folder year/month).
        folder = extract_folder_meta(path)
        if meta.taken_source == "mtime" and folder.year is not None:
            synthesized = datetime(folder.year, folder.month or 1, 1)
            meta.taken_at = synthesized.isoformat(timespec="seconds")
            meta.taken_source = "folder"

        # Detect faces first so the scene tagger can use the count. The backend
        # gets the already-decoded (upright) BGR array, so it never re-reads the file.
        bgr = pil_to_bgr(img)
        observations = backend.detect(path, image=bgr) if backend is not None else []

        thumb_path = thumb_path_for(config, sha1)
        make_thumbnail_from_image(img, thumb_path, size=config.thumb_size)

        # Perceptual hash off the same upright pixels (cheap), for burst/dupe grouping.
        phash = dhash(img)
        tint = tint_of(img)

        # Compute the SigLIP image embedding once (if requested) and reuse it for
        # the zero-shot scene tag, so the vision tower runs a single time per photo.
        embedding = image_encoder.embed_image(img) if image_encoder is not None else None
        if embedding is not None and isinstance(tagger, ZeroShotSceneTagger):
            scene_label, scene_scores = tagger.tag_embedding(
                embedding, face_count=len(observations)
            )
        else:
            scene_label, scene_scores = tagger.tag_image(img, face_count=len(observations))

        faces: list[_PreparedFace] = []
        for obs in observations:
            person_id: int | None = None
            confidence = 0.0
            if enrollment is not None and not enrollment.is_empty:
                person_id, confidence = knn_person_match(
                    obs.embedding, enrollment,
                    k=config.recognition_k, threshold=config.face_match_threshold,
                )
            x, y, w, h = obs.bbox
            quality = obs.quality
            if quality is None and bgr is not None:  # no landmarks (dlib, synthetic)
                quality = face_quality(bgr, obs.bbox)
            confidence = cap_confidence_for_quality(
                confidence, quality,
                review_confidence=config.review_confidence,
                review_quality=config.review_quality,
            )
            # Per-person grounding: embed the region around this face in the same
            # SigLIP space as the photo/text embeddings, so a hybrid query can score
            # *this person's* region. Only when embeddings are on (same encoder).
            region_blob: bytes | None = None
            region_dim: int | None = None
            if image_encoder is not None:
                rx, ry, rw, rh = region_box(obs.bbox, img.width, img.height)
                region_img = img.convert("RGB").crop((rx, ry, rx + rw, ry + rh))
                region_vec = image_encoder.embed_image(region_img)
                region_blob = db.embedding_to_blob(region_vec)
                region_dim = int(region_vec.shape[0])
            faces.append(
                _PreparedFace(
                    bbox=(int(x), int(y), int(w), int(h)),
                    dim=int(obs.embedding.shape[0]),
                    embedding_blob=db.embedding_to_blob(obs.embedding),
                    crop_jpeg=_encode_face_crop(img, obs.bbox),
                    person_id=person_id,
                    confidence=confidence,
                    region_embedding_blob=region_blob,
                    region_dim=region_dim,
                    quality=quality,
                )
            )

    return _PreparedPhoto(
        path=str(path.resolve()),
        filename=nfc(path.name),
        sha1=sha1,
        width=meta.width,
        height=meta.height,
        bytes=path.stat().st_size,
        taken_at=meta.taken_at,
        taken_source=meta.taken_source,
        camera_make=meta.camera_make,
        camera_model=meta.camera_model,
        lat=meta.lat,
        lon=meta.lon,
        folder_place=folder.place,
        scene_type=scene_label,
        scene_scores=scene_scores,
        thumb_path=str(thumb_path),
        faces=faces,
        detection_ran=backend is not None,
        embedding_blob=db.embedding_to_blob(embedding),
        embed_dim=None if embedding is None else int(embedding.shape[0]),
        phash=phash,
        tint=tint,
    )


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection-over-union of two ``(x, y, w, h)`` boxes."""

    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _match_human_labels(
    old_items: list[dict], new_bboxes: list[tuple[int, int, int, int]], *, threshold: float
) -> dict[int, dict]:
    """Greedily assign each prior human label to the new face it best overlaps.

    Returns ``{new_face_index: old_item}`` for every new face whose IoU with an
    ``old_items`` box clears ``threshold``; each old label is used at most once
    (highest-IoU pair wins), so re-detecting an extra face never duplicates a name.
    """

    pairs: list[tuple[float, int, int]] = []
    for ni, nb in enumerate(new_bboxes):
        for oi, item in enumerate(old_items):
            iou = _bbox_iou(nb, item["bbox"])
            if iou >= threshold:
                pairs.append((iou, ni, oi))
    pairs.sort(reverse=True)  # best overlap first
    matched: dict[int, dict] = {}
    used_old: set[int] = set()
    for _iou, ni, oi in pairs:
        if ni in matched or oi in used_old:
            continue
        matched[ni] = old_items[oi]
        used_old.add(oi)
    return matched


def _carry_human_labels(
    conn: sqlite3.Connection,
    photo_id: int,
    face_rows: list[dict],
    *,
    threshold: float = 0.5,
) -> list[dict]:
    """Preserve manual face naming across a re-index (mutates ``face_rows``).

    Before ``replace_faces`` wipes a photo's faces, carry any prior *human*
    assignment (``confidence >= 1.0``) onto the freshly detected face whose bbox
    overlaps it, so an ``index --recompute`` refreshes detection/embeddings without
    discarding the user's naming work. A no-op for a fresh photo (no prior faces)
    and for purely auto-recognised labels.
    """

    old = conn.execute(
        "SELECT * FROM faces WHERE photo_id=? AND ((person_id IS NOT NULL AND "
        "confidence>=1.0) OR EXISTS(SELECT 1 FROM face_negatives n WHERE n.face_id=faces.id))",
        (photo_id,),
    ).fetchall()
    if not old:
        return face_rows
    old_items = [
        {**dict(r), "bbox": (r["bbox_x"], r["bbox_y"], r["bbox_w"], r["bbox_h"])}
        for r in old
    ]
    new_bboxes = [
        (r["bbox_x"], r["bbox_y"], r["bbox_w"], r["bbox_h"]) for r in face_rows
    ]
    matched = _match_human_labels(old_items, new_bboxes, threshold=threshold)
    if len(matched) != len(old_items):
        raise ValueError("Re-detection would discard human feedback; keeping prior faces")
    for ni, item in matched.items():
        face = face_rows[ni]
        face["id"] = item["id"]
        face["person_id"] = item["person_id"]
        face["confidence"] = item["confidence"]
        if face.get("region_embedding") is None:
            face["region_embedding"] = item["region_embedding"]
            face["region_dim"] = item["region_dim"]
    return face_rows


def _store_source(conn: sqlite3.Connection, record: dict) -> int:
    """A replacement gets a fresh ID so stale UI actions cannot target it."""
    old = conn.execute("SELECT id, sha1 FROM photos WHERE path=?", (record["path"],)).fetchone()
    if old and old["sha1"] and old["sha1"] != record["sha1"]:
        conn.execute("DELETE FROM photos WHERE id=?", (old["id"],))
    pid = db.upsert_photo(conn, record)
    conn.execute(
        "INSERT OR REPLACE INTO source_times VALUES (?,?)",
        (pid, Path(record["path"]).stat().st_mtime_ns),
    )
    return pid


def _commit_prepared(
    conn: sqlite3.Connection,
    config: AtlasConfig,
    prepared: _PreparedPhoto,
    place,
    stats: IndexStats | None,
) -> int:
    """Persist one prepared photo and its faces; return the photo id.

    This is the only DB-touching half of indexing, so in parallel mode every
    SQLite write still funnels through the single main-process connection.
    """

    record = {
        "path": prepared.path,
        "filename": prepared.filename,
        "sha1": prepared.sha1,
        "width": prepared.width,
        "height": prepared.height,
        "bytes": prepared.bytes,
        "taken_at": prepared.taken_at,
        "taken_source": prepared.taken_source,
        "camera_make": prepared.camera_make,
        "camera_model": prepared.camera_model,
        "lat": prepared.lat,
        "lon": prepared.lon,
        "place_city": place.city if place else None,
        "place_country": place.country if place else None,
        "place_label": place.label if place else None,
        "folder_place": prepared.folder_place,
        "scene_type": prepared.scene_type,
        "scene_scores": json.dumps(prepared.scene_scores),
        "face_count": len(prepared.faces),
        "thumb_path": prepared.thumb_path,
        "indexed_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    photo_id = _store_source(conn, record)
    if prepared.embedding_blob is not None:
        # Route through the db helper so the embeddings_version bump fires here too
        # (a raw UPDATE would skip it, leaving a live server's semantic cache stale
        # after an in-place `index --embed --recompute`).
        db.set_photo_embedding_blob(
            conn, photo_id, prepared.embedding_blob, prepared.embed_dim
        )
    # Always refresh the perceptual hash (kept out of PHOTO_COLUMNS, like the
    # embedding), so a re-index keeps it current and burst grouping stays accurate.
    db.set_phash(conn, photo_id, prepared.phash)
    db.set_tint(conn, photo_id, prepared.tint)

    if not prepared.detection_ran:
        conn.execute(
            "UPDATE photos SET face_count=(SELECT COUNT(*) FROM faces WHERE photo_id=?) "
            "WHERE id=?", (photo_id, photo_id),
        )
        return photo_id

    face_rows: list[dict] = []
    for face in prepared.faces:
        if face.person_id is not None and stats is not None:
            stats.recognized += 1
        x, y, w, h = face.bbox
        face_rows.append(
            {
                "person_id": face.person_id,
                "cluster_id": None,
                "bbox_x": x, "bbox_y": y, "bbox_w": w, "bbox_h": h,
                "dim": face.dim,
                "embedding": face.embedding_blob,
                "crop_path": None,
                "confidence": face.confidence,
                "region_embedding": face.region_embedding_blob,
                "region_dim": face.region_dim,
                "quality": face.quality,
            }
        )

    # Carry any prior manual naming onto the re-detected faces before the blanket
    # replace, so `index --recompute` doesn't discard the user's assignments.
    _carry_human_labels(conn, photo_id, face_rows)
    for i, face in enumerate(prepared.faces):
        crop_path = config.faces_dir / f"{photo_id}" / f"face_{i}.jpg"
        crop_saved = False
        if face.crop_jpeg is not None:
            try:
                crop_path.parent.mkdir(parents=True, exist_ok=True)
                crop_path.write_bytes(face.crop_jpeg)
                crop_saved = True
            except Exception:
                crop_saved = False
        if crop_saved:
            face_rows[i]["crop_path"] = str(crop_path)
    db.replace_faces(conn, photo_id, face_rows)
    if stats is not None:
        stats.faces += len(face_rows)
    return photo_id


def index_file(
    conn: sqlite3.Connection,
    config: AtlasConfig,
    path: Path,
    *,
    backend: FaceBackend | None,
    geocoder: Geocoder | None,
    tagger: Tagger,
    enrollment: Enrollment | None = None,
    stats: IndexStats | None = None,
    sha1: str | None = None,
    image_encoder: SigLipImageEncoder | None = None,
) -> int:
    """Index a single image file and return its photo id."""

    path = Path(path)
    if sha1 is None:
        sha1 = sha1_of(path)
    prepared = _prepare_photo(
        config, path, backend=backend, tagger=tagger, enrollment=enrollment, sha1=sha1,
        image_encoder=image_encoder,
    )
    place = geocoder.lookup(prepared.lat, prepared.lon) if geocoder is not None else None
    return _commit_prepared(conn, config, prepared, place, stats)


def index_video(
    conn: sqlite3.Connection,
    config: AtlasConfig,
    path: Path,
    *,
    sha1: str,
    geocoder: Geocoder | None = None,
    stats: IndexStats | None = None,
    extract_poster: Callable[[Path, Path], Path] | None = None,
    probe_metadata: Callable[[Path], video.VideoMeta] | None = None,
) -> int:
    """Index one video as a poster-frame row and return its photo id.

    Extracts a full-resolution poster frame (content-addressed by ``sha1``), reads
    the capture date / GPS from the container, and stores a ``photos`` row with
    ``is_video=1`` whose ``path`` is the video itself (so it streams for playback)
    and whose thumbnail is built from the poster. No face/scene pass is run on
    videos. ``extract_poster``/``probe_metadata`` are injectable so the suite can
    exercise this offline without ffmpeg.
    """

    # Resolved at call time (not as defaults) so the suite can monkeypatch the
    # ``video`` module to exercise the whole indexing walk without ffmpeg.
    extract_poster = extract_poster or video.extract_poster
    probe_metadata = probe_metadata or video.probe_metadata

    path = Path(path)
    poster = poster_path_for(config, sha1)
    if not poster.exists():
        extract_poster(path, poster)
    meta = probe_metadata(path)

    with Image.open(poster) as pimg:
        poster_w, poster_h = pimg.size
        thumb_path = thumb_path_for(config, sha1)
        make_thumbnail_from_image(pimg, thumb_path, size=config.thumb_size)

    # Capture time: container metadata → filename → folder hint → filesystem mtime.
    folder = extract_folder_meta(path)
    taken_at, taken_source = meta.taken_at, "video"
    if taken_at is None:
        from_name = parse_filename_date(path.name)
        if from_name is not None:
            taken_at = from_name.isoformat(timespec="seconds")
            taken_source = "filename"
    if taken_at is None and folder.year is not None:
        taken_at = datetime(folder.year, folder.month or 1, 1).isoformat(timespec="seconds")
        taken_source = "folder"
    if taken_at is None:
        taken_at = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC).isoformat(
            timespec="seconds"
        )
        taken_source = "mtime"

    place = geocoder.lookup(meta.lat, meta.lon) if geocoder is not None else None
    record = {
        "path": str(path.resolve()),
        "filename": nfc(path.name),
        "sha1": sha1,
        "width": meta.width or poster_w,
        "height": meta.height or poster_h,
        "bytes": path.stat().st_size,
        "taken_at": taken_at,
        "taken_source": taken_source,
        "camera_make": None,
        "camera_model": None,
        "lat": meta.lat,
        "lon": meta.lon,
        "place_city": place.city if place else None,
        "place_country": place.country if place else None,
        "place_label": place.label if place else None,
        "folder_place": folder.place,
        "scene_type": None,
        "scene_scores": json.dumps({}),
        "face_count": 0,
        "thumb_path": str(thumb_path),
        "indexed_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    photo_id = _store_source(conn, record)
    # ``is_video`` lives outside PHOTO_COLUMNS (like ``favorite``) so a photo
    # re-index never touches it; set it explicitly for the video row here.
    conn.execute("UPDATE photos SET is_video=1 WHERE id=?", (photo_id,))
    db.replace_faces(conn, photo_id, [])  # a re-index of a video clears any stale faces
    if stats is not None:
        stats.indexed += 1
    return photo_id


def iter_files(root: Path):
    """Yield every file under ``root`` in a deterministic order.

    Uses :func:`os.walk` and sorts each directory level in place rather than
    materialising and sorting the *entire* tree up front, so memory stays flat
    on very large libraries (years of folders, 100k+ files).
    """

    root = Path(root)
    if root.is_file():
        yield root
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()  # deterministic descent into subfolders
        for name in sorted(filenames):
            yield Path(dirpath) / name


def iter_images(root: Path):
    """Yield supported image files under ``root`` in a deterministic order."""

    for path in iter_files(root):
        if is_supported(path):
            yield path


# -- parallel worker plumbing ---------------------------------------------
#: Per-process state for the worker pool. Built once by :func:`_worker_init`
#: (the heavy ONNX backend, the scene tagger, the read-only enrollment) and
#: reused across every file that worker handles, so the models load once per
#: process rather than once per image.
_WORKER_STATE: dict = {}


def _worker_init(
    backend_name: str,
    model_dir: Path,
    config: AtlasConfig,
    enrollment: Enrollment | None,
    embed: bool,
    tagger: Tagger | None = None,
) -> None:
    """Initialise a pool worker with its own backend / tagger (called once).

    ``tagger`` may be an injected (picklable) tagger — used by tests to keep the
    suite offline; production passes ``None`` and the worker builds the SigLIP one.
    """

    if tagger is None:
        image_encoder, tagger = _build_encoders(config, embed=embed)
    else:
        image_encoder = None
    _WORKER_STATE["backend"] = (
        get_backend(backend_name, model_dir=model_dir, **config.face_detect_options())
        if backend_name != "none"
        else None
    )
    _WORKER_STATE["tagger"] = tagger
    _WORKER_STATE["image_encoder"] = image_encoder
    _WORKER_STATE["config"] = config
    _WORKER_STATE["enrollment"] = enrollment


def _worker_prepare(task: tuple[str, str]) -> tuple[bool, object]:
    """Prepare one file in a worker; return ``(ok, prepared_or_error_message)``."""

    path_str, sha1 = task
    try:
        prepared = _prepare_photo(
            _WORKER_STATE["config"], Path(path_str),
            backend=_WORKER_STATE["backend"], tagger=_WORKER_STATE["tagger"],
            enrollment=_WORKER_STATE["enrollment"], sha1=sha1,
            image_encoder=_WORKER_STATE["image_encoder"],
        )
        return True, prepared
    except Exception as exc:  # pragma: no cover - hit via the broken-file test
        return False, f"{type(exc).__name__}: {exc}"


def _index_parallel(
    conn: sqlite3.Connection,
    config: AtlasConfig,
    tasks: Iterator[tuple[str, str]],
    *,
    backend_name: str,
    enrollment: Enrollment | None,
    geocoder: Geocoder | None,
    stats: IndexStats,
    workers: int,
    embed: bool,
    progress: Callable[[Path, IndexStats], None] | None,
    tagger: Tagger | None = None,
) -> None:
    """Fan the per-file decode/detect/thumbnail work out over a process pool.

    Workers do the CPU-bound preparation; the main process keeps the single
    SQLite connection and performs every write. Only ``workers * 4`` files are
    ever in flight, so memory stays bounded regardless of library size, and
    commits are batched rather than per-file.
    """

    import multiprocessing as mp
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

    # Make sure the ONNX weights are present before fanning out, so N workers
    # don't race to download the same files into the shared model cache.
    if backend_name in ("auto", "yunet", "arcface"):
        try:
            from .models import ensure_arcface_models

            ensure_arcface_models(config.models_dir, download=True)
        except Exception:  # pragma: no cover - worker surfaces a clearer error
            pass
    elif backend_name == "sface":
        try:
            from .models import ensure_models

            ensure_models(config.models_dir, download=True)
        except Exception:  # pragma: no cover - worker surfaces a clearer error
            pass
    # Likewise pre-fetch the SigLIP vision model so N workers don't race to
    # download it — it's needed for every index run now (the only scene tagger is
    # zero-shot) and additionally for embeddings. Skipped when a tagger is injected
    # (tests), since the worker then never builds the real one.
    if tagger is None:
        try:
            from .models import ensure_scene_model

            ensure_scene_model(config.models_dir, download=True)
        except Exception:  # pragma: no cover - worker surfaces a clearer error
            pass

    ctx = mp.get_context("spawn")  # clean workers; safe for OpenCV/ONNX native libs
    max_inflight = workers * 4
    commit_every = 64
    since_commit = 0

    with ProcessPoolExecutor(
        max_workers=workers, mp_context=ctx,
        initializer=_worker_init,
        initargs=(backend_name, config.models_dir, config, enrollment, embed, tagger),
    ) as pool:
        inflight: dict = {}

        def submit_one() -> bool:
            for task in tasks:
                inflight[pool.submit(_worker_prepare, task)] = task
                return True
            return False

        while len(inflight) < max_inflight and submit_one():
            pass

        while inflight:
            done, _ = wait(inflight, return_when=FIRST_COMPLETED)
            for fut in done:
                path_str, _sha1 = inflight.pop(fut)
                ok, payload = fut.result()
                if ok:
                    prepared = cast(_PreparedPhoto, payload)
                    place = (
                        geocoder.lookup(prepared.lat, prepared.lon)
                        if geocoder is not None else None
                    )
                    if not conn.in_transaction:
                        conn.execute("BEGIN")
                    conn.execute("SAVEPOINT photo")
                    try:
                        _commit_prepared(conn, config, prepared, place, stats)
                    except Exception as exc:
                        conn.execute("ROLLBACK TO photo")
                        stats.add_error(path_str, exc)
                        submit_one()
                        continue
                    finally:
                        conn.execute("RELEASE photo")
                    stats.indexed += 1
                    since_commit += 1
                    if since_commit >= commit_every:
                        conn.commit()
                        since_commit = 0
                else:
                    stats.add_error_text(path_str, str(payload))
                if progress is not None:
                    progress(Path(path_str), stats)
                submit_one()
    conn.commit()


@exclusive
def index_path(
    config: AtlasConfig,
    root: Path,
    *,
    backend_name: str = "auto",
    geocode: bool = True,
    recompute: bool = False,
    workers: int | None = None,
    embed: bool = False,
    progress: Callable[[Path, IndexStats], None] | None = None,
    tagger: Tagger | None = None,
    accept_model_change: bool = False,
) -> IndexStats:
    """Index every supported image under ``root`` into the library.

    ``workers`` controls fan-out: ``None``/``1`` keeps the in-process path; a
    larger value decodes and detects across that many worker processes (DB writes
    still funnel through the single main connection). ``embed`` additionally stores
    a SigLIP image embedding per photo for natural-language semantic search.

    The catalog remembers which face/embedding models produced its vectors; indexing
    with a different one raises :class:`db.ModelMismatchError` unless
    ``accept_model_change`` (use it when deliberately rebuilding with ``recompute``).

    ``tagger`` injects a scene tagger instead of building the SigLIP one; it's the
    dependency-injection seam the offline test suite uses (a picklable stub tagger),
    and it's passed through to the worker processes unchanged. Production leaves it
    ``None`` and every path builds the zero-shot tagger.
    """

    config.ensure_dirs()
    conn = db.connect(config.db_path)
    backend = (
        get_backend(backend_name, model_dir=config.models_dir, **config.face_detect_options())
        if backend_name != "none"
        else None
    )
    if recompute and backend_name != "none" and backend is None:
        conn.close()
        raise db.ModelMismatchError("Requested face model unavailable. Recompute cancelled.")
    if backend_name not in ("none",) and backend is None:
        print(
            f"warning: face backend '{backend_name}' unavailable "
            "(missing models or OpenCV DNN support); indexing without faces.",
            file=sys.stderr,
        )
    try:
        if backend is not None:
            model = getattr(backend, "model_id", type(backend).__name__)
            if (db.get_meta(conn, "face_model") not in (None, model)
                    and conn.execute("SELECT 1 FROM faces LIMIT 1").fetchone()):
                raise db.ModelMismatchError(
                    "Face model changed. Use a separate --home to rebuild. "
                    "--accept-model-change cannot mix existing face vectors."
                )
            db.claim_model(
                conn, "face_model", model,
                replace=accept_model_change,
            )
        if embed:
            db.claim_model(
                conn, "embedding_model", scene_model_id()
            )
        conn.commit()
    except db.ModelMismatchError:
        conn.close()
        raise
    geocoder = Geocoder() if geocode else None
    if geocoder is not None and not geocoder.high_resolution:
        print(
            "warning: reverse geocoding is using the bundled ~120-city table, so "
            "city/country labels will be coarse and often wrong. Install the "
            "high-resolution backend with `pip install reverse_geocoder`.",
            file=sys.stderr,
        )
    stats = IndexStats()

    try:
        enrollment = _load_enrollment(conn, config.min_face_quality)
        existing = {
            r["path"]: r for r in conn.execute(
                "SELECT p.id,p.path,p.sha1,p.bytes,t.mtime_ns FROM photos p "
                "LEFT JOIN source_times t ON p.id=t.photo_id"
            )
        }
        by_hash: dict[str, list[str]] = {}
        for name, row in existing.items():
            if row["sha1"]:
                by_hash.setdefault(row["sha1"], []).append(name)
        seen_sha1 = set(by_hash)
        # Never ingest our own generated derivatives (thumbs / face crops /
        # previews / models) if a library dir happens to sit inside the indexed
        # tree. Scoped to those dirs so e.g. the demo's photos under home still index.
        derived = tuple(
            d.resolve()
            for d in (
                config.thumbs_dir, config.faces_dir, config.previews_dir,
                config.posters_dir, config.models_dir, config.trash_dir,
                config.home / "demo-library",
            )
        )

        # Videos are collected during the walk and ingested after the photo pass
        # (poster-frame extraction is main-process/serial, not part of the worker
        # fan-out). Skip them entirely when ffmpeg isn't available.
        ffmpeg_ok = video.ffmpeg_available()
        videos_to_index: list[tuple[str, str]] = []

        def _dedup_ok(path: Path, resolved: Path) -> str | None:
            """Path-skip + SHA-1 dedup bookkeeping shared by photos and videos.

            Returns the file's SHA-1 when it should be ingested, or ``None`` when it
            was skipped/duplicated/failed (counters are bumped as a side effect).
            """

            old = existing.get(str(resolved))
            try:
                info = resolved.stat()
                if (old and not recompute and old["bytes"] == info.st_size
                        and old["mtime_ns"] == info.st_mtime_ns):
                    stats.skipped += 1
                    return None
                sha1 = sha1_of(path)
            except OSError as exc:
                stats.add_error(path, exc)
                return None
            if old and not recompute:
                if old["sha1"] and old["sha1"] != sha1:
                    stats.add_error_text(path, "File replaced. Review before --recompute "
                                         "(resets labels and favorites for this path).")
                else:
                    conn.execute("INSERT OR REPLACE INTO source_times VALUES (?,?)",
                                 (old["id"], info.st_mtime_ns))
                    conn.commit()
                    stats.skipped += 1
                return None
            if not old and sha1 in seen_sha1:
                matches = by_hash.get(sha1, [])
                if len(matches) == 1:
                    previous = Path(matches[0])
                    from .housekeeping import volume_root

                    volume = volume_root(str(previous))
                    if (not previous.exists() and previous.is_relative_to(root.resolve())
                            and (volume is None or volume.is_mount())):
                        conn.execute("UPDATE photos SET path=?,filename=? WHERE path=?",
                                     (str(resolved), nfc(resolved.name), str(previous)))
                        conn.commit()
                        by_hash[sha1] = [str(resolved)]
                        stats.skipped += 1
                        return None
                if not recompute:
                    stats.duplicates += 1
                    return None
            seen_sha1.add(sha1)
            return sha1

        def iter_tasks() -> Iterator[tuple[str, str]]:
            """Walk the tree, filtering + deduping, and yield ``(path, sha1)``.

            All bookkeeping the parallel path can't do safely from a worker —
            scan/skip/duplicate/video counting and SHA-1 dedup against the
            catalog — happens here in the main process before a file is handed off.
            Videos are siphoned off into ``videos_to_index`` rather than yielded.
            """

            for path in iter_files(root):
                resolved = path.resolve()
                if any(resolved == d or d in resolved.parents for d in derived):
                    continue
                if is_video(path):
                    stats.videos += 1
                    if not ffmpeg_ok:
                        continue  # no ffmpeg: keep counting videos, don't ingest
                    sha1 = _dedup_ok(path, resolved)
                    if sha1 is not None:
                        videos_to_index.append((str(path), sha1))
                    continue
                if not is_supported(path):
                    continue
                stats.scanned += 1
                sha1 = _dedup_ok(path, resolved)
                if sha1 is None:
                    continue
                yield str(path), sha1

        if workers is not None and workers > 1:
            backend = None  # Release the parent model before spawning inference workers.
            # Workers build their own encoders/tagger (the ONNX sessions aren't
            # picklable), so the main process doesn't load them here.
            _index_parallel(
                conn, config, iter_tasks(),
                backend_name=backend_name, enrollment=enrollment, geocoder=geocoder,
                stats=stats, workers=workers, embed=embed, progress=progress,
                tagger=tagger,
            )
        else:
            if tagger is None:
                image_encoder, tagger = _build_encoders(config, embed=embed)
            else:
                image_encoder = None
            for path_str, sha1 in iter_tasks():
                path = Path(path_str)
                try:
                    index_file(
                        conn, config, path,
                        backend=backend, geocoder=geocoder, tagger=tagger,
                        enrollment=enrollment, stats=stats, sha1=sha1,
                        image_encoder=image_encoder,
                    )
                    conn.commit()
                    stats.indexed += 1
                except Exception as exc:
                    conn.rollback()
                    stats.add_error(path, exc)
                if progress is not None:
                    progress(path, stats)
            conn.commit()

        # Video pass: poster-frame ingest happens here in the main process (after
        # the photo fan-out), so it's the same code whether or not workers were used.
        for path_str, sha1 in videos_to_index:
            path = Path(path_str)
            try:
                index_video(conn, config, path, sha1=sha1, geocoder=geocoder, stats=stats)
                conn.commit()
                stats.videos_indexed += 1
            except Exception as exc:
                conn.rollback()
                stats.add_error(path, exc)
            if progress is not None:
                progress(path, stats)
        if stats.videos and not ffmpeg_ok:
            print(
                f"note: found {stats.videos} video(s) but ffmpeg/ffprobe aren't on "
                "PATH, so they were counted but not indexed. Install ffmpeg to get "
                "poster-frame thumbnails + capture dates for videos.",
                file=sys.stderr,
            )
    finally:
        conn.close()
    return stats


def retag_scenes(
    config: AtlasConfig,
    *,
    tagger: Tagger | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> int:
    """Recompute every photo's scene tag in place, without a full re-index.

    Scene tags are independent of faces/thumbnails, so switching tagger
    (heuristic <-> zero-shot) or tuning its hyperparameters shouldn't require
    re-decoding + re-detecting the whole library. Photos that already have a stored
    embedding are re-scored straight from it (no file access, so it's near-instant and
    works even if the original moved); the rest are decoded once. The stored
    ``face_count`` is reused so the people bonus still applies, and only the
    ``scene_type``/``scene_scores`` columns are upserted. Returns the number retagged.
    """

    tagger = tagger or get_tagger(config)
    conn = db.connect(config.db_path)
    retagged = 0
    try:
        rows = conn.execute("SELECT id, path, face_count FROM photos").fetchall()
        total = len(rows)
        # A stored SigLIP embedding is the tagger's whole input, so when the tagger can
        # score one directly (``tag_embedding``) there's no need to touch the file.
        from_embedding = hasattr(tagger, "tag_embedding")
        for i, row in enumerate(rows):
            path = Path(row["path"])
            blob = None
            if from_embedding:
                blob = conn.execute(
                    "SELECT embedding FROM photos WHERE id=?", (row["id"],)
                ).fetchone()[0]
            if blob is None and not path.exists():
                continue
            try:
                if blob is not None:
                    label, scores = tagger.tag_embedding(  # type: ignore[attr-defined]
                        db.blob_to_embedding(blob), face_count=row["face_count"] or 0
                    )
                else:
                    with Image.open(path) as raw:
                        raw.load()
                        img = ImageOps.exif_transpose(raw) or raw
                        label, scores = tagger.tag_image(img, face_count=row["face_count"] or 0)
            except Exception as exc:
                # Skip an unreadable/corrupt file but don't fail silently — report
                # which photo so a partial result is explainable.
                print(f"warning: could not retag {path}: {exc}", file=sys.stderr)
                continue
            conn.execute(
                "UPDATE photos SET scene_type=?, scene_scores=? WHERE id=?",
                (label, json.dumps(scores), row["id"]),
            )
            retagged += 1
            if progress is not None:
                progress(i + 1, total)
        conn.commit()
    finally:
        conn.close()
    return retagged


@exclusive
def embed_library(
    config: AtlasConfig,
    *,
    image_encoder: SigLipImageEncoder | None = None,
    recompute: bool = False,
    progress: Callable[[int, int], None] | None = None,
    accept_model_change: bool = False,
) -> int:
    """Backfill SigLIP image embeddings for semantic search, without a re-index.

    Embeddings are independent of faces/thumbnails, so an already-indexed library
    can gain semantic search by decoding each still-present photo once and storing
    only its image embedding — no face re-detection. By default only photos that
    don't already have an embedding are processed (``recompute`` re-embeds all, and so
    may switch the catalog to a new embedding model; a partial run on a different
    model raises :class:`db.ModelMismatchError` unless ``accept_model_change``).
    Returns the number of photos embedded.
    """

    encoder = image_encoder or SigLipImageEncoder.from_config(config)
    conn = db.connect(config.db_path)
    embedded = 0
    try:
        model = scene_model_id()
        switching = db.get_meta(conn, "embedding_model") not in (None, model)
        if switching:
            if not (recompute and accept_model_change):
                raise db.ModelMismatchError(
                    "Use embed --recompute --accept-model-change to rebuild all vectors."
                )
            # TEMP is private to this connection. The old index remains usable until
            # every still has been encoded successfully, even after an interruption.
            conn.execute("CREATE TEMP TABLE staged(id INTEGER PRIMARY KEY, vec BLOB, dim INT)")
        else:
            db.claim_model(conn, "embedding_model", model)
            conn.commit()
        where = "WHERE is_video=0" + ("" if recompute else " AND embedding IS NULL")
        rows = conn.execute(f"SELECT id, path, sha1 FROM photos {where}").fetchall()
        total = len(rows)
        for i, row in enumerate(rows):
            path = Path(row["path"])
            try:
                if row["sha1"] and sha1_of(path) != row["sha1"]:
                    raise ValueError("Source changed since indexing")
                with Image.open(path) as raw:
                    raw.load()
                    img = ImageOps.exif_transpose(raw) or raw
                    vector = encoder.embed_image(img)
            except Exception as exc:
                print(f"warning: could not embed {path}: {exc}", file=sys.stderr)
                continue
            if switching:
                conn.execute("INSERT INTO staged VALUES (?,?,?)",
                             (row["id"], db.embedding_to_blob(vector), int(vector.size)))
            else:
                db.set_photo_embedding(conn, int(row["id"]), vector)
            conn.commit()
            embedded += 1
            if progress is not None:
                progress(i + 1, total)
        if switching:
            if embedded != total:
                raise db.ModelMismatchError("Incomplete rebuild. Previous embeddings retained.")
            conn.execute("UPDATE photos SET embedding=NULL, embed_dim=NULL")
            conn.execute(
                "UPDATE photos SET embedding=s.vec, embed_dim=s.dim FROM staged s "
                "WHERE photos.id=s.id"
            )
            conn.execute("UPDATE faces SET region_embedding=NULL,region_dim=NULL "
                         "WHERE region_embedding IS NOT NULL")
            db.claim_model(conn, "embedding_model", model, replace=True)
            db.bump_meta(conn, "embeddings_version")
            db.bump_meta(conn, "face_regions_version")
            conn.commit()
    finally:
        conn.close()
    return embedded


@exclusive
def embed_face_regions(
    config: AtlasConfig,
    *,
    image_encoder: SigLipImageEncoder | None = None,
    recompute: bool = False,
    progress: Callable[[int, int], None] | None = None,
    accept_model_change: bool = False,
) -> int:
    """Backfill per-face region embeddings for grounding, without a re-index.

    Decodes each still-present photo that has a face missing a region embedding
    (or every photo with faces when ``recompute``), crops the :func:`region_box`
    around each stored face bbox off the same EXIF-upright pixels detection used,
    and stores its SigLIP embedding via :func:`db.set_face_region_embedding`. No
    face re-detection. Region embeddings share the photo embeddings' space, so they
    must come from the same model (:class:`db.ModelMismatchError` otherwise, unless
    ``accept_model_change``). Returns the number of faces embedded.
    """

    encoder = image_encoder or SigLipImageEncoder.from_config(config)
    conn = db.connect(config.db_path)
    embedded = 0
    try:
        db.claim_model(
            conn, "embedding_model", scene_model_id()
        )
        conn.commit()
        # Photos that have at least one face needing a region embedding (or all
        # photos with faces under ``recompute``). One decode per photo.
        face_filter = "" if recompute else " AND f.region_embedding IS NULL"
        rows = conn.execute(
            "SELECT DISTINCT p.id, p.path FROM photos p JOIN faces f ON f.photo_id = p.id "
            f"WHERE p.is_video = 0{face_filter}"
        ).fetchall()
        total = len(rows)
        for i, row in enumerate(rows):
            path = Path(row["path"])
            if not path.exists():
                continue
            face_where = "photo_id=?" if recompute else "photo_id=? AND region_embedding IS NULL"
            faces = conn.execute(
                f"SELECT id, bbox_x, bbox_y, bbox_w, bbox_h FROM faces WHERE {face_where}",
                (int(row["id"]),),
            ).fetchall()
            if not faces:
                continue
            try:
                with Image.open(path) as raw:
                    raw.load()
                    img = (ImageOps.exif_transpose(raw) or raw).convert("RGB")
            except Exception as exc:
                print(f"warning: could not embed regions for {path}: {exc}", file=sys.stderr)
                continue
            for face in faces:
                bbox = (face["bbox_x"], face["bbox_y"], face["bbox_w"], face["bbox_h"])
                if any(v is None for v in bbox):
                    continue
                rx, ry, rw, rh = region_box(
                    cast(tuple[int, int, int, int], bbox), img.width, img.height
                )
                region_vec = encoder.embed_image(img.crop((rx, ry, rx + rw, ry + rh)))
                db.set_face_region_embedding(conn, int(face["id"]), region_vec)
                conn.commit()
                embedded += 1
            if progress is not None:
                progress(i + 1, total)
        conn.commit()
    finally:
        conn.close()
    return embedded


def backfill_phashes(
    config: AtlasConfig,
    *,
    recompute: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> int:
    """Backfill perceptual hashes for near-duplicate / burst grouping, no re-index.

    New indexes compute the dHash for free, but a library indexed before the column
    existed has none. This decodes each still-present photo once and stores only its
    ``phash`` — no face re-detection, no embedding. By default only photos missing a
    hash are processed (``recompute`` re-hashes all). Videos (no still pixels) are
    skipped. Returns the number of photos hashed.
    """

    conn = db.connect(config.db_path)
    hashed = 0
    try:
        where = "WHERE is_video = 0" if recompute else "WHERE phash IS NULL AND is_video = 0"
        rows = conn.execute(f"SELECT id, path FROM photos {where}").fetchall()
        total = len(rows)
        for i, row in enumerate(rows):
            path = Path(row["path"])
            if not path.exists():
                continue
            try:
                with Image.open(path) as raw:
                    raw.load()
                    img = ImageOps.exif_transpose(raw) or raw
                    value = dhash(img)
            except Exception as exc:
                print(f"warning: could not hash {path}: {exc}", file=sys.stderr)
                continue
            db.set_phash(conn, int(row["id"]), value)
            hashed += 1
            if progress is not None:
                progress(i + 1, total)
        conn.commit()
    finally:
        conn.close()
    return hashed


def backfill_tints(
    config: AtlasConfig,
    *,
    recompute: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> int:
    """Backfill the blur-up average colour from the (small) stored thumbnails.

    Cheap: reads the ~320px thumbnail, never the original, so it also covers videos
    (poster frames) and photos whose source file has moved. Returns the number tinted.
    """

    conn = db.connect(config.db_path)
    done = 0
    try:
        where = "" if recompute else "WHERE tint IS NULL"
        rows = conn.execute(f"SELECT id, thumb_path FROM photos {where}").fetchall()
        total = len(rows)
        for i, row in enumerate(rows):
            thumb = Path(row["thumb_path"] or "")
            if not thumb.is_file():
                continue
            try:
                with Image.open(thumb) as im:
                    value = tint_of(im)
            except Exception as exc:
                print(f"warning: could not tint {thumb}: {exc}", file=sys.stderr)
                continue
            db.set_tint(conn, int(row["id"]), value)
            done += 1
            if progress is not None:
                progress(i + 1, total)
        conn.commit()
    finally:
        conn.close()
    return done


# Housekeeping lives in its own module; re-exported so ``indexer.X`` keeps working.
from .housekeeping import (  # noqa: E402, F401
    cluster_library,
    delete_photos,
    empty_trash,
    export_photos,
    prune_library,
    restore_trash,
    sweep_orphan_derivatives,
)
