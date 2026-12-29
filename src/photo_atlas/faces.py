"""Face detection, embedding, clustering and identity matching.

The default backend (:class:`YuNetArcFaceBackend`) is a modern deep-learning
pipeline: **YuNet** (OpenCV DNN) for detection and **ArcFace R100** (glint360k,
512-d, via ``onnxruntime``) for recognition embeddings (cosine-comparable). YuNet's
5 landmarks drive a similarity alignment to ArcFace's canonical 112² template. The
ONNX weights are fetched on demand by :mod:`photo_atlas.models`. On real
photographs ArcFace cleanly separates identities -- same person ~0.03 cosine
distance, different people ~1.0.

Alternative backends share the same :class:`FaceBackend` contract:

* :class:`YuNetSFaceBackend`   -- legacy YuNet + SFace (128-d) recogniser
  (``faces=sface``); OpenCV-only, no ``onnxruntime`` recogniser session.
* :class:`DlibFaceBackend`     -- optional ``face_recognition`` (dlib) embeddings.
* :class:`SyntheticFaceBackend`-- detects the cartoon faces from the bundled demo
  (and powers the offline test-suite); not for real photographs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np


@dataclass
class FaceObservation:
    """A single detected face within an image."""

    bbox: tuple[int, int, int, int]  # x, y, w, h
    embedding: np.ndarray
    confidence: float = 1.0
    #: 0-1 usefulness for recognition (size, sharpness, pose); ``None`` = not scored.
    quality: float | None = None


class FaceBackend(Protocol):
    def detect(
        self, image_path: Path, image: np.ndarray | None = None
    ) -> list[FaceObservation]:
        ...


def pil_to_bgr(img) -> np.ndarray | None:
    """Convert an open RGB(A) Pillow image to an OpenCV-style BGR ``uint8`` array.

    No EXIF transpose is applied here; the caller is responsible for passing an
    already-upright image. The indexer applies ``exif_transpose`` once up front so
    detection, face crops and the thumbnail all share one consistent orientation.
    """

    rgb = np.asarray(img.convert("RGB"))
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        return None
    return np.ascontiguousarray(rgb[:, :, ::-1])  # RGB -> BGR


def _read_bgr(image_path: Path) -> np.ndarray | None:
    """Decode an image to an OpenCV-style BGR ``uint8`` array, or ``None``.

    ``cv2.imread`` is tried first (fast C path for JPEG/PNG/etc.), but OpenCV's
    bundled ``opencv-python-headless`` build can't decode HEIC/HEIF — the default
    iPhone format and ~a fifth of a typical library — so it silently returns
    ``None`` for those. We fall back to Pillow, which decodes HEIC once
    ``pillow-heif`` has registered its opener (see :mod:`photo_atlas.metadata`).
    """

    import cv2  # noqa: PLC0415

    image = cv2.imread(str(image_path))
    if image is not None:
        return image
    try:
        from PIL import Image  # noqa: PLC0415

        from . import metadata  # noqa: F401,PLC0415 - registers the HEIF opener

        with Image.open(image_path) as img:
            return pil_to_bgr(img)
    except Exception:
        return None


def _maybe_downscale(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Shrink ``image`` so its long edge is ``max_side``; return ``(img, scale)``.

    Running YuNet on a full 12-megapixel frame is needlessly slow; detecting on a
    downscaled copy and mapping the boxes/landmarks back (multiply by ``1/scale``)
    is far cheaper with negligible accuracy loss. ``scale`` is ``detected/original``
    (``<= 1``); an image already within the cap is returned untouched at ``1.0``.
    """

    h, w = image.shape[:2]
    long_side = max(h, w)
    if long_side <= max_side:
        return image, 1.0
    import cv2  # noqa: PLC0415

    scale = max_side / float(long_side)
    resized = cv2.resize(
        image, (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(vec)
    if norm < 1e-8:
        return vec
    return vec / norm


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = l2_normalize(a)
    b = l2_normalize(b)
    return float(1.0 - np.dot(a, b))


# -- ArcFace alignment + preprocessing ------------------------------------
#: The canonical ArcFace 5-point destination template at 112² (eyes, nose,
#: mouth corners), ordered image-left-eye, image-right-eye, nose, image-left
#: mouth, image-right mouth — which matches YuNet's landmark order exactly, so the
#: detector's points map straight onto it with no reordering.
_ARCFACE_TEMPLATE_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)
#: ArcFace normalises pixels to roughly [-1, 1] with mean/std 127.5.
_ARCFACE_MEAN = 127.5
_ARCFACE_STD = 127.5


def arcface_template(size: int = 112) -> np.ndarray:
    """Return the ArcFace 5-point alignment template scaled to a ``size``² crop."""

    return (_ARCFACE_TEMPLATE_112 * (size / 112.0)).astype(np.float32)


def norm_crop(image: np.ndarray, landmarks: np.ndarray, size: int = 112) -> np.ndarray:
    """Align a face to ArcFace's canonical crop via a 5-point similarity transform.

    ``landmarks`` is the ``(5, 2)`` set of detected points (YuNet's order); a
    similarity transform maps them onto :func:`arcface_template`, the standard
    InsightFace ``norm_crop`` that ArcFace expects.
    """

    import cv2  # noqa: PLC0415

    src = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
    matrix, _ = cv2.estimateAffinePartial2D(src, arcface_template(size), method=cv2.LMEDS)
    return cv2.warpAffine(image, matrix, (size, size), borderValue=(0.0, 0.0, 0.0))


def arcface_preprocess(aligned_bgr: np.ndarray) -> np.ndarray:
    """Turn an aligned ``HxWx3`` BGR crop into ArcFace's ``(1, 3, H, W)`` blob.

    ArcFace expects RGB in ``[-1, 1]``; the aligned crop arrives BGR (OpenCV), so
    the channels are swapped and the pixels are scaled ``(x - 127.5) / 127.5``.
    """

    rgb = np.asarray(aligned_bgr)[:, :, ::-1].astype(np.float32)
    rgb = (rgb - _ARCFACE_MEAN) / _ARCFACE_STD
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])


def face_quality(
    image: np.ndarray,
    bbox: tuple[float, float, float, float],
    landmarks: np.ndarray | None = None,
    *,
    side: float | None = None,
) -> float:
    """How trustworthy a face is as a recognition example, 0 (useless) to 1 (ideal).

    A weighted geometric mean of three cues, so one bad cue drags the score down:

    * **size** — the shorter side of the box; ArcFace sees 112 px, so ~112+ is full marks
      and under ~24 px is near zero (``side`` overrides it, e.g. when scoring a crop);
    * **sharpness** — variance of the Laplacian of the face resampled to 112², which
      separates a crisp face from motion/defocus blur independent of the original size;
    * **pose** — from YuNet's 5 landmarks, how far the nose sits from the eye midpoint
      relative to the eye distance (≈0 frontal, large in profile). Without landmarks the
      pose cue is neutral.

    The constants are sensible defaults rather than tuned values; ``min_face_quality`` is
    off by default and ``photo-atlas eval-faces`` is how to check a threshold on your data.
    """

    import cv2  # noqa: PLC0415

    x, y, w, h = bbox
    height, width = image.shape[:2]
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(width, int(x + w)), min(height, int(y + h))
    if w <= 0 or h <= 0 or x1 - x0 < 2 or y1 - y0 < 2:
        return 0.0
    crop = image[y0:y1, x0:x1]
    gray = cv2.cvtColor(
        cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
    )
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    shorter = float(side if side is not None else min(w, h))

    s_size = float(np.clip((shorter - 24.0) / (112.0 - 24.0), 0.0, 1.0))
    s_blur = float(np.clip((sharp - 20.0) / (200.0 - 20.0), 0.0, 1.0))
    s_pose = 1.0
    if landmarks is not None:
        lm = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
        eye_dist = abs(float(lm[1][0] - lm[0][0]))
        if eye_dist > 1.0:
            yaw = abs(float(lm[2][0] - (lm[0][0] + lm[1][0]) / 2.0)) / eye_dist
            s_pose = float(np.clip(1.0 - (yaw - 0.12) / (0.55 - 0.12), 0.0, 1.0))
    parts = ((s_size, 0.3), (s_blur, 0.4), (s_pose, 0.3))
    return float(np.exp(sum(wt * np.log(max(v, 0.02)) for v, wt in parts)))


def cap_confidence_for_quality(
    confidence: float,
    quality: float | None,
    *,
    review_confidence: float,
    review_quality: float,
) -> float:
    """Never let a poor-quality face be auto-trusted: cap its guess just under the
    review threshold so it lands in "Review guesses" for a human to confirm."""

    if quality is not None and quality < review_quality and confidence >= review_confidence:
        return max(0.01, review_confidence - 0.01)
    return confidence


class ArcFaceEmbedder:
    """An ArcFace-style recogniser (112² aligned RGB in, one embedding out) from any ONNX.

    Wraps the session + the alignment/preprocessing the default backend uses, so the
    default model and an evaluation candidate go through exactly the same pipeline.
    """

    def __init__(self, model_path: Path | str):
        import onnxruntime as ort  # noqa: PLC0415

        from .models import onnx_providers  # noqa: PLC0415

        self.model_id = Path(model_path).name
        self._session = ort.InferenceSession(str(model_path), providers=onnx_providers())
        self._input = self._session.get_inputs()[0].name
        self._output = self._session.get_outputs()[0].name

    def embed(self, image: np.ndarray, full_row: np.ndarray) -> np.ndarray:
        """Embed the face of a detection row ``[x, y, w, h, 5×landmark, score]``."""

        aligned = norm_crop(image, full_row[4:14].reshape(5, 2))
        (feature,) = self._session.run([self._output], {self._input: arcface_preprocess(aligned)})
        return feature.flatten()


class _YuNetBackend:
    """Shared YuNet detection; subclasses supply the recognition ``_embed``.

    Detection runs on a downscaled copy for speed, with boxes/landmarks mapped
    back to full-res coordinates so the recogniser aligns/embeds on the best
    available pixels.
    """

    _min_face_px = 0  # shorter-side floor (full-res px); set from config in __init__

    def __init__(
        self,
        model_dir: Path | None = None,
        *,
        download: bool = True,
        score_threshold: float = 0.85,
        nms_threshold: float = 0.3,
        detect_max_side: int = 1280,
        min_face_px: int = 0,
    ):
        self._detect_max_side = detect_max_side
        self._min_face_px = min_face_px
        import cv2  # noqa: PLC0415

        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError(
                "This OpenCV build lacks the DNN face module (FaceDetectorYN). "
                "Install opencv-python>=4.10."
            )
        from .config import AtlasConfig  # noqa: PLC0415

        if model_dir is None:
            model_dir = AtlasConfig().home / "models"
        self._cv2 = cv2
        yunet_path = self._setup(Path(model_dir), download=download)
        self._detector = cv2.FaceDetectorYN.create(
            str(yunet_path), "", (320, 320),
            score_threshold=score_threshold, nms_threshold=nms_threshold,
        )

    def _setup(self, model_dir: Path, *, download: bool) -> Path:
        """Fetch YuNet + the recogniser; return the YuNet path. Subclass hook."""

        raise NotImplementedError

    def _embed(self, image: np.ndarray, full_row: np.ndarray) -> np.ndarray:
        """Embed the face described by ``full_row`` (full-res box + landmarks)."""

        raise NotImplementedError

    def detect_rows(self, image: np.ndarray) -> list[np.ndarray]:
        """Detect faces; return full-resolution rows ``[x, y, w, h, 5×landmark, score]``.

        Faces below ``min_face_px`` are dropped. Detection runs on a downscaled copy for
        speed; boxes/landmarks are mapped back so a recogniser can align on the best
        pixels. Split from :meth:`detect` so an evaluation can reuse one detection pass
        across several recognisers.
        """

        det_img, scale = _maybe_downscale(image, self._detect_max_side)
        dh, dw = det_img.shape[:2]
        self._detector.setInputSize((dw, dh))
        _, results = self._detector.detect(det_img)
        rows: list[np.ndarray] = []
        if results is None:
            return rows
        for raw_row in results:
            # cv2's stubs type each detection row as a scalar; it's really a
            # 1-D [x, y, w, h, 5×landmark, score] array.
            row = cast(np.ndarray, raw_row)
            # Map the box + 5 landmarks (indices 0..13) back to full-res coords;
            # the trailing score (index 14) is left untouched.
            full_row = row.copy()
            if scale != 1.0:
                full_row[:14] = row[:14] / scale
            if min(full_row[2], full_row[3]) < self._min_face_px:
                continue  # too small for a trustworthy embedding
            rows.append(full_row)
        return rows

    def detect(
        self, image_path: Path, image: np.ndarray | None = None
    ) -> list[FaceObservation]:
        if image is None:
            image = _read_bgr(image_path)
        if image is None:
            return []
        observations: list[FaceObservation] = []
        for full_row in self.detect_rows(image):
            x, y, bw, bh = full_row[:4]
            observations.append(
                FaceObservation(
                    bbox=(int(x), int(y), int(bw), int(bh)),
                    embedding=l2_normalize(self._embed(image, full_row)),
                    confidence=float(full_row[-1]),
                    quality=face_quality(
                        image, (x, y, bw, bh), full_row[4:14].reshape(5, 2)
                    ),
                )
            )
        return observations


class YuNetArcFaceBackend(_YuNetBackend):
    """Deep face detection (YuNet) + **ArcFace R100** recognition (512-d).

    The default deep backend. Faces are aligned to ArcFace's canonical 112²
    template via a 5-point similarity transform (:func:`norm_crop`) using YuNet's
    landmarks, then embedded by the ArcFace ONNX through ``onnxruntime``. The
    weights are fetched by :func:`photo_atlas.models.ensure_arcface_models`.
    """

    def _setup(self, model_dir: Path, *, download: bool) -> Path:
        from .models import ensure_arcface_models  # noqa: PLC0415

        yunet_path, arcface_path = ensure_arcface_models(model_dir, download=download)
        self._embedder = ArcFaceEmbedder(arcface_path)
        self.model_id = self._embedder.model_id
        return yunet_path

    def _embed(self, image: np.ndarray, full_row: np.ndarray) -> np.ndarray:
        return self._embedder.embed(image, full_row)


class YuNetDetector(_YuNetBackend):
    """YuNet detection only (no recogniser): feeds :meth:`detect_rows` for evaluations."""

    def _setup(self, model_dir: Path, *, download: bool) -> Path:
        from .models import ensure_yunet  # noqa: PLC0415

        return ensure_yunet(model_dir, download=download)

    def _embed(self, image: np.ndarray, full_row: np.ndarray) -> np.ndarray:
        raise NotImplementedError("YuNetDetector only detects; use ArcFaceEmbedder to embed")


class YuNetSFaceBackend(_YuNetBackend):
    """Deep face detection (YuNet) + recognition embeddings (SFace, 128-d).

    The legacy recogniser, kept selectable (``faces=sface``). Requires OpenCV's
    DNN face module (``FaceRecognizerSF``); weights come from
    :func:`photo_atlas.models.ensure_models`.
    """

    def _setup(self, model_dir: Path, *, download: bool) -> Path:
        from .models import ensure_models  # noqa: PLC0415

        if not hasattr(self._cv2, "FaceRecognizerSF"):
            raise RuntimeError(
                "This OpenCV build lacks FaceRecognizerSF. Install opencv-python>=4.10."
            )
        yunet_path, sface_path = ensure_models(model_dir, download=download)
        self.model_id = sface_path.name
        self._recognizer = self._cv2.FaceRecognizerSF.create(str(sface_path), "")
        return yunet_path

    def _embed(self, image: np.ndarray, full_row: np.ndarray) -> np.ndarray:
        aligned = self._recognizer.alignCrop(image, full_row)
        return self._recognizer.feature(aligned).flatten()


class SyntheticFaceBackend:
    """Detect the simple drawn faces produced by :mod:`photo_atlas.demo`.

    Haar cascades only fire on realistic facial texture, so they cannot detect
    cartoon faces. This backend instead finds skin-tone blobs and embeds each by
    its colour palette, giving deterministic, clusterable "identities". It is
    meant for the bundled demo and for tests -- not for real photographs.
    """

    model_id = "synthetic"

    def __init__(self, min_area: int = 1500, max_area_frac: float = 0.2):
        import cv2  # noqa: PLC0415

        self._cv2 = cv2
        self.min_area = min_area
        self.max_area_frac = max_area_frac

    def detect(
        self, image_path: Path, image: np.ndarray | None = None
    ) -> list[FaceObservation]:
        cv2 = self._cv2
        if image is None:
            image = _read_bgr(image_path)
        if image is None:
            return []
        ih, iw = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        sat, val = hsv[..., 1], hsv[..., 2]
        # Faces use a moderate saturation; pastel scenes / documents are below,
        # vivid food / props are above, so a band cleanly isolates faces.
        mask = ((sat >= 45) & (sat <= 170) & (val > 120)).astype("uint8")
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        observations: list[FaceObservation] = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < self.min_area or area > self.max_area_frac * iw * ih:
                continue
            if not (0.5 <= w / max(h, 1) <= 2.0):  # reject background rectangles
                continue
            sel = mask[y : y + h, x : x + w].astype(bool)
            if sel.sum() == 0:
                continue
            patch = rgb[y : y + h, x : x + w].astype(np.float32)
            mean_rgb = patch[sel].mean(axis=0)
            # Chroma direction (luminance removed) separates distinct hues well
            # under cosine distance, unlike near-grey absolute skin tones.
            embedding = l2_normalize(mean_rgb - mean_rgb.mean())
            observations.append(
                FaceObservation(bbox=(int(x), int(y), int(w), int(h)), embedding=embedding)
            )
        return observations


class DlibFaceBackend:  # pragma: no cover - optional heavy dependency
    """High quality 128-d embeddings via the ``face_recognition`` package."""

    model_id = "dlib"

    def __init__(self):
        try:
            import face_recognition  # noqa: PLC0415
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "face_recognition is not installed. Install with "
                "`pip install 'photo-atlas[dlib]'`."
            ) from exc
        self._fr = face_recognition

    def detect(
        self, image_path: Path, image: np.ndarray | None = None
    ) -> list[FaceObservation]:
        fr = self._fr
        if image is not None:
            # ``image`` is BGR (OpenCV layout); face_recognition wants RGB.
            image = np.ascontiguousarray(image[:, :, ::-1])
        else:
            image = fr.load_image_file(str(image_path))
        locations = fr.face_locations(image)
        encodings = fr.face_encodings(image, locations)
        observations: list[FaceObservation] = []
        for (top, right, bottom, left), enc in zip(locations, encodings, strict=True):
            observations.append(
                FaceObservation(
                    bbox=(int(left), int(top), int(right - left), int(bottom - top)),
                    embedding=l2_normalize(np.asarray(enc, dtype=np.float32)),
                )
            )
        return observations


def get_backend(
    name: str = "auto",
    *,
    model_dir: Path | None = None,
    score_threshold: float | None = None,
    detect_max_side: int | None = None,
    min_face_px: int | None = None,
) -> FaceBackend | None:
    """Return a face backend by name, or ``None`` if none is available.

    ``auto`` prefers the deep YuNet + **ArcFace** pipeline, then dlib. ``yunet`` is
    an alias for that default deep backend; ``sface`` selects the legacy YuNet +
    SFace (128-d) recogniser. The detection options (YuNet backends only) default to the
    backend's own values when ``None``; ``AtlasConfig.face_detect_options()`` supplies them.
    """

    detect_opts: dict[str, Any] = {
        k: v
        for k, v in (
            ("score_threshold", score_threshold),
            ("detect_max_side", detect_max_side),
            ("min_face_px", min_face_px),
        )
        if v is not None
    }

    order = {
        "auto": ["arcface", "dlib"],
        "arcface": ["arcface"],
        "yunet": ["arcface"],
        "sface": ["sface"],
        "dlib": ["dlib"],
        "synthetic": ["synthetic"],
        "none": [],
    }.get(name, ["arcface"])

    for choice in order:
        try:
            if choice == "arcface":
                return YuNetArcFaceBackend(model_dir=model_dir, **detect_opts)
            if choice == "sface":
                return YuNetSFaceBackend(model_dir=model_dir, **detect_opts)
            if choice == "dlib":
                return DlibFaceBackend()
            if choice == "synthetic":
                return SyntheticFaceBackend()
        except (RuntimeError, ModuleNotFoundError, ImportError, OSError):
            continue
    return None


# -- threshold calibration ------------------------------------------------
def sample_pair_distances(
    embeddings: np.ndarray,
    person_ids: np.ndarray,
    *,
    max_pairs: int = 200_000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Sample cosine distances of **genuine** (same person) and **impostor** pairs.

    Returns ``(genuine, impostor)`` or ``None`` when there is no person with two
    faces, or fewer than two people. Deterministic for a given ``seed``.
    """

    emb = np.asarray(embeddings, dtype=np.float32)
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
    pid = np.asarray(person_ids)
    rng = np.random.default_rng(seed)

    groups = [np.flatnonzero(pid == p) for p in np.unique(pid)]
    groups = [ix for ix in groups if ix.size >= 2]
    if not groups or np.unique(pid).size < 2:
        return None

    per_cap = max(1, max_pairs // len(groups))
    gi: list[np.ndarray] = []
    gj: list[np.ndarray] = []
    for ix in groups:
        a, b = np.triu_indices(ix.size, 1)
        if a.size > per_cap:
            pick = rng.choice(a.size, per_cap, replace=False)
            a, b = a[pick], b[pick]
        gi.append(ix[a])
        gj.append(ix[b])
    genuine = _pair_distances(emb, np.concatenate(gi), np.concatenate(gj))

    n = pid.size
    i = rng.integers(0, n, size=3 * max_pairs)
    j = rng.integers(0, n, size=3 * max_pairs)
    keep = pid[i] != pid[j]
    impostor = _pair_distances(emb, i[keep][:max_pairs], j[keep][:max_pairs])
    if impostor.size == 0:
        return None
    return genuine, impostor


def calibrate_threshold(
    embeddings: np.ndarray,
    person_ids: np.ndarray,
    *,
    max_pairs: int = 200_000,
    seed: int = 0,
    max_false_accept: float = 0.001,
) -> dict | None:
    """Derive recognition thresholds from faces whose identity is known.

    Samples **genuine** pairs (two faces of the same person) and **impostor** pairs
    (faces of different people), and measures their cosine distances. The match
    threshold is the distance at which only ``max_false_accept`` of impostor pairs
    would still be accepted (clamped to 0.2-0.7); ``recall`` is the share of genuine
    pairs it keeps. ``review_confidence`` is set so only matches worse than ~90% of
    genuine ones land in the "Review guesses" list. Returns ``None`` when there is no
    genuine or no impostor pair to learn from. Deterministic for a given ``seed``.
    """

    pairs = sample_pair_distances(embeddings, person_ids, max_pairs=max_pairs, seed=seed)
    if pairs is None:
        return None
    genuine, impostor = pairs

    threshold = float(np.clip(np.percentile(impostor, max_false_accept * 100), 0.2, 0.7))
    genuine_p90 = float(np.percentile(genuine, 90))
    return {
        "threshold": round(threshold, 3),
        "review_confidence": round(float(np.clip(1 - genuine_p90, 1 - threshold, 0.9)), 2),
        "recall": float((genuine <= threshold).mean()),
        "false_accept": float((impostor <= threshold).mean()),
        "genuine_p50": float(np.percentile(genuine, 50)),
        "genuine_p90": genuine_p90,
        "impostor_p1": float(np.percentile(impostor, 1)),
        "impostor_p50": float(np.percentile(impostor, 50)),
        "genuine_pairs": int(genuine.size),
        "impostor_pairs": int(impostor.size),
    }


def _pair_distances(emb: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Cosine distance between ``emb[i]`` and ``emb[j]`` row-wise (unit vectors)."""

    return 1.0 - np.einsum("ij,ij->i", emb[i], emb[j])


# -- clustering & recognition ---------------------------------------------
def cluster_embeddings(
    embeddings: list[np.ndarray], eps: float = 0.28, min_samples: int = 2
) -> list[int]:
    """Cluster face embeddings with DBSCAN over cosine distance.

    Returns a list of cluster ids aligned with ``embeddings``; ``-1`` marks
    noise (faces that did not join any cluster).
    """

    if not embeddings:
        return []
    if len(embeddings) == 1:
        return [-1]

    import math  # noqa: PLC0415

    from sklearn.neighbors import BallTree

    if min_samples < 1 or eps <= 0:
        raise ValueError("DBSCAN requires positive eps and min_samples")
    # For normalized vectors, squared Euclidean distance equals twice cosine
    # distance. Query one neighborhood at a time: sklearn's bulk DBSCAN retains
    # all neighborhoods, which can still be quadratic on dense collections.
    radius = math.sqrt(2.0 * eps)
    matrix = np.empty((len(embeddings), embeddings[0].size), dtype=np.float64)
    for i, vector in enumerate(embeddings):
        matrix[i] = l2_normalize(vector)
    tree = BallTree(matrix)
    labels = np.full(len(matrix), -1, dtype=np.int64)
    visited = np.zeros(len(matrix), dtype=bool)
    cluster = 0
    for seed in range(len(matrix)):
        if visited[seed]:
            continue
        pending = [seed]
        while pending:
            point = pending.pop()
            visited[point] = True
            neighbors = tree.query_radius(matrix[point:point + 1], r=radius)[0]
            if len(neighbors) < min_samples:
                continue
            # A previously visited noise point may become a border point. Mark
            # on discovery so a core point is never queued twice.
            fresh = neighbors[labels[neighbors] < 0]
            labels[fresh] = cluster
            pending.extend(fresh[~visited[fresh]].tolist())
        if labels[seed] >= 0:
            cluster += 1
    return labels.tolist()


@dataclass
class Enrollment:
    """Named (enrolled) faces available for k-NN recognition.

    ``embeddings`` is an ``(n, d)`` float32 matrix of L2-normalised face vectors
    and ``person_ids`` the parallel ``(n,)`` array of their owning person ids.
    Built once per index run from the catalog's already-named faces and treated
    as read-only, so it is cheap to ship to worker processes.
    """

    embeddings: np.ndarray
    person_ids: np.ndarray
    #: "Not this person" negatives from active learning: a parallel ``(m, d)``
    #: matrix + ``(m,)`` person ids. A probe near one of a person's negatives has
    #: that person's vote penalised in :func:`knn_person_match`.
    neg_embeddings: np.ndarray = field(
        default_factory=lambda: np.empty((0, 0), dtype=np.float32)
    )
    neg_person_ids: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=np.int64)
    )

    @property
    def is_empty(self) -> bool:
        return int(self.person_ids.size) == 0

    @classmethod
    def from_pairs(
        cls,
        pairs: list[tuple[int, np.ndarray]],
        negatives: list[tuple[int, np.ndarray]] | None = None,
    ) -> Enrollment:
        """Build an enrollment from ``(person_id, embedding)`` positive pairs.

        ``negatives`` carries the same shape of "not this person" examples.
        """

        def _stack(items: list[tuple[int, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
            if not items:
                return (
                    np.empty((0, 0), dtype=np.float32),
                    np.empty((0,), dtype=np.int64),
                )
            ids = np.array([pid for pid, _ in items], dtype=np.int64)
            mat = np.vstack([l2_normalize(vec) for _, vec in items]).astype(np.float32)
            return mat, ids

        pos_mat, pos_ids = _stack(pairs)
        neg_mat, neg_ids = _stack(negatives or [])
        return cls(pos_mat, pos_ids, neg_mat, neg_ids)


def knn_person_match(
    embedding: np.ndarray,
    enrollment: Enrollment,
    *,
    k: int = 5,
    threshold: float = 0.5,
) -> tuple[int | None, float]:
    """Recognise a probe face by majority vote over its k nearest enrolled faces.

    More robust than a single per-person centroid when a person's look drifts over
    years (child→adult, beards, glasses): comparing against the *nearest individual*
    enrolled faces tolerates that spread instead of averaging it away (a far-apart
    pair of enrolments would pull a centroid into the empty space between them).

    Only neighbours within ``threshold`` cosine distance get a vote; the winner is
    the person with the most votes among the ``k`` nearest, ties broken by the
    smaller mean distance. Returns ``(person_id | None, confidence)`` where
    confidence is ``1 - mean distance`` to the winning person's voting neighbours.

    **Active learning:** a person's "not this person" negatives (recorded when the
    user corrects an auto-tag) cast *negative* votes here. Each person's net vote is
    its positive neighbours minus its near negatives, so a probe that looks like a
    rejected example is penalised — or vetoed when the negatives outweigh the
    positives. With no negatives the result is identical to plain k-NN.
    """

    if enrollment.is_empty:
        return None, 0.0
    probe = l2_normalize(embedding)
    # cosine distance = 1 - cosine similarity; all vectors are unit norm.
    dists = 1.0 - (enrollment.embeddings @ probe)
    within = np.where(dists <= threshold)[0]
    if within.size == 0:
        return None, 0.0

    # The k nearest neighbours that fall within the threshold.
    nn = within[np.argsort(dists[within], kind="stable")][:k]
    nn_ids = enrollment.person_ids[nn]
    nn_dists = dists[nn]

    # Negative votes: the k nearest negatives within the threshold, tallied per
    # person, are subtracted from that person's positive votes below.
    neg_votes: dict[int, int] = {}
    if enrollment.neg_person_ids.size:
        ndists = 1.0 - (enrollment.neg_embeddings @ probe)
        nwithin = np.where(ndists <= threshold)[0]
        if nwithin.size:
            nnn = nwithin[np.argsort(ndists[nwithin], kind="stable")][:k]
            for pid in enrollment.neg_person_ids[nnn]:
                neg_votes[int(pid)] = neg_votes.get(int(pid), 0) + 1

    best_id: int | None = None
    best_votes = 0
    best_mean = float("inf")
    for pid in np.unique(nn_ids):
        mask = nn_ids == pid
        votes = int(mask.sum()) - neg_votes.get(int(pid), 0)
        if votes <= 0:
            continue  # negatives cancelled this identity out
        mean_d = float(nn_dists[mask].mean())
        if votes > best_votes or (votes == best_votes and mean_d < best_mean):
            best_votes, best_mean, best_id = votes, mean_d, int(pid)

    confidence = max(0.0, 1.0 - best_mean) if best_id is not None else 0.0
    return best_id, confidence
