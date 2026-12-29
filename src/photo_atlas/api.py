"""FastAPI application for Photo Atlas.

Exposes the catalog as a small JSON API plus media endpoints (full image,
thumbnail, face crop) and serves the single-page web UI from
:mod:`photo_atlas.web`.

Create the app with :func:`create_app` (used by the CLI ``serve`` command) so a
custom :class:`~photo_atlas.config.AtlasConfig` can be injected. Nothing is created at
import time.
"""

from __future__ import annotations

import datetime
import mimetypes
import sqlite3
import threading
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import db, library, metadata, models, planner, search
from .config import AtlasConfig

WEB_DIR = Path(__file__).parent / "web"


def _union(existing, derived: list) -> list:
    """Merge ``derived`` values into ``existing`` (a scalar/list/None), de-duped."""

    out: list = list(existing) if isinstance(existing, (list, tuple)) else (
        [existing] if existing not in (None, "") else []
    )
    for value in derived:
        if value not in out:
            out.append(value)
    return out

# Inclusive ``date_taken`` range bounds are compared on the YYYY-MM-DD prefix, so
# reject anything that isn't that shape (a malformed value would otherwise compare
# lexically and silently mis-filter). Applied to date_from/date_to everywhere.
_DATE_PATTERN = r"^\d{4}-\d{2}-\d{2}$"


def common_filters(
    person_id: list[int] | None = Query(None),
    person_mode: str | None = None,
    scene: list[str] | None = Query(None),
    country: list[str] | None = Query(None),
    city: list[str] | None = Query(None),
    place: list[str] | None = Query(None),
    year: list[str] | None = Query(None),
    date_from: str | None = Query(None, pattern=_DATE_PATTERN),
    date_to: str | None = Query(None, pattern=_DATE_PATTERN),
    camera: list[str] | None = Query(None),
    people: list[str] | None = Query(None),
    known: list[str] | None = Query(None),
    kind: list[str] | None = Query(None),
    has_faces: bool | None = None,
    favorite: bool | None = None,
    hidden: bool = False,
    q: str | None = None,
) -> dict:
    """The structured filter set shared by facets, photos and map.

    Declared once so adding a filter is a single edit here (plus ``search._where``).
    """

    return {
        "person_id": person_id, "person_mode": person_mode, "scene": scene,
        "country": country, "city": city, "place": place, "year": year,
        "date_from": date_from, "date_to": date_to, "camera": camera,
        "people": people, "known": known, "kind": kind, "has_faces": has_faces,
        "favorite": favorite, "hidden": hidden, "q": q,
    }


class AssignRequest(BaseModel):
    name: str | None = None
    person_id: int | None = None


class UnassignClusterRequest(BaseModel):
    face_ids: list[int]
    person_id: int


class RenameRequest(BaseModel):
    name: str


class MergeRequest(BaseModel):
    source_id: int


class CoverRequest(BaseModel):
    face_id: int


class FavoriteRequest(BaseModel):
    favorite: bool


class BulkRequest(BaseModel):
    ids: list[int]
    action: str  # favorite | unfavorite | hide | unhide


class AlbumRequest(BaseModel):
    name: str
    query: str = ""


class DeleteRequest(BaseModel):
    ids: list[int]


class ExportRequest(BaseModel):
    ids: list[int]
    dest: str


# Derivatives (thumbs/previews/crops) are content-addressed on disk but served by
# photo id, so allow a day of browser caching (ETag still revalidates after that)
# rather than ``immutable``.
_DERIVATIVE_CACHE = {"Cache-Control": "private, max-age=86400"}


def _derivative(path) -> FileResponse:
    return FileResponse(path, headers=_DERIVATIVE_CACHE)


# ``Host`` values accepted unless the server is deliberately exposed (``testserver``
# is Starlette's TestClient default).
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "testserver"})


def create_app(config: AtlasConfig | None = None, *, allow_any_host: bool = False) -> FastAPI:
    """Build the app. ``allow_any_host`` disables the loopback-only ``Host`` check
    (set by ``serve --host`` when the user deliberately binds off-loopback)."""

    config = (config or AtlasConfig()).ensure_dirs()
    # The UI is loaded as ES modules, which browsers refuse unless served as a
    # JavaScript MIME type; some Windows registries map .js to text/plain.
    mimetypes.add_type("text/javascript", ".js")
    app = FastAPI(title="Photo Atlas", version="0.1.0")

    # Create / migrate the schema once, here, so the per-request connections below
    # can skip the (idempotent but not free) DDL script on every single call.
    db.connect(config.db_path).close()

    @app.middleware("http")
    async def _local_host_only(request, call_next):
        # DNS-rebinding guard: a hostile page can make its own domain resolve to
        # 127.0.0.1, which makes its requests same-origin (so the Origin check below
        # passes) and lets it read the whole library. Its ``Host`` is still the
        # attacker's name, so refuse any Host that isn't loopback.
        if not allow_any_host:
            host = urlparse("//" + request.headers.get("host", "")).hostname
            if host not in _LOCAL_HOSTS:
                return JSONResponse({"detail": "host not allowed"}, 403)
        return await call_next(request)

    @app.middleware("http")
    async def _same_origin_writes(request, call_next):
        # The catalog has no auth (it's a personal, loopback-bound tool), so guard
        # the state-changing endpoints against cross-site requests: a browser
        # attaches an ``Origin`` to such calls, and a malicious page's Origin won't
        # match our Host. Same-origin (our own UI) and non-browser clients (no
        # Origin, e.g. curl/tests) are allowed; GETs are never blocked.
        if request.method in ("POST", "PUT", "PATCH", "DELETE"):
            origin = request.headers.get("origin")
            if origin and urlparse(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail": "cross-origin request forbidden"}, 403)
        return await call_next(request)

    def get_conn() -> Iterator[sqlite3.Connection]:
        conn = db.connect(config.db_path, ensure_schema=False)
        try:
            yield conn
        finally:
            conn.close()

    # -- semantic search (lazy, cached) -----------------------------------
    # The embedding matrix and the text encoder are both expensive to build, so
    # cache them on the app. The matrix is rebuilt only when the set of embedded
    # photos changes (a concurrent `index`/`embed` run); the text encoder is built
    # once on first use (it downloads the SigLIP text model + tokenizer).
    _semantic: dict = {"index": None, "sig": None, "encoder": None}
    # Sync endpoints run on a threadpool, so two cold requests could otherwise both
    # build the (large) matrix / load the model. One lock per cache serialises that.
    _semantic_lock = threading.Lock()
    _encoder_lock = threading.Lock()

    def _embed_signature(conn: sqlite3.Connection) -> tuple[int, int, str]:
        row = conn.execute(db.PHOTO_EMBED_SIGNATURE_SQL).fetchone()
        # Include the embeddings version so an in-place re-embed (`embed --recompute`,
        # unchanged count/max id) still invalidates the cached index.
        return int(row[0]), int(row[1]), str(db.get_meta(conn, "embeddings_version"))

    def _semantic_index(conn: sqlite3.Connection):
        sig = _embed_signature(conn)
        with _semantic_lock:
            if _semantic["sig"] != sig:
                _semantic["index"] = search.SemanticIndex.load(conn)
                _semantic["sig"] = sig
            return _semantic["index"]

    # Face-embedding index for "more like this person" (SFace cosine over faces),
    # cached and rebuilt only when the set of embedded faces changes.
    _faces: dict = {"index": None, "sig": None}
    _faces_lock = threading.Lock()

    def _face_signature(conn: sqlite3.Connection) -> tuple[int, int, str]:
        row = conn.execute(db.FACE_SIGNATURE_SQL).fetchone()
        return int(row[0]), int(row[1]), str(db.get_meta(conn, "face_vectors_version"))

    def _face_index(conn: sqlite3.Connection):
        sig = _face_signature(conn)
        with _faces_lock:
            if _faces["sig"] != sig:
                _faces["index"] = search.FaceIndex.load(conn)
                _faces["sig"] = sig
            return _faces["index"]

    # Per-face region-embedding index for per-person grounding, cached and rebuilt
    # only when the set of named, region-embedded faces changes (a re-embed bumps
    # ``face_regions_version`` so an in-place backfill also invalidates it).
    _regions: dict = {"index": None, "sig": None}
    _regions_lock = threading.Lock()

    def _region_signature(conn: sqlite3.Connection) -> tuple[int, int, str]:
        row = conn.execute(db.REGION_SIGNATURE_SQL).fetchone()
        return int(row[0]), int(row[1]), str(db.get_meta(conn, "face_regions_version"))

    def _region_index(conn: sqlite3.Connection):
        sig = _region_signature(conn)
        with _regions_lock:
            if _regions["sig"] != sig:
                _regions["index"] = search.RegionIndex.load(conn)
                _regions["sig"] = sig
            return _regions["index"]

    def _text_encoder():
        with _encoder_lock:
            if _semantic["encoder"] is None:
                try:
                    from .embed import SigLipTextEncoder

                    _semantic["encoder"] = SigLipTextEncoder.from_config(config)
                except Exception:
                    _semantic["encoder"] = None  # extra/model unavailable
            return _semantic["encoder"]

    def _stale_embeddings(conn: sqlite3.Connection) -> bool:
        """True when stored embeddings came from a different model than the one that
        would embed a text query now (the two live in different spaces)."""

        stamp = db.get_meta(conn, "embedding_model")
        return stamp is not None and stamp != models.scene_model_id()

    @app.get("/api/capabilities")
    def api_capabilities(conn: sqlite3.Connection = Depends(get_conn)):
        # Semantic search needs both embedded photos and the runtime libraries to
        # embed a query. Checked cheaply (lib presence, not a model download) so the
        # UI can show/hide the control without blocking on a download.
        import importlib.util  # noqa: PLC0415

        has_embeddings = _embed_signature(conn)[0] > 0
        libs = all(importlib.util.find_spec(m) for m in ("onnxruntime", "tokenizers"))
        stale = _stale_embeddings(conn)
        return {"semantic": bool(has_embeddings and libs and not stale),
                "stale_embeddings": stale}

    # -- discovery --------------------------------------------------------
    @app.get("/api/facets")
    def api_facets(
        conn: sqlite3.Connection = Depends(get_conn),
        filters: dict = Depends(common_filters),
    ):
        return search.facets(conn, filters)

    @app.get("/api/photos")
    def api_photos(
        conn: sqlite3.Connection = Depends(get_conn),
        filters: dict = Depends(common_filters),
        text: str | None = None,
        sort: str | None = None,
        limit: int = Query(60, ge=1, le=500),
        offset: int = Query(0, ge=0),
    ):
        filters = {**filters, "text": text, "sort": sort}
        # A natural-language ``text`` query switches to semantic ranking (by image
        # embedding), ANDed with the structured filters. It supersedes ``sort`` —
        # results come back in relevance order — and returns its own (top-k) total.
        if text and text.strip():
            # Hybrid decomposition: peel known person-names and count phrases out of
            # the query into structured filters, leaving the residual for SigLIP.
            persons = [dict(r) for r in conn.execute("SELECT id, name FROM persons")]
            plan = planner.plan_query(text.strip(), persons)
            merged = {k: v for k, v in filters.items() if k != "text"}
            if plan.person_ids:
                merged["person_id"] = _union(merged.get("person_id"), plan.person_ids)
            if plan.person_mode and not merged.get("person_mode"):
                merged["person_mode"] = plan.person_mode
            if plan.people:
                merged["people"] = _union(merged.get("people"), plan.people)
            plan_payload = {
                "persons": plan.person_names, "people": plan.people,
                "person_mode": plan.person_mode, "text": plan.text,
                "grounded": False,
            }

            rows: list[dict]
            total: int | None
            if plan.text:
                if _stale_embeddings(conn):
                    raise HTTPException(
                        409,
                        "The stored embeddings were built with a different model than "
                        "the one now configured, so text search would be meaningless — "
                        "run `photo-atlas embed --recompute --accept-model-change` "
                        "(or switch back to the old model).",
                    )
                # Per-person grounding: when the query named a person *and* that
                # person has region embeddings, rank by how well *their* region
                # matches the residual rather than the whole frame. Decide before
                # building the (heavier) text encoder so the no-embeddings 409 still
                # fires for a plain semantic query on an un-embedded library.
                region_index = _region_index(conn) if plan.person_ids else None
                grounded = bool(region_index is not None and region_index.has_any(plan.person_ids))
                index = None
                if not grounded:
                    index = _semantic_index(conn)
                    if index.size == 0:
                        raise HTTPException(
                            409,
                            "No photo embeddings yet — run `photo-atlas embed` (or "
                            "`index --embed`) to enable semantic search.",
                        )
                encoder = _text_encoder()
                if encoder is None:
                    raise HTTPException(
                        501,
                        "Semantic search could not load the SigLIP text encoder — "
                        "check the model can be downloaded (or set "
                        "PHOTO_ATLAS_SCENE_TEXT_MODEL to a local file).",
                    )
                query_vec = encoder.embed_text(plan.text)
                if grounded:
                    assert region_index is not None
                    rows, total = search.grounded_search(
                        conn, merged, query_vec, region_index, plan.person_ids,
                        top_k=config.semantic_top_k, limit=limit, offset=offset,
                    )
                    plan_payload["grounded"] = True
                else:
                    assert index is not None
                    rows, total = search.semantic_search(
                        conn, merged, query_vec, index,
                        top_k=config.semantic_top_k, limit=limit, offset=offset,
                    )
            else:
                # The query reduced to pure structured filters ("Stefano alone"):
                # no visual leg, so no embeddings/model needed — just filter + page.
                rows, total_count = search.search_photos(
                    conn, merged, limit=limit, offset=offset, count=(offset == 0)
                )
                total = total_count if total_count >= 0 else None
            return {
                "total": total, "count": len(rows), "offset": offset,
                "photos": rows, "plan": plan_payload,
            }

        # ``total`` is page-invariant, so only count on the first page; later
        # infinite-scroll pages send ``total: null`` and the client keeps its copy.
        rows, total = search.search_photos(
            conn, filters, limit=limit, offset=offset, count=(offset == 0)
        )
        return {
            "total": total if total >= 0 else None,
            "count": len(rows), "offset": offset, "photos": rows,
        }

    @app.get("/api/memories")
    def api_memories(
        month: int | None = Query(None, ge=1, le=12),
        day: int | None = Query(None, ge=1, le=31),
        conn: sqlite3.Connection = Depends(get_conn),
    ):
        # "On this day": photos from the same calendar date in past years. Defaults
        # to the server's current date when month/day are omitted.
        today = datetime.date.today()
        m = month or today.month
        d = day or today.day
        groups = search.on_this_day(conn, m, d)
        return {
            "month": m, "day": d,
            "total": sum(g["count"] for g in groups), "groups": groups,
        }

    @app.get("/api/trips")
    def api_trips(conn: sqlite3.Connection = Depends(get_conn)):
        # Auto-detected trips: contiguous runs of photos split on capture-time gaps
        # (and big GPS jumps), labelled by place. Derived on the fly from taken_at /
        # GPS, so there's no schema change and it tracks re-indexing for free.
        trips = search.detect_trips(
            conn,
            gap_days=config.trip_gap_days,
            gap_km=config.trip_gap_km,
            min_photos=config.trip_min_photos,
        )
        return {"count": len(trips), "trips": trips}

    @app.get("/api/duplicates")
    def api_duplicates(conn: sqlite3.Connection = Depends(get_conn)):
        # Near-duplicate / burst groups: runs of visually near-identical shots taken
        # close together in time, each with a best-of-N cover. Derived on the fly
        # from the stored perceptual hashes (no schema change beyond ``phash``), so
        # it tracks re-indexing for free. The UI offers "keep the cover, hide/delete
        # the rest" per group.
        groups = search.find_burst_groups(
            conn,
            max_distance=config.dup_max_distance,
            max_gap_seconds=config.dup_max_gap_seconds,
            min_group=config.dup_min_group,
        )
        redundant = sum(g["count"] - 1 for g in groups)
        return {"count": len(groups), "redundant": redundant, "groups": groups}

    @app.post("/api/photos/delete")
    def api_delete_photos(payload: DeleteRequest):
        # Removes the catalog rows and derivatives and moves the source files to the
        # library's trash (`photo-atlas restore` / `empty-trash`). Behind the
        # same-origin write guard; the UI gates it behind an explicit confirm,
        # separate from the reversible "hide" action.
        # ``indexer.delete_photos`` opens its own connection (it also sweeps files).
        from filelock import Timeout

        from . import indexer

        try:
            result = indexer.delete_photos(config, payload.ids)
        except Timeout as exc:
            raise HTTPException(409, "Library maintenance in progress. Try again later.") from exc
        return {"ok": True, **result}

    @app.post("/api/photos/export")
    def api_export_photos(payload: ExportRequest):
        # Copy a selection's original files into a server-side folder (the catalog is
        # untouched). Behind the same-origin write guard; like export-labels --dest it
        # writes to a path the local user chooses. ``indexer.export_photos`` opens its
        # own connection.
        from . import indexer

        dest = payload.dest.strip()
        if not dest:
            raise HTTPException(400, "dest must not be empty")
        result = indexer.export_photos(config, payload.ids, dest)
        return {"ok": True, **result}

    @app.get("/api/map")
    def api_map(
        conn: sqlite3.Connection = Depends(get_conn),
        filters: dict = Depends(common_filters),
    ):
        limit = config.map_point_limit
        points = search.map_points(conn, filters, limit=limit + 1)
        return {"points": points[:limit], "truncated": len(points) > limit}

    @app.get("/api/map/cells")
    def api_cells(
        west: float = Query(-180, ge=-180, le=180),
        east: float = Query(180, ge=-180, le=540),
        south: float = Query(-90, ge=-90, le=90),
        north: float = Query(90, ge=-90, le=90),
        cell: int | None = Query(None, ge=0, le=959),
        offset: int = Query(0, ge=0),
        conn: sqlite3.Connection = Depends(get_conn),
        filters: dict = Depends(common_filters),
    ):
        if east <= west or north <= south or east - west > 360:
            raise HTTPException(422, "Invalid map bounds")
        cells = search.map_cells(
            conn, filters, west=west, east=east, south=south, north=north,
            cell=cell, offset=offset,
        )
        if cell is not None:
            return {"photos": cells}
        return {"points": cells, "total": sum(cell["n"] for cell in cells)}

    @app.get("/api/photos/{photo_id}")
    def api_photo(photo_id: int, conn: sqlite3.Connection = Depends(get_conn)):
        photo = search.photo_detail(conn, photo_id)
        if photo is None:
            raise HTTPException(404, "photo not found")
        photo["source_status"] = _source_status(conn, photo_id, Path(photo["path"]))
        return photo

    @app.get("/api/photos/{photo_id}/similar")
    def api_similar(
        photo_id: int,
        limit: int = Query(60, ge=1, le=500),
        offset: int = Query(0, ge=0),
        conn: sqlite3.Connection = Depends(get_conn),
    ):
        # "More like this": rank the library by SigLIP image-embedding similarity to
        # this photo. No text encoder/model download needed — it reuses the stored
        # embeddings directly — so it works whenever `embed`/`index --embed` has run.
        if conn.execute("SELECT 1 FROM photos WHERE id=?", (photo_id,)).fetchone() is None:
            raise HTTPException(404, "photo not found")
        index = _semantic_index(conn)
        if index.size == 0:
            raise HTTPException(
                409,
                "No photo embeddings yet — run `photo-atlas embed` (or "
                "`index --embed`) to enable similarity search.",
            )
        rows, total = search.similar_photos(
            conn, photo_id, index, top_k=config.semantic_top_k, limit=limit, offset=offset
        )
        return {"total": total, "count": len(rows), "offset": offset, "photos": rows}

    @app.get("/api/faces/{face_id}/similar")
    def api_similar_faces(
        face_id: int,
        limit: int = Query(60, ge=1, le=500),
        offset: int = Query(0, ge=0),
        conn: sqlite3.Connection = Depends(get_conn),
    ):
        # "More like this person": rank photos by SFace face-embedding similarity to
        # this face. Reuses the stored detection embeddings (no model download), so
        # it works whenever a library has been indexed with faces. Especially useful
        # for an *unnamed* face, which the named-person filter can't gather.
        if conn.execute("SELECT 1 FROM faces WHERE id=?", (face_id,)).fetchone() is None:
            raise HTTPException(404, "face not found")
        index = _face_index(conn)
        if index.size == 0:
            raise HTTPException(
                409,
                "No face embeddings yet — index a library with faces "
                "(`photo-atlas index`) to enable similar-face search.",
            )
        rows, total = search.similar_faces(
            conn, face_id, index, top_k=config.semantic_top_k, limit=limit, offset=offset
        )
        return {"total": total, "count": len(rows), "offset": offset, "photos": rows}

    @app.get("/api/exif/{photo_id}")
    def api_exif(photo_id: int, conn: sqlite3.Connection = Depends(get_conn)):
        # Lazy, read-on-demand capture settings (ƒ/ISO/shutter/lens) for the
        # lightbox info panel. Not stored in the catalog, so this opens the source
        # file; a missing file or EXIF-free image just yields an empty dict (the
        # photo still exists — only an unknown id is a 404).
        row = conn.execute("SELECT path FROM photos WHERE id=?", (photo_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "photo not found")
        src = row["path"]
        if not src or not Path(src).exists():
            return {}
        try:
            return metadata.read_exif_settings(Path(src))
        except Exception:
            return {}

    @app.put("/api/photos/{photo_id}/favorite")
    def api_set_favorite(
        photo_id: int,
        payload: FavoriteRequest,
        conn: sqlite3.Connection = Depends(get_conn),
    ):
        if not db.set_favorite(conn, photo_id, payload.favorite):
            raise HTTPException(404, "photo not found")
        return {"ok": True, "favorite": payload.favorite}

    @app.post("/api/photos/bulk")
    def api_bulk(payload: BulkRequest, conn: sqlite3.Connection = Depends(get_conn)):
        # Apply one flag to a whole selection (multi-select bulk actions). Behind
        # the same-origin write guard like the other mutations.
        actions = {
            "favorite": (db.set_favorite_bulk, True),
            "unfavorite": (db.set_favorite_bulk, False),
            "hide": (db.set_hidden_bulk, True),
            "unhide": (db.set_hidden_bulk, False),
        }
        if payload.action not in actions:
            raise HTTPException(400, f"unknown bulk action: {payload.action}")
        fn, value = actions[payload.action]
        updated = fn(conn, payload.ids, value)
        return {"ok": True, "updated": updated}

    # -- media ------------------------------------------------------------
    def _source_status(conn: sqlite3.Connection, photo_id: int, path: Path) -> str:
        try:
            if path.is_symlink() or not path.is_file():
                return "offline"
            info = path.stat()
            row = conn.execute(
                "SELECT p.bytes, p.sha1, t.mtime_ns FROM photos p "
                "JOIN source_times t ON p.id=t.photo_id WHERE p.id=?", (photo_id,),
            ).fetchone()
            if row and row["sha1"] and (
                info.st_size != row["bytes"] or info.st_mtime_ns != row["mtime_ns"]
            ) and metadata.sha1_of(path) != row["sha1"]:
                return "changed"
        except OSError:
            return "offline"
        return "available"

    def _still_source(row) -> Path | None:
        """The still-image file to derive thumb/preview variants from.

        For a video that's the content-addressed **poster frame** (its ``path`` is
        the un-decodable video itself); for a photo it's the original. Returns
        ``None`` when that file is missing.
        """

        if row["is_video"]:
            sha1 = row["sha1"]
            poster = config.posters_dir / sha1[:2] / f"{sha1}.jpg" if sha1 else None
            return poster if (poster and poster.exists()) else None
        src = Path(row["path"]) if row["path"] else None
        return src if (src and src.exists()) else None

    @app.get("/api/image/{photo_id}")
    def api_image(photo_id: int, conn: sqlite3.Connection = Depends(get_conn)):
        # Serves the raw original — for a video that's the playable file itself, so
        # the lightbox can stream it through a <video> element.
        row = conn.execute("SELECT path FROM photos WHERE id=?", (photo_id,)).fetchone()
        if row is None or not Path(row["path"]).exists():
            raise HTTPException(404, "image not found")
        if _source_status(conn, photo_id, Path(row["path"])) != "available":
            raise HTTPException(409, "Original unavailable or changed since indexing")
        return FileResponse(row["path"])

    @app.get("/api/preview/{photo_id}")
    def api_preview(photo_id: int, conn: sqlite3.Connection = Depends(get_conn)):
        row = conn.execute(
            "SELECT path, sha1, is_video, thumb_path FROM photos WHERE id=?", (photo_id,)
        ).fetchone()
        if row is None:
            raise HTTPException(404, "image not found")
        src = _still_source(row)
        if src and not row["is_video"] and _source_status(conn, photo_id, src) != "available":
            src = None
        if src is None:
            # A video without a poster yet (e.g. a pre-ffmpeg row) falls back to its
            # stored thumbnail so the lightbox still shows something.
            if row["thumb_path"] and Path(row["thumb_path"]).exists():
                return _derivative(row["thumb_path"])
            raise HTTPException(404, "image not found")
        sha1 = row["sha1"] or metadata.sha1_of(src)
        try:
            dest = metadata.cached_resized(
                config.previews_dir, src, sha1, config.preview_size, quality=88
            )
        except Exception:
            # Any decode/encode failure (corrupt or exotic format) falls back to
            # streaming the still source so the lightbox still works.
            return _derivative(src)
        return _derivative(dest)

    @app.get("/api/thumb/{photo_id}")
    def api_thumb(
        photo_id: int,
        size: int | None = Query(None, ge=64, le=1024),
        conn: sqlite3.Connection = Depends(get_conn),
    ):
        row = conn.execute(
            "SELECT thumb_path, path, sha1, is_video FROM photos WHERE id=?", (photo_id,)
        ).fetchone()
        if row is None:
            raise HTTPException(404, "photo not found")
        # A non-default size (e.g. the retina 2x ``srcset`` variant) is generated
        # and cached on demand from the still source (the poster, for a video).
        if size and size != config.thumb_size:
            src = _still_source(row)
            if src and (row["is_video"] or _source_status(conn, photo_id, src) == "available"):
                sha1 = row["sha1"] or metadata.sha1_of(src)
                try:
                    return _derivative(metadata.cached_resized(config.thumbs_dir, src, sha1, size))
                except Exception:
                    pass  # fall back to the pre-generated default thumb
        thumb = row["thumb_path"]
        if thumb and Path(thumb).exists():
            return _derivative(thumb)
        src = _still_source(row)
        if src and (row["is_video"] or _source_status(conn, photo_id, src) == "available"):
            return _derivative(src)
        raise HTTPException(404, "thumbnail not found")

    @app.get("/api/face/{face_id}")
    def api_face(face_id: int, conn: sqlite3.Connection = Depends(get_conn)):
        row = conn.execute("SELECT crop_path FROM faces WHERE id=?", (face_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "face crop not found")
        crop = row["crop_path"]
        if not crop or not Path(crop).exists():
            # The crop may have failed to write at index time (crop_path=NULL) or
            # been deleted since; rebuild it from the source photo before 404ing.
            from . import indexer

            crop = indexer.regenerate_face_crop(conn, config, face_id)
            if not crop:
                raise HTTPException(404, "face crop not found")
        return _derivative(crop)

    # -- smart albums (saved searches) ------------------------------------
    @app.get("/api/albums")
    def api_albums(conn: sqlite3.Connection = Depends(get_conn)):
        return {"albums": db.list_saved_searches(conn)}

    @app.post("/api/albums")
    def api_create_album(
        payload: AlbumRequest, conn: sqlite3.Connection = Depends(get_conn)
    ):
        if not payload.name.strip():
            raise HTTPException(400, "name must not be empty")
        album_id = db.create_saved_search(conn, payload.name, payload.query)
        return {"ok": True, "id": album_id}

    @app.delete("/api/albums/{album_id}")
    def api_delete_album(album_id: int, conn: sqlite3.Connection = Depends(get_conn)):
        db.delete_saved_search(conn, album_id)
        return {"ok": True}

    # -- persons ----------------------------------------------------------
    @app.get("/api/persons")
    def api_persons(conn: sqlite3.Connection = Depends(get_conn)):
        return {"persons": library.list_persons(conn)}

    @app.patch("/api/persons/{person_id}")
    def api_rename(
        person_id: int, payload: RenameRequest, conn: sqlite3.Connection = Depends(get_conn)
    ):
        if not payload.name.strip():
            raise HTTPException(400, "name must not be empty")
        try:
            library.rename_person(conn, person_id, payload.name)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"ok": True}

    @app.delete("/api/persons/{person_id}")
    def api_delete_person(person_id: int, conn: sqlite3.Connection = Depends(get_conn)):
        library.delete_person(conn, person_id)
        return {"ok": True}

    @app.get("/api/persons/{person_id}/faces")
    def api_person_faces(person_id: int, conn: sqlite3.Connection = Depends(get_conn)):
        return {"faces": library.list_person_faces(conn, person_id)}

    @app.post("/api/persons/{person_id}/merge")
    def api_merge_person(
        person_id: int, payload: MergeRequest, conn: sqlite3.Connection = Depends(get_conn)
    ):
        try:
            library.merge_persons(conn, payload.source_id, person_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"ok": True, "person_id": person_id}

    @app.put("/api/persons/{person_id}/cover")
    def api_set_cover(
        person_id: int, payload: CoverRequest, conn: sqlite3.Connection = Depends(get_conn)
    ):
        try:
            library.set_cover_face(conn, person_id, payload.face_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"ok": True}

    # -- clusters & assignment -------------------------------------------
    @app.get("/api/clusters")
    def api_clusters(conn: sqlite3.Connection = Depends(get_conn)):
        from . import indexer

        # confirmed faces -> "looks like X"
        enrollment = indexer._load_enrollment(conn, config.min_face_quality)
        return {"clusters": library.list_clusters(
            conn,
            enrollment=None if enrollment.is_empty else enrollment,
            k=config.recognition_k,
            threshold=config.face_match_threshold,
        )}

    @app.post("/api/clusters/{cluster_id}/assign")
    def api_assign_cluster(
        cluster_id: int, payload: AssignRequest, conn: sqlite3.Connection = Depends(get_conn)
    ):
        # Report which faces were named so the UI can offer an exact undo.
        face_ids = [
            r["id"]
            for r in conn.execute(
                "SELECT id FROM faces WHERE cluster_id=? AND person_id IS NULL", (cluster_id,)
            )
        ]
        try:
            person_id = library.assign_cluster(
                conn, cluster_id, name=payload.name, person_id=payload.person_id
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"ok": True, "person_id": person_id, "face_ids": face_ids}

    @app.post("/api/clusters/{cluster_id}/unassign")
    def api_unassign_cluster(
        cluster_id: int,
        payload: UnassignClusterRequest,
        conn: sqlite3.Connection = Depends(get_conn),
    ):
        restored = library.unassign_cluster(conn, cluster_id, payload.face_ids, payload.person_id)
        return {"ok": True, "restored": restored}

    @app.post("/api/faces/{face_id}/assign")
    def api_assign_face(
        face_id: int, payload: AssignRequest, conn: sqlite3.Connection = Depends(get_conn)
    ):
        try:
            person_id = library.assign_face(
                conn, face_id, name=payload.name, person_id=payload.person_id
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"ok": True, "person_id": person_id}

    @app.post("/api/faces/{face_id}/unassign")
    def api_unassign_face(face_id: int, conn: sqlite3.Connection = Depends(get_conn)):
        library.unassign_face(conn, face_id)
        return {"ok": True}

    @app.post("/api/faces/recognize")
    def api_recognize_faces():
        # Propagate the names you've confirmed to every other face in the catalog (from the
        # stored embeddings; nothing is re-detected). Behind the same-origin write guard.
        from . import housekeeping

        return housekeeping.recognize_faces(config)

    @app.get("/api/faces/review")
    def api_review_faces(conn: sqlite3.Connection = Depends(get_conn)):
        # Active-learning review queue: low-confidence auto-tags for the user to
        # confirm (assign → confidence 1.0) or reject (unassign → records a
        # negative that penalises that identity in future recognition).
        faces = library.low_confidence_faces(
            conn, max_confidence=config.review_confidence
        )
        return {"threshold": config.review_confidence, "count": len(faces), "faces": faces}

    # -- web UI -----------------------------------------------------------
    @app.get("/", response_class=HTMLResponse)
    def index():
        return (WEB_DIR / "index.html").read_text(encoding="utf-8")

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    return app
