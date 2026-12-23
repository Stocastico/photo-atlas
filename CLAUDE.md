# CLAUDE.md

Guidance for Claude Code working in this repo. Keep it accurate — update it when
the architecture or workflow changes.

## What this is

Photo Atlas: a local-first tool to navigate years of photos by **person, scene,
place, date** and **natural-language semantic search**. A CLI indexes a photo
tree into a single SQLite catalog (+ thumbnails/face crops/previews) and a
FastAPI app serves a no-build-step vanilla-JS web UI. Everything runs locally;
photos never leave the machine.

## Environment & commands

Uses [uv](https://docs.astral.sh/uv/). The `dev` dependency group (pytest, httpx,
ruff, mypy) is installed by default.

```bash
uv sync                       # core app + dev tooling into .venv (incl. SigLIP/ONNX)
uv sync --extra heic|dlib     # other optional features (offline ~150k-city geocoding is core)
uv run pytest -q              # full test suite (coverage gate: --cov-fail-under=80)
uv run ruff check src tests   # lint (must pass)
uv run mypy                   # type check, src only (must pass)
uv run photo-atlas --help     # the CLI
```

CI mirrors this: a `lint` job (`ruff check src tests` + `mypy`) and a `test`
matrix (Ubuntu 3.11/3.12, macOS and Windows 3.12) running `uv run pytest -q`. Always run all three
locally before committing.

In the remote (web) environment a SessionStart hook (`.claude/hooks/session-start.sh`)
runs `uv sync` and puts `.venv/bin` on the `PATH`.

## Golden rules

- **Tests must stay offline and green.** No network, no model downloads in the
  default suite. For SigLIP/ONNX code, either test the pure logic with hand-built
  vectors / **stub encoders**, or gate a live round-trip behind an env var (e.g.
  `PHOTO_ATLAS_SCENE_MODEL`) with `pytest.mark.skipif`. Scene tagging is now
  SigLIP-only, so any path that *indexes* must inject the picklable
  `tests/scene_stub.StubTagger` (an autouse conftest fixture patches
  `indexer.get_tagger` for in-process paths; the parallel/spawn path takes
  `index_path(..., tagger=StubTagger())` since a monkeypatch can't cross processes).
  `onnxruntime`/`tokenizers` are core deps but imported lazily inside
  functions/`__init__`, never at module top level, so importing a module never
  triggers a model download.
- **Coverage gate is 80%** (enforced via pyproject `addopts`). New code needs tests.
- **ruff + mypy clean.** ruff selects `E,F,I,B,UP`, line-length 100; `B008` is
  ignored (FastAPI's `Depends()`/`Query()` default idiom). mypy checks `src/` only.
- Models (YuNet detector + **ArcFace R100** recogniser by default, SigLIP 2
  vision/text towers, tokenizer) download on demand to `~/.photo_atlas/models`;
  each has a `PHOTO_ATLAS_*` env override for offline use (incl.
  `PHOTO_ATLAS_ARCFACE`, `PHOTO_ATLAS_SCENE_INPUT_SIZE`). Add new downloads via
  `models._resolve`. The legacy SFace recogniser stays selectable (`--faces sface`).

## Module map (`src/photo_atlas/`)

| Module | Role |
| --- | --- |
| `cli.py` | argparse entry point (`index`, `embed`, `dedup`, `tints`, `cluster`, `retag-scenes`, `serve`, `stats`, `prune`, `empty-trash`, `restore`, `recognize`, `face-quality`, `calibrate-faces`, `eval-faces`, `eval-search`, `eval-init-queries`, `export-labels`, `demo`) |
| `config.py` | `AtlasConfig` — library paths + tunables (`~/.photo_atlas`, `PHOTO_ATLAS_HOME`) |
| `db.py` | SQLite schema, additive migrations (`_migrate`), embedding (de)serialisation. `PHOTO_COLUMNS` is the single source of truth for writable photo columns |
| `indexer.py` | the ingest pipeline; decode-once per file, fan-out over a `ProcessPoolExecutor` (main process does all DB writes). Housekeeping (`sweep_orphan_derivatives`, `prune_library`, `delete_photos`, `empty_trash`, `restore_trash`, `export_photos`, `cluster_library`, `calibrate_faces`) lives in `housekeeping.py` and is re-exported here. Also `embed_library`, `embed_face_regions` (per-person grounding backfill), `region_box` (face→person-region geometry), `backfill_phashes`, `retag_scenes`; `delete_photos` moves originals to `trash_dir` (purged by `empty_trash` / CLI `empty-trash`, put back by `restore_trash` / CLI `restore [ids]`, which never overwrites), `export_photos` copies a selection's originals to a folder |
| `metadata.py` | EXIF/dimensions/thumbnails, `cached_resized` derivatives (atomic temp+replace), HEIF opener. Resolves `taken_at` as **exif → filename → mtime** (folder hint slots in via the indexer) |
| `filename_date.py` | `parse_filename_date` — ordered regex registry mining a capture date/time from real filename conventions (Android/iOS/WP/WhatsApp/`YYYY-MM-DD HH.MM.SS`/bare compact/Italian text), validated against a sane calendar range so counters/resolutions aren't misread |
| `video.py` | optional ffmpeg/ffprobe poster-frame + capture-date/GPS extraction for videos (`index_video`); pure `_parse_probe` is the offline-testable seam |
| `faces.py` | shared `_YuNetBackend` detection + `YuNetArcFaceBackend` (default, 512-d via onnxruntime, 5-pt `norm_crop` alignment) / `YuNetSFaceBackend` (legacy 128-d) embed backends, DBSCAN clustering, negative-aware k-NN recognition (`Enrollment` carries positives + "not this person" negatives) |
| `classify.py` | scene tagging: SigLIP 2-only `ZeroShotSceneTagger` (shares the vision encoder with embeddings) |
| `embed.py` | `SigLipImageEncoder` / `SigLipTextEncoder` for semantic search; `configure_text_tokenizer` honours the tokenizer's embedded pad config (SigLIP 2 Gemma) |
| `search.py` | public search entry point: `search_photos`, `facets`, `map_points`, `photo_detail`; re-exports the three modules below so `photo_atlas.search.X` keeps working |
| `filters.py` | filter dict → SQL (`_where`), `_LIST_COLUMNS`, sort/bucket/picture-type tables |
| `semantic.py` | `SemanticIndex`/`semantic_search` (cosine ranking ANDed with filters), `RegionIndex`/`grounded_search` (per-person grounding), `FaceIndex`/`similar_faces`, `similar_photos` |
| `groups.py` | derived groupings: `on_this_day`, `detect_trips`, `find_burst_groups` (perceptual+temporal near-duplicate detection) |
| `planner.py` | model-free decomposition of NL queries → person/people filters + residual visual text (the API grounds the residual on the named person's region when available) |
| `geocode.py` / `folder_meta.py` | GPS→city/country; year/place mined from folder names (incl. a month from a yearless named-month subfolder, e.g. `2026/01-gennaio`) |
| `library.py` | person/cluster management (rename/merge/cover/assign) |
| `api.py` | FastAPI app (`create_app`); media + JSON endpoints; cross-origin write guard; caches the semantic index + text encoder |
| `evaluate.py` | model evaluation harness behind `eval-*`: pure metrics (`verification_metrics`, `identification_metrics`, `rank_metrics`), `evaluate_faces` (named faces re-detected once, embedded by every candidate), `evaluate_search` (user queries + label-free burst check), candidate builders/presets |
| `models.py` | on-demand model downloads (YuNet/ArcFace/SFace + SigLIP 2) with env overrides; `ensure_arcface_models` (default), `ensure_models` (SFace), `ensure_scene_input_size` |
| `web/js/layout.js` | pure justified-row + grouped layout (`buildLayout`, `visibleRange`, `itemAt`, `groupKey`): no DOM, unit-tested by `tests/js/layout_harness.mjs`. `grid.js` windows its rectangles with the page scroll; headers' counts are `null` while more pages are loading |
| `web/` | `index.html` + `styles.css` + native **ES modules** in `web/js/` (`main.js` entry; `state`/`api`/`filters`/`urlstate`/`sidebar`/`grid`/`lightbox`/one module per view), Leaflet vendored locally; **no build step**. Modules import each other cyclically (function declarations only — no import-time side effects outside `main.js`); a `let` can't be reassigned from another module, so expose a setter (see `urlstate.setRestoringState`) |

## Conventions & gotchas

- **DB writes funnel through one connection.** In parallel indexing, workers only do
  CPU-bound prep (`_prepare_photo`, picklable `_PreparedPhoto`); the main process
  commits. Worker-built objects (ONNX sessions) aren't pickled — they're built in
  `_worker_init`.
- **Photo embeddings live in `photos.embedding`/`embed_dim` but are deliberately
  NOT in `PHOTO_COLUMNS`** — they'd bloat the grid/list payload. They're written
  separately (`db.set_photo_embedding` from `embed`, or `db.set_photo_embedding_blob`
  from the index pipeline's pre-serialised blob — **both** bump
  `meta['embeddings_version']`) and loaded by `SemanticIndex`. The API caches that index
  keyed on `(count, max_id, embeddings_version)`, so an in-place `embed`/`index --embed
  --recompute` (same count + max id) still invalidates the cache and a running `serve`
  reloads it.
- **Per-person grounding embeddings live on `faces.region_embedding`/`region_dim`.**
  A SigLIP embedding of the region *around* each face (`indexer.region_box`), in the
  **same joint image/text space** as `photos.embedding` (so a text query is comparable
  to it) — distinct from the face row's `embedding`, which is the ArcFace **recognition**
  vector in a different space. Computed at index time when embeddings are on (same
  encoder as the photo embedding, in `_prepare_photo` → carried via `replace_faces`) and
  backfillable on an existing catalog with `indexer.embed_face_regions` (run by
  `photo-atlas embed` after the photo pass). `db.set_face_region_embedding` bumps
  `meta['face_regions_version']`; the API caches `RegionIndex` keyed on
  `(count, max_face_id, face_regions_version)` so an in-place backfill still reloads it.
  `grounded_search` is used by `GET /api/photos?text=` only when the planner names a
  person who *has* region embeddings (else it falls back to whole-image semantic search).
- **The perceptual hash (`photos.phash`, dHash hex) is also out of `PHOTO_COLUMNS`**
  (written via `db.set_phash`, kept off `_LIST_COLUMNS`), but unlike embeddings it's
  *always* computed at index time (it's cheap) — `_commit_prepared` refreshes it on
  every re-index, and `indexer.backfill_phashes` (CLI `dedup`) fills it for older
  catalogs. `search.find_burst_groups` reads it for the Duplicates tab; videos carry
  no phash so they fall out naturally.
- **`photos.tint` (average colour, `rrggbb`, schema v4) is the grid's blur-up placeholder.**
  Out of `PHOTO_COLUMNS` like `phash` (written via `db.set_tint`, listed via `_LIST_COLUMNS`),
  computed at index time and backfilled from thumbnails by `indexer.backfill_tints` (CLI
  `tints`). `photos.width/height` are stored **EXIF-transposed** (displayed orientation) since
  the layout derives aspect ratio from them; older catalogs with rotated photos keep
  pre-rotation dims until re-indexed (the lightbox face-box helper compensates).
- **`favorite`, `is_video` and `hidden` are also kept out of `PHOTO_COLUMNS`** so a
  re-index (an `ON CONFLICT DO UPDATE` over only those columns) never resets them; all
  are appended to `_LIST_COLUMNS` by hand and written via their own UPDATEs (bulk via
  `db.set_*_bulk`, the `POST /api/photos/bulk` multi-select action). `hidden` is a
  tri-state `_where` filter — absent (no clause, keeps `_where({})` empty), `False`
  (exclude, the API browsing default), `True` (only hidden, the 🙈 review chip). Videos are
  ingested by `index_video` (poster frame stored content-addressed under
  `posters_dir`; `path` stays the playable file so `/api/image` streams it), gated on
  `video.ffmpeg_available()` — no ffmpeg means videos are counted but not indexed.
  `extract_poster` writes the poster to an atomic `.part` temp, so it **must** pass
  `-f image2` to pin the muxer (ffmpeg otherwise infers the format from the `.part`
  extension and fails); the `at=` seek falls back to the opening frame for short clips.
- **Embeddings are stamped with their model.** `meta['embedding_model']` (SigLIP vision
  model file name, `models.scene_model_id()`) and `meta['face_model']` (`backend.model_id`)
  are claimed on first use via `db.claim_model`; a later run on a different model raises
  `db.ModelMismatchError` (CLI exit 2) unless `--accept-model-change` — or, for photo
  embeddings, a library-wide `embed --recompute`. The API disables text search (409,
  `stale_embeddings` in `/api/capabilities`) when the stamp differs from the configured model;
  "more like this" still works since it only compares stored vectors. Add the new model's
  file name to the right stamp whenever you add an embedding model.
- **Face/recognition tunables** (`AtlasConfig`) have `PHOTO_ATLAS_*` env overrides:
  `FACE_THRESHOLD`, `CLUSTER_EPS`, `REVIEW_CONFIDENCE`, `FACE_SCORE`, `DETECT_MAX_SIDE`,
  `MIN_FACE_PX`; `photo-atlas calibrate-faces` derives the first three from human-named
  faces. ONNX providers: `PHOTO_ATLAS_PROVIDERS` (auto = CUDA/DirectML if present).
- **Facet filters accept a scalar or a list** (OR within a facet, AND across facets).
  Semantic search is a *ranking* layered on top, via the `text` query param.
- **Human-confirmed = `faces.confidence >= 1.0`**, however it got there (`assign_face`,
  `assign_cluster`, confirming a guess; migration v2 promoted faces named through clusters
  before this was true). Enrolment (`indexer._load_enrollment`), `calibrate-faces`, `eval-faces`
  and `--recompute` carry-over use only those; unconfirmed auto-tags are never ground truth.
  `housekeeping.recognize_faces` (CLI `recognize`, `POST /api/faces/recognize`, the “Auto-tag”
  button) re-runs k-NN over the **stored** embeddings for every non-confirmed face, so naming
  someone reaches already-indexed photos without re-indexing. Cluster cards come from
  `library.list_clusters` (samples = faces closest to the centroid; `suggestion` = “looks like X”).
- **Face quality** (`faces.quality`, 0-1, schema v3): `faces.face_quality` blends size,
  Laplacian sharpness and landmark-based pose (geometric mean; constants are sensible defaults,
  not tuned). Set at index time (`FaceObservation.quality`, fallback size+sharpness for backends
  without landmarks), backfilled from crops by `face-quality`. Used to (a) lead cluster previews and
  person covers with legible faces, (b) force guesses on poor faces (`review_quality`, 0.35) into
  “Review guesses” via `cap_confidence_for_quality`, and (c) optionally gate enrolment/clustering/
  auto-tagging with `PHOTO_ATLAS_MIN_FACE_QUALITY` (default 0 = off; unscored faces are never excluded).
- **Face active learning:** correcting an auto-tag (un/reassign) records a
  `face_negatives` row; `_load_enrollment` feeds those into `Enrollment` so
  `knn_person_match` penalises a rejected identity. A human `assign_face` sets
  `confidence=1.0`; the "Review guesses" list (`/api/faces/review`) shows auto-tags
  below `config.review_confidence`. **`index --recompute` preserves manual naming:**
  before `replace_faces` blanket-deletes a photo's faces, `_carry_human_labels`
  (IoU-matched by bbox) copies any prior `confidence>=1.0` assignment onto the
  re-detected face, so re-indexing refreshes detection/embeddings without wiping names.
- **Frontend tests:** pure helpers (grid windowing, URL state, facet cache, zoom) are
  exercised by Node harnesses in `tests/js/*_harness.mjs` (layout, lightbox/face boxes, quick-review keys, …) that `import()` the real
  modules over `tests/js/fake_dom.mjs` (`tests/test_web_js.py`); a real-Chromium smoke
  test (`tests/js/browser_smoke.cjs` via `tests/test_web_browser.py`) loads the UI against the
  demo library and fails on any console/page/request error. Both skip when Node /
  Playwright aren't installed. `tests/test_web_modules.py` statically checks that every
  `import {x} from "./y.js"` has a matching `export` and that `web/js/*` is packaged.
- **Cross-platform (macOS default, Windows).** CI runs the suite on ubuntu (3.11/3.12), macos-latest and windows-latest. Rules: names from the file system are normalised with `textutil.nfc` before they feed display/search columns (the stored `path` stays byte-exact); anything that replaces/deletes a file another handle may hold open goes through `fsutil.replace_atomic` / `unlink_quietly` (Windows raises `PermissionError`); never print without `cli._configure_streams()` having run (non-UTF-8 consoles); worker pools are `spawn` and capped at 61 on Windows; tests can't import `tests.*` (not a package) — share helpers as bare modules like `scene_stub`/`face_stubs`.
- **`prune` never trusts a mass disappearance**: photos on an unmounted volume, or all missing ones when
  they are most of the catalog, count as `offline` and keep their rows (names, stars) unless `--force`.
- **Plain-text search (`q`) goes through the SQL function `fold`** (`textutil.fold`, registered by
  `db.connect`): no case, no accents. A connection opened without `db.connect` doesn't have it.
- Open work lives in `TODO.md` (keep it short: delete an item when it ships); performance notes in
  `PERFORMANCE.md`, models in `MODELS.md`. `docs/archive/` is history, not guidance.

## Git

Develop on a feature branch, never commit directly to `main`. Run ruff + mypy +
pytest before every commit. Open PRs against `main`; don't create a PR unless asked.
