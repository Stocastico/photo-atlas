# TODO

What is still open. Shipped work and dropped ideas, with their reasons, are in
[docs/archive/backlog-2026.md](docs/archive/backlog-2026.md).

## Needs you (real library or real hardware)

- [ ] **Index the real library** on a copy of the catalog first (`--home` on another folder):
  `photo-atlas index <folder> --embed --prune`, then `cluster`, then name people. Keep `index_errors.log`.
- [ ] **Model bake-off**: name ~20 people, run `eval-init-queries`, edit the queries, then `eval-faces` and
  `eval-search` (see [MODELS.md](MODELS.md)). Decide whether a larger SigLIP 2 is worth it.
- [ ] **`calibrate-faces`** after naming people, to replace the default face thresholds.
- [ ] **macOS / Windows on real hardware**: GPU providers (CoreML, DirectML), HEIC from an iPhone, long Windows
  paths. CI runs both systems but with stub models. CoreML only pays off on Apple Silicon.
- [ ] **InsightFace licence**: read it upstream before sharing a build with anyone
  ([docs/PACKAGING.md](docs/PACKAGING.md)); the weights are for non-commercial research use.

## Next, in order of value

- [ ] Pin YuNet 2026may (OpenCV Zoo) by SHA-256, like the other models: `sha256sum ~/.photo_atlas/models/face_detection_yunet_2026may.onnx`.
- [ ] Query-time prompt template ("this is a photo of …") for short semantic queries: measure with `eval-search` first.
- [ ] Batched GPU inference through one session, instead of one session per worker (only with a GPU host).
- [ ] Evaluate Meta's Perception Encoder (Apache-2.0) once an ONNX export exists.

## Maybe

- [ ] Draggable year / month scrubber in the grid.
- [ ] Filter menu with popovers at the top instead of the sidebar.
- [ ] One-click desktop app ([docs/PACKAGING.md](docs/PACKAGING.md)).
