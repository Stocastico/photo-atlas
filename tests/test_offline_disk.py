"""A disconnected disk must never cost the user the names, stars and albums in the catalog."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from photo_atlas import cli, db, housekeeping, indexer
from photo_atlas.config import AtlasConfig


def _seed(tmp_path, count, *, folder=None):
    cfg = AtlasConfig(home=tmp_path / "lib").ensure_dirs()
    folder = folder or tmp_path / "pics"
    conn = db.connect(cfg.db_path)
    paths = [folder / f"{i}.jpg" for i in range(count)]
    for i, p in enumerate(paths):
        db.upsert_photo(conn, {"path": str(p), "filename": p.name, "sha1": f"{i:040x}"})
    conn.commit()
    conn.close()
    return cfg, paths


def _count(cfg):
    conn = db.connect(cfg.db_path)
    try:
        return conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0]
    finally:
        conn.close()


def test_prune_keeps_the_catalog_when_most_files_vanished(tmp_path, capsys):
    cfg, _ = _seed(tmp_path, 30)  # nothing exists: the mount point is empty
    result = indexer.prune_library(cfg)
    assert (result["removed"], result["offline"]) == (0, 30)
    assert _count(cfg) == 30

    assert cli.main(["--home", str(cfg.home), "prune"]) == 0
    assert "--force" in capsys.readouterr().out
    assert _count(cfg) == 30

    assert cli.main(["--home", str(cfg.home), "prune", "--force"]) == 0
    assert _count(cfg) == 0


def test_prune_still_removes_a_minority_of_missing_files(tmp_path):
    cfg, paths = _seed(tmp_path, 30)
    paths[0].parent.mkdir()
    for p in paths[:20]:
        p.write_bytes(b"x")
    result = indexer.prune_library(cfg)
    assert (result["removed"], result["kept"], result["offline"]) == (10, 20, 0)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX mount points")
@pytest.mark.parametrize(
    ("path", "root"),
    [
        ("/Volumes/Foto/2019/a.jpg", "/Volumes/Foto"),
        ("/media/ste/Foto/a.jpg", "/media/ste/Foto"),
        ("/run/media/ste/Foto/a.jpg", "/run/media/ste/Foto"),
        ("/mnt/nas/a.jpg", "/mnt/nas"),
        ("/Users/ste/Pictures/a.jpg", None),
    ],
)
def test_volume_root(path, root):
    assert housekeeping.volume_root(path) == (None if root is None else Path(root))


def test_prune_keeps_the_photos_of_a_disconnected_volume(tmp_path, monkeypatch):
    cfg, paths = _seed(tmp_path, 6)
    paths[0].parent.mkdir()
    for p in paths[:4]:
        p.write_bytes(b"x")
    gone = tmp_path / "Volumes" / "Foto"
    monkeypatch.setattr(
        housekeeping, "volume_root", lambda p: gone if p.endswith("5.jpg") else None
    )
    result = indexer.prune_library(cfg)
    assert (result["removed"], result["kept"], result["offline"]) == (1, 4, 1)


def test_a_photo_that_cannot_be_trashed_stays_in_the_catalog(tmp_path, monkeypatch):
    cfg, paths = _seed(tmp_path, 2)
    paths[0].parent.mkdir()
    for p in paths:
        p.write_bytes(b"x")

    from photo_atlas.metadata import sha1_of

    conn = db.connect(cfg.db_path)
    conn.execute("UPDATE photos SET sha1=?", (sha1_of(paths[0]),))
    conn.commit()
    conn.close()

    def fail(config, photo_id, src):
        if src == paths[0]:
            raise PermissionError("read-only disk")

    monkeypatch.setattr(housekeeping, "_move_to_trash", fail)
    result = indexer.delete_photos(cfg, [1, 2])
    assert (result["rows"], result["files"], result["failed"]) == (1, 1, 1)
    assert _count(cfg) == 1
