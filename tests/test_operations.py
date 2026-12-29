import shutil
import sqlite3

from PIL import Image

from photo_atlas import cli, db, indexer


def test_backup_and_verified_relocation(config, tmp_path):
    args = ["--home", str(config.home)]
    old = tmp_path / "source"
    old.mkdir()
    for i in range(2):
        Image.new("RGB", (10, 10), (100 * i, 0, 0)).save(old / f"{i}.jpg")
    indexer.index_path(config, old, backend_name="none", geocode=False)
    conn = db.connect(config.db_path)
    conn.execute("UPDATE photos SET favorite=1")
    conn.commit()
    backup = tmp_path / "backup.db"
    assert cli.main([*args, "backup", str(backup)]) == 0
    assert cli.main([*args, "backup", str(backup)]) == 1
    snapshot = sqlite3.connect(backup)
    assert snapshot.execute("SELECT SUM(favorite) FROM photos").fetchone()[0] == 2
    snapshot.close()
    new = tmp_path / "new"
    shutil.copytree(old, new)
    move = [*args, "relocate", str(old), str(new)]
    assert cli.main(move) == 0
    (new / "1.jpg").write_bytes(b"corrupt")
    assert cli.main([*move, "--apply"]) == 1
    assert all(str(old) in r[0] for r in conn.execute("SELECT path FROM photos"))
    shutil.copy2(old / "1.jpg", new / "1.jpg")
    assert cli.main([*move, "--apply"]) == 0
    assert all(str(new) in r[0] for r in conn.execute("SELECT path FROM photos"))
    conn.close()


def test_volume_guard(config, tmp_path, monkeypatch):
    marker = tmp_path / "volume-id"
    marker.write_text("other")
    monkeypatch.setenv("PHOTO_ATLAS_VOLUME_MARKER", str(marker))
    monkeypatch.setenv("PHOTO_ATLAS_VOLUME_ID", "photos")
    args = ["--home", str(config.home), "prune"]
    assert cli.main(args) == 2
    marker.unlink()
    assert cli.main(args) == 2
    marker.write_text("photos")
    assert cli.main(args) == 0
