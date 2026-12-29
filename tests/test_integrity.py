from PIL import Image

from photo_atlas import db, indexer, library


def test_move_and_replacement(config, tmp_path):
    root = tmp_path / "pics"
    root.mkdir()
    path = root / "a.jpg"
    Image.new("RGB", (40, 40), "red").save(path)

    def scan(**kwargs):
        return indexer.index_path(config, root, backend_name="none", geocode=False, **kwargs)

    assert scan().indexed == 1
    conn = db.connect(config.db_path)
    conn.execute("UPDATE photos SET favorite=1")
    conn.commit()
    new = path.rename(root / "b.jpg")
    assert scan().failed == 0
    row = conn.execute("SELECT * FROM photos").fetchone()
    assert row["path"] == str(new.resolve()) and row["favorite"]
    Image.new("RGB", (60, 60), "blue").save(new)
    assert scan().failed == 1
    assert scan(recompute=True).indexed == 1
    current = conn.execute("SELECT * FROM photos").fetchone()
    assert current["id"] != row["id"] and not current["favorite"]
    assert indexer.delete_photos(config, [row["id"]])["files"] == 0
    assert new.exists()
    conn.close()


def test_preserve_feedback_and_invalidate_regions(config, tmp_path):
    path = tmp_path / "a.jpg"
    Image.new("RGB", (40, 40), "red").save(path)
    indexer.index_path(config, path, backend_name="none", geocode=False)
    conn = db.connect(config.db_path)
    pid = conn.execute("SELECT id FROM photos").fetchone()[0]
    box = dict(bbox_x=1, bbox_y=1, bbox_w=10, bbox_h=10)
    db.replace_faces(conn, pid, [{**box, "region_embedding": bytes(4)}])
    fid = conn.execute("SELECT id FROM faces").fetchone()[0]
    library.assign_face(conn, fid, name="Anna")
    version = db.get_meta(conn, "face_regions_version")
    person = library.assign_face(conn, fid, name="Bea")
    assert version != db.get_meta(conn, "face_regions_version")
    rows = indexer._carry_human_labels(conn, pid, [box])
    db.replace_faces(conn, pid, rows)
    conn.commit()
    indexer.index_path(config, path, backend_name="none", geocode=False, recompute=True)
    assert conn.execute("SELECT person_id FROM faces WHERE id=?", (fid,)).fetchone()[0] == person
    assert conn.execute("SELECT COUNT(*) FROM face_negatives").fetchone()[0] == 1
    conn.close()


def test_unavailable_source_cannot_replace_preview_or_export(config, tmp_path):
    from fastapi.testclient import TestClient

    from photo_atlas.api import create_app

    path = tmp_path / "source.jpg"
    Image.new("RGB", (40, 40), "red").save(path)
    indexer.index_path(config, path, backend_name="none", geocode=False)
    client = TestClient(create_app(config))
    raw = client.get("/api/image/1")
    assert raw.status_code == 200
    path.write_bytes(b"replacement")
    assert client.get("/api/photos/1").json()["source_status"] == "changed"
    assert client.get("/api/image/1").status_code == 409
    assert client.get("/api/preview/1").content == client.get("/api/thumb/1").content
    assert indexer.export_photos(config, [1], tmp_path / "export")["copied"] == 0
    path.unlink()
    assert client.get("/api/photos/1").json()["source_status"] == "offline"


def test_scope_prune_does_not_remove_other_roots(config, tmp_path):
    paths = [tmp_path / "one" / "1.jpg", tmp_path / "two" / "2.jpg"]
    for i, path in enumerate(paths):
        path.parent.mkdir()
        Image.new("RGB", (40, 40), (i * 160, 0, 0)).save(path)
        indexer.index_path(config, path, backend_name="none", geocode=False)
        path.unlink()
    result = indexer.prune_library(config, root=paths[0].parent)
    assert result["removed"] == 1
    conn = db.connect(config.db_path)
    assert conn.execute("SELECT filename FROM photos").fetchone()[0] == "2.jpg"
    conn.close()
