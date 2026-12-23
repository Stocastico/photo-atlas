"""Plain-text search ignores case and accents (SQLite's LIKE only folds ASCII)."""

from __future__ import annotations

import pytest

from photo_atlas import db, models, search


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "atlas.db")
    for i, (name, city) in enumerate(
        [("ÈSTATE.jpg", "Málaga"), ("pranzo.jpg", "Forlì"), ("IMG_1.jpg", None)]
    ):
        c.execute(
            "INSERT INTO photos (path, filename, place_city, indexed_at) VALUES (?, ?, ?, 0)",
            (f"/p/{i}.jpg", name, city),
        )
    yield c
    c.close()


@pytest.mark.parametrize(
    ("query", "names"),
    [
        ("èstate", ["ÈSTATE.jpg"]),
        ("estate", ["ÈSTATE.jpg"]),
        ("MALAGA", ["ÈSTATE.jpg"]),
        ("forli", ["pranzo.jpg"]),
        ("img_1", ["IMG_1.jpg"]),
        ("jpg forl", []),  # a match never spans two fields
    ],
)
def test_search_folds_case_and_accents(conn, query, names):
    rows, _ = search.search_photos(conn, {"q": query})
    assert [r["filename"] for r in rows] == names


def test_sface_download_is_pinned():
    assert models.SFACE_NAME in models.MODEL_SHA256
