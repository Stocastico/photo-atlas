"""Local deployment checks and non-destructive library migration."""
from __future__ import annotations

import os
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

from . import models
from .config import AtlasConfig
from .maintenance import exclusive
from .metadata import sha1_of


def _open(config: AtlasConfig, *, writable: bool = False) -> sqlite3.Connection:
    # URI mode prevents a mistyped home from silently creating an empty catalog.
    mode = "rw" if writable else "ro"
    return sqlite3.connect(f"{config.db_path.resolve().as_uri()}?mode={mode}", uri=True)


def _check(conn: sqlite3.Connection) -> None:
    if conn.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
        raise ValueError("SQLite quick_check failed")
    if conn.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("Catalog contains broken references")
    conn.execute("SELECT id FROM photos LIMIT 1")


def backup(config: AtlasConfig, dest: Path) -> None:
    """Snapshot committed rows, including WAL, without overwriting an earlier backup."""
    with closing(_open(config)) as source:
        with dest.open("xb"):
            pass
        try:
            with closing(sqlite3.connect(dest)) as target:
                source.backup(target)
                _check(target)
        except Exception:
            dest.unlink(missing_ok=True)
            raise


@exclusive
def relocate(config: AtlasConfig, old: Path, new: Path, *, apply: bool = False) -> int:
    """Repoint a copied tree after checking every new file. Never move originals."""
    old, new = old.resolve(), new.resolve(strict=True)
    if old == new or not new.is_dir():
        raise ValueError("Choose a different destination directory")
    changes = []
    with closing(_open(config, writable=apply)) as conn:
        for pid, name, digest in conn.execute("SELECT id,path,sha1 FROM photos"):
            source = Path(name)
            if not source.is_relative_to(old):
                continue
            target = (new / source.relative_to(old)).resolve(strict=True)
            if not digest or not target.is_relative_to(new) or sha1_of(target) != digest:
                raise ValueError(f"Unverified destination: {target}")
            changes.append((str(target), pid, name))
        if not changes:
            raise ValueError("No matching source paths")
        if apply:
            with conn:
                result = conn.executemany(
                    "UPDATE photos SET path=? WHERE id=? AND path=?", changes
                )
                if result.rowcount != len(changes):
                    raise ValueError("Catalog changed during verification")
        return len(changes)


def doctor(config: AtlasConfig, *, download: bool = False) -> int:
    """Check the default face and semantic stack, with no network by default."""
    failed = 0
    print(f"Library: {config.home}, free: {shutil.disk_usage(config.home).free // 2**20} MiB")
    if config.db_path.exists():
        with closing(_open(config)) as conn:
            _check(conn)
            print("SQLite: OK")
    else:
        print("No catalog yet")
    for exe in ("ffmpeg", "ffprobe"):
        print(f"{exe}: {shutil.which(exe) or 'unavailable (optional)'}")
    for ensure in (models.ensure_yunet, models.ensure_arcface, models.ensure_scene_model,
                   models.ensure_scene_text_model, models.ensure_scene_tokenizer):
        try:
            path = ensure(config.models_dir, download=download)
            print(f"{path.name}: available")
        except (OSError, RuntimeError) as exc:
            print(f"{ensure.__name__}: {exc}")
            failed += 1
    return int(bool(failed))


def require_volume() -> None:
    """Optional marker on removable storage must match a user-supplied identifier."""
    marker = os.getenv("PHOTO_ATLAS_VOLUME_MARKER")
    if marker:
        expected = os.getenv("PHOTO_ATLAS_VOLUME_ID")
        if not expected or Path(marker).read_text(encoding="utf-8").strip() != expected:
            raise ValueError("Wrong or unavailable photo volume")
