"""Small text helpers."""

from __future__ import annotations

import unicodedata


def nfc(text: str) -> str:
    """Unicode NFC form. macOS file systems hand back decomposed (NFD) names
    ("e" + combining accent), while people type and browsers send composed text, so
    names that feed display/search are normalised to NFC."""

    return unicodedata.normalize("NFC", text)


def fold(text: str | None) -> str:
    """Key for "contains" searches: no case, no accents ("ÈSTATE" and "estate" match).

    Registered as the SQL function ``fold`` on every catalog connection (``db.connect``),
    because SQLite's ``LIKE`` only ignores the case of ASCII letters.
    """

    if not text:
        return ""
    if text.isascii():
        return text.lower()
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()
