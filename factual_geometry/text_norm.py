"""Text normalization modes for the FOF-80M / F2LLM-v2-80M benchmark.

- ``raw``: claim text unchanged.
- ``unicode_ws``: NFC, typographic quotes to ASCII, control/format characters removed, whitespace
  collapsed. Scientific symbols (``Cα``, ``Å``, ``ΔBF``, ``–``, ``−``, ``≥``, ``≤``, ``²``, ``µ``) are kept.
  NFC rather than NFKC: NFKC rewrites ``²`` to ``2`` and ``µ`` to ``μ``.
- ``fof_paper_ascii``: the ``clean`` function from the FOF-80M model card, verbatim (NFKD, then
  ASCII-ignore). It deletes ``−``, ``–``, ``±``, Greek letters and superscripts, e.g.
  ``(− 2.0SD)`` becomes ``( 2.0SD)`` and ``2007–2009`` becomes ``20072009``.
"""

from __future__ import annotations

import re
import unicodedata

NORM_MODES: tuple[str, ...] = ("raw", "unicode_ws", "fof_paper_ascii")

_QUOTE_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u2032": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2033": '"',
    }
)
_WS_RE = re.compile(r"\s+")
_LINEBREAK_RE = re.compile(r"[\n\r\t]+")


def _unicode_ws(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_QUOTE_MAP)
    text = _LINEBREAK_RE.sub(" ", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) not in ("Cc", "Cf"))
    return _WS_RE.sub(" ", text).strip()


def _fof_paper_ascii(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKD", text)
    text = text.replace("”", '"').replace("“", '"').replace("’", "'").replace("‘", "'")
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[\n\r\t]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_text(text: str, mode: str = "raw") -> str:
    """Apply normalization ``mode`` (one of :data:`NORM_MODES`) to ``text``."""
    if mode == "raw":
        return text
    if mode == "unicode_ws":
        return _unicode_ws(text)
    if mode == "fof_paper_ascii":
        return _fof_paper_ascii(text)
    raise ValueError(f"Unknown norm mode {mode!r}; expected one of {NORM_MODES}")


def has_non_ascii(text: str) -> bool:
    """True when ``text`` contains any character outside 7-bit ASCII."""
    return any(ord(ch) > 127 for ch in text)
