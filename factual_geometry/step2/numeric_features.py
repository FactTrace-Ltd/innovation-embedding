"""Deterministic numeric / unit mismatch features for a (source claim, candidate claim) pair.

No model and no fitted parameter: quantities are parsed with regular expressions and compared
as numbers. The parser reads integers, decimals, thousands separators, scientific notation,
percentages and percentage points, p-values, fold changes, ranges, negative signs (``-`` and
``−``), comparators (``<``, ``≤``, ``>``, ``≥``, ``=``, ``~`` and their word forms) and a closed
list of units.

Pair features (all in ``[0, 1]``, larger = more evidence of a numeric contradiction):

- ``num_has_numbers_both``: both claims carry at least one quantity.
- ``num_set_mismatch``: symmetric share of quantities, over both claims, left without a match.
- ``num_src_mismatch``: asymmetric share of the *source's* quantities that the candidate does
  not reproduce (a quantity was changed or dropped). Extra quantities that only the candidate
  carries do not count, so a context rewrite that adds ``n = 412`` is not flagged.
- ``num_cand_extra``: share of the candidate's quantities that the source does not carry.
- ``num_max_rel_diff``: largest ``|a - b| / max(|a|, |b|)`` over unmatched source quantities
  paired with their nearest unmatched candidate quantity.
- ``num_comparator_flip``: the same value carries opposite comparators (``p < 0.05`` vs ``p > 0.05``).
- ``num_unit_mismatch``: the same value carries incompatible known units (``25%`` vs ``25 percentage points``).

- ``num_word_swap``: a number word was replaced by a different one (``two`` vs ``three``).

Derived flags: ``num_flag_sym`` (``num_set_mismatch > 0``, or a flip, a unit mismatch or a word
swap), ``num_flag_asym`` (the same with ``num_src_mismatch``) and ``num_flip_or_unit``.

Matching is conservative, in this order: same value and unit; same value with a unit on one
side only; a percentage against the equal fraction (``25%`` and ``0.25`` or ``a quarter``); same
value with two different known units (matched, and flagged as a unit mismatch). ``0.05`` equals
``0.050`` and a quantity repeated inside one claim counts once. Number words (``three``,
``a quarter``) can explain a digit on the other side, but an unmatched number word only counts
when the other claim also has a different unmatched number word, because words like ``one``
are too ambiguous on their own. Numbers that label a table, figure or file are skipped.

Digits glued to letters (``miR-21``, ``COVID-19``, ``MODPEP2.0``, ``A5–2``) are identifiers, not
quantities. They are compared as strings and reported separately as ``id_src_mismatch``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Sequence

import numpy as np

FEATURE_NAMES: tuple[str, ...] = (
    "num_has_numbers_both",
    "num_set_mismatch",
    "num_src_mismatch",
    "num_cand_extra",
    "num_max_rel_diff",
    "num_comparator_flip",
    "num_unit_mismatch",
    "num_flag_sym",
    "num_flag_asym",
    "num_flip_or_unit",
    "num_word_swap",
    "id_src_mismatch",
)


@dataclass(frozen=True)
class NumericMention:
    """One parsed quantity."""

    value: float
    unit: str = ""  # canonical known unit, "" when none was recognised
    comparator: str = ""  # "", "<", "<=", ">", ">=", "=", "~"
    hard: bool = True  # False for number words, which never count as a mismatch on their own
    raw: str = ""

    @property
    def direction(self) -> str:
        return {"<": "lt", "<=": "lt", ">": "gt", ">=": "gt"}.get(self.comparator, "")


# ---------------------------------------------------------------------------
# Normalisation and vocabularies
# ---------------------------------------------------------------------------

_CHAR_MAP = str.maketrans(
    {
        "\u2212": "-",  # minus sign
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2014": "–",
        "\u2264": "<=",
        "\u2a7d": "<=",
        "\u2265": ">=",
        "\u2a7e": ">=",
        "\u2248": "~",
        "\u223c": "~",
        "\u2243": "~",
        "\u00a0": " ",
        "\u2009": " ",
        "\u202f": " ",
        "\uff05": "%",
        "\u2217": "*",  # asterisk operator, used as a multiplication sign
        "\u03bc": "µ",  # Greek mu -> micro sign
    }
)


_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉₋₊", "0123456789-+")
_SUPERSCRIPT_RE = re.compile(r"(?<=\d)[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+")


def _normalize(text: str) -> str:
    t = (text or "").translate(_CHAR_MAP)
    # After a digit a superscript is an exponent ("10⁻³" -> "10^-3"); after a letter it is part of
    # the symbol ("χ²" -> "χ2", the form PDF text extraction produces anyway).
    t = _SUPERSCRIPT_RE.sub(lambda m: "^" + m.group(0).translate(_SUPERSCRIPTS), t)
    return t.translate(_SUPERSCRIPTS).translate(_SUBSCRIPTS)


def _aliases(canonical: str, *names: str) -> dict[str, str]:
    return {n: canonical for n in (canonical, *names)}


# Case-sensitive unit spellings. Bare "m", "l", "M" and "K" are left out as too ambiguous.
_UNITS_CS: dict[str, str] = {
    **_aliases("ms"),
    **_aliases("s", "sec", "secs", "second", "seconds"),
    **_aliases("min", "mins", "minute", "minutes"),
    **_aliases("h", "hr", "hrs", "hour", "hours"),
    **_aliases("day", "d", "days"),
    **_aliases("week", "wk", "wks", "weeks"),
    **_aliases("month", "mo", "months"),
    **_aliases("year", "y", "yr", "yrs", "years"),
    **_aliases("ng"),
    **_aliases("µg", "ug", "mcg"),
    **_aliases("mg"),
    **_aliases("g"),
    **_aliases("kg"),
    **_aliases("µl", "µL", "ul", "uL"),
    **_aliases("ml", "mL"),
    **_aliases("dl", "dL"),
    **_aliases("nm"),
    **_aliases("µm", "um"),
    **_aliases("mm"),
    **_aliases("cm"),
    **_aliases("km"),
    **_aliases("angstrom", "Å", "angstroms", "Angstrom", "Angstroms"),
    **_aliases("nM"),
    **_aliases("µM", "uM"),
    **_aliases("mM"),
    **_aliases("Da"),
    **_aliases("kDa"),
    **_aliases("bp"),
    **_aliases("kb"),
    **_aliases("Hz"),
    **_aliases("kHz"),
    **_aliases("mmHg"),
    **_aliases("kcal"),
    **_aliases("kJ"),
    **_aliases("sd", "SD"),
    **_aliases("U/L"),
    **_aliases("U/mg"),
    **_aliases("mg/kg"),
    **_aliases("mg/dL", "mg/dl"),
    **_aliases("mg/L", "mg/l"),
}
_UNITS_CI = {k.lower(): v for k, v in _UNITS_CS.items() if len(k) > 2}

_NUM_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?(?!\d)|\d+(?:\.\d+)?|(?<![\d.])\.\d+")
_SCI_RE = re.compile(r"\s*[×x*]\s*10\s*(?:\^\s*\(?\s*(-?\d+)\)?|(-\d+))")
_POW_RE = re.compile(r"\^\s*\(?\s*(-?\d+)\)?")
_EXP_RE = re.compile(r"[eE]([-+]?\d+)(?![\w.])")
_PP_RE = re.compile(r"\s?(?:%|percent|per cent)[\s-]?points?\b|\s?percentage[\s-]points?\b|\s?pp\b", re.I)
_PCT_RE = re.compile(r"\s?(?:%|percent\b|per cent\b)", re.I)
_FOLD_RE = re.compile(r"[\s-]?(?:fold|times)\b", re.I)
_X_RE = re.compile(r"\s?[×x](?![\s]*[\d(])(?![A-Za-z])")
_DEG_RE = re.compile(r"\s?(?:°\s?C|℃)|\s?°\s?F|\s?°")
_WORD_UNIT_RE = re.compile(r"[\s-]?([A-Za-zµÅ]+(?:/[A-Za-zµ]+)?)")  # "5 mg", "14Å", "20-day"
_GLUED_ALPHA_RE = re.compile(r"[^\W\d_]+")
_RANGE_GAP_RE = re.compile(r"^\s*(?:-|–|to|and|or|±|\+/-|vs\.?|versus)\s*$", re.I)
_CONNECTORS = "-–._"  # may join the parts of one identifier ("MODPEP2.0", "A5–2")
_LEFT_GLUE = "-–_"  # letters, one of these, then a digit: "miR-21"

_COMPARATORS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(<=|>=|<|>|=|~)\s*$"), ""),
    (re.compile(r"\b(?:no less than|not less than|at least)\s*$", re.I), ">="),
    (re.compile(r"\b(?:no more than|not more than|at most|up to)\s*$", re.I), "<="),
    (re.compile(r"\b(?:less than|fewer than|lower than|smaller than|below|under)\s*$", re.I), "<"),
    (re.compile(r"\b(?:more than|greater than|higher than|larger than|over|above|exceeding|exceeds|exceeded)\s*$", re.I), ">"),
    (re.compile(r"\b(?:approximately|approx\.?|about|around|roughly|nearly|almost|circa|ca\.)\s*$", re.I), "~"),
)
# "Table 7", "Fig. 5", "Additional file 3": a label that points into the paper, not a quantity.
_REF_LABEL_RE = re.compile(
    r"\b(?:tables?|figs?\.?|figures?|files?|eqs?\.?|equations?|refs?\.?|references?|sections?|suppl\.?|supplementary|appendix|chapters?|panels?)\s*(?:S?\d+[A-Za-z]?\s*(?:,|and|to|-|–)\s*)*$",
    re.I,
)
_PVALUE_RE = re.compile(r"(?<![A-Za-z])p\s*(?:-?\s*values?)?\s*(?:of|was|were|is)?\s*(?:<=|>=|<|>|=|~)?\s*$", re.I)

_FRACTION_WORDS: tuple[tuple[re.Pattern[str], float], ...] = (
    (re.compile(r"\bthree[\s-](?:quarters|fourths)\b", re.I), 0.75),
    (re.compile(r"\btwo[\s-]thirds\b", re.I), 2.0 / 3.0),
    (re.compile(r"\b(?:a|one)[\s-](?:quarter|fourth)\b(?!-)", re.I), 0.25),
    (re.compile(r"\b(?:a|one)[\s-]third\b(?!-)", re.I), 1.0 / 3.0),
    (re.compile(r"\b(?:one[\s-])?half\b", re.I), 0.5),
)
_CARDINALS = {w: float(i) for i, w in enumerate("one two three four five six seven eight nine ten eleven twelve".split(), start=1)}
_CARDINAL_RE = re.compile(r"\b(" + "|".join(_CARDINALS) + r")\b", re.I)


def _known_unit(token: str) -> str:
    """Canonical unit for ``token``, or ``""`` when it is not in the closed unit list."""
    if token in _UNITS_CS:
        return _UNITS_CS[token]
    low = token.lower()
    if low in _UNITS_CI:
        return _UNITS_CI[low]
    if "/" in token:
        head, tail = token.split("/", 1)
        base = _known_unit(head)
        if base:
            return f"{base}/{tail.lower()}"
    return ""


def _parse_unit(text: str, pos: int) -> tuple[str, int]:
    """Unit that follows a number ending at ``pos``; returns ``(unit, end)``."""
    rest = text[pos : pos + 40]
    for pattern, unit in ((_PP_RE, "pp"), (_PCT_RE, "%"), (_FOLD_RE, "fold"), (_X_RE, "fold")):
        m = pattern.match(rest)
        if m:
            return unit, pos + m.end()
    m = _DEG_RE.match(rest)
    if m:
        token = m.group(0).replace(" ", "")
        return ("degc" if token in ("°C", "℃") else "degf" if token == "°F" else "deg"), pos + m.end()
    m = _WORD_UNIT_RE.match(rest)
    if m:
        unit = _known_unit(m.group(1))
        if unit:
            return unit, pos + m.end()
    return "", pos


def _comparator(left: str) -> str:
    for pattern, value in _COMPARATORS:
        m = pattern.search(left)
        if m:
            return value or m.group(1)
    return ""


def _expand_token(text: str, start: int, end: int) -> tuple[int, int]:
    """Grow ``[start, end)`` over the surrounding alphanumeric token and its inner connectors."""
    i, j, n = start, end, len(text)
    while i > 0 and (text[i - 1].isalnum() or (text[i - 1] in _CONNECTORS and i > 1 and text[i - 2].isalnum())):
        i -= 1
    while j < n and (text[j].isalnum() or (text[j] in _CONNECTORS and j + 1 < n and text[j + 1].isalnum())):
        j += 1
    return i, j


@lru_cache(maxsize=200_000)
def _parse(text: str) -> tuple[tuple[NumericMention, ...], tuple[str, ...]]:
    t = _normalize(text)
    mentions: list[tuple[int, int, NumericMention]] = []  # (start, end, mention)
    identifiers: list[str] = []
    pos = 0
    while True:
        m = _NUM_RE.search(t, pos)
        if m is None:
            break
        start, end = m.span()
        prev = t[start - 1] if start > 0 else ""
        prev2 = t[start - 2] if start > 1 else ""
        nxt = t[end] if end < len(t) else ""

        # "IL6", "p53", "miR-21", "COVID-19": a digit glued to letters names something, it does not measure it.
        glued_left = prev.isalpha() or (prev != "" and prev in _LEFT_GLUE and prev2.isalpha())
        glued_right = False
        if nxt.isalpha():
            suffix = _GLUED_ALPHA_RE.match(t, end).group(0)
            is_quantity_suffix = (
                bool(_known_unit(suffix))
                or suffix.lower() in ("x", "fold")  # "10x", "2fold"
                or (suffix in ("e", "E") and _EXP_RE.match(t, end) is not None)  # "1e-5"
            )
            glued_right = not is_quantity_suffix
        if glued_left or glued_right:
            i, j = _expand_token(t, start, end)
            token = re.sub(r"[^0-9a-zµα-ω]", "", t[i:j].lower())
            if token:
                identifiers.append(token)
            pos = max(j, end)
            continue

        if _REF_LABEL_RE.search(t[max(0, start - 32) : start]):
            pos = end
            continue

        value = float(m.group(0).replace(",", ""))
        cursor = end
        sci = _SCI_RE.match(t, cursor)
        if sci:
            value *= 10.0 ** int(sci.group(1) or sci.group(2))
            cursor = sci.end()
        else:
            exp = _EXP_RE.match(t, cursor)
            power = _POW_RE.match(t, cursor)
            if exp:
                value *= 10.0 ** int(exp.group(1))
                cursor = exp.end()
            elif power:
                try:
                    value = float(value ** int(power.group(1)))
                except (OverflowError, ZeroDivisionError):
                    value = math.inf
                cursor = power.end()

        sign_start = start
        if prev == "-" and (start == 1 or prev2 in " (=<>~:,;[/±"):
            value, sign_start = -value, start - 1
        elif prev == " " and prev2 == "-" and start > 2 and t[start - 3] in "(=<>~":
            value, sign_start = -value, start - 2

        unit, cursor = _parse_unit(t, cursor)
        left = t[max(0, sign_start - 28) : sign_start]
        comparator = _comparator(left)
        if not unit and _PVALUE_RE.search(left):
            unit = "p"
        mentions.append((start, cursor, NumericMention(value=value, unit=unit, comparator=comparator, raw=t[sign_start:cursor].strip())))
        pos = max(cursor, end)

    # A unit written once after a range or list applies to its earlier members ("2–15%", "30 to 150 °C").
    for i in range(len(mentions) - 2, -1, -1):
        s, e, cur = mentions[i]
        ns, _ne, following = mentions[i + 1]
        if not cur.unit and following.unit and following.unit != "p" and _RANGE_GAP_RE.match(t[e:ns]):
            mentions[i] = (s, e, NumericMention(cur.value, following.unit, cur.comparator, cur.hard, cur.raw))

    taken = [(s, e) for s, e, _m in mentions]
    soft: list[NumericMention] = []
    for pattern, value in _FRACTION_WORDS:
        for fm in pattern.finditer(t):
            if not any(s < fm.end() and fm.start() < e for s, e in taken):
                taken.append(fm.span())
                soft.append(NumericMention(value=value, hard=False, raw=fm.group(0)))
    for cm in _CARDINAL_RE.finditer(t):
        if not any(s < cm.end() and cm.start() < e for s, e in taken):
            soft.append(NumericMention(value=_CARDINALS[cm.group(1).lower()], hard=False, raw=cm.group(0)))

    return tuple(mn for _s, _e, mn in mentions) + tuple(soft), tuple(identifiers)


def extract_mentions(text: str) -> list[NumericMention]:
    """All quantities in ``text``: parsed numbers first (in text order), then number words."""
    return list(_parse(text)[0])


def extract_identifiers(text: str) -> list[str]:
    """Normalised alphanumeric identifiers (``mir21``, ``covid19``) in ``text``."""
    return list(_parse(text)[1])


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def _same(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def _tier(a: NumericMention, b: NumericMention) -> int:
    """Match quality of two mentions: 1 (best) .. 4, or 0 for no match."""
    if _same(a.value, b.value):
        if a.unit == b.unit:
            return 1
        if not a.unit or not b.unit or "p" in (a.unit, b.unit):
            return 2
        return 4
    if a.unit == "%" and not b.unit and _same(a.value / 100.0, b.value):
        return 3
    if b.unit == "%" and not a.unit and _same(b.value / 100.0, a.value):
        return 3
    return 0


def _rel_diff(a: float, b: float) -> float:
    if not (math.isfinite(a) and math.isfinite(b)):
        return 1.0
    top = max(abs(a), abs(b))
    return 0.0 if top == 0.0 else min(1.0, abs(a - b) / top)


def _distinct(mentions: Sequence[NumericMention]) -> list[NumericMention]:
    """Set semantics: a quantity repeated in one claim counts once."""
    seen: set[tuple[float, str, str, bool]] = set()
    out = []
    for m in mentions:
        key = (round(m.value, 12), m.unit, m.direction, m.hard)
        if key not in seen:
            seen.add(key)
            out.append(m)
    return out


def pair_features(source: str, candidate: str) -> dict[str, float]:
    """Numeric mismatch features of ``candidate`` judged against ``source``."""
    src_all, src_ids = _parse(source)
    cand_all, cand_ids = _parse(candidate)
    src, cand = _distinct(src_all), _distinct(cand_all)
    used_s = [False] * len(src)
    used_c = [False] * len(cand)
    flip = unit_mismatch = 0.0
    for tier in (1, 2, 3, 4):
        for i, a in enumerate(src):
            if used_s[i]:
                continue
            for j, b in enumerate(cand):
                if used_c[j] or _tier(a, b) != tier or not (a.hard or b.hard):
                    continue
                used_s[i] = used_c[j] = True
                if tier == 4:
                    unit_mismatch = 1.0
                if a.direction and b.direction and a.direction != b.direction:
                    flip = 1.0
                break

    n_src = sum(m.hard for m in src)
    n_cand = sum(m.hard for m in cand)
    miss_s = [m for m, u in zip(src, used_s) if m.hard and not u]
    miss_c = [m for m, u in zip(cand, used_c) if m.hard and not u]

    max_rel = 0.0
    if miss_s and miss_c:
        order = sorted((_rel_diff(a.value, b.value), i, j) for i, a in enumerate(miss_s) for j, b in enumerate(miss_c))
        done_s: set[int] = set()
        done_c: set[int] = set()
        for rel, i, j in order:
            if i in done_s or j in done_c:
                continue
            done_s.add(i)
            done_c.add(j)
            max_rel = max(max_rel, rel)

    src_mismatch = len(miss_s) / n_src if n_src else 0.0
    cand_extra = len(miss_c) / n_cand if n_cand else 0.0
    set_mismatch = (len(miss_s) + len(miss_c)) / (n_src + n_cand) if (n_src + n_cand) else 0.0
    ids_s, ids_c = set(src_ids), set(cand_ids)
    # A number word replaced by a different number word ("one participant" -> "three participants").
    # "one" is left out: it is usually a pronoun or an article.
    words_s = {m.value for m, u in zip(src, used_s) if not m.hard and not u and m.value != 1.0}
    words_c = {m.value for m, u in zip(cand, used_c) if not m.hard and not u and m.value != 1.0}
    word_swap = float(bool(words_s - words_c) and bool(words_c - words_s))
    return {
        "num_word_swap": word_swap,
        "num_has_numbers_both": float(n_src > 0 and n_cand > 0),
        "num_set_mismatch": set_mismatch,
        "num_src_mismatch": src_mismatch,
        "num_cand_extra": cand_extra,
        "num_max_rel_diff": max_rel,
        "num_comparator_flip": flip,
        "num_unit_mismatch": unit_mismatch,
        "num_flag_sym": float(set_mismatch > 0 or flip > 0 or unit_mismatch > 0 or word_swap > 0),
        "num_flag_asym": float(src_mismatch > 0 or flip > 0 or unit_mismatch > 0 or word_swap > 0),
        "num_flip_or_unit": max(flip, unit_mismatch),
        "id_src_mismatch": len(ids_s - ids_c) / len(ids_s) if ids_s else 0.0,
    }


def pair_features_undirected(text_a: str, text_b: str) -> dict[str, float]:
    """Element-wise maximum of both directions, for pairs with no source/candidate roles."""
    ab = pair_features(text_a, text_b)
    ba = pair_features(text_b, text_a)
    return {k: max(ab[k], ba[k]) for k in ab}


def batch_pair_features(pairs: Iterable[tuple[str, str]], *, undirected: bool = False) -> dict[str, np.ndarray]:
    """Column arrays of :func:`pair_features` for ``(source, candidate)`` pairs."""
    fn = pair_features_undirected if undirected else pair_features
    rows = [fn(a, b) for a, b in pairs]
    return {k: np.array([r[k] for r in rows], dtype=np.float64) for k in FEATURE_NAMES}


def flag_rates(features: dict[str, np.ndarray], mask: Sequence[bool] | np.ndarray) -> dict[str, float]:
    """Share of the masked pairs that each flag fires on (the parser's false/true positive rates)."""
    m = np.asarray(mask, dtype=bool)
    n = int(m.sum())
    out: dict[str, float] = {"n_pairs": n}
    for key in ("num_has_numbers_both", "num_flag_sym", "num_flag_asym", "num_comparator_flip", "num_unit_mismatch"):
        out[key] = float(np.mean(features[key][m] > 0)) if n else math.nan
    out["id_src_mismatch"] = float(np.mean(features["id_src_mismatch"][m] > 0)) if n else math.nan
    return out
