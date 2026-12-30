"""Text normalisation and filtering for English-Sinhala parallel data.

Sinhala notes
-------------
* Sinhala uses the Unicode block U+0D80-U+0DFF.
* Conjuncts such as yansaya (්‍ය), rakaransaya (්‍ර) and touching letters are
  written with ZERO WIDTH JOINER (U+200D). Many generic "clean-up" routines
  strip zero-width characters - that silently corrupts Sinhala text, so we
  keep U+200D and only remove other invisible characters.
* Text is normalised to NFC so that visually identical strings compare equal.
"""
from __future__ import annotations

import re
import unicodedata

ZWJ = "\u200d"
_INVISIBLE = re.compile("[\u200b\u200c\u200e\u200f\u2060\ufeff\u00ad]")  # NOT \u200d
_SPACES = re.compile(r"\s+")
_URL = re.compile(r"https?://\S+|www\.\S+")


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = _INVISIBLE.sub("", s)
    return _SPACES.sub(" ", s).strip()


def sinhala_ratio(s: str) -> float:
    """Fraction of letters that are Sinhala."""
    letters = [c for c in s if c.isalpha() or "\u0d80" <= c <= "\u0dff"]
    if not letters:
        return 0.0
    return sum("\u0d80" <= c <= "\u0dff" for c in letters) / len(letters)


def latin_ratio(s: str) -> float:
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return 0.0
    return sum(c.isascii() for c in letters) / len(letters)


def keep_pair(en: str, si: str, min_chars: int = 2, max_words: int = 120, max_ratio: float = 3.0) -> bool:
    """Heuristic filter for noisy web-crawled pairs (OPUS-100 contains many)."""
    if len(en) < min_chars or len(si) < min_chars:
        return False
    if en == si or _URL.search(en) or _URL.search(si):
        return False
    ne, ns = len(en.split()), len(si.split())
    if ne > max_words or ns > max_words:
        return False
    if max(ne, ns) / max(1, min(ne, ns)) > max_ratio and max(ne, ns) > 4:
        return False
    return sinhala_ratio(si) >= 0.5 and latin_ratio(en) >= 0.8


def clean_corpus(pairs, **kw):
    """Normalise, filter and de-duplicate (en, si) pairs; returns (kept, stats)."""
    seen, out = set(), []
    stats = {"input": 0, "filtered": 0, "duplicate": 0}
    for en, si in pairs:
        stats["input"] += 1
        en, si = normalize(en), normalize(si)
        if not keep_pair(en, si, **kw):
            stats["filtered"] += 1
            continue
        key = (en.lower(), si)
        if key in seen:
            stats["duplicate"] += 1
            continue
        seen.add(key)
        out.append((en, si))
    stats["kept"] = len(out)
    return out, stats
