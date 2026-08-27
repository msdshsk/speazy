"""Scoring for the engine comparison.

Two numbers matter here and they measure different failures.

CER answers "did it hear the sentence". It is the honest overall-quality score
but it is dominated by ordinary Japanese, so a model can post a good CER while
mangling every single identifier -- which is exactly the failure we care about.

Term recall answers "did the identifiers survive". Each fixture declares the
ASCII terms it contains; recall is the fraction that appear literally in the
output. This is the metric that decides the engine choice.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from rapidfuzz.distance import Levenshtein

from ..kana import kana_key

# Punctuation an engine may add or drop freely without being wrong.
_NOISE = re.compile(r"[\s、。，．,.!?！？「」『』（）()・:：;；\"'`]+")


def norm_text(text: str) -> str:
    """Fold away differences that should not count as errors."""
    text = unicodedata.normalize("NFKC", text)
    text = _NOISE.sub("", text)
    return text.lower()


def cer(ref: str, hyp: str) -> float:
    """Character error rate. 0.0 is perfect; can exceed 1.0 on insertions."""
    r, h = norm_text(ref), norm_text(hyp)
    if not r:
        return 0.0 if not h else 1.0
    return Levenshtein.distance(r, h) / len(r)


@dataclass
class TermScore:
    found: list[str]
    missing: list[str]
    # Terms absent as ASCII but present as katakana -- the katakana-leak case
    # that Layer B is built to repair.
    as_katakana: list[str]

    @property
    def recall(self) -> float:
        total = len(self.found) + len(self.missing)
        return len(self.found) / total if total else 1.0


def score_terms(terms: list[str], hyp: str, readings: str = "") -> TermScore:
    """Check which expected ASCII terms are literally present in *hyp*.

    *readings* is the fixture's katakana script. When a term is missing we look
    for its reading in the output to tell "the engine misheard the word" apart
    from "the engine heard it fine and just spelled it in katakana" -- only the
    second is repairable downstream.
    """
    flat_hyp = norm_text(hyp)
    hyp_kana = kana_key(hyp)
    found, missing, leaked = [], [], []

    for term in terms:
        if norm_text(term) in flat_hyp:
            found.append(term)
            continue
        missing.append(term)
        # We do not know this term's reading directly, but the fixture's script
        # does: if the output's kana overlaps the script's kana around where the
        # term should be, the sound was captured and only the spelling is wrong.
        if readings and _reading_present(term, readings, hyp_kana):
            leaked.append(term)

    return TermScore(found=found, missing=missing, as_katakana=leaked)


def _reading_present(term: str, readings: str, hyp_kana: str) -> bool:
    """Heuristic: is *term*'s katakana reading somewhere in the output?

    The fixture script is a single string, so we cannot index the exact reading
    for one term. Instead we slide the script's kana and ask whether any window
    of roughly term-length appears in the output but not as ASCII. Coarse, but
    it only feeds a diagnostic column, never the ranking.
    """
    script = kana_key(readings)
    # A katakana reading runs roughly one mora per two ASCII characters.
    width = max(3, min(len(script), round(len(term) * 0.7)))
    for i in range(0, max(1, len(script) - width + 1)):
        window = script[i : i + width]
        if len(window) >= 3 and window in hyp_kana:
            return True
    return False
