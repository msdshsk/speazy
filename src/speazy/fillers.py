"""Filler removal for dictated prompts.

Spontaneous Japanese is full of えっと / まあ / なんか. A transcription model that
is faithful to the audio keeps every one of them, which is correct behaviour and
exactly what you want for subtitles -- and noise when the transcript is going
straight into a prompt box.

Two levels, because the risk is not uniform:

* ``safe``   -- only fillers that cannot be anything else. えっと is never a
  word; あのー with a long vowel is never the demonstrative あの.
* ``aggressive`` -- adds まあ / なんか / ええ. These *are* real words in other
  contexts (「まあまあ」, 「なんか変」), so this level can remove meaning. It is
  worth it when dictating prompts and wrong when transcribing someone speaking.

Deliberately not here: ちょっと, その, あの (no long vowel), はい. Each one
carries meaning often enough that removing it is a bug, not a tidy-up.
"""

from __future__ import annotations

import re

# Never anything but a filler.
SAFE = [
    "えーと", "えっと", "ええと", "えーっと", "えと",
    "あのー", "あのう", "あのぉ",
    "そのー", "そのう",
    "うーん", "うーむ", "んーと", "んー",
    "なんていうか", "なんというか",
]

# Real words elsewhere; only strip these when the transcript is a prompt.
AGGRESSIVE = SAFE + [
    "まあ", "まー",
    "なんか", "なんだろう", "何だろう",
    "ええ", "えー",
    "やっぱり", "やっぱ",
]

LEVELS = {"off": [], "safe": SAFE, "aggressive": AGGRESSIVE}

# Words that contain a filler but are not one. Matched first and passed through,
# so aggressive mode cannot turn まあまあの出来 into の出来.
PROTECTED = ["まあまあ", "なんかしら", "なんだかんだ"]

# Punctuation left stranded once a filler between two clauses is removed.
_DOUBLE_PUNCT = re.compile(r"([、。])\s*[、。]+")
_LEADING_PUNCT = re.compile(r"^\s*[、。]\s*")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([、。])")


class FillerFilter:
    def __init__(self, level: str = "off"):
        if level not in LEVELS:
            raise ValueError(f"unknown filler level: {level} (want {', '.join(LEVELS)})")
        self.level = level
        words = LEVELS[level]
        # Longest first, so なんていうか is consumed before なんか can match it.
        ordered = sorted(words, key=len, reverse=True)
        if not ordered:
            self._pattern = None
            return
        # Protected words come first in the alternation: the regex engine tries
        # them before any filler, so a word that merely contains a filler wins.
        keep = "|".join(re.escape(w) for w in sorted(PROTECTED, key=len, reverse=True))
        drop = "|".join(re.escape(w) for w in ordered)
        self._pattern = re.compile(f"(?P<keep>{keep})|(?P<drop>{drop})")

    def __call__(self, text: str) -> str:
        if self._pattern is None or not text:
            return text
        out = self._pattern.sub(lambda m: m.group("keep") or "", text)
        out = _DOUBLE_PUNCT.sub(r"\1", out)
        out = _SPACE_BEFORE_PUNCT.sub(r"\1", out)
        out = _LEADING_PUNCT.sub("", out)
        # Collapse the runs of spaces that removals leave behind, without
        # touching the Japanese text itself.
        out = re.sub(r"[ \t]{2,}", " ", out)
        return out.strip()
