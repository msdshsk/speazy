"""Kana normalisation.

The katakana that an ASR engine emits for an English technical term is not
stable: ``React`` comes back as リアクト / リアクツ / リアークト depending on the
model, the speaker and the surrounding audio. Matching those against a glossary
only works if we first collapse the axes along which the spelling wobbles.

``kana_key`` is that collapse. It is deliberately lossy -- it throws away
distinctions that never separate two real glossary entries (long-vowel marks,
sokuon, small-kana size) while keeping the ones that do (voicing: バグ vs パク).
"""

from __future__ import annotations

import re
import unicodedata

# Small kana fold to their full-size form. ファイル -> フアイル, キャッシュ -> キヤシユ.
_SMALL_TO_LARGE = str.maketrans(
    "ァィゥェォャュョヮヵヶ",
    "アイウエオヤユヨワカケ",
)

# Mora that different engines spell inconsistently for the same English sound.
_MORA_ALIASES = {
    "ヴ": "ブ",
    "ヂ": "ジ",
    "ヅ": "ズ",
    "ヲ": "オ",
}

# Long-vowel mark, sokuon, interpuncts and every flavour of space carry no
# information once the above folds have run.
_DROPPED = set("ーッ・･ 　\u3000\t")

_HIRA_START, _HIRA_END = 0x3041, 0x3096
_KATA_OFFSET = 0x30A1 - 0x3041

# A katakana run: katakana proper, halfwidth katakana, plus the joiners that can
# appear inside a single spoken term.
KATAKANA_RUN = re.compile(r"[\u30A1-\u30FF\u31F0-\u31FF\uFF66-\uFF9Fー・]+")


def to_katakana(text: str) -> str:
    """Fold hiragana and halfwidth katakana into full-width katakana."""
    # NFKC turns ﾊﾞ into ハ + combining dakuten, then into バ.
    text = unicodedata.normalize("NFKC", text)
    out = []
    for ch in text:
        cp = ord(ch)
        if _HIRA_START <= cp <= _HIRA_END:
            out.append(chr(cp + _KATA_OFFSET))
        else:
            out.append(ch)
    return "".join(out)


def kana_key(text: str) -> str:
    """Reduce a kana string to its comparison key.

    Returns an empty string when nothing kana-like survives, which callers use
    as the signal to skip the span entirely.
    """
    text = to_katakana(text)
    text = text.translate(_SMALL_TO_LARGE)
    out = []
    for ch in text:
        if ch in _DROPPED:
            continue
        out.append(_MORA_ALIASES.get(ch, ch))
    return "".join(out)


def is_katakana_run(text: str) -> bool:
    return bool(text) and KATAKANA_RUN.fullmatch(text) is not None


def find_katakana_runs(text: str) -> list[tuple[int, int, str]]:
    """Return ``(start, end, run)`` for every maximal katakana span in *text*."""
    return [(m.start(), m.end(), m.group()) for m in KATAKANA_RUN.finditer(text)]
