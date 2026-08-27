"""Loading and indexing of the coding-term glossary.

The same glossary feeds both correction layers:

* Layer A -- recognition-time bias. ``bias_terms``/``context_prompt`` hand the
  ASCII forms to the engine so it never produces the katakana in the first
  place (faster-whisper ``hotwords``, Qwen3-ASR ``context``).
* Layer B -- post-hoc rewriting. ``index`` maps a folded kana key to the ASCII
  form, for the katakana that slipped through anyway.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

import re

from .kana import kana_key

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "glossary.yaml"

# Sentinel stored in the index for readings we must never rewrite.
KEEP = object()

_HAS_KANA = re.compile(r"[぀-ヿｦ-ﾟ]")
_ASCII_NOISE = re.compile(r"[^0-9a-z]+")


def ascii_key(text: str) -> str:
    """Fold an ASCII spelling to its comparison key.

    Case, spaces and the punctuation inside identifiers all vary in what an
    engine emits -- "Node Modules", "node modules" and "node_modules" are the
    same token spoken aloud. Dropping them leaves the letters that matter.
    """
    return _ASCII_NOISE.sub("", text.lower())


@dataclass
class Settings:
    min_ratio: float = 0.84
    # Keys shorter than this are ignored entirely -- one or two mora collide
    # with far too much ordinary Japanese.
    min_key_len: int = 2
    # Keys shorter than this may only match exactly. Fuzzy matching on the
    # two-mora key for Git would swallow half the katakana in the sentence.
    exact_only_below: int = 4


@dataclass
class Glossary:
    settings: Settings
    # folded kana key -> ASCII term, or KEEP
    index: dict[str, object] = field(default_factory=dict)
    # folded ascii key -> canonical ASCII term. Catches the case where the
    # engine already wrote latin letters but spelled the identifier its own way
    # ("Node Modules", "TSConfig") -- katakana matching never sees those.
    ascii_index: dict[str, str] = field(default_factory=dict)
    # group name -> ASCII terms, preserved for building bias prompts
    groups: dict[str, list[str]] = field(default_factory=dict)
    max_key_len: int = 0
    max_ascii_words: int = 1

    @classmethod
    def load(cls, path: Path | str | None = None) -> "Glossary":
        path = Path(path) if path else DEFAULT_PATH
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        settings = Settings(**(raw.get("settings") or {}))
        gloss = cls(settings=settings)

        for reading in raw.get("keep_katakana") or []:
            key = kana_key(reading)
            if len(key) >= settings.min_key_len:
                gloss.index[key] = KEEP
                gloss.max_key_len = max(gloss.max_key_len, len(key))

        for group, entries in (raw.get("groups") or {}).items():
            gloss.groups[group] = list(entries)
            for term, readings in entries.items():
                gloss._add_ascii(term, term)
                for reading in readings:
                    # A reading with no kana in it is an ASCII alias -- an
                    # alternative latin spelling the engine produces -- not a
                    # pronunciation. Route it to the other index.
                    if not _HAS_KANA.search(reading):
                        gloss._add_ascii(reading, term)
                        continue
                    key = kana_key(reading)
                    if len(key) < settings.min_key_len:
                        continue
                    # keep_katakana wins: an explicit "leave this alone" beats a
                    # term that happens to fold onto the same key.
                    gloss.index.setdefault(key, term)
                    gloss.max_key_len = max(gloss.max_key_len, len(key))
        return gloss

    def _add_ascii(self, spelling: str, term: str) -> None:
        key = ascii_key(spelling)
        # One or two letters collide with ordinary English words in the text.
        if len(key) < 3:
            return
        self.ascii_index.setdefault(key, term)
        self.max_ascii_words = max(self.max_ascii_words, len(spelling.split()))

    def terms(self) -> list[str]:
        return [t for entries in self.groups.values() for t in entries]

    def bias_terms(self, groups: list[str] | None = None) -> list[str]:
        """ASCII forms to feed an engine's hotword/keyword slot."""
        names = groups or list(self.groups)
        return [t for g in names for t in self.groups.get(g, [])]

    def context_prompt(self, groups: list[str] | None = None, limit: int = 400) -> str:
        """A free-form context string for engines that bias off a prompt.

        Whisper's initial_prompt is capped at 224 tokens and silently truncates,
        so callers on that path should pass a narrowed group list rather than
        the whole glossary.
        """
        terms = self.bias_terms(groups)[:limit]
        return (
            "以下はソフトウェア開発の指示です。次の固有名詞・技術用語は"
            "アルファベット表記のまま書き起こしてください: " + ", ".join(terms)
        )
