"""In-house vocabulary: words the recogniser has never seen.

Different problem from the katakana glossary that used to live in this project,
and it needs different machinery. That one turned English terms written in
katakana back into ASCII, and it was removed because on real speech the model
already writes them correctly. This one is about Japanese words that are not in
any training set -- a company's internal jargon.

Two mechanisms, because measurement showed neither is sufficient alone.

**Reading hint.** Qwen3-ASR takes a vocabulary string, and the form that works
is ``表記(よみ)``. Measured on 後確 (read あとかく, a juubako compound of
後で確認する): no hint recovered it 0 times out of 3, a bare word list 1/3,
and ``後確(あとかく)`` 2/3. Spelling out the reading in a sentence
("あとかく=後確") did worse than the parenthesised form.

**Repair list.** For what the hint does not catch. The entries are safe for a
specific reason: what the recogniser produces for an unknown word is usually
**not a word at all** -- 後確 came back as あと核 / あと格 / あと覚 / 後覚, none
of which exist in Japanese. Replacing a non-word can not damage a real
sentence, which is exactly what the old katakana matcher got wrong when it
found RAG's reading inside プラグイン.

So: put a term's reading in ``yomi``, and put **observed** mis-recognitions in
``fix``. Observed, not guessed -- read them out of logs/dictation.jsonl after
speaking the word. Guessing is how the previous dictionary broke things.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "vocabulary.yaml"

# A term whose fix candidates contain kana-only or common strings is a risk;
# warn rather than silently accept it.
_ALL_KANA = re.compile(r"^[ぁ-んァ-ヶー]+$")


@dataclass
class Term:
    text: str
    yomi: str = ""
    fix: list[str] = field(default_factory=list)
    note: str = ""

    def hint(self) -> str:
        """How this term is offered to the recogniser."""
        return f"{self.text}({self.yomi})" if self.yomi else self.text


@dataclass
class Vocabulary:
    terms: list[Term] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path | str | None = None) -> "Vocabulary":
        path = Path(path) if path else DEFAULT_PATH
        if not path.exists():
            return cls()
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        terms = [
            Term(
                text=row["text"],
                yomi=row.get("yomi", ""),
                fix=list(row.get("fix", [])),
                note=row.get("note", ""),
            )
            for row in (raw.get("terms") or [])
        ]
        return cls(terms=terms)

    def save(self, path: Path | str | None = None) -> None:
        path = Path(path) if path else DEFAULT_PATH
        rows = []
        for t in self.terms:
            row: dict = {"text": t.text}
            if t.yomi:
                row["yomi"] = t.yomi
            if t.fix:
                row["fix"] = t.fix
            if t.note:
                row["note"] = t.note
            rows.append(row)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump({"terms": rows}, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    # ---- the two mechanisms -------------------------------------------

    def hint(self, limit: int = 100) -> str:
        """The vocabulary string handed to the recogniser."""
        terms = [t.hint() for t in self.terms[:limit]]
        return "Vocabulary: " + ", ".join(terms) if terms else ""

    def repair(self, text: str) -> tuple[str, list[tuple[str, str]]]:
        """Replace observed mis-recognitions. Returns (text, replacements)."""
        done: list[tuple[str, str]] = []
        # Longest first: a shorter wrong form may be a prefix of a longer one.
        pairs = sorted(
            ((wrong, t.text) for t in self.terms for wrong in t.fix),
            key=lambda p: -len(p[0]),
        )
        for wrong, right in pairs:
            if wrong and wrong in text:
                text = text.replace(wrong, right)
                done.append((wrong, right))
        return text, done

    # ---- authoring help ------------------------------------------------

    def risky_fixes(self) -> list[tuple[str, str]]:
        """Fix entries that look unsafe, for the settings UI to flag.

        A repair is safe when its left side is not a real word. We cannot check
        a dictionary from here, but two shapes are worth questioning: an entry
        written entirely in kana (likely a real reading of something else), and
        a very short one (more likely to appear inside an unrelated word).
        """
        risky = []
        for t in self.terms:
            for wrong in t.fix:
                if len(wrong) <= 2 or _ALL_KANA.match(wrong):
                    risky.append((wrong, t.text))
        return risky
