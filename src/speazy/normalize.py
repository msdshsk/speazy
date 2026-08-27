"""Layer B: rewrite katakana spans back into ASCII identifiers.

Runs after recognition, on the engine's raw text. Every katakana run is
segmented by dynamic programming: among all the ways to cut the run into
glossary terms and leftovers, we keep the one that covers the most characters
with the highest-confidence matches. That beats greedy longest-match, because a
compound like the katakana for "state hook" only resolves correctly if a short
match is allowed to follow another short match instead of one long fuzzy match
eating both.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass

from rapidfuzz.distance import Levenshtein

from .glossary import KEEP, Glossary, ascii_key
from .kana import find_katakana_runs, kana_key

_ASCII_EDGE = re.compile(r"[0-9A-Za-z]")

# A latin-script run: words joined by the separators that appear inside
# identifiers when an engine spells one out ("Node Modules", "package.json").
_ASCII_RUN = re.compile(r"[0-9A-Za-z]+(?:[ ._\-][0-9A-Za-z]+)*")


@dataclass
class Replacement:
    start: int
    end: int
    source: str
    term: str
    ratio: float


class Normalizer:
    def __init__(self, glossary: Glossary | None = None):
        self.gloss = glossary or Glossary.load()
        # Bucket keys by length so fuzzy lookup only compares plausible lengths.
        self._by_len: dict[int, list[str]] = {}
        for key in self.gloss.index:
            self._by_len.setdefault(len(key), []).append(key)

    # ---- lookup -------------------------------------------------------

    def _lookup(self, key: str) -> tuple[object | None, float]:
        """Resolve a folded key to (term-or-KEEP, similarity)."""
        s = self.gloss.settings
        if len(key) < s.min_key_len:
            return None, 0.0
        hit = self.gloss.index.get(key)
        if hit is not None:
            return hit, 1.0
        if len(key) < s.exact_only_below:
            return None, 0.0

        # An edit distance of d can only come from keys within d of our length,
        # and d is bounded by (1 - min_ratio) * len.
        slack = int(len(key) * (1.0 - s.min_ratio)) + 1
        best_key, best_ratio = None, 0.0
        for length in range(max(1, len(key) - slack), len(key) + slack + 1):
            for cand in self._by_len.get(length, ()):
                ratio = Levenshtein.normalized_similarity(key, cand)
                if ratio > best_ratio:
                    best_key, best_ratio = cand, ratio
        if best_key is None or best_ratio < s.min_ratio:
            return None, 0.0
        return self.gloss.index[best_key], best_ratio

    # ---- segmentation -------------------------------------------------

    def _plausible(self, run: str, spans: list[tuple[int, int, Replacement | None]]) -> list[Replacement]:
        """Drop matches that are really a fragment of a longer katakana word.

        The DP maximises coverage, which on its own is happy to pull a short
        term out of the middle of an unrelated word: プラグイン contains ラグ,
        so RAG "matches" and the output becomes プRAGイン. Nonsense, and worse
        than leaving the katakana alone.

        Two guards, both about what surrounds a match rather than the match
        itself:

        * A match with unmatched katakana on **both** sides is interior to a
          longer word. Real compounds segment cleanly from one end.
        * A **short** key (under exact_only_below mora once folded) is only
          trustworthy when the segmentation covers the whole run. ステートフック
          survives because state+hook accounts for every character; ラグ inside
          プラグイン does not.
        """
        n = len(run)
        covered = sum(end - start for start, end, _ in spans)
        full = covered == n
        limit = self.gloss.settings.exact_only_below
        kept: list[Replacement] = []

        for i, (start, end, rep) in enumerate(spans):
            if rep is None:  # a keep_katakana span: nothing to emit, but it counts
                continue
            gap_before = start > (spans[i - 1][1] if i else 0)
            gap_after = end < (spans[i + 1][0] if i + 1 < len(spans) else n)
            if gap_before and gap_after:
                continue
            if len(kana_key(rep.source)) < limit and not full:
                continue
            kept.append(rep)
        return kept

    def _segment(self, run: str) -> list[Replacement]:
        """Best segmentation of one katakana run, offsets relative to the run."""
        n = len(run)
        # best[i] = (score, replacement-or-None, next_index) for run[i:]
        best: list[tuple[float, Replacement | None, int]] = [(0.0, None, n)] * (n + 1)
        max_span = self.gloss.max_key_len + 4  # folding shortens keys; allow slack

        for i in range(n - 1, -1, -1):
            # Option 1: leave run[i] uncovered and move on. The small penalty
            # makes the DP prefer covering characters when scores would tie.
            choice = (best[i + 1][0] - 0.01, None, i + 1)
            for j in range(min(n, i + max_span), i, -1):
                span = run[i:j]
                hit, ratio = self._lookup(kana_key(span))
                if hit is None:
                    continue
                # Reward long, confident matches -- but square the similarity
                # so length cannot buy its way past a worse fit. Without it,
                # コンポーネント (exact, 6 mora) ties with コンポーネントツ
                # (fuzzy, 7 mora) and the longer sloppier match wins the tie,
                # swallowing the ツ of the following word.
                score = len(kana_key(span)) * ratio * ratio + best[j][0]
                if score > choice[0]:
                    rep = None if hit is KEEP else Replacement(i, j, span, str(hit), ratio)
                    choice = (score, rep, j)
            best[i] = choice

        # Walk the chosen path, recording every covered span -- keep_katakana
        # hits included, since they are what makes a segmentation "complete".
        spans: list[tuple[int, int, Replacement | None]] = []
        i = 0
        while i < n:
            _, rep, nxt = best[i]
            if rep is not None:
                spans.append((rep.start, rep.end, rep))
            elif nxt > i + 1:
                # A multi-character step with no replacement is a KEEP match.
                spans.append((i, nxt, None))
            i = nxt
        return self._plausible(run, spans)

    # ---- ascii pass ---------------------------------------------------

    def _fix_ascii(self, text: str) -> tuple[str, list[Replacement]]:
        """Canonicalise latin-script spellings of glossary terms.

        Qwen3-ASR in particular often writes the identifier in latin letters
        but with its own capitalisation and spacing -- "Node Modules" for
        node_modules, "TSConfig" for tsconfig.json. The katakana pass cannot
        see those at all, so they need their own sweep.

        Matching is by longest word n-gram within a run, so a run that holds a
        term plus unrelated words ("npm install") still resolves the part that
        is a term and leaves the rest alone.
        """
        index = self.gloss.ascii_index
        if not index:
            return text, []

        out: list[str] = []
        reps: list[Replacement] = []
        cursor = 0

        for m in _ASCII_RUN.finditer(text):
            run = m.group()
            words = re.split(r"[ ._\-]", run)
            # Offsets of each word inside the run, so a partial match can be
            # spliced back without disturbing the separators around it.
            starts, pos = [], 0
            for w in words:
                idx = run.index(w, pos)
                starts.append(idx)
                pos = idx + len(w)

            pieces: list[str] = []
            i, last = 0, 0
            changed = False
            while i < len(words):
                for n in range(min(self.gloss.max_ascii_words, len(words) - i), 0, -1):
                    span_start = starts[i]
                    span_end = starts[i + n - 1] + len(words[i + n - 1])
                    term = index.get(ascii_key(run[span_start:span_end]))
                    if term is None:
                        continue
                    source = run[span_start:span_end]
                    if term != source:
                        pieces.append(run[last:span_start])
                        pieces.append(term)
                        last = span_end
                        changed = True
                        reps.append(
                            Replacement(
                                m.start() + span_start, m.start() + span_end, source, term, 1.0
                            )
                        )
                    i += n
                    break
                else:
                    i += 1

            if changed:
                pieces.append(run[last:])
                out.append(text[cursor:m.start()])
                out.append("".join(pieces))
                cursor = m.end()

        out.append(text[cursor:])
        return "".join(out), reps

    # ---- public API ---------------------------------------------------

    def apply(self, text: str) -> tuple[str, list[Replacement]]:
        """Return the corrected text and the replacements that were made."""
        all_reps: list[Replacement] = []
        out: list[str] = []
        cursor = 0

        def emit(chunk: str) -> None:
            if not chunk:
                return
            # Two ASCII terms landing next to each other would fuse into one
            # word ("statehook"); keep them separable.
            prev = out[-1][-1] if out and out[-1] else ""
            if _ASCII_EDGE.match(prev) and _ASCII_EDGE.match(chunk[0]):
                out.append(" ")
            out.append(chunk)

        for start, end, run in find_katakana_runs(text):
            emit(text[cursor:start])
            inner = 0
            for rep in self._segment(run):
                emit(run[inner:rep.start])
                emit(rep.term)
                inner = rep.end
                all_reps.append(
                    Replacement(
                        start + rep.start, start + rep.end, rep.source, rep.term, rep.ratio
                    )
                )
            emit(run[inner:])
            cursor = end

        emit(text[cursor:])
        # The ascii sweep runs last, so it also tidies what the katakana pass
        # just produced -- and its offsets refer to the rewritten string.
        fixed, ascii_reps = self._fix_ascii("".join(out))
        return fixed, all_reps + ascii_reps

    def __call__(self, text: str) -> str:
        return self.apply(text)[0]


def _cli() -> int:
    """spz-fix: read Japanese text from argv or stdin, print the corrected form."""
    norm = Normalizer()
    args = sys.argv[1:]
    lines = args if args else [line.rstrip("\n") for line in sys.stdin]
    for line in lines:
        fixed, reps = norm.apply(line)
        print(fixed)
        for r in reps:
            print(f"    {r.source} -> {r.term}  ({r.ratio:.2f})", file=sys.stderr)
    return 0
