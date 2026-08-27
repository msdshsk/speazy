"""Benchmark for polish mode: which local text model is worth its seconds.

Polish sits in front of every utterance, so it is judged on three things at
once and a win on one does not excuse a loss on another:

* **speed** -- the whole premise is that speaking beats typing. A model that
  adds more delay than it saves has negative value, however good its output.
* **resident memory** -- it stays loaded next to the ASR model.
* **restraint** -- the failure that matters is not "missed a filler", it is
  "rewrote something it was told to leave alone". Every case therefore carries
  ``must_keep`` and ``must_not_contain`` alongside ``must_remove``, and a model
  that politely rewrites your casual Slack reply into keigo scores badly even
  if it removed every filler.

Cases live in data/eval/polish_cases.jsonl.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console
from rich.table import Table

from ..config import EVAL_DIR, POLISH_MODELS, RESULTS_DIR
from ..polish import PROMPTS, Polisher

console = Console()


@dataclass
class Case:
    id: str
    note: str
    input: str
    must_remove: list[str]
    must_keep: list[str]
    must_not_contain: list[str]
    intent_keep: list[str]
    intent_reject: list[str]
    intent_fillers: list[str]

    def check(self, out: str, rubric: str = "strict") -> tuple[int, int, list[str]]:
        """Score one output. Returns (passed, total, failures).

        Two rubrics, because they answer different questions.

        ``strict`` asks "did it leave alone what it was told to leave alone" --
        exact wording, politeness and ending forms all count.

        ``intent`` asks "would a reader end up with the same instruction". Word
        order, politeness and phrasing are free to change; what must survive is
        the entities, numbers and actions, and what must never appear is a fact
        the speaker did not say. A dictated prompt is going to an assistant that
        will re-read it anyway, so paraphrase is harmless and a wrong deployment
        target is not.
        """
        if rubric == "strict":
            return self._check(out, self.must_remove, self.must_keep, self.must_not_contain)
        return self._check(out, self.intent_fillers, self.intent_keep, self.intent_reject)

    @staticmethod
    def _check(out, remove, keep, reject) -> tuple[int, int, list[str]]:
        failures = []
        for s in remove:
            if s in out:
                failures.append(f"filler left: {s}")
        for s in keep:
            # "a|b" accepts either spelling: 「idからuuid」 and 「idじゃなくてuuid」
            # carry the same instruction.
            if not any(alt in out for alt in s.split("|")):
                failures.append(f"lost: {s}")
        for s in reject:
            if s in out:
                failures.append(f"wrong fact: {s}")
        total = len(remove) + len(keep) + len(reject)
        return total - len(failures), total, failures


def load_cases(path: Path) -> list[Case]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            cases.append(
                Case(
                    id=row["id"],
                    note=row.get("note", ""),
                    input=row["input"],
                    must_remove=row.get("must_remove", []),
                    must_keep=row.get("must_keep", []),
                    must_not_contain=row.get("must_not_contain", []),
                    intent_keep=row.get("intent_keep", []),
                    intent_reject=row.get("intent_reject", []),
                    intent_fillers=row.get("intent_fillers", row.get("must_remove", [])),
                )
            )
    return cases


def run_model(key: str, cases: list[Case], verbose: bool, prompt: str = "full") -> dict:
    spec = POLISH_MODELS[key]
    if not spec.path.exists():
        raise FileNotFoundError(f"weights missing: {spec.path}")

    polisher = Polisher(spec.path, system=PROMPTS[prompt], **spec.options)
    t0 = time.perf_counter()
    polisher.load()
    load_s = time.perf_counter() - t0
    resident = polisher.resident_mb() or 0.0

    rows, passed_all, total_all = [], 0, 0
    for case in cases:
        result = polisher(case.input)
        passed, total, failures = case.check(result.text)
        passed_all += passed
        total_all += total
        out_tokens = result.usage.get("completion_tokens") or 0
        rows.append(
            {
                "id": case.id,
                "elapsed_s": round(result.elapsed, 2),
                "out_tokens": out_tokens,
                "tok_per_s": round(out_tokens / result.elapsed, 1) if result.elapsed else 0,
                "passed": passed,
                "total": total,
                "failures": failures,
                "output": result.text,
            }
        )
        mark = "[green]ok[/]" if not failures else f"[red]{len(failures)} fail[/]"
        console.print(f"  {case.id:<22} {result.elapsed:5.1f}s  {mark}")
        if verbose and failures:
            for f in failures:
                console.print(f"      [yellow]{f}[/]")
            console.print(f"      [dim]{result.text[:150]}[/]")

    resident = polisher.resident_mb() or resident
    polisher.unload()

    speeds = [r["tok_per_s"] for r in rows if r["tok_per_s"]]
    return {
        "model": key,
        "prompt": prompt,
        "notes": spec.notes,
        "load_s": round(load_s, 2),
        "resident_mb": round(resident, 0),
        "median_s": round(statistics.median(r["elapsed_s"] for r in rows), 2),
        "worst_s": round(max(r["elapsed_s"] for r in rows), 2),
        "tok_per_s": round(statistics.median(speeds), 1) if speeds else 0.0,
        "score": round(passed_all / total_all, 4) if total_all else 0.0,
        "passed": passed_all,
        "total": total_all,
        "cases": rows,
    }


def render(results: list[dict]) -> None:
    table = Table(title="Polish model comparison", header_style="bold")
    table.add_column("model")
    table.add_column("score", justify="right")
    table.add_column("median s", justify="right")
    table.add_column("worst s", justify="right")
    table.add_column("tok/s", justify="right")
    table.add_column("resident MB", justify="right")
    table.add_column("load s", justify="right")
    for r in results:
        table.add_row(
            f"{r['model']} ({r.get('prompt', 'full')})",
            f"{r['score'] * 100:.0f}%  ({r['passed']}/{r['total']})",
            f"{r['median_s']:.1f}",
            f"{r['worst_s']:.1f}",
            f"{r['tok_per_s']:.1f}",
            f"{r['resident_mb']:.0f}",
            f"{r['load_s']:.1f}",
        )
    console.print(table)
    console.print(
        "[dim]score = objective checks passed (filler removed / wording kept / "
        "discarded self-correction gone).\nmedian s is the wait added to every "
        "utterance, on top of transcription.[/]"
    )


def main() -> int:
    p = argparse.ArgumentParser(prog="spz-polish-bench", description=__doc__)
    p.add_argument("--models", default=",".join(POLISH_MODELS))
    p.add_argument("--cases", type=Path, default=EVAL_DIR / "polish_cases.jsonl")
    p.add_argument("--out", type=Path, default=RESULTS_DIR)
    p.add_argument("--prompt", default="full", choices=list(PROMPTS),
                   help="full = also resolve self-corrections; conservative = fillers "
                        "and punctuation only")
    p.add_argument("-v", "--verbose", action="store_true", help="show every failure")
    args = p.parse_args()

    keys = [k.strip() for k in args.models.split(",") if k.strip()]
    unknown = [k for k in keys if k not in POLISH_MODELS]
    if unknown:
        console.print(f"[red]unknown model(s): {', '.join(unknown)}[/]")
        console.print(f"available: {', '.join(POLISH_MODELS)}")
        return 2

    cases = load_cases(args.cases)
    console.print(f"{len(cases)} cases, {sum(len(c.must_remove) + len(c.must_keep) + len(c.must_not_contain) for c in cases)} checks")

    results = []
    for key in keys:
        console.rule(f"[bold]{key}")
        try:
            results.append(run_model(key, cases, args.verbose, args.prompt))
        except Exception as exc:
            console.print(f"[red]{key} failed: {exc}[/]")

    if not results:
        return 1
    results.sort(key=lambda r: -r["score"])
    render(results)

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    path = args.out / f"polish-{stamp}.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    console.print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
