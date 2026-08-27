"""Engine comparison harness.

Each clip is decoded twice per engine -- once with Layer A bias off, once with
it on -- and Layer B is applied to both transcripts afterwards. That yields the
full 2x2 ablation from two decodes:

    raw    no bias, no rewrite      what the engine does out of the box
    A      bias only                how much the engine can be steered
    B      rewrite only             how much a dictionary alone buys
    A+B    both                     the shipping configuration

Reporting all four matters because A and B overlap: if B alone already fixes
everything, paying A's latency and prompt budget is waste.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import psutil
from rich.console import Console
from rich.table import Table

from ..config import ENGINES, EVAL_DIR, RESULTS_DIR
from ..engines import build
from ..engines.base import Bias
from ..glossary import Glossary
from ..normalize import Normalizer
from .metrics import cer, score_terms

console = Console()

VARIANTS = ("raw", "A", "B", "A+B")


@dataclass
class Fixture:
    id: str
    ref: str
    read: str
    terms: list[str]
    wav: Path


def load_fixtures(sentences: Path, wav_dir: Path, voice: str | None) -> list[Fixture]:
    rows = {}
    for line in sentences.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["id"]] = row

    out: list[Fixture] = []
    for wav in sorted(wav_dir.glob("*.wav")):
        # Files are named <id>__<voice>.wav; a bare <id>.wav is a real recording.
        stem = wav.stem
        sid, _, wav_voice = stem.partition("__")
        if voice and wav_voice and wav_voice != voice:
            continue
        row = rows.get(sid)
        if row is None:
            console.print(f"[yellow]no reference for {wav.name}, skipping[/]")
            continue
        out.append(Fixture(id=stem, ref=row["ref"], read=row["read"], terms=row["terms"], wav=wav))
    return out


def _rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 1e6


def run_engine(
    key: str,
    fixtures: list[Fixture],
    bias: Bias,
    norm: Normalizer,
    limit: int | None,
) -> dict:
    spec = ENGINES[key]
    engine = build(spec)

    base_rss = _rss_mb()
    t0 = time.perf_counter()
    engine.load()
    load_s = time.perf_counter() - t0
    load_rss = _rss_mb()

    per_clip = []
    peak_rss = load_rss
    todo = fixtures[:limit] if limit else fixtures
    # Engines that shell out hold their weights elsewhere; ask them directly
    # rather than reporting this process's RSS as if it were the whole cost.
    external_mb = engine.resident_mb()

    for fx in todo:
        texts: dict[str, str] = {}
        timings: dict[str, float] = {}
        for label, active in (("raw", None), ("A", bias)):
            res = engine.transcribe(fx.wav, active)
            texts[label] = res.text
            timings[label] = res.elapsed
            audio_s = res.audio_seconds
        texts["B"] = norm(texts["raw"])
        texts["A+B"] = norm(texts["A"])
        peak_rss = max(peak_rss, _rss_mb())

        row = {
            "id": fx.id,
            "ref": fx.ref,
            "audio_s": round(audio_s, 2),
            "rtf_raw": round(timings["raw"] / audio_s, 3),
            "rtf_bias": round(timings["A"] / audio_s, 3),
            "variants": {},
        }
        for v in VARIANTS:
            ts = score_terms(fx.terms, texts[v], fx.read)
            row["variants"][v] = {
                "text": texts[v],
                "cer": round(cer(fx.ref, texts[v]), 4),
                "recall": round(ts.recall, 4),
                "missing": ts.missing,
                "katakana_leak": ts.as_katakana,
            }
        per_clip.append(row)
        console.print(f"  [dim]{fx.id}[/] {texts['A+B'][:70]}")

    # Re-read after the run: a server's RSS settles once it has served traffic,
    # and whisper-cli's peak is only known after a clip has gone through.
    external_mb = engine.resident_mb() or external_mb
    engine.unload()

    def agg(field: str, variant: str) -> float:
        return statistics.fmean(c["variants"][variant][field] for c in per_clip)

    return {
        "engine": key,
        "source": spec.source,
        "notes": spec.notes,
        "options": spec.options,
        "clips": len(per_clip),
        "load_s": round(load_s, 2),
        # Where the weights live, whichever process that is.
        "weights_rss_mb": round(external_mb if external_mb else load_rss - base_rss, 1),
        "out_of_process": external_mb is not None,
        "peak_rss_mb": round(peak_rss + (external_mb or 0.0), 1),
        "rtf_raw": round(statistics.median(c["rtf_raw"] for c in per_clip), 3),
        "rtf_bias": round(statistics.median(c["rtf_bias"] for c in per_clip), 3),
        "summary": {
            v: {"cer": round(agg("cer", v), 4), "recall": round(agg("recall", v), 4)}
            for v in VARIANTS
        },
        "per_clip": per_clip,
    }


VARIANT_HELP = {
    "raw": "engine as-is",
    "A": "+ recognition bias",
    "B": "+ katakana dictionary",
    "A+B": "both layers",
}


def render(results: list[dict]) -> None:
    # Two narrow tables rather than one 11-column monster: the combined form
    # wraps unreadably in a normal terminal.
    cost = Table(title="Cost (CPU)", header_style="bold")
    cost.add_column("engine")
    cost.add_column("RTF", justify="right")
    cost.add_column("RTF +bias", justify="right")
    cost.add_column("weights MB", justify="right")
    cost.add_column("peak MB", justify="right")
    cost.add_column("load s", justify="right")
    for r in results:
        # Mark the figures that come from a child process, so the column is not
        # silently comparing in-process and out-of-process measurements.
        mark = "*" if r.get("out_of_process") else ""
        cost.add_row(
            r["engine"],
            f"{r['rtf_raw']:.2f}",
            f"{r['rtf_bias']:.2f}",
            f"{r['weights_rss_mb']:.0f}{mark}",
            f"{r['peak_rss_mb']:.0f}",
            f"{r['load_s']:.1f}",
        )

    acc = Table(title="Accuracy", header_style="bold")
    acc.add_column("engine")
    acc.add_column("variant")
    acc.add_column("CER", justify="right")
    acc.add_column("term recall", justify="right")
    acc.add_column("", style="dim")
    for r in results:
        for i, v in enumerate(VARIANTS):
            s = r["summary"][v]
            acc.add_row(
                r["engine"] if i == 0 else "",
                v,
                f"{s['cer']:.3f}",
                f"{s['recall'] * 100:.0f}%",
                VARIANT_HELP[v],
                end_section=(v == VARIANTS[-1]),
            )

    console.print(cost)
    console.print(acc)
    console.print(
        "[dim]RTF = decode seconds per audio second; lower is better, <1 is faster than real time.\n"
        "CER lower is better. term recall = share of expected identifiers present verbatim.\n"
        "* = weights live in a child process (llama-server / whisper-cli), measured there.[/]"
    )


def main() -> int:
    p = argparse.ArgumentParser(prog="spz-bench", description=__doc__)
    p.add_argument("--engines", default="fw-turbo,kotoba", help="comma-separated keys")
    p.add_argument("--wav-dir", type=Path, default=EVAL_DIR / "wav")
    p.add_argument("--sentences", type=Path, default=EVAL_DIR / "sentences.jsonl")
    p.add_argument("--voice", default=None, help="only clips from this TTS voice")
    p.add_argument("--limit", type=int, default=None, help="first N clips only")
    p.add_argument(
        "--bias-limit",
        type=int,
        default=60,
        help="terms handed to the engine. Whisper's prompt/hotword window is "
        "224 tokens and truncates silently, so the full glossary will not fit.",
    )
    p.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = p.parse_args()

    keys = [k.strip() for k in args.engines.split(",") if k.strip()]
    unknown = [k for k in keys if k not in ENGINES]
    if unknown:
        console.print(f"[red]unknown engine(s): {', '.join(unknown)}[/]")
        console.print(f"available: {', '.join(ENGINES)}")
        return 2

    fixtures = load_fixtures(args.sentences, args.wav_dir, args.voice)
    if not fixtures:
        console.print(f"[red]no clips found in {args.wav_dir}[/]")
        return 1

    gloss = Glossary.load()
    norm = Normalizer(gloss)
    terms = gloss.bias_terms()[: args.bias_limit]
    bias = Bias(terms=terms, prompt=gloss.context_prompt(limit=args.bias_limit))

    console.print(
        f"{len(fixtures)} clips, {len(gloss.terms())} glossary terms "
        f"({len(terms)} used for bias)"
    )

    results = []
    for key in keys:
        console.rule(f"[bold]{key}")
        try:
            results.append(run_engine(key, fixtures, bias, norm, args.limit))
        except Exception as exc:  # one broken backend must not sink the run
            console.print(f"[red]{key} failed: {exc}[/]")
            console.print_exception(max_frames=6)

    if not results:
        return 1

    render(results)

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    path = args.out / f"bench-{stamp}.json"
    path.write_text(
        json.dumps(
            {"generated": stamp, "bias_limit": args.bias_limit, "results": results},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    console.print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
