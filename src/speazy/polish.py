"""Polish mode: a local LLM repairs the artifacts that only speech produces.

Scope is deliberately narrow. This is a **capture** tool -- the value is that
speaking is faster than typing -- so the model's job is to clean up the
mechanics of talking, not to write for you:

* fillers that the ASR faithfully transcribed
* self-corrections, where you said the wrong thing and immediately fixed it
  ("認証の処理を、いや違うな、セッションの処理を")
* punctuation and line breaks

What it must not do is rewrite tone, formalise, summarise or restructure. Not
because a model cannot, but because that job needs context this tool does not
have -- who you are writing to, what came before, what you are trying to
achieve. Long formal writing belongs in a conversation with a full assistant
where you can supply that background, not in a dictation box.

Measured on this machine, that scope choice is also forced by latency: see
README. A model large enough to restructure prose is far too slow to sit in
front of every utterance.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

from .llama_server import LlamaServer

SYSTEM_PROMPT = """あなたは音声入力の書き起こしを整える校正器です。話し言葉に特有の事故だけを直します。

必ず行うこと:
- フィラー（えっと、あのー、まあ、なんか等）を、意味を持つ場合を除いて削除する
- 言い直しを解決する。「AじゃなくてB」「Aで、いやBで」は、最終的な意図であるBだけを残す
- 句読点と改行を整える

絶対に行わないこと:
- 語彙や言い回しを変えない。丁寧さの度合いを変えない
- 内容を要約・追加・整理しない。箇条書きにしない
- 固有名詞や技術用語の綴りを変えない

整えた本文だけを出力し、説明や前置きは書かないこと。"""

CONSERVATIVE_PROMPT = """あなたは音声入力の書き起こしを整える校正器です。次の2点だけを行います。

- フィラー（えっと、あのー、まあ、なんか等）を、意味を持つ場合を除いて削除する
- 句読点と改行を整える

それ以外は一切変更しません。語順・語彙・語尾・丁寧さ・数値・固有名詞は原文のまま残します。
言い直しや矛盾があっても、解決せずそのまま残してください。

整えた本文だけを出力し、説明や前置きは書かないこと。"""

# Conservative is the default. Resolving a self-correction means choosing which
# of two things the speaker meant, and a model that chooses wrong inverts the
# instruction -- measured: "ステージング環境に、あ、違う、本番環境に" came back as
# the staging environment. Dropping that goal cost nothing and gained
# everything: on the intent rubric qwen3-4b went 96% -> 98%, and every remaining
# failure became a leftover filler rather than a wrong fact. The unresolved
# self-correction is passed downstream, where the assistant reading the prompt
# has the context to settle it.
PROMPTS = {"full": SYSTEM_PROMPT, "conservative": CONSERVATIVE_PROMPT}


# Small models sometimes wrap the answer in a fence or a preamble despite the
# instruction. Strip the wrapper rather than hand the user a code block.
_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*\n(.*?)\n?\s*```\s*$", re.S)
_PREAMBLE = re.compile(r"^\s*(?:整えた本文|修正後|出力|結果)\s*[:：]\s*", re.M)


@dataclass
class PolishResult:
    text: str
    elapsed: float
    changed: bool
    usage: dict


class Polisher:
    """Wraps a text model held resident alongside the ASR model."""

    def __init__(
        self,
        model: Path,
        *,
        backend: str = "cpu",
        threads: int = 8,
        ctx_size: int = 4096,
        max_tokens: int = 800,
        timeout: float = 120.0,
        system: str = CONSERVATIVE_PROMPT,
        extra_args: list[str] | None = None,
    ):
        self.server = LlamaServer(
            model,
            backend=backend,
            threads=threads,
            ctx_size=ctx_size,
            extra_args=extra_args,
        )
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.system = system

    def load(self) -> None:
        self.server.start()

    def unload(self) -> None:
        self.server.stop()

    def resident_mb(self) -> float | None:
        return self.server.resident_mb()

    def __call__(self, text: str) -> PolishResult:
        if not text.strip():
            return PolishResult(text, 0.0, False, {})
        start = time.perf_counter()
        raw, usage = self.server.chat(
            text,
            system=self.system,
            max_tokens=self.max_tokens,
            timeout=self.timeout,
        )
        elapsed = time.perf_counter() - start
        out = _clean(raw)
        # An empty or absurd answer means the model lost the plot; the raw
        # transcript is always better than nothing at all.
        if not out or len(out) > len(text) * 3:
            return PolishResult(text, elapsed, False, usage)
        return PolishResult(out, elapsed, out != text, usage)


def _clean(text: str) -> str:
    text = text.strip()
    fence = _FENCE.match(text)
    if fence:
        text = fence.group(1)
    return _PREAMBLE.sub("", text).strip()
