# Ternary Bonsai 8B を試した記録

2026-08-22 に検証。**このマシン（x86 / Core Ultra 7 155U / dGPU なし）では実用外**
と判断して重みは削除したが、**別のマシンでは結論が変わる可能性が高い**ので手順ごと残す。

スケーリング則の帰結として「まともな性能の LLM はローカルでは動かない」が
既定になりつつあるなか、1.58bit 量子化はその前提に正面から挑んでいる。
今回の落選理由は**能力ではなく x86 のカーネル事情**なので、ウォッチを続ける価値がある。

---

## 何なのか

PrismML の Bonsai ファミリー（Apache 2.0）。1bit 版と ternary 版があり、
ternary のほうが精度が高い（公称ベンチ平均 75.5 / 1bit 版 70.5）。

| 項目 | 値（GGUF ヘッダから実測） |
|---|---|
| ベースモデル | **Qwen3-8B** |
| パラメータ | 8.19B（非埋め込み 6.95B） |
| アーキテクチャ | `qwen3` / 36 層 / embedding 4096 / GQA 32:8 |
| 文脈長 | 65,536 |
| 重み形式 | **GGUF Q2_0 g128** |
| ファイルサイズ | **2.18 GB** |

Q2_0 は各重みが `{-1, 0, +1}`、128 個ごとに FP16 のスケール 1 つ。
1 ブロック 128 要素が 34 バイト（FP16 スケール 2 + 2bit コード 32）で
**実効 2.125 bits/weight**。4 番目のコード点は将来拡張用の予約で未使用。

サイズ感がわかりやすい比較：**gemma-4-E4B (7.5B) が Q4 で 5.13 GB**、
Bonsai は 8.19B で **2.18 GB**。バイト当たりの能力は断然こちら。

---

## 動かし方

**Q2_0 は本家 llama.cpp に未収録。** PrismML のフォークが要る
（[llama.cpp#22019](https://github.com/ggml-org/llama.cpp/discussions/22019) で
group-128 ternary 形式の取り込みが議論されている。取り込まれたら本家で動く）。

フォークは**ビルド済みバイナリを配布している**ので、cmake も MSVC も要らない。

```bash
# フォークのバイナリ（Windows x64 CPU 版で 17.4 MB）
uv run py scripts/fetch_llama_cpp.py --backend prism
#   → ~/models/asr/llama.cpp/prism/
#   このとき使ったのは prism-b9599-9ca265a

# 重み
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download('prism-ml/Ternary-Bonsai-8B-gguf','Ternary-Bonsai-8B-Q2_0.gguf',
                local_dir='~/models/ternary-bonsai-8b')"
```

同リポジトリには `Q2_0_g64`（2310 MB）と `PQ2_0`（2182 MB）もある。今回は `Q2_0` のみ検証。
27B 版のほうがダウンロード数は多い（8B の倍以上）。

起動は本家 llama-server と同じ。

```bash
~/models/asr/llama.cpp/prism/llama-server.exe \
  -m ~/models/ternary-bonsai-8b/Ternary-Bonsai-8B-Q2_0.gguf \
  --no-mmproj --host 127.0.0.1 --port 8095 -t 8 -c 2048
```

このリポジトリの設定に戻すなら `config.py` の `POLISH_MODELS` に
`options={"backend": "prism", "ctx_size": 2048, "threads": 8}` で登録すれば
`spz-polish-bench --models bonsai-8b` がそのまま動く。

---

## 実測（x86 / Core Ultra 7 155U / 8 スレッド）

| | 値 |
|---|---|
| ロード | **2.2 秒** |
| 常駐 RSS | **2286 MB**（起動直後）→ 2477 MB（連続処理後） |
| **生成速度** | **0.9〜2.0 tok/s** |
| 1 発話あたり | 中央値 11.5 秒 / 最悪 44.2 秒 |
| 品質（intent 基準 12 ケース） | 93% |

### 遅い理由 — ここが肝心

配布元の注記：

> Q2_0 kernels: **CPU (NEON/generic) and Metal**

**NEON は ARM、Metal は Apple。x86 の最適化パスが無い。**
サーバのログは `AVX2 = 1 / AVX_VNNI = 1` と検出しているのに使われていない。
三値コードの展開が移植性重視の C 実装で回っている。

結果、**ファイルは小さくなったが演算は安くなっていない**：
5.13 GB の gemma-4-e4b（2.4〜5.5 tok/s）より遅い。
帯域律速なら 2.4 倍速いはずが、実際は 2〜5 倍遅かった。

### 別マシンでどうなるか

- **Apple Silicon** — NEON と Metal のカーネルが揃っているので、順当なら大きく速い。
  ここが最も期待できる。手持ちの Mac があるなら最初に試す先
- **本家に Q2_0 が入り AVX2 カーネルが付いたら** — x86 でも化ける可能性
- **RTX 4090 のような dGPU** — 三値量子化を使う動機自体が薄い。
  VRAM が潤沢なら普通に Q4/Q8 を載せたほうが速くて賢い

---

## 品質の所感

**指示への素直さは 8B の地力を感じた。**

- 触る必要のない文はそのまま返す（`p09` を無改変で通した）
- 「言い直しを解決するな」という指示に従い、勝手に解釈しない
- **危険な書き換えがゼロ**だった。同じテストで qwen3-4b-instruct は
  `修正してください` → `修正します` と依頼を宣言に反転させ、
  `本番環境` を `ステージング環境` に取り違えた。Bonsai はどちらも起こしていない

**落とし方は「比較の軸ごと抜ける」タイプ。**

```
IN : でまあWordpressほどテーマ設定だったりとかプラグインのような…
OUT: テーマ設定やプラグインのような…
```

`Wordpress` が消え、「Wordpress ほどではない」という比較の前提が失われる。
8B としては物足りないが、破壊的ではない。

---

## 総括

**狙っている制約は正しい。** 今回の一連の測定でボトルネックは
一貫してメモリ帯域だった（毎トークン舐めるバイト数）。三値量子化はそこを直撃する。

落選は**アイデアの問題ではなく、x86 がターゲット外だった**というだけ。
「面白いが役に立たない」ではなく「面白いが、このマシンでは今のところ役に立たない」。

ウォッチすべき点：

1. [llama.cpp#22019](https://github.com/ggml-org/llama.cpp/discussions/22019) — Q2_0 の本家取り込み
2. x86（AVX2 / AVX-512 / VNNI）向けカーネルの登場
3. [PrismML-Eng/Bonsai-demo](https://github.com/PrismML-Eng/Bonsai-demo) — 公式のサンプルとベンチ
4. 27B 版 — 三値なら 27B でも 7 GB 前後に収まるはずで、
   dGPU なしで 27B が動くならインパクトは 8B の比ではない
