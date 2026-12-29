<div align="center">

# Jelly Bilingual Golf

**Sub-1KB bilingual (Chinese + English) handwritten neural classifiers compiled into bit-exact Jelly SBCS programs**

<p>
  <a href="docs/benchmarks.md#1-verified-pareto-summary"><img src="https://img.shields.io/badge/Digits--25-443%20B%20%7C%2093.31%25%20Acc-1A4CFF?style=for-the-badge" alt="Bilingual-Digits-25: 443 Bytes 93.31% Accuracy" /></a>
  <a href="docs/benchmarks.md#1-verified-pareto-summary"><img src="https://img.shields.io/badge/Chars--52-619%20B%20%7C%2075.01%25%20Acc-047857?style=for-the-badge" alt="Bilingual-Chars-52: 619 Bytes 75.01% Accuracy" /></a>
  <a href="docs/architecture.md"><img src="https://img.shields.io/badge/Baseline-96%20B%20%7C%2095.13%25%20MNIST-5319E7?style=for-the-badge" alt="96 Bytes 95.13% MNIST Baseline" /></a>
  <a href="#installation"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+" /></a>
  <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/badge/CI-Manual%20Workflow%20Dispatch-1D76DB?style=for-the-badge&logo=githubactions&logoColor=white" alt="Manual-Only Tiered CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-3DA639?style=for-the-badge" alt="MIT License" /></a>
</p>

<p>
  <a href="#highlights"><b>Highlights</b></a> ·
  <a href="#benchmark-results"><b>Benchmarks</b></a> ·
  <a href="#how-ultra-compact-jelly-classifiers-work"><b>How It Works</b></a> ·
  <a href="#quick-start"><b>Quick Start</b></a> ·
  <a href="#2-interactive-web-demo"><b>Web Demo</b></a> ·
  <a href="#3-promotional-video-renderer"><b>Video Renderer</b></a> ·
  <a href="#tiered-testing"><b>Testing</b></a> ·
  <a href="docs/benchmarks.md"><b>Full Report</b></a>
</p>

<br />

</div>

https://github.com/user-attachments/assets/144c579c-2018-46c4-9dfc-28d4cbd225e7

<div align="center">

<p>
  <sub>
    <b>1080×1080 · 60 fps H.264 showcase</b> (<a href="assets/jelly_bilingual_promo.mp4"><code>assets/jelly_bilingual_promo.mp4</code></a>) —
    Every heatmap cell and probability bar is computed live from <code>jelly_engine</code> as real human handwritten strokes are drawn.
  </sub>
</p>

<table>
  <tr>
    <td align="center" width="50%">
      <a href="assets/showcase_card_digits25.png">
        <img src="assets/showcase_card_digits25.png" alt="Bilingual-Digits-25 in 443 bytes (93.31% test accuracy) predicting handwritten Chinese numeral 万" width="100%" />
      </a>
      <br />
      <sub><b>Bilingual-Digits-25</b> · <code>443 B</code> (<code>51 + 392</code>) · <b>93.31%</b> test accuracy</sub>
    </td>
    <td align="center" width="50%">
      <a href="assets/showcase_card_chars52.png">
        <img src="assets/showcase_card_chars52.png" alt="Bilingual-Chars-52 in 619 bytes (75.01% test accuracy) predicting handwritten Chinese character 中" width="100%" />
      </a>
      <br />
      <sub><b>Bilingual-Chars-52</b> · <code>619 B</code> (<code>69 + 550</code>) · <b>75.01%</b> test accuracy</sub>
    </td>
  </tr>
</table>

<details>
  <summary><sub>View inline animated GIF fallback (<code>assets/jelly_bilingual_showcase.gif</code>) for offline Markdown viewers</sub></summary>
  <br />
  <a href="assets/jelly_bilingual_promo.mp4">
    <img src="assets/jelly_bilingual_showcase.gif" width="540" alt="Jelly Bilingual Golf animated GIF preview" />
  </a>
</details>

</div>

**Jelly Bilingual Golf** pushes extreme byte-level machine learning beyond 10-class English digits into **bilingual Chinese + English handwriting recognition**, compiling complete inference code and learned weights into standalone **sub-1KB Jelly SBCS programs** (`96 B` – `619 B`) with zero external checkpoints or tensor runtimes.

Inspired by the landmark **96-byte MNIST classifier in Jelly** (`42` code bytes + `54` weight bytes achieving `95.13%` / `9,513 / 10,000` test accuracy), this repository reverse-engineers the exact three-stage chaotic trigonometric classifier paradigm, scales it to **25 bilingual numeral classes** (`Bilingual-Digits-25`: **93.31% in 443 bytes**, or **89.16% in 250 bytes**) and **52 bilingual character classes** (`Bilingual-Chars-52`: **75.01% in 619 bytes** across 26 English letters and 26 authentic handwritten Chinese characters), optimizes discrete byte dictionaries on NVIDIA L4 GPUs, and verifies every compiled `.jelly` binary bit-for-bit against the official `jelly` CLI interpreter.

---

## Highlights

| Capability | What it does |
|---|---|
| **7 verified sub-1KB `.jelly` programs** | Ships the bit-exact `96 B` MNIST baseline plus 3 Pareto checkpoints each for `Bilingual-Digits-25` (`154 B`, `250 B`, `443 B`) and `Bilingual-Chars-52` (`230 B`, `380 B`, `619 B`)—self-contained executable code + weights in a single file. |
| **100% bit-exact Python ↔ `jelly` CLI parity** | Every model is verified bit-for-bit against the official `DennisMitchell/jellylanguage` interpreter under IEEE-754 `float64` semantics across `4,500/4,500` in-process evals (`Digits-25`) and `60/60` stratified + hard-margin `jelly f` CLI runs per tier. |
| **Chaotic byte dictionaries & zero-byte ELM** | Combines 1-byte (`sin(w^c)`) and 2-byte pair (`D[w1] ± D[w2]` over `sin(w^c)` or `sin((w+c)^3)`) chaotic weight tables with optional zero-weight-byte fixed ReLU ELM projections (`elm_hidden=275`) for 52-class bilingual capacity under 620 bytes. |
| **100% authentic human bilingual handwriting** | Pairs MNIST (`0–9`) + writer-disjoint Chinese-MNIST (`零–亿`, 100 writers) for `Digits-25`, and upright `.T`-corrected EMNIST Letters (`A–Z`) + writer-disjoint CASIA-HWDB 1.0/1.1 (`中–平`, 720 writers) for `Chars-52`—zero synthetic font fakes. |
| **Interactive bilingual Web Demo & 60 fps Video Engine** | Draw Chinese or English characters live in the browser (`python -m web_demo.server`) with real-time feature heatmaps and optional `jelly f` CLI verification, or render 1080×1080 60 fps showcase videos (`python -m promo_video.render_promo`). |
| **Cost-aware tiered testing & manual-only CI** | Partitions fast Tier 1 checks (`< 5 s`), Tier 2 `jelly` CLI equivalence, and Tier 3 full-dataset evaluation, paired with a strictly manual `workflow_dispatch` GitHub Actions workflow and concurrency-2 Colab GPU locking. |

---

## Benchmark Results

All 7 compiled `.jelly` binaries are checked into `jelly_engine/` and `models/` with verified raw SBCS byte lengths and 100% Python ↔ `jelly f` CLI prediction parity. For full ablation studies, per-class accuracies, Colab L4 hardware logs, and SBCS SHA-256 digests, see [docs/benchmarks.md](docs/benchmarks.md).

### Unified Sub-1KB Pareto Frontier

<p align="center">
  <a href="assets/pareto_frontier.png">
    <img src="assets/pareto_frontier.png" width="900" alt="Sub-1KB Jelly SBCS Pareto Frontier plotting standalone program bytes against held-out test accuracy across all 7 models" />
  </a>
</p>

| Suite | Tier | Program | Total Bytes | Code + Weights | Bytes / Class | Test Acc | EN Split | ZH Split | Full EN Test | CLI Parity |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`MNIST-96`** *(10 cls)* | Baseline | [`MNIST-96.jelly`](jelly_engine/MNIST-96.jelly) | **96 B** | `42 + 54` | `9.60` | **95.13%** *(9,513/10,000)* | 95.13% | — | 95.13% | **100%** |
| **`Bilingual-Digits-25`** *(25 cls)* | Nano | [`digits25_nano.jelly`](models/digits25/digits25_nano.jelly) | **154 B** | `46 + 108` | `6.16` | **84.00%** *(3,780/4,500)* | 86.57% | 78.87% | 87.27% *(MNIST-10k)* | **59/59** |
| **`Bilingual-Digits-25`** *(25 cls)* | Compact | [`digits25_compact.jelly`](models/digits25/digits25_compact.jelly) | **250 B** | `50 + 200` | `10.00` | **89.16%** *(4,012/4,500)* | 90.70% | 86.07% | 91.43% *(MNIST-10k)* | **60/60** |
| **`Bilingual-Digits-25`** *(25 cls)* | High-Acc | [`digits25_highacc.jelly`](models/digits25/digits25_highacc.jelly) | **443 B** | `51 + 392` | `17.72` | **93.31%** *(4,199/4,500)* | **94.00%** | **91.93%** | **94.47%** *(MNIST-10k)* | **60/60** |
| **`Bilingual-Chars-52`** *(52 cls)* | Nano | [`chars52_nano.jelly`](models/chars52/chars52_nano.jelly) | **230 B** | `56 + 174` | `4.42` | **54.69%** *(4,479/8,190)* | 55.92% | 49.94% | 56.38% *(EMNIST-20.8k)* | **60/60** |
| **`Bilingual-Chars-52`** *(52 cls)* | Compact | [`chars52_compact.jelly`](models/chars52/chars52_compact.jelly) | **380 B** | `58 + 322` | `7.31` | **67.22%** *(5,505/8,190)* | 68.34% | 62.90% | 69.37% *(EMNIST-20.8k)* | **60/60** |
| **`Bilingual-Chars-52`** *(52 cls)* | High-Acc | [`chars52_highacc.jelly`](models/chars52/chars52_highacc.jelly) | **619 B** | `69 + 550` | `11.90` | **75.01%** *(6,143/8,190)* | **76.12%** | **70.71%** | **76.59%** *(EMNIST-20.8k)* | **60/60** |

### Dataset Composition & Writer-Disjoint Integrity

All suites share unified $28 \times 28$ `uint8` white-on-black stroke normalization with zero exact-hash overlap and strictly writer-disjoint Chinese train/val/test partitions:

| Suite | Classes ($C$) | Real Human Sources | Splits (`Train / Val / Test`) | Normalization |
|---|---:|---|---|---|
| **`MNIST-96`** | `10` | Official MNIST (`0–9`) | `60,000 / — / 10,000` | $20 \times 20$ inner box, COM-centered in $28 \times 28$ |
| **`Bilingual-Digits-25`** | `25` | MNIST (`0–9`) + Newcastle Chinese-MNIST (`零一二三四五六七八九十百千万亿`, 100 writers: 80/10/10 disjoint) | `27,000 / 3,500 / 4,500` *(+10k MNIST)* | $20 \times 20$ aspect-preserving inner box, COM-centered in $28 \times 28$ |
| **`Bilingual-Chars-52`** | `52` | Upright `.T` EMNIST Letters (`A–Z`) + CASIA-HWDB 1.0+1.1 (`中文人大天日月山水火木金土心手口目田力学生国家爱和平`, 720 writers: 576/72/72 disjoint) | `45,500 / 5,590 / 8,190` *(+20.8k EMNIST)* | $22 \times 22$ aspect-preserving inner box, COM-centered in $28 \times 28$ |

> **Data Hygiene:** Raw datasets and `.npz` bundles stay outside Git (ignored by `.gitignore`). Only reproducible builders (`datasets/`) and SHA-256 manifests (`datasets/*_manifest.json`) are version-controlled.

<table>
  <tr>
    <td align="center" width="50%" valign="top">
      <a href="assets/dataset_digits25_preview.png">
        <img src="assets/dataset_digits25_preview.png" alt="Bilingual-Digits-25 human handwriting preview across 10 MNIST digits and 15 Chinese-MNIST numerals" width="100%" />
      </a>
      <br />
      <sub><b>Bilingual-Digits-25</b> — 25 real human handwritten numeral classes (<code>0–9</code> + <code>零–亿</code>)</sub>
    </td>
    <td align="center" width="50%" valign="top">
      <a href="assets/dataset_chars52_preview.png">
        <img src="assets/dataset_chars52_preview.png" alt="Bilingual-Chars-52 human handwriting preview across 26 upright EMNIST letters and 26 CASIA-HWDB Chinese characters" width="100%" />
      </a>
      <br />
      <sub><b>Bilingual-Chars-52</b> — 52 real human handwritten character classes (<code>A–Z</code> + 26 CASIA-HWDB Chinese characters)</sub>
    </td>
  </tr>
</table>

---

## How Ultra-Compact Jelly Classifiers Work

Instead of storing megabytes of floating-point tensors, Jelly classifiers combine a **parameter-free oriented structure-tensor + sinusoidal projection** with a **chaotic trigonometric weight dictionary** that expands each single SBCS byte into a dense $C$-class weight vector at runtime.

```mermaid
flowchart LR
    IMG["28x28 uint8 Image (EN or ZH)"]
    S1["Stage 1: 4ch Structure Tensor [gy^2, gy*gx, gx^2, I^2]"]
    S2["Stage 2: 2D Sine Projection (+ optional 0-byte ReLU ELM)"]
    S3["Stage 3: 1B or 2B Chaotic Dictionary (sin(w^c) / sin((w+c)^3))"]
    OUT["Argmax Prediction (C = 10 / 25 / 52)"]

    IMG --> S1 --> S2 --> S3 --> OUT
```

1. **Stage 1 — Parameter-Free 4-Channel Structure Tensor (`,Zµ+ƝZIḊ¹Zƭ)ŒċP€¶²ṭÇ`):**
   Computes exact central-difference gradients $(g_y, g_x)$, forms the oriented structure tensor $[g_y^2, g_y g_x, g_x^2]$, and appends raw squared intensity $I^2$ (`¶²ṭÇ`, +4 code bytes) to capture dense Chinese stroke interiors and closed radicals.
2. **Stage 2 — 2D Spatial-Frequency Projection & Zero-Byte ReLU ELM:**
   Projects each channel onto a $K \times K$ 2D sine basis (`µ⁹×þ<K>÷<div >ÆSḋ€µ⁺`). For 52-class `chars52_highacc.jelly`, an additional 18-byte fixed chaotic ReLU ELM layer (`µ⁹+þ275*3ÆSḋ¹»0`) expands the 144 base features into 275 non-linear hidden units using **zero learned weight bytes**.
3. **Stage 3 — Chaotic Byte-Dictionary Readout (`“<bytes>‘...ḋFM’`):**
   Every weight byte $w \in \{0,\dots,249\}$ (excluding Jelly string delimiters `250..255`) expands deterministically into a $C$-dimensional pseudo-orthogonal vector via `*þ<C>ÆS` ($\sin(w^c)$) or `+þ<C>*3ÆS` ($\sin((w+c)^3)$). Pairing 2 bytes per feature (`µF;F` sum or `µ;N` signed difference) expands the per-feature codebook from $250$ to $62{,}500$ directions while staying comfortably under 1 KB total.

For the full glyph-by-glyph dissection of `MNIST-96.jelly`, template code budgets, and GPU coordinate-descent mathematics, see [docs/architecture.md](docs/architecture.md).

---

## Installation

### Prerequisites

- Python `3.11+` (verified on `3.12` and `3.13`)
- Git `2.30+`
- `ffmpeg` (optional, required only for rendering promotional `.mp4` / `.gif` media)
- CUDA GPU or Google Colab runtime (optional, required only for re-running discrete byte-dictionary search)

### Setup

```bash
git clone https://github.com/occcat/jelly-bilingual-golf.git
cd jelly-bilingual-golf

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install numpy torch torchvision pillow pytest datasets huggingface_hub pyyaml

# Install the official Jelly SBCS interpreter
pip install "git+https://github.com/DennisMitchell/jellylanguage.git"
```

Verify the `jelly` interpreter is available on `PATH`:

```bash
command -v jelly && python -c "import jelly; print(jelly.__file__)"
```

---

## Quick Start

### 1. Run a Compiled `.jelly` Classifier Directly via CLI or Python

Evaluate any compiled SBCS binary directly from Python with bit-exact parity against the official `jelly f` CLI:

```python
import json
import numpy as np
from jelly_engine.compiler import evaluate_python, run_jelly_cli

metrics = json.load(open("models/digits25/metrics.json"))
samples = json.load(open("models/digits25/showcase_samples.json"))["samples"]
model = metrics["models"]["highacc"]

# Sample 23 is a real handwritten Chinese numeral "万" (class_id=23)
img = np.asarray(samples[23]["pixels"], dtype=np.uint8)
preds, _ = evaluate_python(img, model["weights_idx"], model["template_config"])
cli_pred = run_jelly_cli(open("models/digits25/digits25_highacc.jelly", "rb").read(), img)

print("Python:", metrics["class_names"][int(preds[0])], "| jelly CLI:", metrics["class_names"][cli_pred])
# Output: Python: 万 | jelly CLI: 万
```

Or execute a raw SBCS `.jelly` file straight from your shell:

```bash
jelly f models/digits25/digits25_highacc.jelly "$(python -c 'import json; print(json.load(open("models/digits25/showcase_samples.json"))["samples"][23]["pixels"])')"
# Output: 23  (class "万")
```

### 2. Interactive Web Demo

Launch the zero-dependency local web server to draw Chinese or English characters live on a canvas, inspect real-time feature heatmaps and top-k probabilities across all 7 models, and toggle live `jelly f` CLI bit-exact verification:

```bash
python -m web_demo.server --port 8765
# Open http://127.0.0.1:8765
```

<p align="center">
  <a href="assets/web_demo_ui.png">
    <img src="assets/web_demo_ui.png" width="900" alt="Interactive Bilingual Jelly Classifier Web Demo verifying handwritten Chinese numeral 万 in 443 bytes against the official Jelly CLI" />
  </a>
</p>

### 3. Promotional Video Renderer

Regenerate the deterministic `1080×1080` 60 fps H.264 showcase video and README preview GIF from any combination of trained checkpoints:

```bash
# Default dual-benchmark showcase (Digits-25 443B + Chars-52 619B)
python -m promo_video.render_promo \
  --output assets/jelly_bilingual_promo.mp4 \
  --gif assets/jelly_bilingual_showcase.gif

# Custom multi-act render (e.g., MNIST-96 baseline + Digits-25 Compact 250B + Chars-52 High-Acc 619B)
python -m promo_video.render_promo \
  --acts mnist96:baseline,digits25:compact,chars52:highacc \
  --output video_tmp/custom_showcase.mp4
```

### 4. Rebuild Bilingual Handwriting Caches & Retrain on Colab GPU

Dataset builders write normalized `.npz` bundles and contact sheets to an external cache outside Git:

```bash
python datasets/build_digits25.py
python datasets/build_chars52.py
pytest -q tests/test_datasets.py
```

For reproducible 2-slot Colab GPU training (strictly honoring `.colab_locks/slot_{1|2}.lock` and automatic runtime teardown), see [docs/colab_protocol.md](docs/colab_protocol.md).

---

## Tiered Testing

`jelly-bilingual-golf` enforces a **cost-aware tiered testing strategy** so fast checks complete in seconds while heavier dataset and CLI evaluations run explicitly when needed.

| Tier | Scope | Latency | Cost | Local Command |
|---|---|---:|---|---|
| **Tier 1 (`tier1-fast`)** | Unit tests, synthetic GPU/CPU search core, promo renderer, `.gitignore` & YAML hygiene | `< 5 s` | CPU only | `pytest -q tests/test_search_core.py tests/test_promo_video.py` |
| **Tier 2 (`tier2-jelly-equivalence`)** | Bit-exact Python vs. `jelly` CLI parity & SBCS byte budgets (`C = 10, 25, 52`) | `5–30 s` | CPU subprocesses | `pytest -q tests/test_jelly_equivalence.py tests/test_web_demo.py` |
| **Tier 3 (`tier3-full`)** | Full `.npz` dataset verification & compiled Pareto model suites (`Digits-25`, `Chars-52`) | `30–60 s` | Local cache | `pytest -q tests/` |

### Manual-Only GitHub Actions CI

`.github/workflows/ci.yml` uses **only** `on: workflow_dispatch` (no automatic `push` or `pull_request` triggers). Run a specific tier manually from the Actions UI or via `gh`:

```bash
gh workflow run ci.yml -f tier=tier1-fast
gh workflow run ci.yml -f tier=tier2-jelly-equivalence
gh workflow run ci.yml -f tier=tier3-full
```

Full policy and cost rules: [docs/testing-strategy.md](docs/testing-strategy.md).

---

## Project Layout

```text
jelly-bilingual-golf/
├── AGENTS.md                        # Concise governance & progressive-disclosure map
├── LICENSE                          # MIT License
├── README.md                        # Overview, live showcase, benchmarks, and quick start
├── .github/workflows/ci.yml         # Manual-only workflow_dispatch tiered CI pipeline
├── assets/
│   ├── jelly_bilingual_promo.mp4    # 1080x1080 60fps H.264 dual-benchmark promo video
│   ├── jelly_bilingual_showcase.gif # Lean (< 2 MB) inline README preview animation
│   ├── showcase_card_digits25.png   # 1080x1080 keyframe hero card for Digits-25 (443 B)
│   ├── showcase_card_chars52.png    # 1080x1080 keyframe hero card for Chars-52 (619 B)
│   ├── pareto_frontier.png          # Sub-1KB program bytes vs. test accuracy Pareto chart
│   ├── web_demo_ui.png              # Live interactive Web Demo UI & Jelly CLI badge capture
│   ├── dataset_digits25_preview.png # Real human handwriting contact sheet (25 numerals)
│   └── dataset_chars52_preview.png  # Real human handwriting contact sheet (52 characters)
├── docs/
│   ├── architecture.md              # 3-stage Jelly paradigm, math, & GPU search design
│   ├── benchmarks.md                # Full Pareto tables, ablations, per-class stats, & hashes
│   ├── colab_protocol.md            # Concurrency-2 Colab GPU orchestration protocol
│   ├── git-workflow.md              # Normative .worktree, branch, commit, & PR runbook
│   └── testing-strategy.md          # Cost-aware Tier 1 / Tier 2 / Tier 3 test matrix
├── jelly_engine/                    # MNIST-96.jelly (96 B), feature extractors, SBCS compiler
├── datasets/                        # Bilingual-Digits-25 & Bilingual-Chars-52 builders + manifests
├── trainers/                        # PyTorch GPU discrete dictionary search & Colab runners
├── models/
│   ├── digits25/                    # 154 B / 250 B / 443 B .jelly models + metrics & samples
│   └── chars52/                     # 230 B / 380 B / 619 B .jelly models + metrics & samples
├── promo_video/                     # Deterministic 60fps bilingual promotional video engine
├── web_demo/                        # Interactive browser handwriting inference showcase
└── tests/                           # Tiered pytest suites (core, equivalence, models, web, video)
```

---

## Contributing & Governance

All contributors and coding agents must follow the repository governance contract before opening pull requests:

- Read [AGENTS.md](AGENTS.md) first (do not modify `AGENTS.md` without explicit user permission).
- Follow [docs/git-workflow.md](docs/git-workflow.md): keep the root checkout cleanly on `main`, work inside `.worktree/<capability-slug>` on a unique English `$USER/<capability-slug>` branch, commit every small milestone using detailed multi-line English Conventional Commits describing only what changed and why, include all five required verification sections in the PR, and prune merged branches and worktrees cleanly after merging.
- Follow [docs/testing-strategy.md](docs/testing-strategy.md) to pick the lowest-cost test tier that fully verifies each change.

## License

Released under the [MIT License](LICENSE).
