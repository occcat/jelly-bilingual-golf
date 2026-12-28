<div align="center">

# Jelly Bilingual Golf

**Sub-1KB bilingual (Chinese + English) handwritten neural classifiers compiled into bit-exact Jelly SBCS programs**

<p>
  <a href="docs/architecture.md"><img src="https://img.shields.io/badge/Baseline-96%20Bytes%20%7C%2095.13%25%20MNIST-5319E7?style=for-the-badge" alt="96 Bytes 95.13% MNIST Baseline" /></a>
  <a href="#bilingual-benchmark-suites"><img src="https://img.shields.io/badge/Benchmarks-25%20Digits%20%7C%2052%20Chars-0E8A16?style=for-the-badge" alt="Bilingual Benchmarks: 25 Digits and 52 Characters" /></a>
  <a href="#installation"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+" /></a>
  <a href="#colab-gpu-training-guide"><img src="https://img.shields.io/badge/PyTorch-GPU%20Discrete%20Search-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch GPU Discrete Search" /></a>
  <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/badge/CI-Manual%20Workflow%20Dispatch-1D76DB?style=for-the-badge&logo=githubactions&logoColor=white" alt="Manual-Only Tiered CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-3DA639?style=for-the-badge" alt="MIT License" /></a>
</p>

<p>
  <a href="#highlights"><b>Highlights</b></a> ·
  <a href="#how-ultra-compact-jelly-classifiers-work"><b>How It Works</b></a> ·
  <a href="#bilingual-benchmark-suites"><b>Benchmarks</b></a> ·
  <a href="#installation"><b>Installation</b></a> ·
  <a href="#quick-start"><b>Quick Start</b></a> ·
  <a href="#colab-gpu-training-guide"><b>Colab GPU Guide</b></a> ·
  <a href="#tiered-testing"><b>Tiered Testing</b></a> ·
  <a href="docs/architecture.md"><b>Architecture Docs</b></a>
</p>

</div>

**Jelly Bilingual Golf** pushes extreme byte-level machine learning beyond 10-class English digits into **bilingual Chinese + English handwriting recognition**, compiling complete inference code and learned weights into standalone **sub-1KB Jelly SBCS programs**.

Inspired by the landmark **96-byte MNIST classifier in Jelly** (`42` code bytes + `54` weight bytes achieving `95.13%` / `9,513 / 10,000` test accuracy), this repository reverse-engineers the exact three-stage chaotic trigonometric classifier paradigm, scales it to **25 bilingual numeral classes** (`Bilingual-Digits-25`) and **52 bilingual character classes** (`Bilingual-Chars-52`), optimizes discrete byte dictionaries on CUDA GPUs, and verifies every compiled `.jelly` program bit-for-bit against the official `jelly` interpreter.

---

## Highlights

| Capability | What it does |
|---|---|
| **Sub-1KB standalone code + weights** | Packs the entire feature extractor, chaotic weight table, linear readout, and argmax classifier into a single Jelly 256-byte SBCS file—no external checkpoints, no runtime tensor libraries, and zero weight deserialization boilerplate. |
| **Bit-exact Python ↔ `jelly` CLI parity** | Every vectorized NumPy/PyTorch simulator in `jelly_engine/` is verified bit-for-bit against the official `DennisMitchell/jellylanguage` interpreter under IEEE-754 `float64` semantics across $C \in \{10, 25, 52\}$. |
| **Chaotic 1-byte weight dictionary ($\sin(w^c)$)** | Maps each single non-delimiter byte $w_f \in \{0,\dots,249\}$ inside a Jelly string literal `“...‘` to a full $C$-dimensional pseudo-random weight vector $D_{w_f, c} = \sin(w_f^c)$, compressing an entire class projection column into 1 byte (or 2-byte signed pairs for higher accuracy). |
| **Authentic human bilingual handwriting benchmarks** | Pairs MNIST (`0–9`) and upright EMNIST Letters (`A–Z`) with real human Chinese handwriting (`Chinese-MNIST` 15 numerals + 26 authentic public Chinese handwritten characters) under unified $28 \times 28$ white-on-black centering—zero synthetic font fakes. |
| **3-phase PyTorch GPU discrete optimizer** | Combines sub-second continuous linear upper-bound screening, temperature-annealed soft-dictionary relaxation, and vectorized GPU batched coordinate descent + simulated annealing with incremental residual logits to trace the byte-vs-accuracy Pareto frontier. |
| **Cost-aware tiered testing & manual-only CI** | Separates sub-second Tier 1 checks, local Tier 2 `jelly` CLI equivalence verification, and full Tier 3 dataset/GPU evaluations, backed by a strictly manual `workflow_dispatch` GitHub Actions workflow and concurrency-2 Colab GPU locking. |

---

## How Ultra-Compact Jelly Classifiers Work

Instead of storing millions of floating-point weights, Jelly classifiers combine a **tiny parameter-free non-linear feature pipeline** with a **chaotic trigonometric dictionary** that turns each single weight byte into a dense $C$-class vector at runtime.

```mermaid
flowchart LR
    IMG["28x28 uint8 Image (EN or ZH)"]
    S1["Stage 1: Parameter-Free Spatial + Quadratic Pooling"]
    S2["Stage 2: Deterministic Sinusoidal Projection (F features)"]
    S3["Stage 3: 1-Byte Chaotic Dictionary D(w, c) = sin(w^c)"]
    OUT["Argmax Prediction (C = 10 / 25 / 52)"]

    IMG --> S1 --> S2 --> S3 --> OUT
```

1. **Stage 1 — Parameter-Free Spatial & Quadratic Polynomial Pooling:**
   Iterative axis transpositions and adjacent pairwise sums downsample the $28 \times 28$ input without storing convolution kernels, followed by pairwise feature products (`ŒċP€`) that capture stroke intersections, curvature, and spatial co-occurrence.
2. **Stage 2 — Deterministic Sinusoidal Projection:**
   A fixed trigonometric projection (`×þ5÷11ÆSḋ€` and multi-pass `⁺` reduction in the 96-byte baseline) compresses the quadratic expansion into $F$ compact, linearly separable features using only a few bytes of Jelly code.
3. **Stage 3 — 1-Byte Chaotic Trigonometric Weight Dictionary ($\sin(w^c)$):**
   Each feature $f \in \{1,\dots,F\}$ stores a single byte $w_f \in \{0,\dots,249\}$ (avoiding Jelly's 6 string-delimiter indices `250..255`). At inference time, `*þ<C>ÆS` expands $w_f$ into a $C$-class chaotic vector $\sin(w_f^1), \dots, \sin(w_f^C)$ (safe in IEEE-754 `float64` even at $C=52$, where $249^{52} \approx 3.8 \times 10^{124} \ll 1.79 \times 10^{308}$). Class logits $Z_c = \sum_{f=1}^F x_f D_{w_f, c}$ are computed via dot product and mapped to the predicted label via `ḋFM’`.

For the full glyph-by-glyph dissection of `MNIST-96.jelly`, alternative chaotic dictionary templates (linear frequency `×þ`, signed 2-byte pairs `D[w1] - D[w2]`), and GPU discrete search mathematics, see [docs/architecture.md](docs/architecture.md).

### How It Compares

| Dimension | Standard CNN (PyTorch) | Int8 TinyML Model | Jelly Bilingual Golf (`.jelly`) |
|---|:---:|:---:|:---:|
| Typical model + code footprint | 1–50 MB | 20–200 KB | **96 B – < 1 KB** |
| Single self-contained executable source | — | — | **✓** |
| Bilingual EN + ZH handwriting support | ✓ | ✓ | **✓** |
| Zero learned convolution parameters | — | — | **✓** |
| Bit-exact interpreter CLI equivalence suite | — | — | **✓** |
| Discrete byte-dictionary GPU optimization | — | — | **✓** |

---

## Bilingual Benchmark Suites

All three suites use unified $28 \times 28$ `uint8` (`0..255`) white-foreground-on-black-background stroke normalization with deterministic, hash-disjoint train/validation/test splits verified by SHA-256 manifests.

| Suite | Classes ($C$) | Composition (100% Real Human Handwriting) | Normalization Protocol | Target Footprint |
|---|---:|---|---|---|
| **`MNIST-96` (Baseline)** | `10` | Official MNIST test set (`0`–`9`, 10,000 test images) | Standard MNIST $20 \times 20$ inner box centered in $28 \times 28$ | **96 B** (`42` code + `54` weights) · **`95.13%`** (`9,513 / 10,000`) |
| **`Bilingual-Digits-25`** | `25` | `0–9` (MNIST) + 15 authentic Chinese-MNIST numerals (`零`, `一`, `二`, `三`, `四`, `五`, `六`, `七`, `八`, `九`, `十`, `百`, `千`, `万`, `亿`) | Aspect-preserving $20 \times 20$ inner box + center-of-mass centering in $28 \times 28$ | **Sub-512 B – Sub-1 KB** Pareto frontier (EN-10, ZH-15, Combined-25) |
| **`Bilingual-Chars-52`** | `52` | `A–Z` (upright `.T`-corrected EMNIST Letters) + 26 authentic public human-handwritten Chinese characters | Aspect-preserving $22 \times 22$ inner box centered in $28 \times 28$ | **Sub-1 KB** Pareto frontier (EN-26, ZH-26, Combined-52) |

> **Data Integrity Rule:** Raw datasets and `.npz` bundles live outside Git (ignored by `.gitignore`). Only reproducible builder scripts (`datasets/`) and compact SHA-256 JSON manifests are version-controlled.

---

## Installation

### Prerequisites

- Python `3.11+` (tested on `3.12` and `3.13`)
- Git `2.30+`
- Optional: CUDA-capable GPU or Google Colab runtime for discrete byte-dictionary search

### Setup

```bash
git clone https://github.com/occcat/jelly-bilingual-golf.git
cd jelly-bilingual-golf

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install numpy torch torchvision pytest pillow datasets huggingface_hub pyyaml

# Install the official Jelly SBCS interpreter
pip install "git+https://github.com/DennisMitchell/jellylanguage.git"
```

Verify the `jelly` interpreter is installed on your `PATH`:

```bash
command -v jelly && python -c "import jelly; print(jelly.__file__)"
```

---

## Quick Start

### 1. Run Fast Tier 1 Verification

```bash
pytest -q tests/test_search_core.py
```

### 2. Verify Bit-Exact Python vs. Jelly CLI Equivalence (Tier 2)

```bash
pytest -q tests/test_jelly_equivalence.py
```

This verifies exact SBCS byte lengths (including the literal `96`-byte `MNIST-96.jelly` baseline) and confirms bit-exact prediction parity between `jelly_engine/` and the official `jelly` CLI for $C=10$, $C=25$, and $C=52$.

### 3. Build Bilingual Handwriting Caches

Dataset builders write normalized `.npz` bundles and visual contact-sheet previews to an external cache directory (outside Git so the repository stays lean):

```bash
python datasets/build_digits25.py
python datasets/build_chars52.py
pytest -q tests/test_datasets.py
```

### 4. Inspect or Compile a Jelly Program

```python
from jelly_engine.compiler import compile_jelly, get_dictionary
from jelly_engine.features import extract_features
```

See [docs/architecture.md](docs/architecture.md) for full details on feature templates, valid SBCS byte indices `0..249`, and dictionary modes.

---

## Colab GPU Training Guide

Optimizing discrete byte assignments over $V = 250$ chaotic rows and tens of thousands of bilingual images benefits dramatically from A100 / L4 CUDA throughput.

### Optimizer Pipeline (`trainers/gpu_search_core.py`)

1. **Continuous Linear Teacher Screening (`< 0.5 s` on GPU):** Solves Ridge / L-BFGS / AdamW linear classification over extracted Jelly features $X \in \mathbb{R}^{N \times F}$ to measure each candidate Jelly feature extractor's accuracy ceiling before spending discrete search budget.
2. **Annealed Soft-Dictionary Relaxation:** Optimizes a differentiable probability matrix $P \in \Delta_V^F$ with Gumbel-Softmax / temperature annealing and projects onto discrete bytes (paired with greedy matching pursuit initialization).
3. **Vectorized Batched Coordinate Descent & Simulated Annealing:** Evaluates all $V \le 250$ candidate bytes for feature $f$ in a single batched GPU pass via incremental residual logits $Z_{\text{res}} = Z - x_f D[b_f]$, followed by multi-restart simulated annealing and pairwise swap polishing under both 1-byte and 2-byte (`D[b1] ± D[b2]`) budgets.

### Concurrency-2 Slot Orchestration (`trainers/colab_runner.py`)

To respect Colab's hard 2-session concurrency limit and conserve compute units:

- Every remote GPU job acquires an exclusive `fcntl` lock under `.colab_locks/slot_1.lock` or `.colab_locks/slot_2.lock` (e.g., Slot 1 for `Bilingual-Digits-25`, Slot 2 for `Bilingual-Chars-52`).
- Jobs stream structured results delimited by `===COLAB_JSON_BEGIN===` / `===COLAB_JSON_END===` and **always trigger `Disconnect and delete runtime`** on exit.
- Full operational runbook: `docs/colab_protocol.md` *(added by the Colab runner workstream)*.

---

## Tiered Testing

`jelly-bilingual-golf` enforces a **cost-aware tiered testing architecture** so fast checks run in seconds while expensive dataset and GPU benchmarks only run when explicitly requested.

| Tier | Scope | Latency | Cost | Local Command |
|---|---|---:|---|---|
| **Tier 1 (`tier1-fast`)** | Unit tests, synthetic optimizer checks, `.gitignore` & YAML hygiene | `< 5 s` | CPU only | `pytest -q tests/test_search_core.py` |
| **Tier 2 (`tier2-jelly-equivalence`)** | Bit-exact Python vs. official `jelly` CLI parity & SBCS byte budgets | `5–30 s` | CPU subprocesses | `pytest -q tests/test_jelly_equivalence.py` |
| **Tier 3 (`tier3-full`)** | Full `.npz` dataset verification, 10k MNIST & bilingual test evals | `1–15 min` | Local cache / GPU | `pytest -q tests/` |

### Manual-Only GitHub Actions CI

`.github/workflows/ci.yml` uses **only** `on: workflow_dispatch` (no automatic `push` or `pull_request` triggers). Run a specific tier manually from the GitHub Actions UI or via `gh`:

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
├── AGENTS.md                   # Concise governance & progressive-disclosure map
├── LICENSE                     # MIT License
├── README.md                   # Project overview, benchmarks, and quick start
├── .github/
│   └── workflows/
│       └── ci.yml              # Manual-only workflow_dispatch tiered CI pipeline
├── docs/
│   ├── architecture.md         # 3-stage Jelly paradigm, math, & GPU search design
│   ├── git-workflow.md         # Normative .worktree, branch, commit, & PR runbook
│   ├── testing-strategy.md     # Cost-aware Tier 1 / Tier 2 / Tier 3 test matrix
│   └── colab_protocol.md       # 2-slot Colab GPU orchestration guide (trainer workstream)
├── jelly_engine/               # MNIST-96 dissection, feature extractors, SBCS compiler
├── datasets/                   # Bilingual-Digits-25 & Bilingual-Chars-52 builders + manifests
├── trainers/                   # PyTorch GPU discrete dictionary optimizer & Colab runner
├── models/                     # Compiled sub-1KB .jelly SBCS programs & eval metrics
├── web_demo/                   # Interactive browser handwriting inference showcase
└── tests/                      # Tiered pytest suites (unit, equivalence, datasets)
```

---

## Contributing & Governance

All contributors and coding agents must follow the repository governance contract before opening pull requests:

- Read [AGENTS.md](AGENTS.md) first (do not modify `AGENTS.md` without explicit user permission).
- Follow [docs/git-workflow.md](docs/git-workflow.md): keep the root checkout cleanly on `main`, work inside `.worktree/<capability-slug>` on a unique English `$USER/<capability-slug>` branch, commit every small milestone using detailed multi-line English Conventional Commits describing only what changed and why, include all five required verification sections in the PR, and prune merged branches and worktrees cleanly after merging.
- Follow [docs/testing-strategy.md](docs/testing-strategy.md) to pick the lowest-cost test tier that fully verifies each change.

## License

Released under the [MIT License](LICENSE).
