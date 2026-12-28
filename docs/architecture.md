# Architecture: Ultra-Compact Bilingual Jelly Classifiers

This document explains the mathematical and engineering architecture of `jelly-bilingual-golf`: how raw $28 \times 28$ handwritten English and Chinese character images are classified inside **sub-1KB standalone Jelly SBCS programs**, and how discrete chaotic weight bytes are discovered on CUDA GPUs.

---

## 1. System Overview

```mermaid
flowchart TD
    subgraph DATA["1. Bilingual Dataset Pipeline (datasets/)"]
        D1["MNIST 0-9 + Chinese-MNIST 15 -> Bilingual-Digits-25"]
        D2["EMNIST A-Z upright + 26 Real ZH -> Bilingual-Chars-52"]
        D3["Unified 28x28 uint8 White-on-Black + SHA-256 Manifests"]
        D1 --> D3
        D2 --> D3
    end

    subgraph ENGINE["2. Jelly Compiler & Simulator (jelly_engine/)"]
        E1["Parameter-Free Spatial + Quadratic Feature Extractor"]
        E2["Deterministic Sinusoidal Projection -> F Features"]
        E3["Chaotic Weight Dictionary D in R^(250 x C)"]
        E4["256-Byte SBCS Codepage Byte Compiler"]
        E1 --> E2 --> E3 --> E4
    end

    subgraph TRAIN["3. GPU Discrete Search (trainers/)"]
        T1["Phase A: Continuous Linear Upper Bound (< 0.5 s)"]
        T2["Phase B: Annealed Soft-Dictionary + Matching Pursuit"]
        T3["Phase C: GPU Batched Coordinate Descent + Annealing"]
        T1 --> T2 --> T3
    end

    subgraph VERIFY["4. Bit-Exact Verification & Showcase"]
        V1["Compiled models/*.jelly (Exact Raw SBCS Byte Count)"]
        V2["Official jelly CLI vs Python Bit-Exact Equivalence"]
        V3["Interactive web_demo/ Bilingual Classifier"]
        V1 --> V2 --> V3
    end

    D3 --> E1
    E2 --> T1
    E3 --> T2
    T3 --> E4
    E4 --> V1
```

---

## 2. The Three-Stage Jelly Paradigm

Traditional neural networks allocate almost all of their storage to dense weight tensors (`FP32` / `FP16` / `INT8`) and rely on external runtimes (PyTorch, ONNX, TFLite). By contrast, code-golf classifiers written in [Jelly](https://github.com/DennisMitchell/jellylanguage) encode both **executable inference code** and **all learned parameters** into a single file using Jelly's 1-byte **SBCS (Single-Byte Character Set)** 256-symbol codepage.

The 96-byte `MNIST-96.jelly` baseline (`42` code bytes + `54` weight bytes, `95.13%` / `9,513 / 10,000` MNIST test accuracy) demonstrates the three-stage architecture that `jelly-bilingual-golf` generalizes to bilingual multi-class recognition:

```text
,Zµ+ƝZIḊ¹Zƭ)ŒċP€µ⁹×þ5÷11ÆSḋ€µ⁺µ“<54 SBCS weight bytes>‘*þ⁵ÆSḋFM’
|------------- 42 code bytes (3 stages) -------------| |-54B-|
```

### Stage 1: Parameter-Free Spatial & Quadratic Polynomial Pooling

**Goal:** Transform a raw $28 \times 28$ grayscale handwriting grid $I \in \{0,\dots,255\}^{28 \times 28}$ into a compact non-linear feature representation using **zero learned weights**.

- **Multi-axis spatial downsampling (`,Zµ+ƝZIḊ¹Zƭ)`):**
  - Duplicates the input orientation and its transpose (`,Z`) so both horizontal and vertical stroke structure are captured symmetrically.
  - Repeatedly applies adjacent pairwise summation (`+Ɲ`), matrix transposition (`Z`), and stride/decimation (`I`, `Ḋ`, alternating links via `ƭ`) to shrink spatial grids smoothly without storing any convolutional kernels.
- **Pairwise quadratic feature expansion (`ŒċP€`):**
  - Computes all unordered pairwise products $u_i \cdot u_j$ (`Œċ` combinations of length 2 followed by product `P€`) over pooled spatial cells.
  - Because handwriting discrimination depends heavily on stroke intersections, corners, closed loops, and radical co-occurrence (critical for distinguishing visually close Chinese characters such as `日`/`目`, `大`/`天`, or `千`/`十`), quadratic products inject strong non-linearity for just **3 bytes of Jelly code**.

### Stage 2: Deterministic Sinusoidal Projection

**Goal:** Compress the high-dimensional quadratic feature vector into a fixed budget of $F$ compact, informative features (e.g., $F = 54$ in `MNIST-96.jelly`, scaling to $F \in [64, 250]$ for 25-class and 52-class bilingual tasks).

- **Fixed trigonometric mixing (`µ⁹×þ5÷11ÆSḋ€µ⁺`):**
  - Constructs a deterministic, pseudo-orthogonal projection basis using simple rational-frequency sine tables (`×þ<K>÷<M>ÆS`) and projects pooled blocks via dot products (`ḋ€`).
  - Applying the link twice (`⁺`) composes two ultra-compact deterministic non-linear pooling/projection passes, yielding a dense feature matrix $X \in \mathbb{R}^{N \times F}$ with zero stored projection parameters.
- **Architectural search trade-off:**
  - Because Stage 1 and Stage 2 are completely parameter-free, candidate Jelly feature pipelines (varying downsample depth, frequency divisors, quadratic pooling scope, or multi-pass structure) can be evaluated in `< 0.5 s` on GPU by solving a continuous Ridge / cross-entropy linear probe on $(X_{\text{train}}, y_{\text{train}})$.

### Stage 3: 1-Byte Chaotic Trigonometric Weight Dictionary ($\sin(w^c)$)

**Goal:** Encode a full $F \times C$ linear classifier weight matrix $W \in \mathbb{R}^{F \times C}$ into just **$F$ bytes** (1 byte per feature, independent of class count $C$!).

- **Chaotic dictionary expansion (`“<bytes>‘*þ<C>ÆS`):**
  - Jelly's codepage-index string literal `“...‘` converts each character directly into its integer codepage index $w_f \in \{0,\dots,249\}$.
  - Taking outer powers `*þ<C>` over $c \in \{1,\dots,C\}$ and applying sine (`ÆS`) maps every single byte $w_f$ into a deterministic $C$-dimensional chaotic vector:
    $$D_{w, c} = \sin\!\left(w^c\right), \quad w \in \{0, \dots, 249\},\; c \in \{1, \dots, C\}.$$
  - Because integer exponentiation $w^c$ grows rapidly, reducing modulo $2\pi$ inside $\sin(\cdot)$ acts like a deterministic cryptographic PRNG: the 250 rows of $D \in \mathbb{R}^{250 \times C}$ behave as nearly isotropic, low-coherence random directions in $\mathbb{R}^C$!
- **Readout & Argmax (`ḋFM’`):**
  - Logits are computed as a single dot product between the $F$-dimensional feature vector $x$ and the selected dictionary rows:
    $$Z_c(x) = \sum_{f=1}^{F} x_f \, D_{w_f, c}, \quad \hat{y}(x) = \arg\max_{c \in \{1,\dots,C\}} Z_c(x).$$
  - `ḋ` computes class dot products, `FM` finds the maximal-index class, and `’` converts Jelly's 1-indexed result to a 0-indexed class label (`0..C-1`).

---

## 3. Scaling to Bilingual Multi-Class Classification ($C = 25$ and $C = 52$)

Scaling from 10-class MNIST to 25-class `Bilingual-Digits-25` and 52-class `Bilingual-Chars-52` introduces three engineering constraints that `jelly_engine/` explicitly handles:

### 3.1 SBCS String-Literal Byte Vocabulary ($V = 250$)

Jelly's 256-byte SBCS codepage reserves indices `250..255` for string delimiters (`“`, `‘`, `”`, `’`, `«`, `»`). Including any byte in `250..255` inside a `“...‘` literal terminates or alters parsing prematurely. Therefore, the compiler strictly restricts learned weight indices to the **250 safe codepage bytes `0..249`**, verifying exact round-trip SBCS byte count on disk.

### 3.2 IEEE-754 `float64` Precision & Overflow Safety

Python (and thus the official `jelly` interpreter) evaluates `math.sin(w ** c)` by first computing exact arbitrary-precision Python integers `w ** c`, then casting to IEEE-754 `float64` for `math.sin`.
- At $w_{\max} = 249$ and $C = 52$:
  $$249^{52} \approx 3.80 \times 10^{124} \ll 1.797 \times 10^{308} = \text{DBL\_MAX}.$$
- No `OverflowError` occurs anywhere across $C \in \{10, 25, 52\}$.
- However, because `float64` has 53 bits of significand precision, exact bit-parity between PyTorch/NumPy and `jelly` requires precomputing $D \in \mathbb{R}^{250 \times C}$ in Python `float64` using exact `math.sin(int(w) ** int(c))` before transferring $D$ to GPU tensors for optimization!

### 3.3 Alternative Dictionary Modes & Byte-vs-Accuracy Pareto Frontier

When $C$ increases from 10 to 52, the probability that a single random dictionary row aligns tightly with a target 52-D weight vector decreases geometrically. `jelly_engine/` and `trainers/gpu_search_core.py` support multiple ultra-compact templates to trace the byte-vs-accuracy Pareto frontier:

| Weight Mode | Jelly Expression | Bytes / Feature | Effective Codebook Size | Use Case |
|---|---|---:|---:|---|
| **1-Byte Power Chaotic** | `*þ<C>ÆS` ($D_{w,c} = \sin(w^c)$) | `1 B` | $250$ | Ultra-minimal sub-256B / baseline models |
| **1-Byte Linear Frequency** | `×þ<C>ÆS` ($D_{w,c} = \sin(w \cdot c)$) | `1 B` | $250$ | Alternative phase structure without large-exponent cancellation |
| **2-Byte Signed Pair** | $D[w_1] - D[w_2]$ or $D[w_1] + \alpha D[w_2]$ | `2 B` | $250^2 = 62{,}500$ | High-accuracy `Bilingual-Digits-25` & `Bilingual-Chars-52` under 1 KB |

Increasing from 1 byte to 2 signed bytes per feature expands the effective per-feature dictionary from $250$ to $62{,}500$ directions while remaining comfortably under 1 KB total file size!

---

## 4. Bilingual Dataset Alignment (`datasets/`)

Combining English and Chinese handwriting inside a parameter-free spatial feature pipeline requires strict geometric parity so the classifier distinguishes **character identity** rather than dataset preprocessing artifacts:

1. **Unified Stroke Polarity:** Every sample across MNIST, EMNIST, Chinese-MNIST, and public Chinese handwriting corpora is normalized to $28 \times 28$ `uint8` (`0..255`) with **white foreground strokes on a pure black (`0`) background**.
2. **Aspect-Preserving Inner-Box Centering:** Bounding-box crops preserve stroke aspect ratio, scale into a consistent inner canvas ($20 \times 20$ for `Bilingual-Digits-25`, $22 \times 22$ for `Bilingual-Chars-52` to retain finer Chinese radical detail), and align by center-of-mass inside $28 \times 28$.
3. **Orientation Correction:** `torchvision` EMNIST Letters are transposed/mirrored by default; the builder applies `.T` transposition and generates visual contact sheets for human/agent inspection.
4. **Zero Leakage & Reproducibility:** Stratified train/val/test splits enforce zero perceptual/exact image-hash overlap across splits and record class labels, sample counts, and `.npz` SHA-256 digests in versioned `datasets/*_manifest.json` files.

---

## 5. Three-Phase GPU Discrete Optimization (`trainers/`)

Finding optimal discrete bytes $b = (b_1, \dots, b_F) \in \{0,\dots,249\}^F$ is a combinatorial optimization problem of size $250^F$. `trainers/gpu_search_core.py` solves it cleanly on CUDA GPUs (with CPU/MPS fallback for local Tier 1 unit tests):

1. **Phase A — Continuous Linear Teacher Upper Bound:**
   Solves continuous Ridge and L-BFGS / AdamW cross-entropy on $(X_{\text{train}}, y_{\text{train}})$ to obtain an exact upper-bound accuracy $A_{\text{cont}}$ and teacher weights $W^* \in \mathbb{R}^{F \times C}$. Weak feature extractors are pruned immediately in `< 0.5 s`.
2. **Phase B — Differentiable Soft-Dictionary Annealing & Matching Pursuit:**
   Optimizes soft row mixtures $P \in \Delta_V^F$ (via temperature-annealed Gumbel-Softmax / softmax relaxation with learnable logit scale $\tau$) minimizing cross-entropy on $Z = X (P D)$, plus greedy matching pursuit initialization against $W^*$, then projects to discrete byte indices $b^{(0)}$.
3. **Phase C — Vectorized GPU Batched Coordinate Descent & Simulated Annealing:**
   Maintains current logits $Z \in \mathbb{R}^{N \times C}$. For each feature $f$, subtracting its contribution yields incremental residual logits:
   $$Z_{\text{res}} = Z - x_{:, f} D[b_f, :].$$
   All $V = 250$ candidate replacements are evaluated in parallel in a single tiled GPU tensor pass:
   $$Z_{\text{cand}}[v] = Z_{\text{res}} + x_{:, f} D[v, :], \quad v \in \{0, \dots, 249\},$$
   directly optimizing **exact 0-1 classification accuracy** with margin/cross-entropy tie-breaking, wrapped in multi-restart simulated annealing and pairwise swap polishing to escape local minima.

---

## 6. Verification & Governance Contracts

- **Bit-Exact Equivalence (Tier 2):** Every compiled `.jelly` binary is executed through the real `jelly` interpreter CLI and checked for 100% prediction agreement with the Python simulator plus exact on-disk SBCS byte count.
- **Workflow & Testing Specifications:** See [docs/git-workflow.md](git-workflow.md) and [docs/testing-strategy.md](testing-strategy.md).
