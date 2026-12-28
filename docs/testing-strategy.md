# Cost-Aware Tiered Testing Strategy

This specification defines the tiered verification architecture referenced in [AGENTS.md](../AGENTS.md). Because `jelly-bilingual-golf` spans lightweight Python compilers, external Jelly SBCS interpreter execution, multi-tens-of-thousands-sample bilingual handwriting datasets, and paid Google Colab GPU compute units, tests are strictly partitioned by **execution latency** and **compute/resource cost**.

## 1. Tier Summary Matrix

| Tier | CI Input | Target Latency | Compute & I/O Cost | External Dependencies | When to Run |
|---|---|---:|---|---|---|
| **Tier 1 — Fast** | `tier1-fast` | `< 5 s` | Negligible (CPU, < 100 MB RAM) | None (pure Python / synthetic tensors / metadata) | Every milestone commit and quick local iteration |
| **Tier 2 — Jelly Equivalence** | `tier2-jelly-equivalence` | `5–30 s` | Low (CPU subprocesses) | Installed `jellylanguage` CLI | Before pushing PRs touching `jelly_engine/` or `models/` |
| **Tier 3 — Full Evaluation** | `tier3-full` | `1–15 min` | Moderate to High (full `.npz` datasets / Colab GPU units) | Local dataset cache and/or Colab GPU runtime | Explicit release checkpoints, model validation, or manual CI dispatch |

## 2. Tier Definitions & Scope

### Tier 1: Fast Unit, Schema, and Hygiene Checks (`tier1-fast`)

**Goal:** Catch syntax errors, API regressions, YAML/JSON schema issues, optimizer logic bugs, and repository hygiene violations in seconds without downloading datasets or spawning GPUs.

**Scope:**
- Repository hygiene checks: `.gitignore` rules (`.worktree`, ML artifacts, lockfiles), manual-only CI trigger validation (`.github/workflows/ci.yml` contains only `workflow_dispatch`), and YAML syntax validation.
- Pure-Python compiler unit tests: SBCS codepage bounds (`0..249` string-literal safety), feature-shape invariants, and deterministic dictionary generation (`get_dictionary`).
- Synthetic optimizer unit tests (`tests/test_search_core.py`): verifying continuous linear upper-bound solvers, soft-dictionary annealing, and discrete coordinate descent improve objective values on tiny synthetic CPU tensors.
- Manifest schema validation (`datasets/*_manifest.json`) when full `.npz` caches are absent.

**Typical local command:**

```bash
pytest -q -m "not slow and not equivalence and not gpu" tests/
```

*(When markers are not yet attached to a newly added file, run the targeted Tier 1 test files directly, e.g., `pytest -q tests/test_search_core.py`.)*

### Tier 2: Bit-Exact Python vs. Jelly SBCS Equivalence (`tier2-jelly-equivalence`)

**Goal:** Prove that the vectorized Python/PyTorch simulator matches the official `jelly` SBCS interpreter **bit-for-bit** on exact $28 \times 28$ integer inputs and that compiled `.jelly` binaries satisfy strict on-disk byte budgets.

**Scope:**
- Running the official `jelly` CLI (`jelly fu <program.jelly> <input>`) against the Python simulator (`jelly_engine/`) on sampled $28 \times 28$ images across:
  - $C = 10$ (`MNIST-96.jelly` baseline, verifying exact `96`-byte SBCS file length),
  - $C = 25$ (`Bilingual-Digits-25` templates),
  - $C = 52$ (`Bilingual-Chars-52` templates).
- Floating-point boundary checks for IEEE-754 `float64` chaotic expressions (e.g., verifying $v^c$ stays finite without overflow for $v \in [0, 249], c \in [1, 52]$, where $249^{52} \approx 3.8 \times 10^{124} \ll 1.79 \times 10^{308}$).
- Exact UTF-8 <-> Jelly 256-byte SBCS round-trip encoding assertions.

**Typical local command:**

```bash
pytest -q tests/test_jelly_equivalence.py
```

### Tier 3: Full-Dataset & Colab GPU Evaluation (`tier3-full`)

**Goal:** Verify end-to-end generalization accuracy on authentic human handwriting test splits and validate GPU discrete search pipelines under real hardware constraints.

**Scope:**
- Dataset integrity suite (`tests/test_datasets.py`): verifying `.npz` tensor shapes, `uint8` ranges, white-on-black stroke polarity, class balance, zero train/val/test image-hash leakage, and SHA-256 manifest parity for `Bilingual-Digits-25` and `Bilingual-Chars-52`.
- Full test-split accuracy reproduction:
  - `MNIST-96.jelly`: exact `9,513 / 10,000` (`95.13%`) accuracy on the official MNIST test split.
  - Compiled `Bilingual-Digits-25` and `Bilingual-Chars-52` `.jelly` programs across EN-only, ZH-only, and combined bilingual splits.
- Colab GPU smoke tests and Pareto-frontier discrete optimization runs (strictly bounded by the 2-slot lock in `.colab_locks/` with mandatory runtime teardown after completion).

**Typical local command:**

```bash
pytest -q tests/
```

## 3. Cost & Execution Trade-Off Rules

1. **Escalate progressively:** Never run Tier 3 before Tier 1 and Tier 2 are green. Fixing a shape bug or SBCS delimiter collision in Tier 1/2 saves minutes of dataset I/O and Colab compute units.
2. **Keep large data out of Git and CI defaults:** Full `.npz` bundles reside in local cache directories outside Git; Tier 1 CI runs must degrade gracefully or skip dataset-cache-only checks when caches are not mounted.
3. **Protect GPU quota:** Colab runs consume paid compute units and are capped at **2 concurrent runtimes**. Never launch unbounded grid sweeps without first checking the continuous linear upper bound (`< 0.5 s` on GPU) to prune weak feature extractors.
4. **Manual-only CI:** `.github/workflows/ci.yml` exposes an explicit `tier` dropdown (`tier1-fast`, `tier2-jelly-equivalence`, `tier3-full`) under `workflow_dispatch`. Automatic triggers on every push/PR are intentionally prohibited to prevent redundant cloud runner consumption.

## 4. Reporting Tests in Pull Requests

Every PR description must map directly to this specification:
- **Test Plan:** State which tiers apply to the changed files and why higher tiers are included or intentionally omitted.
- **Test Execution Process:** Record the exact commands run (and hardware/runtime if Tier 3 was invoked).
- **Test Results:** Include concrete counts (tests passed/skipped, byte counts, accuracy numbers, runtime duration).
- **Test Conclusion:** Confirm whether all required tiers passed with zero regressions.
