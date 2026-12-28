# Wave 2 Google Colab GPU Protocol (`concurrency = 2`)

This runbook specifies how Wave 2 parallel trainers (`trainer-digits` and `trainer-chars`) share Google Colab GPUs safely via `trainers/colab_runner.py` and `trainers/gpu_search_core.py`.

## 1. Hard Concurrency-2 Slot Assignment

The Colab account has **2,546+ compute units** (Google AI Ultra / Colab Pro+) with a strict **maximum concurrency of 2 active Colab GPU runtimes**.

| Worker | Assigned Slot | Lock File | Benchmark Task | Classes ($C$) |
|---|---:|---|---|---:|
| `trainer-digits` | `--slot 1` | `/Users/huiliu/tmp/.colab_locks/slot_1.lock` | `Bilingual-Digits-25` (MNIST 0–9 + Chinese-MNIST 15) | 25 |
| `trainer-chars` | `--slot 2` | `/Users/huiliu/tmp/.colab_locks/slot_2.lock` | `Bilingual-Chars-52` (EMNIST A–Z + 26 ZH chars) | 52 |

### Concurrency & Browser Safety Invariants

1. **OS-level `fcntl.flock` mutual exclusion**: `trainers/colab_runner.py` rejects any slot outside `{1, 2}` and acquires an exclusive non-blocking lock on `/Users/huiliu/tmp/.colab_locks/slot_{slot}.lock` for the full job duration (exit code `2` on contention unless `--lock-timeout <sec>` is set).
2. **Serialized short `ego-browser` RPCs**: Every short browser interaction (`open tab`, `select GPU`, `upload`, `poll`, `teardown`) acquires `/Users/huiliu/tmp/.colab_locks/browser_rpc.lock` briefly (1–10 s), allowing Slot 1 and Slot 2 GPU kernels to crunch concurrently inside the single dedicated TaskSpace `"colab-gpu-cluster"` without tab collisions or RPC races.
3. **Never touch user TaskSpaces or `p1`**: The runner strictly filters `ownership !== "user"` and opens every slot tab via `task.newPage()` (`about:blank`) before navigating to `https://colab.research.google.com/notebooks/empty.ipynb` (avoiding both the New Tab extension CDP trap and Google Drive clutter).
4. **Per-slot teardown guarantee**: A signal-safe `finally` block (catching exceptions, timeouts, `SIGINT`, and `SIGTERM`) calls `window.colab.global.notebook.kernel.unassignCurrentVm({ skipConfirm: true })` with a bilingual UI menu fallback (`代码执行程序 -> 断开连接并删除运行时 -> 是` / `Runtime -> Disconnect and delete runtime -> Yes`) on **ONLY that slot's tab**, closes that tab, and calls `task.finish({ keep: [] })` only when no other slot lock or Colab tab remains active.

## 2. Verified Wave 1 Live Hardware Baseline

Verified via end-to-end live smoke test (`trainers/colab_runner.py --slot 1 --gpu auto`):

- **Account**: Colab Pro+ / Google AI Ultra (`2,546.89` compute units verified).
- **Available accelerators**: `H100 GPU`, `G4 GPU`, `A100 GPU`, `L4 GPU`, `T4 GPU`.
- **Auto GPU preference (`--gpu auto`)**: Requests `A100 GPU` first; uses rank-aware fallback (`A100` -> `L4` -> `T4`). If `A100` falls back immediately to `NVIDIA L4`, the runner keeps the `L4` without wasting an extra reconnect cycle.
- **Verified live GPU execution**:
  - Device: **NVIDIA L4** (`22.03 GB` VRAM, `58` SMs, PyTorch `2.14.1+cu130`, CUDA `13.0`)
  - Throughput: `13.20` FP32 TFLOPS / `73.12` FP16 TFLOPS
  - Payload upload: native `/content/` upload + exact byte-size & checksum verification
  - Post-teardown audit: `active_sessions: 0`

> **Tip for faster startup during peak hours**: If `A100` consistently takes ~70 s before falling back to `L4`, pass `--gpu L4` directly to connect in ~35–40 s. Use `--gpu A100` (or `--gpu auto`) when targeting A100 capacity.

## 3. Running Wave 2 Jobs on Slot 1 and Slot 2

### Slot 1 (`trainer-digits`)

```bash
/Users/huiliu/tmp/jelly-venv/bin/python trainers/colab_runner.py \
  --slot 1 \
  --gpu auto \
  --script /tmp/run_digits25_search.py \
  --upload /Users/huiliu/tmp/jelly-bilingual-cache/bilingual_digits25.npz \
  --upload trainers/gpu_search_core.py \
  --upload jelly_engine/features.py \
  --out /tmp/digits25_pareto.json \
  --log-out /tmp/digits25_colab.log \
  --timeout 1800
```

### Slot 2 (`trainer-chars`)

```bash
/Users/huiliu/tmp/jelly-venv/bin/python trainers/colab_runner.py \
  --slot 2 \
  --gpu auto \
  --script /tmp/run_chars52_search.py \
  --upload /Users/huiliu/tmp/jelly-bilingual-cache/bilingual_chars52.npz \
  --upload trainers/gpu_search_core.py \
  --upload jelly_engine/features.py \
  --out /tmp/chars52_pareto.json \
  --log-out /tmp/chars52_colab.log \
  --timeout 1800
```

All `--upload` files are placed directly under `/content/<basename>` and verified to match exact local byte size before `--script` starts.

## 4. Required Remote Script Output Contract

Your Colab script MUST print one valid JSON object delimited by exact sentinel lines:

```python
import json, sys
sys.path.insert(0, "/content")

import numpy as np
from gpu_search_core import (
    SearchConfig,
    build_trig_dictionary,
    pair_mode_to_budget,
    score_feature_candidates,
    search_jelly_weights,
)

# ... load /content/bilingual_digits25.npz, extract Jelly features, run search ...

payload = {
    "task": "bilingual_digits25",
    "pareto_models": pareto_results,
}
print("===COLAB_JSON_BEGIN===")
print(json.dumps(payload))
print("===COLAB_JSON_END===")
```

`colab_runner.py` reads the **full untruncated** Jupyter cell outputs via `cell.model.toJson()`, parses the **last** `===COLAB_JSON_BEGIN=== ... ===COLAB_JSON_END===` block, and atomically writes it to `--out`.

## 5. Recommended Cost-Aware Two-Stage Search Recipe

To maximize accuracy per compute unit on $C = 25$ and $C = 52$:

1. **Stage 1 — Fast Feature Screening (< 30 s on L4/A100)**:
   - Compute features `X_train, X_val` for candidate `JellyTemplateConfig` variants (varying `K`, `div`, `channels="3ch"|"4ch"`, `elm_hidden`, `elm_mode`, `bias`).
   - Call `score_feature_candidates(candidates, y_train, y_val, num_classes=C, device="cuda")` to rank continuous linear upper bounds (`fit_linear_teacher`, `< 0.5 s` each).
   - Keep only the top 2–3 feature extractors for discrete byte search.
2. **Stage 2 — Discrete Pareto Frontier Search**:
   - Use `jelly_engine.features.get_dictionary(C, weight_mode)` (or `build_trig_dictionary`) to build exact IEEE-754 float64 dictionary `D[250, C]`.
   - Sweep byte budgets along the Pareto frontier (`pair_mode="single"` for 1 byte/feature; `"signed"`, `"half"`, `"sum"` for 2 bytes/feature via `pair_mode_to_budget(pair_mode)`).
   - Run `search_jelly_weights(X_tr, y_tr, D, X_val=X_va, y_val=y_va, config=SearchConfig(...))`:
     - `num_restarts=6` (combines `matching_pursuit`, `soft_gumbel_teacher`, noisy matching pursuit + SA, and random + SA)
     - `cd_sweeps=18`, `cd_warmup_ce_sweeps=2`, `sa_temp_start=0.004`, `polish_pairs=64`, `polish_top_k=16`
   - Never leak test labels into search; select winners strictly on `val_eval_f64["accuracy"]`, then evaluate final compiled `.jelly` programs locally against the official `jelly` CLI on `X_test`.

## 6. Mandatory Post-Run Session Audit

After Wave 2 jobs finish (or after recovering from an interrupted run), verify **zero** Colab runtimes remain allocated:

```bash
/Users/huiliu/tmp/jelly-venv/bin/python trainers/colab_runner.py --check-sessions
```

Expected output:

```json
{
  "active_sessions": 0,
  "compute_units": 2546.89,
  "raw_matches": {
    "sessions": "您有 0 个有效会话",
    "units": "可用：2546.89个计算单元"
  }
}
```
