#!/usr/bin/env python3
"""Colab GPU Slot-1 Pareto Trainer & Local Bit-Exact Compiler for Bilingual-Digits-25.

Orchestrates a zero-leakage two-stage GPU search on Google Colab (`--slot 1` ONLY)
using `trainers/colab_runner.py` and `trainers/gpu_search_core.py`, then compiles,
verifies bit-exact equivalence against the official `jelly` interpreter & CLI, and
exports three Pareto-optimal SBCS `.jelly` classifiers under `models/digits25/`:

  - `digits25_nano.jelly`    (~100–155 SBCS bytes, 1-byte/feature `pair_mode="single"`)
  - `digits25_compact.jelly` (~160–260 SBCS bytes, balanced accuracy-vs-bytes flagship)
  - `digits25_highacc.jelly` (~280–480 SBCS bytes, maximum 25-class accuracy)

Strict zero-test-leakage guarantee:
  - The Colab GPU search script ONLY loads `X_train, y_train, X_val, y_val` (and
    `is_en_val, is_zh_val`). It never accesses `X_test`, `y_test`, or `X_en_full_test`.
  - Test sets are evaluated exclusively locally AFTER the three tier winners have
    been selected strictly on raw float64 validation accuracy and compiled to SBCS.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import tempfile
import textwrap
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# Ensure repository root is importable when executed as a standalone script
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.colab_loader import load_dataset, load_manifest  # noqa: E402
from jelly_engine.compiler import (  # noqa: E402
    code_byte_length,
    compile_jelly,
    decode_sbcs,
    eval_jelly_inproc,
    evaluate_python,
    run_jelly_cli,
    total_byte_length,
)
from jelly_engine.features import (  # noqa: E402
    JellyTemplateConfig,
    extract_features,
    normalize_config,
)
from trainers.colab_runner import run_colab_job  # noqa: E402

# Hard concurrency slot ownership for trainer-digits (NEVER touch slot 2!)
COLAB_SLOT_DIGITS25 = 1
DEFAULT_DATASET_PATH = Path("/Users/huiliu/tmp/jelly-bilingual-cache/bilingual_digits25.npz")
DEFAULT_OUTPUT_DIR = REPO_ROOT / "models" / "digits25"

TIER_BYTE_BOUNDS: dict[str, tuple[int, int]] = {
    "nano": (100, 155),
    "compact": (160, 260),
    "highacc": (280, 480),
}

TIER_ORDER: tuple[str, ...] = ("nano", "compact", "highacc")


def estimate_template_bytes(cfg_dict: dict[str, Any]) -> tuple[int, int, int]:
    """Return exact `(code_bytes, weight_bytes, total_bytes)` for a config dict."""
    cfg = normalize_config(cfg_dict)
    c_bytes = code_byte_length(cfg)
    w_bytes = cfg.num_weight_bytes
    t_bytes = total_byte_length(cfg)
    assert c_bytes + w_bytes == t_bytes
    return c_bytes, w_bytes, t_bytes


def build_stage1_feature_grid() -> list[dict[str, Any]]:
    """Build a broad Stage-1 grid of C=25 Jelly feature-extractor architectures.

    Covers 3ch vs 4ch, spatial frequencies K=5..10, divisors div=9..12, feature
    truncations F, fixed zero-weight ReLU/skip ELM reservoirs, and scale-matched
    L1 bias across all three Pareto byte-budget tiers.
    """
    specs: list[dict[str, Any]] = []

    def _add(
        name: str,
        tier_hints: list[str],
        *,
        K: int,
        div: int,
        channels: str,
        F: int | None = None,
        elm_hidden: int = 0,
        elm_mode: str = "skip",
        bias: bool = False,
        pair_mode: str = "single",
        family: str = "spatial",
    ) -> None:
        cfg = JellyTemplateConfig(
            C=25,
            K=K,
            div=div,
            channels=channels,
            F=F,
            elm_hidden=elm_hidden,
            elm_mode=elm_mode,
            bias=bias,
            weight_mode="pow",
            pair_mode=pair_mode,
        )
        c_b, w_b, t_b = estimate_template_bytes(cfg.to_dict())
        specs.append(
            {
                "name": name,
                "family": family,
                "tier_hints": tier_hints,
                "config": cfg.to_dict(),
                "code_bytes_pow": c_b,
                "weight_bytes": w_b,
                "total_bytes_pow": t_b,
            }
        )

    # --- Nano candidates (100..155 total SBCS bytes, pair_mode="single") ---
    for div in (9, 10, 11, 12):
        _add(f"nano_3ch_K5_d{div}_F75", ["nano"], K=5, div=div, channels="3ch", F=75)
        _add(f"nano_3ch_K6_d{div}_F108", ["nano"], K=6, div=div, channels="3ch", F=108)
        _add(f"nano_4ch_K5_d{div}_F100", ["nano"], K=5, div=div, channels="4ch", F=100)
    _add("nano_3ch_K5_d10_F64", ["nano"], K=5, div=10, channels="3ch", F=64)
    _add("nano_4ch_K5_d9_F100_bias", ["nano"], K=5, div=9, channels="4ch", F=100, bias=True)
    _add("nano_4ch_K5_d10_F100_bias", ["nano"], K=5, div=10, channels="4ch", F=100, bias=True)
    _add("nano_4ch_K6_d9_F108", ["nano"], K=6, div=9, channels="4ch", F=108)
    _add("nano_4ch_K6_d10_F104", ["nano"], K=6, div=10, channels="4ch", F=104)
    _add("nano_4ch_K6_d11_F104", ["nano"], K=6, div=11, channels="4ch", F=104)
    _add("nano_4ch_K6_d10_F108", ["nano"], K=6, div=10, channels="4ch", F=108)
    _add("nano_3ch_K6_d10_F102_bias", ["nano"], K=6, div=10, channels="3ch", F=102, bias=True)
    _add(
        "nano_3ch_K6_d10_elm90_relu",
        ["nano"],
        K=6,
        div=10,
        channels="3ch",
        F=108,
        elm_hidden=90,
        elm_mode="relu",
        family="elm_relu",
    )
    _add(
        "nano_4ch_K5_d11_elm88_relu",
        ["nano"],
        K=5,
        div=11,
        channels="4ch",
        F=100,
        elm_hidden=88,
        elm_mode="relu",
        family="elm_relu",
    )
    _add(
        "nano_4ch_K6_d11_elm88_relu",
        ["nano"],
        K=6,
        div=11,
        channels="4ch",
        F=144,
        elm_hidden=88,
        elm_mode="relu",
        family="elm_relu",
    )

    # --- Compact candidates (160..260 total SBCS bytes) ---
    for div in (9, 10, 11, 12):
        _add(f"cmp_3ch_K7_d{div}_F147", ["compact"], K=7, div=div, channels="3ch", F=147)
        _add(f"cmp_4ch_K6_d{div}_F144", ["compact"], K=6, div=div, channels="4ch", F=144)
        _add(f"cmp_4ch_K7_d{div}_F196", ["compact"], K=7, div=div, channels="4ch", F=196)
    for div in (10, 11, 12):
        _add(f"cmp_3ch_K8_d{div}_F192", ["compact"], K=8, div=div, channels="3ch", F=192)
    _add("cmp_4ch_K6_d10_F144_bias", ["compact"], K=6, div=10, channels="4ch", F=144, bias=True)
    _add("cmp_4ch_K7_d10_F196_bias", ["compact"], K=7, div=10, channels="4ch", F=196, bias=True)
    _add("cmp_4ch_K7_d11_F196_bias", ["compact"], K=7, div=11, channels="4ch", F=196, bias=True)
    _add("cmp_4ch_K8_d10_F208", ["compact"], K=8, div=10, channels="4ch", F=208)
    _add("cmp_4ch_K8_d11_F208", ["compact"], K=8, div=11, channels="4ch", F=208)
    _add(
        "cmp_3ch_K5_d10_F75_pair",
        ["compact"],
        K=5,
        div=10,
        channels="3ch",
        F=None,
        pair_mode="signed",
        family="pair2b",
    )
    _add(
        "cmp_4ch_K5_d10_F100_pair",
        ["compact"],
        K=5,
        div=10,
        channels="4ch",
        F=None,
        pair_mode="signed",
        family="pair2b",
    )
    _add(
        "cmp_4ch_K5_d11_F100_pair",
        ["compact"],
        K=5,
        div=11,
        channels="4ch",
        F=None,
        pair_mode="signed",
        family="pair2b",
    )
    _add(
        "cmp_4ch_K6_d9_elm192_relu",
        ["compact"],
        K=6,
        div=9,
        channels="4ch",
        F=144,
        elm_hidden=192,
        elm_mode="relu",
        family="elm_relu",
    )
    _add(
        "cmp_4ch_K6_d10_elm192_relu",
        ["compact"],
        K=6,
        div=10,
        channels="4ch",
        F=144,
        elm_hidden=192,
        elm_mode="relu",
        family="elm_relu",
    )
    _add(
        "cmp_4ch_K6_d11_elm192_relu",
        ["compact"],
        K=6,
        div=11,
        channels="4ch",
        F=144,
        elm_hidden=192,
        elm_mode="relu",
        family="elm_relu",
    )
    _add(
        "cmp_4ch_K7_d11_elm192_relu",
        ["compact"],
        K=7,
        div=11,
        channels="4ch",
        F=196,
        elm_hidden=192,
        elm_mode="relu",
        family="elm_relu",
    )
    _add(
        "cmp_4ch_K5_d11_elm90_skip",
        ["compact"],
        K=5,
        div=11,
        channels="4ch",
        F=100,
        elm_hidden=90,
        elm_mode="skip",
        family="elm_skip",
    )
    _add(
        "cmp_3ch_K6_d10_elm88_skip",
        ["compact"],
        K=6,
        div=10,
        channels="3ch",
        F=108,
        elm_hidden=88,
        elm_mode="skip",
        family="elm_skip",
    )

    # --- High-Accuracy candidates (280..480 total SBCS bytes) ---
    for div in (10, 11, 12):
        _add(f"hi_4ch_K8_d{div}_F256", ["highacc"], K=8, div=div, channels="4ch", F=256)
        _add(f"hi_4ch_K9_d{div}_F324", ["highacc"], K=9, div=div, channels="4ch", F=324)
        _add(f"hi_4ch_K10_d{div}_F400", ["highacc"], K=10, div=div, channels="4ch", F=400)
    _add("hi_4ch_K10_d11_F400_bias", ["highacc"], K=10, div=11, channels="4ch", F=400, bias=True)
    for div in (10, 11):
        _add(
            f"hi_4ch_K6_d{div}_F144_pair",
            ["highacc"],
            K=6,
            div=div,
            channels="4ch",
            F=None,
            pair_mode="signed",
            family="pair2b",
        )
        _add(
            f"hi_4ch_K7_d{div}_F196_pair",
            ["highacc"],
            K=7,
            div=div,
            channels="4ch",
            F=None,
            pair_mode="signed",
            family="pair2b",
        )
        _add(
            f"hi_3ch_K8_d{div}_F192_pair",
            ["highacc"],
            K=8,
            div=div,
            channels="3ch",
            F=None,
            pair_mode="signed",
            family="pair2b",
        )
    _add(
        "hi_4ch_K7_d11_F196_bias_pair",
        ["highacc"],
        K=7,
        div=11,
        channels="4ch",
        F=None,
        bias=True,
        pair_mode="signed",
        family="pair2b",
    )
    _add(
        "hi_4ch_K6_d10_elm256_skip",
        ["highacc"],
        K=6,
        div=10,
        channels="4ch",
        F=144,
        elm_hidden=256,
        elm_mode="skip",
        family="elm_skip",
    )
    _add(
        "hi_4ch_K6_d11_elm256_skip",
        ["highacc"],
        K=6,
        div=11,
        channels="4ch",
        F=144,
        elm_hidden=256,
        elm_mode="skip",
        family="elm_skip",
    )
    _add(
        "hi_4ch_K6_d11_elm256_skip_bias",
        ["highacc"],
        K=6,
        div=11,
        channels="4ch",
        F=144,
        elm_hidden=256,
        elm_mode="skip",
        bias=True,
        family="elm_skip",
    )
    _add(
        "hi_4ch_K7_d11_elm210_skip",
        ["highacc"],
        K=7,
        div=11,
        channels="4ch",
        F=196,
        elm_hidden=210,
        elm_mode="skip",
        family="elm_skip",
    )
    _add(
        "hi_4ch_K8_d11_elm154_skip",
        ["highacc"],
        K=8,
        div=11,
        channels="4ch",
        F=256,
        elm_hidden=154,
        elm_mode="skip",
        family="elm_skip",
    )
    _add(
        "hi_4ch_K7_d11_elm256_relu",
        ["highacc"],
        K=7,
        div=11,
        channels="4ch",
        F=196,
        elm_hidden=256,
        elm_mode="relu",
        family="elm_relu",
    )
    _add(
        "hi_4ch_K6_d10_elm412_relu",
        ["highacc"],
        K=6,
        div=10,
        channels="4ch",
        F=144,
        elm_hidden=412,
        elm_mode="relu",
        family="elm_relu",
    )
    _add(
        "hi_4ch_K7_d9_elm412_relu",
        ["highacc"],
        K=7,
        div=9,
        channels="4ch",
        F=196,
        elm_hidden=412,
        elm_mode="relu",
        family="elm_relu",
    )
    _add(
        "hi_4ch_K7_d10_elm408_relu",
        ["highacc"],
        K=7,
        div=10,
        channels="4ch",
        F=196,
        elm_hidden=408,
        elm_mode="relu",
        family="elm_relu",
    )
    _add(
        "hi_4ch_K7_d11_elm408_relu",
        ["highacc"],
        K=7,
        div=11,
        channels="4ch",
        F=196,
        elm_hidden=408,
        elm_mode="relu",
        family="elm_relu",
    )
    _add(
        "hi_4ch_K8_d11_elm408_relu",
        ["highacc"],
        K=8,
        div=11,
        channels="4ch",
        F=256,
        elm_hidden=408,
        elm_mode="relu",
        family="elm_relu",
    )
    _add(
        "hi_4ch_K7_d11_elm200_relu_pair",
        ["highacc"],
        K=7,
        div=11,
        channels="4ch",
        F=196,
        elm_hidden=200,
        elm_mode="relu",
        pair_mode="signed",
        family="elm_pair2b",
    )

    # Sanity-verify every candidate fits inside its declared tier byte bounds
    for spec in specs:
        tier = spec["tier_hints"][0]
        lo, hi = TIER_BYTE_BOUNDS[tier]
        tb = spec["total_bytes_pow"]
        if not (lo <= tb <= hi):
            raise ValueError(
                f"Candidate {spec['name']} has total_bytes_pow={tb} outside tier {tier} bounds [{lo}, {hi}]"
            )
    return specs


def generate_colab_search_script(
    seed: int = 20260401,
    soft_time_budget_sec: int = 1500,
    stage1_grid: Sequence[dict[str, Any]] | None = None,
) -> str:
    """Build self-contained Colab GPU Python script for Stage 1 + Stage 2 Pareto search.

    Zero test leakage: only reads `X_train, y_train, X_val, y_val, is_en_val, is_zh_val`.
    """
    grid = list(stage1_grid) if stage1_grid is not None else build_stage1_feature_grid()
    grid_json = json.dumps(grid, ensure_ascii=False)
    bounds_json = json.dumps(TIER_BYTE_BOUNDS, ensure_ascii=False)

    script = textwrap.dedent(
        f'''\
        #!/usr/bin/env python3
        """Auto-generated Colab GPU Stage-1 + Stage-2 search for Bilingual-Digits-25.

        STRICT ZERO-TEST-LEAKAGE: Never accesses X_test, y_test, or X_en_full_test.
        """
        import gc
        import json
        import math
        import os
        import sys
        import time
        from typing import Sequence

        sys.path.insert(0, "/content")

        import numpy as np
        import torch

        from features import JellyTemplateConfig, extract_features, get_dictionary
        from gpu_search_core import (
            SearchConfig,
            discrete_coordinate_search,
            evaluate_discrete_float64,
            expand_features_for_budget,
            fit_linear_teacher,
            optimize_soft_dictionary,
            pair_mode_to_budget,
            pairwise_swap_polish,
            search_jelly_weights,
            select_device,
        )

        SEED = {int(seed)}
        SOFT_BUDGET_SEC = {int(soft_time_budget_sec)}
        TIER_BOUNDS = json.loads({bounds_json!r})
        STAGE1_GRID = json.loads({grid_json!r})
        T_START = time.monotonic()

        def elapsed() -> float:
            return time.monotonic() - T_START

        def log(msg: str) -> None:
            print(f"[digits25 +{{elapsed():.1f}}s] {{msg}}", flush=True)

        def jelly_int_len(n: int) -> int:
            if n in (10, 16, 256):
                return 1
            return len(str(n))

        def exact_byte_counts(cfg: JellyTemplateConfig) -> tuple[int, int, int]:
            """Exact mirror of jelly_engine.compiler.build_template_parts byte lengths."""
            prefix_len = (16 if cfg.channels == "3ch" else 20) + 4 + jelly_int_len(cfg.K) + 1 + jelly_int_len(cfg.div) + 6
            truncated = cfg.F is not None and cfg.F < cfg.full_base_feature_dim
            is_flat = False
            if cfg.elm_hidden > 0:
                prefix_len += (3 + jelly_int_len(cfg.base_feature_dim)) if truncated else 2
                prefix_len += 12 + jelly_int_len(cfg.elm_hidden) + (0 if cfg.elm_mode == "relu" else 2)
                is_flat = True
            elif cfg.bias or (cfg.pair_mode != "single" and truncated):
                prefix_len += (3 + jelly_int_len(cfg.base_feature_dim)) if truncated else 2
                is_flat = True
            if cfg.bias:
                prefix_len += 4
                is_flat = True
            if cfg.pair_mode != "single":
                prefix_len += 3 if is_flat else 4
            prefix_len += 2  # `µ“`
            c_len = jelly_int_len(cfg.C)
            dict_len = {{"pow": 4 + c_len, "mul": 4 + c_len, "mul_sq": 5 + c_len, "add_cb": 6 + c_len}}[cfg.weight_mode]
            suffix_len = 1 + dict_len + 4  # `‘<dict>ḋFM’`
            code_b = prefix_len + suffix_len
            weight_b = cfg.num_weight_bytes
            return code_b, weight_b, code_b + weight_b

        def row_l2_normalize(X: np.ndarray) -> np.ndarray:
            """Per-sample positive L2 scaling preserving argmax(x_i @ W) identically."""
            norms = np.linalg.norm(X, axis=1, keepdims=True)
            return np.ascontiguousarray(X / np.maximum(norms, 1e-12), dtype=np.float64)

        def eval_raw_val(
            X_tr_raw: np.ndarray,
            y_tr: np.ndarray,
            X_va_raw: np.ndarray,
            y_va: np.ndarray,
            is_en_va: np.ndarray,
            is_zh_va: np.ndarray,
            D: np.ndarray,
            weights_idx: list[int],
            pair_mode: str,
        ) -> dict:
            bpf, alpha = pair_mode_to_budget(pair_mode)
            tr_ev = evaluate_discrete_float64(X_tr_raw, y_tr, D, weights_idx, bytes_per_feature=bpf, pair_alpha=alpha)
            va_ev = evaluate_discrete_float64(X_va_raw, y_va, D, weights_idx, bytes_per_feature=bpf, pair_alpha=alpha)
            X_va_eff = expand_features_for_budget(X_va_raw, bytes_per_feature=bpf, pair_alpha=alpha)
            preds_va = np.argmax(X_va_eff @ D[np.asarray(weights_idx, dtype=np.int64)], axis=1)
            va_en = float(np.mean(preds_va[is_en_va] == y_va[is_en_va]))
            va_zh = float(np.mean(preds_va[is_zh_va] == y_va[is_zh_va]))
            return {{
                "train_acc": float(tr_ev["accuracy"]),
                "val_acc": float(va_ev["accuracy"]),
                "val_macro_acc": float(va_ev["macro_accuracy"]),
                "val_en_acc": va_en,
                "val_zh_acc": va_zh,
                "val_mean_margin": float(va_ev["mean_margin"]),
            }}

        def main() -> None:
            dev = select_device("auto")
            cuda_ok = torch.cuda.is_available()
            gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
            vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2) if cuda_ok else 0.0
            max_tile_mb = 768.0 if vram_gb >= 18.0 else (384.0 if vram_gb >= 12.0 else 128.0)
            log(f"Device={{dev}} gpu={{gpu_name}} vram={{vram_gb}}GB max_tile_mb={{max_tile_mb}} torch={{torch.__version__}} cuda={{torch.version.cuda}}")

            # STRICT ZERO TEST LEAKAGE: Load ONLY train and validation arrays!
            with np.load("/content/bilingual_digits25.npz", allow_pickle=False) as z:
                X_train_img = z["X_train"].copy()
                y_train = z["y_train"].astype(np.int64).copy()
                X_val_img = z["X_val"].copy()
                y_val = z["y_val"].astype(np.int64).copy()
                is_en_val = z["is_en_val"].astype(bool).copy()
                is_zh_val = z["is_zh_val"].astype(bool).copy()
            log(f"Loaded train={{X_train_img.shape}} val={{X_val_img.shape}} (test untouched)")

            # Feature cache keyed by feature-relevant config fields
            feat_cache: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {{}}

            def get_feats(cfg: JellyTemplateConfig):
                key = (cfg.K, cfg.div, cfg.channels, cfg.F, cfg.elm_hidden, cfg.elm_mode, cfg.bias)
                if key not in feat_cache:
                    x_tr = extract_features(X_train_img, cfg)
                    x_va = extract_features(X_val_img, cfg)
                    feat_cache[key] = (x_tr, x_va, row_l2_normalize(x_tr), row_l2_normalize(x_va))
                return feat_cache[key]

            # =====================================================================
            # STAGE 1A: Wide Continuous Linear Teacher Feature Screening
            # =====================================================================
            log(f"=== Stage 1A: Screening {{len(STAGE1_GRID)}} feature templates on GPU ===")
            # Group by feature key so shared base extractors are computed once and freed immediately
            grouped_specs: dict[tuple, list[dict]] = {{}}
            for spec in STAGE1_GRID:
                cfg = JellyTemplateConfig(**spec["config"])
                fkey = (cfg.K, cfg.div, cfg.channels, cfg.F, cfg.elm_hidden, cfg.elm_mode, cfg.bias)
                grouped_specs.setdefault(fkey, []).append(spec)

            stage1_rows = []
            for fkey, group in grouped_specs.items():
                cfg0 = JellyTemplateConfig(**group[0]["config"])
                x_tr_raw = extract_features(X_train_img, cfg0)
                x_va_raw = extract_features(X_val_img, cfg0)
                x_tr_n = row_l2_normalize(x_tr_raw)
                x_va_n = row_l2_normalize(x_va_raw)

                t_res = fit_linear_teacher(
                    X_train=x_tr_n,
                    y_train=y_train,
                    X_val=x_va_n,
                    y_val=y_val,
                    num_classes=25,
                    device=dev,
                    fit_bias=False,
                    ce_steps=60,
                )
                # Verify continuous teacher on RAW unnormalized X_val
                va_logits = x_va_raw @ t_res.W
                va_preds = np.argmax(va_logits, axis=1)
                va_acc_raw = float(np.mean(va_preds == y_val))
                va_en = float(np.mean(va_preds[is_en_val] == y_val[is_en_val]))
                va_zh = float(np.mean(va_preds[is_zh_val] == y_val[is_zh_val]))

                for spec in group:
                    cfg = JellyTemplateConfig(**spec["config"])
                    c_b, w_b, t_b = exact_byte_counts(cfg)
                    stage1_rows.append(
                        {{
                            "name": spec["name"],
                            "family": spec["family"],
                            "tier": spec["tier_hints"][0],
                            "config": cfg.to_dict(),
                            "effective_dim": cfg.effective_feature_dim,
                            "code_bytes": c_b,
                            "weight_bytes": w_b,
                            "total_bytes": t_b,
                            "teacher_train_acc": round(t_res.train_acc, 6),
                            "teacher_val_acc": round(va_acc_raw, 6),
                            "teacher_val_en": round(va_en, 6),
                            "teacher_val_zh": round(va_zh, 6),
                            "acc_per_100b": round(100.0 * va_acc_raw / max(t_b, 1), 5),
                        }}
                    )
                del x_tr_raw, x_va_raw, x_tr_n, x_va_n
            gc.collect()

            stage1_rows.sort(key=lambda r: (r["teacher_val_acc"], r["teacher_train_acc"]), reverse=True)
            for tier in ("nano", "compact", "highacc"):
                top_t = [r for r in stage1_rows if r["tier"] == tier][:4]
                summary = ", ".join(
                    f"{{r['name']}}({{r['total_bytes']}}B:{{r['teacher_val_acc']*100:.2f}}%)" for r in top_t
                )
                log(f"Stage 1A top {{tier}}: {{summary}}")

            # =====================================================================
            # STAGE 1B: Dictionary weight_mode & pair_mode Discrete Screening
            # =====================================================================
            log("=== Stage 1B: Empirical weight_mode & pair_mode discrete screening ===")
            probe_cfg = JellyTemplateConfig(C=25, K=5, div=11, channels="4ch", F=100, weight_mode="pow", pair_mode="single")
            p_tr_raw, p_va_raw, p_tr_n, p_va_n = get_feats(probe_cfg)

            # Stratified 10,000-sample subset (400/class) for rapid dictionary & pair-mode screening
            rng_s1b = np.random.default_rng(SEED + 55)
            sub_ids = []
            for cid in range(25):
                c_idx = np.where(y_train == cid)[0]
                pick = rng_s1b.choice(c_idx, size=min(400, len(c_idx)), replace=False)
                sub_ids.append(pick)
            s1b_idx = np.concatenate(sub_ids)
            p_tr_sub = p_tr_n[s1b_idx]
            y_tr_sub = y_train[s1b_idx]

            t_bench0 = time.monotonic()
            weight_mode_scores = []
            for wm in ("pow", "mul", "mul_sq", "add_cb"):
                D_wm = get_dictionary(25, wm)
                sr = search_jelly_weights(
                    p_tr_sub,
                    y_tr_sub,
                    D_wm,
                    X_val=p_va_n,
                    y_val=y_val,
                    config=SearchConfig(
                        bytes_per_feature=1,
                        num_restarts=1,
                        soft_steps=200,
                        cd_sweeps=8,
                        cd_warmup_ce_sweeps=2,
                        sa_temp_start=0.0,
                        polish_pairs=0,
                        max_tile_mb=max_tile_mb,
                        seed=SEED + 101,
                        device=str(dev),
                    ),
                )
                ev = eval_raw_val(p_tr_raw, y_train, p_va_raw, y_val, is_en_val, is_zh_val, D_wm, sr.weights_idx, "single")
                weight_mode_scores.append(
                    {{
                        "weight_mode": wm,
                        "val_acc": round(ev["val_acc"], 6),
                        "val_en_acc": round(ev["val_en_acc"], 6),
                        "val_zh_acc": round(ev["val_zh_acc"], 6),
                        "train_acc": round(ev["train_acc"], 6),
                        "elapsed_sec": sr.elapsed_sec,
                    }}
                )
            weight_mode_scores.sort(key=lambda r: (r["val_acc"], r["train_acc"]), reverse=True)
            best_wm = weight_mode_scores[0]["weight_mode"]
            second_wm = weight_mode_scores[1]["weight_mode"]
            # Estimate full-27k GPU sweep speed from Stage 1B (10k subset scaled x2.7)
            ms_per_feat_sweep = ((time.monotonic() - t_bench0) / 4.0) / (8.0 * 100.0) * 1000.0 * 2.7
            log(
                f"Stage 1B weight_mode ranking: "
                + ", ".join(f"{{r['weight_mode']}}={{r['val_acc']*100:.2f}}%" for r in weight_mode_scores)
                + f" | est_27k={{ms_per_feat_sweep:.2f}} ms/feat-sweep"
            )

            # Screen 2-byte pair modes ("signed" vs "half" vs "sum") using best_wm
            D_best_wm = get_dictionary(25, best_wm)
            pair_mode_scores = []
            for pm in ("signed", "half", "sum"):
                bpf, alpha = pair_mode_to_budget(pm)
                sr = search_jelly_weights(
                    p_tr_sub,
                    y_tr_sub,
                    D_best_wm,
                    X_val=p_va_n,
                    y_val=y_val,
                    config=SearchConfig(
                        bytes_per_feature=bpf,
                        pair_alpha=alpha,
                        num_restarts=1,
                        soft_steps=200,
                        cd_sweeps=8,
                        cd_warmup_ce_sweeps=2,
                        sa_temp_start=0.0,
                        polish_pairs=0,
                        max_tile_mb=max_tile_mb,
                        seed=SEED + 202,
                        device=str(dev),
                    ),
                )
                ev = eval_raw_val(p_tr_raw, y_train, p_va_raw, y_val, is_en_val, is_zh_val, D_best_wm, sr.weights_idx, pm)
                pair_mode_scores.append(
                    {{
                        "pair_mode": pm,
                        "weight_mode": best_wm,
                        "val_acc": round(ev["val_acc"], 6),
                        "val_en_acc": round(ev["val_en_acc"], 6),
                        "val_zh_acc": round(ev["val_zh_acc"], 6),
                        "train_acc": round(ev["train_acc"], 6),
                        "elapsed_sec": sr.elapsed_sec,
                    }}
                )
            pair_mode_scores.sort(key=lambda r: (r["val_acc"], r["train_acc"]), reverse=True)
            best_pair_mode = pair_mode_scores[0]["pair_mode"]
            log(
                "Stage 1B pair_mode ranking: "
                + ", ".join(f"{{r['pair_mode']}}={{r['val_acc']*100:.2f}}%" for r in pair_mode_scores)
            )

            # Determine GPU speed tier for adaptive Stage 2 budget
            fast_gpu = ("A100" in gpu_name.upper()) or ("H100" in gpu_name.upper()) or (ms_per_feat_sweep < 6.0)
            log(f"Adaptive compute mode: {{'FAST (A100/H100-class)' if fast_gpu else 'BALANCED (L4/T4-class)'}}")

            # =====================================================================
            # Helper: Select high-performing diverse Stage 2A finalists per tier
            # =====================================================================
            def pick_tier_finalists(tier: str, max_count: int) -> list[dict]:
                lo, hi = TIER_BOUNDS[tier]
                tier_rows = [r for r in stage1_rows if r["tier"] == tier]
                chosen: list[dict] = []
                seen_keys: set[tuple] = set()

                def _try_add(row: dict, wm: str, pm_override: str | None = None) -> bool:
                    cfg_d = dict(row["config"])
                    cfg_d["weight_mode"] = wm
                    if cfg_d["pair_mode"] != "single" and pm_override is not None:
                        cfg_d["pair_mode"] = pm_override
                    cfg_obj = JellyTemplateConfig(**cfg_d)
                    c_b, w_b, t_b = exact_byte_counts(cfg_obj)
                    if not (lo <= t_b <= hi):
                        cfg_d["weight_mode"] = "pow"
                        cfg_obj = JellyTemplateConfig(**cfg_d)
                        c_b, w_b, t_b = exact_byte_counts(cfg_obj)
                        if not (lo <= t_b <= hi):
                            return False
                    key = tuple(sorted(cfg_obj.to_dict().items()))
                    if key in seen_keys:
                        return False
                    seen_keys.add(key)
                    chosen.append(
                        {{
                            "name": f"{{row['name']}}_{{cfg_obj.weight_mode}}_{{cfg_obj.pair_mode}}",
                            "family": row["family"],
                            "tier": tier,
                            "config": cfg_obj.to_dict(),
                            "code_bytes": c_b,
                            "weight_bytes": w_b,
                            "total_bytes": t_b,
                            "teacher_val_acc": row["teacher_val_acc"],
                        }}
                    )
                    return True

                if tier == "nano":
                    # Prioritize highest-capacity spatial templates (146..155B) over weak small-H ELM
                    spatial_rows = [r for r in tier_rows if r["family"] == "spatial"]
                    # Prefer distinct (K, bias) combos with highest teacher_val_acc
                    seen_kb = set()
                    for r in spatial_rows:
                        kb = (r["config"]["K"], r["config"]["channels"], r["config"]["bias"])
                        if kb not in seen_kb and r["total_bytes"] >= 140:
                            if _try_add(r, best_wm):
                                seen_kb.add(kb)
                        if len(chosen) >= max_count:
                            break
                elif tier == "compact":
                    # Head-to-head across: best 2-byte signed pair (~250B), best large-F 1-byte spatial (~242B), best ~190B spatial
                    for pred in (
                        lambda r: r["family"] == "pair2b" and r["total_bytes"] >= 230,
                        lambda r: r["family"] == "spatial" and r["weight_bytes"] >= 190,
                        lambda r: r["family"] == "spatial" and r["weight_bytes"] < 190,
                        lambda r: r["family"] == "elm_relu",
                    ):
                        if len(chosen) >= max_count:
                            break
                        matches = [r for r in tier_rows if pred(r)]
                        if matches:
                            _try_add(matches[0], best_wm, best_pair_mode)
                else:
                    # High-Acc head-to-head across: best elm_skip (~464B), best large 2-byte pair (~442B), best elm_relu (~472B), best 2-byte ~338B
                    for pred in (
                        lambda r: r["family"] == "elm_skip" and r["weight_bytes"] >= 380,
                        lambda r: r["family"] == "pair2b" and r["weight_bytes"] >= 360,
                        lambda r: r["family"] == "elm_relu" and r["weight_bytes"] >= 380,
                        lambda r: r["family"] == "pair2b" and r["weight_bytes"] < 360,
                    ):
                        if len(chosen) >= max_count:
                            break
                        matches = [r for r in tier_rows if pred(r)]
                        if matches:
                            _try_add(matches[0], best_wm, best_pair_mode)

                for r in tier_rows:
                    if len(chosen) >= max_count:
                        break
                    _try_add(r, best_wm, best_pair_mode)
                return chosen[:max_count]

            finalists = {{
                "nano": pick_tier_finalists("nano", 4 if fast_gpu else 3),
                "compact": pick_tier_finalists("compact", 4 if fast_gpu else 3),
                "highacc": pick_tier_finalists("highacc", 4 if fast_gpu else 3),
            }}
            for tier, items in finalists.items():
                log(
                    f"Stage 2A {{tier}} finalists: "
                    + ", ".join(f"{{x['name']}}({{x['total_bytes']}}B,t={{x['teacher_val_acc']*100:.2f}}%)" for x in items)
                )

            # =====================================================================
            # STAGE 2A: Fast Stratified Discrete Tournament (10k train -> full 3.5k val)
            # =====================================================================
            log("=== Stage 2A: Discrete GPU Tournament (10k stratified train -> full raw val) ===")
            stage2a_results: dict[str, list[dict]] = {{"nano": [], "compact": [], "highacc": []}}
            tourn_restarts = 3 if fast_gpu else 2
            tourn_sweeps = 12 if fast_gpu else 10
            tourn_soft_steps = 350 if fast_gpu else 260

            for tier in ("nano", "compact", "highacc"):
                for idx_c, cand in enumerate(finalists[tier]):
                    cfg = JellyTemplateConfig(**cand["config"])
                    x_tr_raw, x_va_raw, x_tr_n, x_va_n = get_feats(cfg)
                    D_c = get_dictionary(25, cfg.weight_mode)
                    bpf, alpha = pair_mode_to_budget(cfg.pair_mode)

                    # Use full 27k on A100/H100, or stratified 10k subset (s1b_idx) on L4/T4 so Stage 2A stays brisk
                    x_tourn_tr = x_tr_n if fast_gpu else x_tr_n[s1b_idx]
                    y_tourn_tr = y_train if fast_gpu else y_tr_sub

                    sr = search_jelly_weights(
                        x_tourn_tr,
                        y_tourn_tr,
                        D_c,
                        X_val=x_va_n,
                        y_val=y_val,
                        config=SearchConfig(
                            bytes_per_feature=bpf,
                            pair_alpha=alpha,
                            num_restarts=tourn_restarts,
                            soft_steps=tourn_soft_steps,
                            soft_batch_size=2048,
                            soft_lr=0.15,
                            cd_sweeps=tourn_sweeps,
                            cd_warmup_ce_sweeps=2,
                            sa_temp_start=0.004,
                            sa_temp_end=0.0,
                            polish_pairs=0,
                            max_tile_mb=max_tile_mb,
                            seed=SEED + 1000 + idx_c * 37,
                            device=str(dev),
                        ),
                    )
                    ev = eval_raw_val(x_tr_raw, y_train, x_va_raw, y_val, is_en_val, is_zh_val, D_c, sr.weights_idx, cfg.pair_mode)
                    rec = {{
                        "name": cand["name"],
                        "family": cand["family"],
                        "tier": tier,
                        "config": cfg.to_dict(),
                        "code_bytes": cand["code_bytes"],
                        "weight_bytes": cand["weight_bytes"],
                        "total_bytes": cand["total_bytes"],
                        "teacher_val_acc": cand["teacher_val_acc"],
                        "weights_idx": sr.weights_idx,
                        "eval": ev,
                        "restart_history": sr.restart_history,
                        "elapsed_sec": sr.elapsed_sec,
                    }}
                    stage2a_results[tier].append(rec)
                    log(
                        f"  [2A {{tier}}] {{cand['name']}} ({{cand['total_bytes']}}B) -> "
                        f"val={{ev['val_acc']*100:.2f}}% (EN={{ev['val_en_acc']*100:.2f}}%, ZH={{ev['val_zh_acc']*100:.2f}}%) "
                        f"train={{ev['train_acc']*100:.2f}}% ({{sr.elapsed_sec:.1f}}s)"
                    )

                stage2a_results[tier].sort(
                    key=lambda r: (r["eval"]["val_acc"], r["eval"]["train_acc"], -r["total_bytes"]),
                    reverse=True,
                )

            # =====================================================================
            # STAGE 2B: Full-27k Deep Champion Optimization (Guaranteed Per-Tier Budget)
            # =====================================================================
            log("=== Stage 2B: Full-27k Deep Champion Optimization & Multi-Pass Polish ===")
            champions: dict[str, dict] = {{}}

            def refine_champion(
                cand_rec: dict,
                seed_offset: int,
                deep_restarts: int,
                deep_sweeps: int,
                tier_deadline: float,
            ) -> dict:
                cfg = JellyTemplateConfig(**cand_rec["config"])
                x_tr_raw, x_va_raw, x_tr_n, x_va_n = get_feats(cfg)
                D_c = get_dictionary(25, cfg.weight_mode)
                bpf, alpha = pair_mode_to_budget(cfg.pair_mode)
                x_tr_eff = expand_features_for_budget(x_tr_n, bytes_per_feature=bpf, pair_alpha=alpha)
                x_va_eff = expand_features_for_budget(x_va_n, bytes_per_feature=bpf, pair_alpha=alpha)
                F_raw = x_tr_n.shape[1]
                explicit_pairs = [(f, f + F_raw) for f in range(F_raw)] if bpf == 2 else None

                best_w = list(cand_rec["weights_idx"])
                best_ev = dict(cand_rec["eval"])
                history = list(cand_rec.get("restart_history", []))
                t_ref0 = time.monotonic()

                def _consider(tag: str, w_cand: Sequence[int]) -> None:
                    nonlocal best_w, best_ev
                    w_list = [int(v) for v in w_cand]
                    ev = eval_raw_val(x_tr_raw, y_train, x_va_raw, y_val, is_en_val, is_zh_val, D_c, w_list, cfg.pair_mode)
                    history.append({{"stage": tag, "val_acc": round(ev["val_acc"], 6), "train_acc": round(ev["train_acc"], 6)}})
                    if (ev["val_acc"] > best_ev["val_acc"] + 1e-9) or (
                        abs(ev["val_acc"] - best_ev["val_acc"]) <= 1e-9
                        and ev["train_acc"] > best_ev["train_acc"] + 1e-9
                    ):
                        best_w = w_list
                        best_ev = ev
                        log(
                            f"    * NEW BEST [{{cand_rec['tier']}}:{{tag}}] val={{ev['val_acc']*100:.2f}}% "
                            f"(EN={{ev['val_en_acc']*100:.2f}}%, ZH={{ev['val_zh_acc']*100:.2f}}%) train={{ev['train_acc']*100:.2f}}%"
                        )

                # Pass 0: Upgrade Stage 2A winner onto FULL 27k with greedy CD right away
                cd_up = discrete_coordinate_search(
                    x_tr_eff,
                    y_train,
                    D_c,
                    init_idx=best_w,
                    X_val=x_va_eff,
                    y_val=y_val,
                    device=dev,
                    max_sweeps=14,
                    warmup_ce_sweeps=0,
                    objective="acc_margin",
                    sa_temp_start=0.0,
                    max_tile_mb=max_tile_mb,
                    patience=3,
                    seed=SEED + seed_offset + 11,
                )
                _consider("full27k_upgrade_cd", cd_up.best_idx)

                # Pass 1: Full-27k multi-restart search_jelly_weights
                if deep_restarts > 0 and elapsed() < tier_deadline:
                    sr2 = search_jelly_weights(
                        x_tr_n,
                        y_train,
                        D_c,
                        X_val=x_va_n,
                        y_val=y_val,
                        config=SearchConfig(
                            bytes_per_feature=bpf,
                            pair_alpha=alpha,
                            num_restarts=deep_restarts,
                            soft_steps=550 if fast_gpu else 420,
                            soft_batch_size=2048,
                            soft_lr=0.14,
                            cd_sweeps=deep_sweeps,
                            cd_warmup_ce_sweeps=2,
                            sa_temp_start=0.0035,
                            sa_temp_end=0.0,
                            polish_pairs=64 if fast_gpu else 32,
                            polish_top_k=16,
                            max_tile_mb=max_tile_mb,
                            seed=SEED + seed_offset,
                            device=str(dev),
                        ),
                    )
                    _consider("deep_multirestart", sr2.weights_idx)

                # Pass 2: Straight-Through Gumbel-Softmax warm-start + deep CD on full 27k
                if elapsed() < tier_deadline:
                    teacher = fit_linear_teacher(x_tr_n, y_train, x_va_n, y_val, num_classes=25, device=dev, ce_steps=60)
                    soft_st = optimize_soft_dictionary(
                        x_tr_eff,
                        y_train,
                        D_c,
                        X_val=x_va_eff,
                        y_val=y_val,
                        teacher_W=teacher.W,
                        device=dev,
                        steps=650 if fast_gpu else 480,
                        batch_size=2048,
                        lr=0.12,
                        tau_start=1.8,
                        tau_end=0.05,
                        use_gumbel=True,
                        straight_through=True,
                        entropy_reg=1.5e-3,
                        seed=SEED + seed_offset + 77,
                    )
                    cd_st = discrete_coordinate_search(
                        x_tr_eff,
                        y_train,
                        D_c,
                        init_idx=soft_st.best_hard_idx,
                        X_val=x_va_eff,
                        y_val=y_val,
                        device=dev,
                        max_sweeps=deep_sweeps,
                        warmup_ce_sweeps=1,
                        objective="acc_margin",
                        sa_temp_start=0.002,
                        sa_temp_end=0.0,
                        max_tile_mb=max_tile_mb,
                        seed=SEED + seed_offset + 79,
                    )
                    _consider("st_gumbel_cd", cd_st.best_idx)

                # Pass 3: Pairwise swap polish + low-temp SA escape + final greedy cleanup
                if elapsed() < tier_deadline + 90:
                    pol = pairwise_swap_polish(
                        x_tr_eff,
                        y_train,
                        D_c,
                        init_idx=best_w,
                        X_val=x_va_eff,
                        y_val=y_val,
                        device=dev,
                        pairs=explicit_pairs,
                        max_pairs=96 if fast_gpu else 48,
                        top_k_per_feat=16,
                        max_tile_mb=max_tile_mb,
                        seed=SEED + seed_offset + 151,
                    )
                    _consider("pairwise_polish", pol.best_idx)

                    cd_sa = discrete_coordinate_search(
                        x_tr_eff,
                        y_train,
                        D_c,
                        init_idx=best_w,
                        X_val=x_va_eff,
                        y_val=y_val,
                        device=dev,
                        max_sweeps=12,
                        warmup_ce_sweeps=0,
                        objective="acc_margin",
                        sa_temp_start=0.0015,
                        sa_temp_end=0.0,
                        max_tile_mb=max_tile_mb,
                        patience=4,
                        seed=SEED + seed_offset + 173,
                    )
                    _consider("low_temp_sa_polish", cd_sa.best_idx)

                    cd_final = discrete_coordinate_search(
                        x_tr_eff,
                        y_train,
                        D_c,
                        init_idx=best_w,
                        X_val=x_va_eff,
                        y_val=y_val,
                        device=dev,
                        max_sweeps=10,
                        warmup_ce_sweeps=0,
                        objective="acc_margin",
                        sa_temp_start=0.0,
                        max_tile_mb=max_tile_mb,
                        patience=3,
                        seed=SEED + seed_offset + 199,
                    )
                    _consider("final_greedy_cleanup", cd_final.best_idx)

                out = dict(cand_rec)
                out["weights_idx"] = best_w
                out["eval"] = best_ev
                out["restart_history"] = history
                out["refinement_sec"] = round(time.monotonic() - t_ref0, 2)
                return out

            # Allocate proportional per-tier Stage 2B budgets so highacc is NEVER starved
            stage2b_start = elapsed()
            stage2b_total = max(450.0, SOFT_BUDGET_SEC - stage2b_start)
            tier_shares = {{"nano": 0.22, "compact": 0.33, "highacc": 0.45}}
            cum_deadline = stage2b_start

            for t_i, tier in enumerate(("nano", "compact", "highacc")):
                cum_deadline += stage2b_total * tier_shares[tier]
                top_list = stage2a_results[tier]
                # Refine top-2 on fast GPU (or if runner-up is within 0.6% val accuracy on L4)
                close_second = (
                    len(top_list) >= 2
                    and (top_list[0]["eval"]["val_acc"] - top_list[1]["eval"]["val_acc"]) <= 0.006
                )
                num_to_refine = 2 if (len(top_list) >= 2 and (fast_gpu or close_second)) else 1
                refined_cands = []
                for k_i in range(num_to_refine):
                    c_rec = top_list[k_i]
                    if fast_gpu:
                        d_restarts = 6 if k_i == 0 else 4
                        d_sweeps = 22
                    else:
                        d_restarts = (4 if c_rec["weight_bytes"] <= 220 else 3) if k_i == 0 else 2
                        d_sweeps = 18 if c_rec["weight_bytes"] <= 220 else 15
                    cand_deadline = cum_deadline if (k_i == num_to_refine - 1) else (elapsed() + (cum_deadline - elapsed()) * 0.65)
                    log(
                        f"Refining {{tier}} #{{k_i+1}} {{c_rec['name']}} ({{c_rec['total_bytes']}}B, "
                        f"2A val={{c_rec['eval']['val_acc']*100:.2f}}%, restarts={{d_restarts}}, sweeps={{d_sweeps}})..."
                    )
                    ref = refine_champion(
                        c_rec,
                        seed_offset=5000 + t_i * 500 + k_i * 211,
                        deep_restarts=d_restarts,
                        deep_sweeps=d_sweeps,
                        tier_deadline=cand_deadline,
                    )
                    refined_cands.append(ref)
                    gc.collect()
                    if cuda_ok:
                        torch.cuda.empty_cache()

                refined_cands.sort(
                    key=lambda r: (r["eval"]["val_acc"], r["eval"]["train_acc"], -r["total_bytes"]),
                    reverse=True,
                )
                champions[tier] = refined_cands[0]
                ch = champions[tier]
                log(
                    f">>> CHAMPION [{{tier}}]: {{ch['name']}} ({{ch['total_bytes']}}B = {{ch['code_bytes']}}+{{ch['weight_bytes']}}) "
                    f"val={{ch['eval']['val_acc']*100:.2f}}% (EN={{ch['eval']['val_en_acc']*100:.2f}}%, ZH={{ch['eval']['val_zh_acc']*100:.2f}}%) "
                    f"train={{ch['eval']['train_acc']*100:.2f}}%"
                )

            payload = {{
                "task": "bilingual_digits25",
                "seed": SEED,
                "device": {{
                    "torch_device": str(dev),
                    "gpu_name": gpu_name,
                    "vram_gb": vram_gb,
                    "torch_version": torch.__version__,
                    "cuda_version": torch.version.cuda,
                    "est_ms_per_feat_sweep": round(ms_per_feat_sweep, 3),
                }},
                "wall_time_sec": round(elapsed(), 2),
                "stage1_candidates_screened": len(stage1_rows),
                "stage1_top_per_tier": {{
                    tier: [r for r in stage1_rows if r["tier"] == tier][:6]
                    for tier in ("nano", "compact", "highacc")
                }},
                "stage1_weight_mode_screening": weight_mode_scores,
                "stage1_pair_mode_screening": pair_mode_scores,
                "stage2a_tournament_summary": {{
                    tier: [
                        {{
                            "name": r["name"],
                            "family": r["family"],
                            "total_bytes": r["total_bytes"],
                            "teacher_val_acc": r["teacher_val_acc"],
                            "val_acc": round(r["eval"]["val_acc"], 6),
                            "val_en_acc": round(r["eval"]["val_en_acc"], 6),
                            "val_zh_acc": round(r["eval"]["val_zh_acc"], 6),
                            "train_acc": round(r["eval"]["train_acc"], 6),
                            "elapsed_sec": r["elapsed_sec"],
                        }}
                        for r in stage2a_results[tier]
                    ]
                    for tier in ("nano", "compact", "highacc")
                }},
                "champions": champions,
            }}

            print("===COLAB_JSON_BEGIN===")
            print(json.dumps(payload, ensure_ascii=False))
            print("===COLAB_JSON_END===")

        if __name__ == "__main__":
            main()
        '''
    )
    return script


def _inproc_worker_chunk(args: tuple[str, np.ndarray]) -> list[int]:
    """Worker helper for parallel in-process Jelly interpreter verification."""
    utf8_code, imgs_chunk = args
    return [eval_jelly_inproc(utf8_code, imgs_chunk[i]) for i in range(len(imgs_chunk))]


def verify_inproc_parallel(
    utf8_code: str,
    images: np.ndarray,
    expected_preds: np.ndarray,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Verify bit-exact `eval_jelly_inproc` parity across all `images` in parallel."""
    n = len(images)
    workers = max_workers or min(8, max(1, os.cpu_count() or 1))
    t0 = time.monotonic()

    if workers == 1 or n <= 32:
        actual = [eval_jelly_inproc(utf8_code, images[i]) for i in range(n)]
    else:
        chunk_size = max(1, (n + workers * 2 - 1) // (workers * 2))
        chunks = [(utf8_code, images[i : i + chunk_size]) for i in range(0, n, chunk_size)]
        actual = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            for part in ex.map(_inproc_worker_chunk, chunks):
                actual.extend(part)

    actual_arr = np.asarray(actual, dtype=np.int64)
    matches = int(np.sum(actual_arr == expected_preds))
    mismatches = np.where(actual_arr != expected_preds)[0].tolist()
    if mismatches:
        first_i = mismatches[0]
        raise AssertionError(
            f"In-process Jelly parity failure: {len(mismatches)}/{n} mismatches "
            f"(first idx={first_i}: py={expected_preds[first_i]} vs jelly={actual_arr[first_i]})"
        )
    return {
        "inproc_samples_checked": n,
        "inproc_exact_matches": matches,
        "inproc_parity": float(matches / max(n, 1)),
        "inproc_elapsed_sec": round(time.monotonic() - t0, 2),
    }


def _select_cli_verification_indices(
    y_test: np.ndarray,
    logits_test: np.ndarray,
    per_class: int = 2,
    min_margin_k: int = 10,
) -> tuple[list[int], list[int]]:
    """Select stratified per-class samples (>=50) plus smallest-margin edge cases."""
    selected: list[int] = []
    seen: set[int] = set()
    for c in range(25):
        cls_ids = np.where(y_test == c)[0]
        for idx in cls_ids[:per_class]:
            ii = int(idx)
            if ii not in seen:
                seen.add(ii)
                selected.append(ii)

    sorted_logits = np.sort(logits_test, axis=1)
    margins = sorted_logits[:, -1] - sorted_logits[:, -2]
    hard_ids: list[int] = []
    for idx in np.argsort(margins):
        ii = int(idx)
        hard_ids.append(ii)
        if ii not in seen:
            seen.add(ii)
            selected.append(ii)
        if len(hard_ids) >= min_margin_k:
            break
    return selected, hard_ids


def _cli_worker_single(args: tuple[str, np.ndarray]) -> int:
    file_path, img = args
    return run_jelly_cli(b"", img, file_path=file_path)


def verify_cli_parallel(
    jelly_file: Path,
    images: np.ndarray,
    indices: Sequence[int],
    expected_preds: np.ndarray,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Verify real `jelly f <file>` CLI parity across selected indices."""
    workers = max_workers or min(8, max(1, os.cpu_count() or 1))
    t0 = time.monotonic()
    tasks = [(str(jelly_file), images[i]) for i in indices]
    if workers == 1 or len(tasks) <= 4:
        cli_preds = [_cli_worker_single(t) for t in tasks]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            cli_preds = list(ex.map(_cli_worker_single, tasks))

    mismatches = []
    for pos, idx in enumerate(indices):
        if int(cli_preds[pos]) != int(expected_preds[idx]):
            mismatches.append((idx, int(expected_preds[idx]), int(cli_preds[pos])))
    if mismatches:
        raise AssertionError(
            f"CLI parity failure on {jelly_file.name}: {len(mismatches)}/{len(indices)} mismatches; "
            f"first={mismatches[0]}"
        )
    return {
        "cli_samples_checked": len(indices),
        "cli_exact_matches": len(indices),
        "cli_parity": 1.0,
        "cli_elapsed_sec": round(time.monotonic() - t0, 2),
    }


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def compile_verify_and_export(
    colab_payload: dict[str, Any],
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    colab_meta: dict[str, Any] | None = None,
    inproc_full_test: bool = True,
    cli_per_class: int = 2,
    cli_min_margin_k: int = 10,
) -> dict[str, Any]:
    """Compile Colab Pareto champions, verify bit-exact parity, and export models/digits25/."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest("digits25")
    data = load_dataset("digits25", cache_dir=dataset_path.parent, verify_sha256=True)

    X_train, y_train = data["X_train"], data["y_train"].astype(np.int64)
    X_val, y_val = data["X_val"], data["y_val"].astype(np.int64)
    X_test, y_test = data["X_test"], data["y_test"].astype(np.int64)
    is_en_val, is_zh_val = data["is_en_val"].astype(bool), data["is_zh_val"].astype(bool)
    is_en_test, is_zh_test = data["is_en_test"].astype(bool), data["is_zh_test"].astype(bool)
    X_en_full, y_en_full = data["X_en_full_test"], data["y_en_full_test"].astype(np.int64)
    class_names = [str(c) for c in data["class_names"].tolist()]

    champions = colab_payload["champions"]
    models_meta: dict[str, Any] = {}
    cached_test_preds: dict[str, np.ndarray] = {}
    cached_test_logits: dict[str, np.ndarray] = {}
    cached_cfgs: dict[str, JellyTemplateConfig] = {}
    cached_jelly_files: dict[str, Path] = {}

    for tier in TIER_ORDER:
        champ = champions[tier]
        cfg = JellyTemplateConfig(**champ["config"])
        weights_idx = [int(v) for v in champ["weights_idx"]]

        # 1. Compile to exact raw SBCS bytes + UTF-8 source
        raw_sbcs, utf8_code = compile_jelly(weights_idx, cfg)
        code_b = code_byte_length(cfg)
        weight_b = cfg.num_weight_bytes
        total_b = len(raw_sbcs)
        assert total_b == total_byte_length(cfg) == code_b + weight_b
        assert decode_sbcs(raw_sbcs) == utf8_code

        lo, hi = TIER_BYTE_BOUNDS[tier]
        if not (lo <= total_b <= hi):
            raise ValueError(
                f"Tier {tier} compiled size {total_b}B is outside target bounds [{lo}, {hi}]"
            )

        stem = f"digits25_{tier}"
        jelly_path = output_dir / f"{stem}.jelly"
        utf8_path = output_dir / f"{stem}.utf8.jelly"
        jelly_path.write_bytes(raw_sbcs)
        utf8_path.write_text(utf8_code, encoding="utf-8")
        assert jelly_path.stat().st_size == total_b

        # 2. Evaluate all splits locally in exact IEEE-754 float64
        tr_preds, _ = evaluate_python(X_train, weights_idx, cfg)
        va_preds, _ = evaluate_python(X_val, weights_idx, cfg)
        te_preds, te_logits = evaluate_python(X_test, weights_idx, cfg)
        en10k_preds, _ = evaluate_python(X_en_full, weights_idx, cfg)

        train_acc = float(np.mean(tr_preds == y_train))
        val_acc = float(np.mean(va_preds == y_val))
        val_en_acc = float(np.mean(va_preds[is_en_val] == y_val[is_en_val]))
        val_zh_acc = float(np.mean(va_preds[is_zh_val] == y_val[is_zh_val]))
        test_acc = float(np.mean(te_preds == y_test))
        test_en_acc = float(np.mean(te_preds[is_en_test] == y_test[is_en_test]))
        test_zh_acc = float(np.mean(te_preds[is_zh_test] == y_test[is_zh_test]))
        en_full_acc = float(np.mean(en10k_preds == y_en_full))

        per_class_table = []
        for cid in range(25):
            mask = y_test == cid
            c_tot = int(np.sum(mask))
            c_ok = int(np.sum(te_preds[mask] == cid))
            per_class_table.append(
                {
                    "class_id": cid,
                    "label": class_names[cid],
                    "language": "en" if cid < 10 else "zh",
                    "correct": c_ok,
                    "total": c_tot,
                    "accuracy": round(c_ok / max(c_tot, 1), 6),
                }
            )
        test_macro_acc = float(np.mean([r["accuracy"] for r in per_class_table]))

        # 3. Bit-exact parity vs real Jelly interpreter (full 4,500 test set in-proc + >=60 CLI)
        print(
            f"[verify:{stem}] {total_b}B ({code_b}B code + {weight_b}B weights) | "
            f"val={val_acc*100:.2f}% test={test_acc*100:.2f}% "
            f"(EN={test_en_acc*100:.2f}%, ZH={test_zh_acc*100:.2f}%, MNIST10k={en_full_acc*100:.2f}%)",
            flush=True,
        )

        if inproc_full_test:
            inproc_info = verify_inproc_parallel(utf8_code, X_test, te_preds)
        else:
            inproc_info = verify_inproc_parallel(utf8_code, X_test[:250], te_preds[:250])

        cli_indices, hard_ids = _select_cli_verification_indices(
            y_test, te_logits, per_class=cli_per_class, min_margin_k=cli_min_margin_k
        )
        cli_info = verify_cli_parallel(jelly_path, X_test, cli_indices, te_preds)
        print(
            f"[verify:{stem}] inproc={inproc_info['inproc_exact_matches']}/{inproc_info['inproc_samples_checked']} "
            f"({inproc_info['inproc_elapsed_sec']}s) | "
            f"cli={cli_info['cli_exact_matches']}/{cli_info['cli_samples_checked']} ({cli_info['cli_elapsed_sec']}s) PASS",
            flush=True,
        )

        models_meta[tier] = {
            "tier": tier,
            "name": stem,
            "candidate_name": champ.get("name", stem),
            "family": champ.get("family", "spatial"),
            "jelly_file": jelly_path.name,
            "utf8_file": utf8_path.name,
            "template_config": cfg.to_dict(),
            "weights_idx": weights_idx,
            "code_bytes": code_b,
            "weight_bytes": weight_b,
            "total_bytes": total_b,
            "bytes_per_class": round(total_b / 25.0, 3),
            "utf8_code": utf8_code,
            "sbcs_sha256": _sha256_bytes(raw_sbcs),
            "teacher_val_acc": round(float(champ.get("teacher_val_acc", 0.0)), 6),
            "train_acc": round(train_acc, 6),
            "val_acc": round(val_acc, 6),
            "val_en_acc": round(val_en_acc, 6),
            "val_zh_acc": round(val_zh_acc, 6),
            "test_acc": round(test_acc, 6),
            "test_en_acc": round(test_en_acc, 6),
            "test_zh_acc": round(test_zh_acc, 6),
            "test_macro_acc": round(test_macro_acc, 6),
            "en_full_mnist10k_acc": round(en_full_acc, 6),
            "test_correct": int(np.sum(te_preds == y_test)),
            "test_total": int(len(y_test)),
            "per_class_acc": [r["accuracy"] for r in per_class_table],
            "per_class_test_accuracy": per_class_table,
            "cli_verified": True,
            "wall_time_s": champ.get("refinement_sec"),
            "verification": {
                **inproc_info,
                **cli_info,
                "cli_min_margin_samples_included": len(hard_ids),
                "cli_verified_test_indices": cli_indices,
            },
            "search_summary": {
                "refinement_sec": champ.get("refinement_sec"),
                "restart_history": champ.get("restart_history", []),
            },
        }
        cached_test_preds[tier] = te_preds
        cached_test_logits[tier] = te_logits
        cached_cfgs[tier] = cfg
        cached_jelly_files[tier] = jelly_path

    # 4. Build showcase_samples.json (1 real test sample per class 0..24 + CLI verify)
    showcase_samples = []
    for cid in range(25):
        cls_ids = np.where(y_test == cid)[0]
        # Prefer a clean sample predicted correctly by all 3 tiers (fallback: highacc+compact, else highacc, else first)
        chosen_idx = int(cls_ids[0])
        for cand_i in cls_ids:
            ii = int(cand_i)
            ok_all = all(int(cached_test_preds[t][ii]) == cid for t in TIER_ORDER)
            if ok_all:
                chosen_idx = ii
                break
        else:
            for cand_i in cls_ids:
                ii = int(cand_i)
                if int(cached_test_preds["highacc"][ii]) == cid and int(cached_test_preds["compact"][ii]) == cid:
                    chosen_idx = ii
                    break

        img = X_test[chosen_idx]
        preds_by_tier: dict[str, Any] = {}
        for tier in TIER_ORDER:
            cfg = cached_cfgs[tier]
            feats = extract_features(img, cfg)[0]
            logits = cached_test_logits[tier][chosen_idx]
            pred_c = int(cached_test_preds[tier][chosen_idx])
            cli_pred = run_jelly_cli(b"", img, file_path=cached_jelly_files[tier])
            assert cli_pred == pred_c, f"Showcase CLI mismatch class={cid} tier={tier}"
            preds_by_tier[tier] = {
                "predicted_class": pred_c,
                "predicted_label": class_names[pred_c],
                "correct": bool(pred_c == cid),
                "features": [round(float(x), 4) for x in feats.tolist()],
                "logits": [round(float(z), 6) for z in logits.tolist()],
                "cli_verified": True,
            }

        showcase_samples.append(
            {
                "class_id": cid,
                "label": class_names[cid],
                "language": "en" if cid < 10 else "zh",
                "test_index": chosen_idx,
                "pixels": img.tolist(),
                "predictions": preds_by_tier,
            }
        )

    showcase_payload = {
        "task": "bilingual_digits25",
        "num_classes": 25,
        "class_names": class_names,
        "num_samples": len(showcase_samples),
        "samples": showcase_samples,
    }
    showcase_path = output_dir / "showcase_samples.json"
    showcase_path.write_text(json.dumps(showcase_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    dev_info = colab_payload.get("device", {})
    gpu_actual_str = (colab_meta or {}).get("gpu_actual", dev_info.get("gpu_name", "unknown"))
    vram_gb_val = (colab_meta or {}).get("vram_gb", dev_info.get("vram_gb", 0.0))
    metrics_payload = {
        "task": "bilingual_digits25",
        "display_name": "Bilingual-Digits-25 (EN 0-9 + ZH 零-亿)",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": f"{gpu_actual_str} ({vram_gb_val} GB VRAM, Colab Slot 1)",
        "num_classes": 25,
        "en_classes": 10,
        "zh_classes": 15,
        "class_names": class_names,
        "dataset": {
            "name": manifest["dataset"],
            "version": manifest["version"],
            "npz_sha256": manifest["artifacts"]["npz_sha256"],
            "splits": {
                "train": int(len(y_train)),
                "val": int(len(y_val)),
                "test": int(len(y_test)),
                "test_en": int(np.sum(is_en_test)),
                "test_zh": int(np.sum(is_zh_test)),
                "en_full_mnist10k": int(len(y_en_full)),
            },
        },
        "colab_run": {
            "slot": COLAB_SLOT_DIGITS25,
            "gpu_requested": (colab_meta or {}).get("gpu_requested", "auto"),
            "gpu_actual": (colab_meta or {}).get("gpu_actual", dev_info.get("gpu_name", "unknown")),
            "vram_gb": (colab_meta or {}).get("vram_gb", dev_info.get("vram_gb", 0.0)),
            "torch_version": dev_info.get("torch_version"),
            "cuda_version": dev_info.get("cuda_version"),
            "search_wall_time_sec": colab_payload.get("wall_time_sec"),
            "runner_wall_time_sec": (colab_meta or {}).get("elapsed_sec"),
            "est_ms_per_feat_sweep": dev_info.get("est_ms_per_feat_sweep"),
            "stage1_candidates_screened": colab_payload.get("stage1_candidates_screened"),
            "stage1_top_per_tier": colab_payload.get("stage1_top_per_tier"),
            "stage1_weight_mode_screening": colab_payload.get("stage1_weight_mode_screening"),
            "stage1_pair_mode_screening": colab_payload.get("stage1_pair_mode_screening"),
            "stage2a_tournament_summary": colab_payload.get("stage2a_tournament_summary"),
        },
        "models": models_meta,
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[export] Wrote {metrics_path} and {showcase_path}", flush=True)
    return metrics_payload


def run_colab_digits25_training(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    gpu: str = "auto",
    timeout: float = 2400.0,
    soft_budget_sec: int = 1500,
    seed: int = 20260401,
    colab_out: Path = Path("/tmp/digits25_colab_result.json"),
    colab_log: Path = Path("/tmp/digits25_colab.log"),
    inproc_full_test: bool = True,
) -> dict[str, Any]:
    """Execute full Stage-1 + Stage-2 training on Colab Slot 1 and compile locally."""
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    script_src = generate_colab_search_script(seed=seed, soft_time_budget_sec=soft_budget_sec)
    fd, tmp_script = tempfile.mkstemp(prefix="run_digits25_colab_", suffix=".py", dir="/tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(script_src)

        job_res = run_colab_job(
            slot=COLAB_SLOT_DIGITS25,
            script_path=Path(tmp_script),
            gpu=gpu,
            uploads=[
                dataset_path,
                REPO_ROOT / "trainers" / "gpu_search_core.py",
                REPO_ROOT / "jelly_engine" / "features.py",
            ],
            out_path=colab_out,
            log_out_path=colab_log,
            job_timeout=timeout,
            poll_interval=6.0,
            verbose=True,
        )
    finally:
        if os.path.exists(tmp_script):
            os.unlink(tmp_script)

    colab_meta = {
        "slot": job_res.slot,
        "gpu_requested": job_res.gpu_requested,
        "gpu_actual": job_res.gpu_actual,
        "vram_gb": job_res.vram_gb,
        "elapsed_sec": job_res.elapsed_sec,
    }
    return compile_verify_and_export(
        colab_payload=job_res.data,
        dataset_path=dataset_path,
        output_dir=output_dir,
        colab_meta=colab_meta,
        inproc_full_test=inproc_full_test,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Colab Slot-1 GPU Pareto Trainer & Bit-Exact Compiler for Bilingual-Digits-25."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--run-colab",
        action="store_true",
        help="Run two-stage GPU search on Colab Slot 1, then compile and verify locally.",
    )
    mode.add_argument(
        "--compile-from-json",
        type=Path,
        default=None,
        help="Compile, verify, and export models/digits25/ from a saved Colab result JSON.",
    )
    mode.add_argument(
        "--emit-colab-script",
        type=Path,
        default=None,
        help="Write the generated Colab GPU script to a file (dry-run inspection) and exit.",
    )

    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--gpu", default="auto", choices=["auto", "A100", "L4", "T4", "H100"])
    parser.add_argument("--timeout", type=float, default=2400.0)
    parser.add_argument("--soft-budget-sec", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=20260401)
    parser.add_argument("--colab-out", type=Path, default=Path("/tmp/digits25_colab_result.json"))
    parser.add_argument("--colab-log", type=Path, default=Path("/tmp/digits25_colab.log"))
    parser.add_argument(
        "--fast-inproc-verify",
        action="store_true",
        help="Verify 250 test samples in-proc instead of full 4,500 (debugging only).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.emit_colab_script is not None:
        script_src = generate_colab_search_script(
            seed=args.seed, soft_time_budget_sec=args.soft_budget_sec
        )
        args.emit_colab_script.write_text(script_src, encoding="utf-8")
        print(f"Wrote Colab script ({len(script_src)} chars) to {args.emit_colab_script}")
        return 0

    if args.compile_from_json is not None:
        payload = json.loads(args.compile_from_json.read_text(encoding="utf-8"))
        metrics = compile_verify_and_export(
            colab_payload=payload,
            dataset_path=args.dataset_path,
            output_dir=args.output_dir,
            inproc_full_test=not args.fast_inproc_verify,
        )
    else:
        metrics = run_colab_digits25_training(
            dataset_path=args.dataset_path,
            output_dir=args.output_dir,
            gpu=args.gpu,
            timeout=args.timeout,
            soft_budget_sec=args.soft_budget_sec,
            seed=args.seed,
            colab_out=args.colab_out,
            colab_log=args.colab_log,
            inproc_full_test=not args.fast_inproc_verify,
        )

    summary = {
        tier: {
            "total_bytes": m["total_bytes"],
            "code_bytes": m["code_bytes"],
            "weight_bytes": m["weight_bytes"],
            "val_acc": m["val_acc"],
            "test_acc": m["test_acc"],
            "test_en_acc": m["test_en_acc"],
            "test_zh_acc": m["test_zh_acc"],
            "en_full_mnist10k_acc": m["en_full_mnist10k_acc"],
        }
        for tier, m in metrics["models"].items()
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
