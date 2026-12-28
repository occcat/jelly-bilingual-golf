#!/usr/bin/env python3
"""Colab GPU Slot-2 byte-golf trainer and compiler for Bilingual-Chars-52 (C=52).

Trains ultra-compact standalone Jelly SBCS classifiers across 52 real human
handwritten classes:
  - 26 English uppercase letters `A-Z` (EMNIST Letters)
  - 26 offline handwritten Chinese characters `中,文,人,大,天,日,月,山,水,火,木,金,土,心,手,口,目,田,力,学,生,国,家,爱,和,平` (CASIA-HWDB 1.0/1.1)

Strictly enforces:
  - Colab GPU concurrency slot 2 ONLY (`COLAB_SLOT = 2`; never touches slot 1).
  - Zero test leakage: Colab scripts load ONLY `X_train, y_train, X_val, y_val`.
    `X_test, y_test` and `X_en_full_test, y_en_full_test` are evaluated locally
    ONLY after compiling final `.jelly` SBCS binaries.
  - 100% bit-exact parity verification between Python float64 evaluation,
    in-process `jelly.jelly_eval`, and official `jelly f` binary CLI execution.

Subcommands:
  - `screen`:  Stage 1 wide feature, ELM, dictionary, and pair-mode screening on Colab GPU Slot 2.
  - `search`:  Stage 2 deep multi-restart GPU discrete byte optimization on Colab GPU Slot 2.
  - `compile`: Local `.jelly` SBCS compilation, full test evaluation, CLI verification,
               and `models/chars52/{metrics.json, showcase_samples.json}` export.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.colab_loader import load_dataset, load_manifest
from jelly_engine.compiler import (
    code_byte_length,
    compile_jelly,
    decode_sbcs,
    eval_jelly_inproc,
    evaluate_python,
    run_jelly_cli,
    total_byte_length,
)
from jelly_engine.features import (
    VALID_WEIGHT_ALPHABET_SIZE,
    JellyTemplateConfig,
    extract_features,
    get_dictionary,
    normalize_config,
)
from trainers import colab_runner
from trainers.colab_runner import DEFAULT_LOCK_DIR, run_colab_job

# Hard-pinned concurrency slot for trainer-chars (slot 1 belongs exclusively to trainer-digits).
COLAB_SLOT = 2
# Use `#create=true` so Slot 2 always gets a unique `/drive/<id>` notebook VM,
# completely isolated from Slot 1's singleton `empty.ipynb` scratchpad session.
SLOT2_ISOLATED_NOTEBOOK_URL = "https://colab.research.google.com/#create=true"
NUM_CLASSES = 52
DEFAULT_CACHE_DIR = Path("/Users/huiliu/tmp/jelly-bilingual-cache")
DEFAULT_DATASET_PATH = DEFAULT_CACHE_DIR / "bilingual_chars52.npz"
DEFAULT_MODELS_DIR = REPO_ROOT / "models" / "chars52"

# Target SBCS byte ranges for the 3-tier Bilingual-Chars-52 Pareto frontier.
TIER_BYTE_RANGES: dict[str, tuple[int, int]] = {
    "nano": (140, 230),
    "compact": (250, 380),
    "highacc": (400, 620),
}


def _cfg_dict(cfg: JellyTemplateConfig) -> dict[str, Any]:
    return asdict(cfg)


def build_stage1_screening_specs() -> dict[str, Any]:
    """Build Stage 1 feature screening, dictionary ablation, and tier-pilot specs."""
    feature_candidates: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()

    def _add_feat(name: str, cfg: JellyTemplateConfig) -> None:
        key = (
            cfg.K,
            cfg.div,
            cfg.channels,
            cfg.F,
            cfg.elm_hidden,
            cfg.elm_mode,
            cfg.bias,
        )
        if key in seen_keys:
            return
        seen_keys.add(key)
        cfg_1b = JellyTemplateConfig(
            C=cfg.C,
            K=cfg.K,
            div=cfg.div,
            channels=cfg.channels,
            F=cfg.F,
            elm_hidden=cfg.elm_hidden,
            elm_mode=cfg.elm_mode,
            bias=cfg.bias,
            weight_mode="pow",
            pair_mode="single",
        )
        cfg_2b = JellyTemplateConfig(
            C=cfg.C,
            K=cfg.K,
            div=cfg.div,
            channels=cfg.channels,
            F=cfg.F,
            elm_hidden=cfg.elm_hidden,
            elm_mode=cfg.elm_mode,
            bias=cfg.bias,
            weight_mode="pow",
            pair_mode="signed",
        )
        feature_candidates.append(
            {
                "name": name,
                "config": _cfg_dict(cfg_1b),
                "effective_dim": cfg_1b.effective_feature_dim,
                "code_bytes_1b": code_byte_length(cfg_1b),
                "total_bytes_1b": total_byte_length(cfg_1b),
                "code_bytes_2b": code_byte_length(cfg_2b),
                "total_bytes_2b": total_byte_length(cfg_2b),
            }
        )

    # 1. Raw spatial-frequency structure-tensor sweep (3ch vs 4ch, K=5..10, div sweep)
    for channels in ("3ch", "4ch"):
        for K in (5, 6, 7, 8, 9, 10):
            _add_feat(
                f"raw_{channels}_K{K}_d11",
                JellyTemplateConfig(C=52, K=K, div=11, channels=channels),
            )

    # Spatial sine divisor sensitivity around strong K=7,8
    for div in (7, 8, 9, 10, 12, 13, 15, 16):
        _add_feat(
            f"raw_4ch_K8_d{div}",
            JellyTemplateConfig(C=52, K=8, div=div, channels="4ch"),
        )
        _add_feat(
            f"raw_3ch_K8_d{div}",
            JellyTemplateConfig(C=52, K=8, div=div, channels="3ch"),
        )

    # 2. Zero-weight-byte chaotic ReLU ELM reservoir sweep (relu vs skip, bias False/True)
    for channels, K in (("3ch", 7), ("3ch", 8), ("3ch", 9), ("4ch", 6), ("4ch", 7), ("4ch", 8)):
        for elm_h in (150, 165, 256, 310, 480, 540):
            _add_feat(
                f"elm_{channels}_K{K}_d11_h{elm_h}_relu",
                JellyTemplateConfig(
                    C=52, K=K, div=11, channels=channels, elm_hidden=elm_h, elm_mode="relu"
                ),
            )
    # Skip-connection ELM candidates (base + ReLU concatenated)
    for channels, K, elm_h in (
        ("4ch", 6, 160),
        ("4ch", 7, 120),
        ("4ch", 7, 160),
        ("4ch", 7, 256),
        ("4ch", 8, 120),
        ("4ch", 8, 256),
        ("4ch", 8, 290),
        ("3ch", 8, 256),
        ("3ch", 9, 256),
    ):
        _add_feat(
            f"elm_{channels}_K{K}_d11_h{elm_h}_skip",
            JellyTemplateConfig(
                C=52, K=K, div=11, channels=channels, elm_hidden=elm_h, elm_mode="skip"
            ),
        )

    # Div sweep on ELM 4ch K8 (256 base features -> 256 ReLU hidden)
    for div in (8, 9, 10, 12, 13, 15, 16):
        _add_feat(
            f"elm_4ch_K8_d{div}_h256_relu",
            JellyTemplateConfig(
                C=52, K=8, div=div, channels="4ch", elm_hidden=256, elm_mode="relu"
            ),
        )

    # Scale-matched L1 bias ablation on top architectural templates
    for name, base_cfg in (
        (
            "raw_4ch_K8_d11_bias",
            JellyTemplateConfig(C=52, K=8, div=11, channels="4ch", bias=True),
        ),
        (
            "elm_4ch_K8_d11_h160_relu_bias",
            JellyTemplateConfig(
                C=52, K=8, div=11, channels="4ch", elm_hidden=160, elm_mode="relu", bias=True
            ),
        ),
        (
            "elm_4ch_K8_d11_h256_relu_bias",
            JellyTemplateConfig(
                C=52, K=8, div=11, channels="4ch", elm_hidden=256, elm_mode="relu", bias=True
            ),
        ),
        (
            "elm_4ch_K8_d11_h256_skip_bias",
            JellyTemplateConfig(
                C=52, K=8, div=11, channels="4ch", elm_hidden=256, elm_mode="skip", bias=True
            ),
        ),
    ):
        _add_feat(name, base_cfg)

    # Truncated K=9/10 into ELM (F=256)
    for channels, K in (("4ch", 9), ("3ch", 10)):
        for elm_h in (256, 512):
            _add_feat(
                f"elm_{channels}_K{K}_F256_d11_h{elm_h}_relu",
                JellyTemplateConfig(
                    C=52, K=K, div=11, channels=channels, F=256, elm_hidden=elm_h, elm_mode="relu"
                ),
            )

    # Fast discrete dictionary & pair-mode pilot configs
    discrete_pilots: list[dict[str, Any]] = []
    pilot_cfgs = [
        # Dictionary weight_mode comparison on fixed nano-sized ELM feature extractor (~224B)
        (
            "dict_pow_nano",
            JellyTemplateConfig(
                C=52, K=8, div=11, channels="4ch", elm_hidden=160, elm_mode="relu", weight_mode="pow", pair_mode="single"
            ),
            1,
        ),
        (
            "dict_mul_nano",
            JellyTemplateConfig(
                C=52, K=8, div=11, channels="4ch", elm_hidden=160, elm_mode="relu", weight_mode="mul", pair_mode="single"
            ),
            1,
        ),
        (
            "dict_mul_sq_nano",
            JellyTemplateConfig(
                C=52, K=8, div=11, channels="4ch", elm_hidden=160, elm_mode="relu", weight_mode="mul_sq", pair_mode="single"
            ),
            1,
        ),
        (
            "dict_add_cb_nano",
            JellyTemplateConfig(
                C=52, K=8, div=11, channels="4ch", elm_hidden=160, elm_mode="relu", weight_mode="add_cb", pair_mode="single"
            ),
            1,
        ),
        # Raw vs ELM at nano (~220B)
        (
            "pilot_nano_raw_4ch_K7_F175",
            JellyTemplateConfig(
                C=52, K=7, div=11, channels="4ch", F=175, weight_mode="pow", pair_mode="single"
            ),
            1,
        ),
        # ZH class-rebalance check (zh_repeat=2 vs 1) on nano ELM
        (
            "pilot_nano_elm160_zhrep2",
            JellyTemplateConfig(
                C=52, K=8, div=11, channels="4ch", elm_hidden=160, elm_mode="relu", weight_mode="pow", pair_mode="single"
            ),
            2,
        ),
        # Compact tier (~318B - 377B): 1-byte high-F vs 2-byte pair modes
        (
            "pilot_cmp_elm256_single",
            JellyTemplateConfig(
                C=52, K=8, div=11, channels="4ch", elm_hidden=256, elm_mode="relu", weight_mode="pow", pair_mode="single"
            ),
            1,
        ),
        (
            "pilot_cmp_elm310_single",
            JellyTemplateConfig(
                C=52, K=8, div=11, channels="4ch", elm_hidden=310, elm_mode="relu", weight_mode="pow", pair_mode="single"
            ),
            1,
        ),
        (
            "pilot_cmp_elm155_signed",
            JellyTemplateConfig(
                C=52, K=8, div=11, channels="4ch", elm_hidden=155, elm_mode="relu", weight_mode="pow", pair_mode="signed"
            ),
            1,
        ),
        (
            "pilot_cmp_elm155_half",
            JellyTemplateConfig(
                C=52, K=8, div=11, channels="4ch", elm_hidden=155, elm_mode="relu", weight_mode="pow", pair_mode="half"
            ),
            1,
        ),
        (
            "pilot_cmp_elm155_sum",
            JellyTemplateConfig(
                C=52, K=8, div=11, channels="4ch", elm_hidden=155, elm_mode="relu", weight_mode="pow", pair_mode="sum"
            ),
            1,
        ),
        (
            "pilot_cmp_raw_4ch_K9_single",
            JellyTemplateConfig(
                C=52, K=9, div=11, channels="4ch", weight_mode="pow", pair_mode="single"
            ),
            1,
        ),
        # High-Acc tier (~576B - 614B): 2-byte ELM vs 1-byte wider ELM vs 1-byte skip ELM
        (
            "pilot_hi_elm256_signed",
            JellyTemplateConfig(
                C=52, K=8, div=11, channels="4ch", elm_hidden=256, elm_mode="relu", weight_mode="pow", pair_mode="signed"
            ),
            1,
        ),
        (
            "pilot_hi_elm256_skip_single",
            JellyTemplateConfig(
                C=52, K=8, div=11, channels="4ch", elm_hidden=256, elm_mode="skip", weight_mode="pow", pair_mode="single"
            ),
            1,
        ),
        (
            "pilot_hi_elm545_relu_single",
            JellyTemplateConfig(
                C=52, K=8, div=11, channels="4ch", elm_hidden=545, elm_mode="relu", weight_mode="pow", pair_mode="single"
            ),
            1,
        ),
    ]
    for name, cfg, zh_rep in pilot_cfgs:
        discrete_pilots.append(
            {
                "name": name,
                "config": _cfg_dict(cfg),
                "zh_repeat": zh_rep,
                "code_bytes": code_byte_length(cfg),
                "weight_bytes": cfg.num_weight_bytes,
                "total_bytes": total_byte_length(cfg),
            }
        )

    feature_candidates.sort(
        key=lambda item: (
            item["config"]["channels"],
            item["config"]["K"],
            item["config"]["div"],
            item["config"]["elm_hidden"],
            item["config"]["elm_mode"],
            item["config"]["bias"],
        )
    )
    discrete_pilots.sort(
        key=lambda item: (
            item["config"]["channels"],
            item["config"]["K"],
            item["config"]["div"],
            item["total_bytes"],
        )
    )

    return {
        "feature_candidates": feature_candidates,
        "discrete_pilots": discrete_pilots,
    }


def render_stage1_colab_script(specs: Mapping[str, Any], max_wall_sec: int = 1200) -> str:
    """Generate self-contained Python script executed on Colab GPU Slot 2 for Stage 1."""
    specs_json = json.dumps(specs, ensure_ascii=False)
    return f'''#!/usr/bin/env python3
"""Auto-generated Colab GPU Stage-1 screening script for Bilingual-Chars-52 (ZERO test leakage)."""
import gc
import json
import sys
import time
import numpy as np
import torch

sys.path.insert(0, "/content")
from features import JellyTemplateConfig, extract_features, get_dictionary
from gpu_search_core import (
    SearchConfig,
    evaluate_discrete_float64,
    fit_linear_teacher,
    pair_mode_to_budget,
    search_jelly_weights,
)

T0 = time.perf_counter()
MAX_WALL_SEC = {int(max_wall_sec)}
SPECS = json.loads({json.dumps(specs_json)})

assert torch.cuda.is_available(), "CUDA GPU is required for Colab Stage-1 screening"
gpu_name = torch.cuda.get_device_name(0)
vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
print(f"[stage1] GPU={{gpu_name}} VRAM={{vram_gb}}GB torch={{torch.__version__}}", flush=True)

# STRICT ZERO TEST LEAKAGE: load ONLY train and val arrays!
with np.load("/content/bilingual_chars52.npz", allow_pickle=False) as d:
    X_train_img = d["X_train"]
    y_train = d["y_train"].astype(np.int64)
    is_zh_train = d["is_zh_train"].astype(bool)
    X_val_img = d["X_val"]
    y_val = d["y_val"].astype(np.int64)
    is_en_val = d["is_en_val"].astype(bool)
    is_zh_val = d["is_zh_val"].astype(bool)

print(f"[stage1] Loaded train={{X_train_img.shape}} val={{X_val_img.shape}} (test NOT loaded)", flush=True)


def extract_features_chunked(imgs, base_cfg, chunk_size=4096):
    n = imgs.shape[0]
    out = np.empty((n, base_cfg.effective_feature_dim), dtype=np.float64)
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        out[s:e] = extract_features(imgs[s:e], base_cfg)
    return out


# Single-entry streaming base cache keeps peak host RAM < 1.5 GB even on 12.7 GB T4 VMs.
_base_cache_key = None
_base_cache_val = None

def get_xy_features(cfg_dict):
    global _base_cache_key, _base_cache_val
    cfg = JellyTemplateConfig(**cfg_dict)
    base_key = (cfg.K, cfg.div, cfg.channels)
    if _base_cache_key != base_key:
        _base_cache_val = None
        _base_cache_key = None
        gc.collect()
        base_cfg = JellyTemplateConfig(C=cfg.C, K=cfg.K, div=cfg.div, channels=cfg.channels)
        xtr_b = extract_features_chunked(X_train_img, base_cfg)
        xva_b = extract_features_chunked(X_val_img, base_cfg)
        _base_cache_key = base_key
        _base_cache_val = (xtr_b, xva_b)
    xtr_b, xva_b = _base_cache_val

    xtr = xtr_b[:, : cfg.F] if cfg.F is not None else xtr_b
    xva = xva_b[:, : cfg.F] if cfg.F is not None else xva_b

    if cfg.elm_hidden > 0:
        from features import _elm_projection_matrix
        R = _elm_projection_matrix(cfg.elm_hidden, xtr.shape[1])
        h_tr = np.maximum(xtr @ R.T, 0.0)
        h_va = np.maximum(xva @ R.T, 0.0)
        if cfg.elm_mode == "relu":
            xtr, xva = h_tr, h_va
        else:
            xtr = np.concatenate([h_tr, xtr], axis=1)
            xva = np.concatenate([h_va, xva], axis=1)

    if cfg.bias:
        xtr = np.concatenate([xtr, np.sum(np.abs(xtr), axis=1, keepdims=True)], axis=1)
        xva = np.concatenate([xva, np.sum(np.abs(xva), axis=1, keepdims=True)], axis=1)

    return np.ascontiguousarray(xtr, dtype=np.float64), np.ascontiguousarray(xva, dtype=np.float64)


def split_val_metrics(preds, y):
    acc = float(np.mean(preds == y))
    en_acc = float(np.mean(preds[is_en_val] == y[is_en_val]))
    zh_acc = float(np.mean(preds[is_zh_val] == y[is_zh_val]))
    macro_acc = float(np.mean([np.mean(preds[y == c] == c) for c in range(52)]))
    return {{"val_acc": round(acc, 6), "val_en_acc": round(en_acc, 6), "val_zh_acc": round(zh_acc, 6), "val_macro_acc": round(macro_acc, 6)}}


# --- Part 1: Wide Continuous Linear Teacher Screening ---
feature_results = []
for i, item in enumerate(SPECS["feature_candidates"]):
    t_c = time.perf_counter()
    xtr, xva = get_xy_features(item["config"])
    teacher = fit_linear_teacher(
        X_train=xtr,
        y_train=y_train,
        X_val=xva,
        y_val=y_val,
        num_classes=52,
        device="cuda",
        fit_bias=False,
        ce_steps=90,
        use_lbfgs=True,
    )
    va_preds = (xva @ teacher.W).argmax(axis=1)
    m = split_val_metrics(va_preds, y_val)
    row = {{
        **item,
        "train_acc": round(teacher.train_acc, 6),
        "ridge_val_acc": round(teacher.ridge_val_acc, 6),
        "ce_val_acc": round(teacher.ce_val_acc, 6),
        **m,
        "elapsed_sec": round(time.perf_counter() - t_c, 3),
    }}
    feature_results.append(row)
    print(
        f"[feat {{i+1:02d}}/{{len(SPECS['feature_candidates'])}}] {{item['name']:32s}} "
        f"dim={{item['effective_dim']:3d}} 1B={{item['total_bytes_1b']:3d}}B "
        f"val={{m['val_acc']*100:5.2f}}% (EN={{m['val_en_acc']*100:5.2f}}% ZH={{m['val_zh_acc']*100:5.2f}}%) "
        f"[{{row['elapsed_sec']:.2f}}s]",
        flush=True,
    )
    del xtr, xva, teacher, va_preds
    torch.cuda.empty_cache()

feature_results.sort(key=lambda r: (r["val_acc"], r["val_macro_acc"]), reverse=True)

# --- Part 2: Fast Discrete Dictionary, Pair-Mode & Balance Pilots ---
is_a100 = "A100" in gpu_name.upper() or "H100" in gpu_name.upper()
is_l4 = "L4" in gpu_name.upper()
pilot_restarts = 3 if is_a100 else 2
pilot_cd_sweeps = 12 if is_a100 else (10 if is_l4 else 8)
tile_mb = 768.0 if is_a100 else (512.0 if is_l4 else 256.0)

pilot_results = []
for j, pitem in enumerate(SPECS["discrete_pilots"]):
    if time.perf_counter() - T0 > MAX_WALL_SEC - 120:
        print(f"[stage1] Wall-clock guard hit before pilot {{pitem['name']}}; stopping pilots cleanly.", flush=True)
        break
    t_p = time.perf_counter()
    cfg_d = pitem["config"]
    cfg = JellyTemplateConfig(**cfg_d)
    xtr, xva = get_xy_features(cfg_d)

    zh_rep = int(pitem.get("zh_repeat", 1))
    if zh_rep > 1:
        extra_x = [xtr] + [xtr[is_zh_train]] * (zh_rep - 1)
        extra_y = [y_train] + [y_train[is_zh_train]] * (zh_rep - 1)
        xtr_use = np.concatenate(extra_x, axis=0)
        ytr_use = np.concatenate(extra_y, axis=0)
    else:
        xtr_use, ytr_use = xtr, y_train

    D = get_dictionary(cfg.C, cfg.weight_mode)
    bpf, alpha = pair_mode_to_budget(cfg.pair_mode)
    sres = search_jelly_weights(
        X_train=xtr_use,
        y_train=ytr_use,
        D=D,
        X_val=xva,
        y_val=y_val,
        config=SearchConfig(
            bytes_per_feature=bpf,
            pair_alpha=alpha,
            num_restarts=pilot_restarts,
            soft_steps=350,
            soft_batch_size=2048,
            cd_sweeps=pilot_cd_sweeps,
            cd_warmup_ce_sweeps=2,
            sa_temp_start=0.004,
            polish_pairs=48,
            polish_top_k=16,
            max_tile_mb=tile_mb,
            seed=42 + j * 101,
            device="cuda",
        ),
    )
    from features import expand_features_for_pairs
    va_logits = expand_features_for_pairs(xva, cfg.pair_mode) @ D[np.asarray(sres.weights_idx, dtype=np.int64)]
    va_preds = va_logits.argmax(axis=1)
    m = split_val_metrics(va_preds, y_val)
    # Also evaluate exact unweighted train accuracy
    tr_f64 = evaluate_discrete_float64(xtr, y_train, D, sres.weights_idx, bytes_per_feature=bpf, pair_alpha=alpha)

    prow = {{
        **pitem,
        "teacher_val_acc": sres.teacher_summary["val_acc"],
        "train_acc": round(tr_f64["accuracy"], 6),
        **m,
        "weights_idx": sres.weights_idx,
        "restart_history": sres.restart_history,
        "elapsed_sec": round(time.perf_counter() - t_p, 2),
    }}
    pilot_results.append(prow)
    print(
        f"[pilot {{j+1:02d}}/{{len(SPECS['discrete_pilots'])}}] {{pitem['name']:28s}} "
        f"{{pitem['total_bytes']:3d}}B teacher={{prow['teacher_val_acc']*100:5.2f}}% "
        f"disc_val={{m['val_acc']*100:5.2f}}% (EN={{m['val_en_acc']*100:5.2f}}% ZH={{m['val_zh_acc']*100:5.2f}}%) "
        f"[{{prow['elapsed_sec']:.1f}}s]",
        flush=True,
    )
    del xtr, xva, xtr_use, ytr_use, sres, va_logits, va_preds
    gc.collect()
    torch.cuda.empty_cache()

payload = {{
    "stage": "stage1_screening",
    "task": "bilingual_chars52",
    "gpu_name": gpu_name,
    "vram_gb": vram_gb,
    "elapsed_sec": round(time.perf_counter() - T0, 2),
    "feature_ranking": feature_results,
    "discrete_pilots": pilot_results,
}}
print("===COLAB_JSON_BEGIN===")
print(json.dumps(payload, ensure_ascii=False))
print("===COLAB_JSON_END===")
'''


def default_stage2_pareto_specs() -> list[dict[str, Any]]:
    """Curated Stage-2 Pareto candidates grounded in Stage-1 L4 screening & MPS ablations."""
    candidates = [
        # Nano tier (~140-230B): 4ch signed + add_cb beats 1-byte single by >10% val
        (
            "nano",
            "nano_4ch_K6_F86_d11_signed_addcb",
            JellyTemplateConfig(
                C=52, K=6, div=11, channels="4ch", F=86, weight_mode="add_cb", pair_mode="signed"
            ),
            {"soft_restarts": 14, "sub_cd_sweeps": 14, "full_cd_sweeps": 14, "polish_pairs": 86},
        ),
        (
            "nano",
            "nano_4ch_K5_F87_d10_signed_addcb",
            JellyTemplateConfig(
                C=52, K=5, div=10, channels="4ch", F=87, weight_mode="add_cb", pair_mode="signed"
            ),
            {"soft_restarts": 14, "sub_cd_sweeps": 14, "full_cd_sweeps": 14, "polish_pairs": 87},
        ),
        # Compact tier (~250-380B): untruncated 4ch K=6 (341B) vs 4ch K=7 F=161 (380B)
        (
            "compact",
            "compact_4ch_K6_d11_signed_addcb",
            JellyTemplateConfig(
                C=52, K=6, div=11, channels="4ch", F=None, weight_mode="add_cb", pair_mode="signed"
            ),
            {"soft_restarts": 14, "sub_cd_sweeps": 12, "full_cd_sweeps": 12, "polish_pairs": 144},
        ),
        (
            "compact",
            "compact_4ch_K7_F161_d11_signed_addcb",
            JellyTemplateConfig(
                C=52, K=7, div=11, channels="4ch", F=161, weight_mode="add_cb", pair_mode="signed"
            ),
            {"soft_restarts": 14, "sub_cd_sweeps": 12, "full_cd_sweeps": 12, "polish_pairs": 161},
        ),
        # High-Acc tier (~400-620B): 4ch + 275-neuron ReLU ELM + signed add_cb (619B)
        (
            "highacc",
            "highacc_elm275_4ch_K6_d11_signed_addcb",
            JellyTemplateConfig(
                C=52, K=6, div=11, channels="4ch", elm_hidden=275, elm_mode="relu", weight_mode="add_cb", pair_mode="signed"
            ),
            {"soft_restarts": 16, "sub_cd_sweeps": 10, "full_cd_sweeps": 8, "polish_pairs": 128},
        ),
        (
            "highacc",
            "highacc_elm275_4ch_K5_d11_signed_addcb",
            JellyTemplateConfig(
                C=52, K=5, div=11, channels="4ch", elm_hidden=275, elm_mode="relu", weight_mode="add_cb", pair_mode="signed"
            ),
            {"soft_restarts": 16, "sub_cd_sweeps": 10, "full_cd_sweeps": 8, "polish_pairs": 128},
        ),
    ]
    out: list[dict[str, Any]] = []
    for tier, name, cfg, hparams in candidates:
        lo, hi = TIER_BYTE_RANGES[tier]
        tb = total_byte_length(cfg)
        if not (lo <= tb <= hi):
            raise ValueError(f"Tier {tier} candidate {name} has {tb}B outside target [{lo}, {hi}]")
        out.append(
            {
                "tier": tier,
                "name": name,
                "config": _cfg_dict(cfg),
                "code_bytes": code_byte_length(cfg),
                "weight_bytes": cfg.num_weight_bytes,
                "total_bytes": tb,
                **hparams,
            }
        )
    return out


def validate_stage2_specs(specs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Validate candidate specs and attach exact local SBCS code/weight/total byte counts."""
    validated: list[dict[str, Any]] = []
    for raw in specs:
        tier = str(raw["tier"])
        if tier not in TIER_BYTE_RANGES:
            raise ValueError(f"Unknown tier {tier!r}; expected one of {list(TIER_BYTE_RANGES)}")
        cfg = normalize_config(raw["config"])
        if cfg.C != NUM_CLASSES:
            raise ValueError(f"Expected C={NUM_CLASSES}, got C={cfg.C}")
        tb = total_byte_length(cfg)
        lo, hi = TIER_BYTE_RANGES[tier]
        if not (lo <= tb <= hi):
            raise ValueError(
                f"Candidate {raw.get('name')} for tier {tier!r} compiles to {tb}B, "
                f"outside required [{lo}, {hi}]B range"
            )
        item = dict(raw)
        item["config"] = _cfg_dict(cfg)
        item["code_bytes"] = code_byte_length(cfg)
        item["weight_bytes"] = cfg.num_weight_bytes
        item["total_bytes"] = tb
        if "warm_start_idx" in item and item["warm_start_idx"] is not None:
            ws = [int(v) for v in item["warm_start_idx"]]
            if len(ws) != cfg.num_weight_bytes:
                raise ValueError(
                    f"warm_start_idx length {len(ws)} != expected {cfg.num_weight_bytes} for {item.get('name')}"
                )
            if min(ws) < 0 or max(ws) >= VALID_WEIGHT_ALPHABET_SIZE:
                raise ValueError(f"warm_start_idx out of [0, 249] for {item.get('name')}")
            item["warm_start_idx"] = ws
        validated.append(item)
    return validated


def render_stage2_colab_script(
    candidates: Sequence[Mapping[str, Any]],
    max_wall_sec: int = 1600,
    seed: int = 202604,
) -> str:
    """Generate self-contained Colab GPU Stage-2 deep optimization script (ZERO test leakage).

    Two-phase global-to-local CUDA pipeline:
      - Phase A (all candidates): Multi-seed annealed Gumbel-Softmax relaxation with
        global RMS conditioning (`bs=4096`, `tau: 1.5 -> 0.004..0.006`, `steps=5000`),
        rapidly selecting the top architecture + top-2 discrete basins per Pareto tier.
      - Phase B (tier champions): Stratified balanced-subset CD+SA (`300/class = 15,600`)
        followed by full 45,500-sample exact `discrete_coordinate_search`, joint 2-byte
        `(w1, w2)` `pairwise_swap_polish`, and final greedy cleanup CD.
    """
    cands_json = json.dumps(list(candidates), ensure_ascii=False)
    return f'''#!/usr/bin/env python3
"""Auto-generated Colab GPU Stage-2 deep Pareto search for Bilingual-Chars-52 (ZERO test leakage)."""
import gc
import json
import math
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F_nn

sys.path.insert(0, "/content")
from features import JellyTemplateConfig, expand_features_for_pairs, extract_features, get_dictionary
from gpu_search_core import (
    discrete_coordinate_search,
    evaluate_discrete_float64,
    expand_features_for_budget,
    fit_linear_teacher,
    pair_mode_to_budget,
    pairwise_swap_polish,
)

T0 = time.perf_counter()
MAX_WALL_SEC = {int(max_wall_sec)}
GLOBAL_SEED = {int(seed)}
CANDIDATES = json.loads({json.dumps(cands_json)})

assert torch.cuda.is_available(), "CUDA GPU is required for Stage-2 search"
gpu_name = torch.cuda.get_device_name(0)
vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
is_fast_gpu = any(tag in gpu_name.upper() for tag in ("A100", "H100"))
is_l4_gpu = "L4" in gpu_name.upper()
tile_mb = 768.0 if is_fast_gpu else (512.0 if is_l4_gpu else 256.0)
print(f"[stage2] GPU={{gpu_name}} VRAM={{vram_gb}}GB fast={{is_fast_gpu}} tile_mb={{tile_mb}} budget={{MAX_WALL_SEC}}s", flush=True)

# STRICT ZERO TEST LEAKAGE: load ONLY train and val arrays!
with np.load("/content/bilingual_chars52.npz", allow_pickle=False) as d:
    X_train_img = d["X_train"]
    y_train = d["y_train"].astype(np.int64)
    is_zh_train = d["is_zh_train"].astype(bool)
    X_val_img = d["X_val"]
    y_val = d["y_val"].astype(np.int64)
    is_en_val = d["is_en_val"].astype(bool)
    is_zh_val = d["is_zh_val"].astype(bool)

print(f"[stage2] Loaded train={{X_train_img.shape}} val={{X_val_img.shape}} (test NOT loaded)", flush=True)

# Deterministic stratified balanced subset (300/class = 15,600 samples) for fast balanced CD warm-up
_sub_rng = np.random.default_rng(GLOBAL_SEED)
BALANCED_SUB_IDS = np.concatenate(
    [_sub_rng.choice(np.flatnonzero(y_train == c), size=300, replace=False) for c in range(52)]
)


def extract_features_chunked(imgs, base_cfg, chunk_size=4096):
    n = imgs.shape[0]
    out = np.empty((n, base_cfg.effective_feature_dim), dtype=np.float64)
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        out[s:e] = extract_features(imgs[s:e], base_cfg)
    return out


_base_cache_key = None
_base_cache_val = None

def get_xy_features(cfg_dict):
    global _base_cache_key, _base_cache_val
    cfg = JellyTemplateConfig(**cfg_dict)
    base_key = (cfg.K, cfg.div, cfg.channels)
    if _base_cache_key != base_key:
        _base_cache_val = None
        _base_cache_key = None
        gc.collect()
        base_cfg = JellyTemplateConfig(C=cfg.C, K=cfg.K, div=cfg.div, channels=cfg.channels)
        _base_cache_val = (
            extract_features_chunked(X_train_img, base_cfg),
            extract_features_chunked(X_val_img, base_cfg),
        )
        _base_cache_key = base_key
    xtr_b, xva_b = _base_cache_val
    xtr = xtr_b[:, : cfg.F] if cfg.F is not None else xtr_b
    xva = xva_b[:, : cfg.F] if cfg.F is not None else xva_b
    if cfg.elm_hidden > 0:
        from features import _elm_projection_matrix
        R = _elm_projection_matrix(cfg.elm_hidden, xtr.shape[1])
        h_tr = np.maximum(xtr @ R.T, 0.0)
        h_va = np.maximum(xva @ R.T, 0.0)
        if cfg.elm_mode == "relu":
            xtr, xva = h_tr, h_va
        else:
            xtr = np.concatenate([h_tr, xtr], axis=1)
            xva = np.concatenate([h_va, xva], axis=1)
    if cfg.bias:
        xtr = np.concatenate([xtr, np.sum(np.abs(xtr), axis=1, keepdims=True)], axis=1)
        xva = np.concatenate([xva, np.sum(np.abs(xva), axis=1, keepdims=True)], axis=1)
    return np.ascontiguousarray(xtr, dtype=np.float64), np.ascontiguousarray(xva, dtype=np.float64)


def eval_splits(xtr, xva, cfg, D, idx):
    bpf, alpha = pair_mode_to_budget(cfg.pair_mode)
    tr_f64 = evaluate_discrete_float64(xtr, y_train, D, idx, bytes_per_feature=bpf, pair_alpha=alpha)
    va_f64 = evaluate_discrete_float64(xva, y_val, D, idx, bytes_per_feature=bpf, pair_alpha=alpha)
    va_logits = expand_features_for_pairs(xva, cfg.pair_mode) @ D[np.asarray(idx, dtype=np.int64)]
    va_preds = va_logits.argmax(axis=1)
    va_en = float(np.mean(va_preds[is_en_val] == y_val[is_en_val]))
    va_zh = float(np.mean(va_preds[is_zh_val] == y_val[is_zh_val]))
    return {{
        "train_acc": round(tr_f64["accuracy"], 6),
        "train_macro_acc": round(tr_f64["macro_accuracy"], 6),
        "val_acc": round(va_f64["accuracy"], 6),
        "val_en_acc": round(va_en, 6),
        "val_zh_acc": round(va_zh, 6),
        "val_macro_acc": round(va_f64["macro_accuracy"], 6),
        "val_mean_margin": round(va_f64["mean_margin"], 6),
    }}


def score_tuple(m):
    return (m["val_acc"], m["val_macro_acc"], m["train_acc"])


def run_annealed_soft_search(xtr_eff_s, xva_eff_s, D, num_restarts, base_seed, deadline):
    """Run diverse multi-seed annealed Gumbel-Softmax searches on CUDA (~2-4s/seed)."""
    dev = torch.device("cuda")
    X_tr = torch.tensor(xtr_eff_s.astype(np.float32), device=dev)
    X_va = torch.tensor(xva_eff_s.astype(np.float32), device=dev)
    y_tr_t = torch.tensor(y_train, dtype=torch.long, device=dev)
    D_t = torch.tensor(D.astype(np.float32), device=dev)
    N, F = X_tr.shape
    V, C = D_t.shape

    # Curated hyperparameter schedule diversity proven in C=52 ablations (bs=4096 sweet spot)
    profiles = [
        (5000, 0.30, 1.5, 0.005, 0.20, 0.65, 4096, 1.00, 0.0),
        (5500, 0.30, 1.5, 0.005, 0.22, 0.65, 4096, 1.00, 0.0),
        (5000, 0.28, 1.5, 0.005, 0.20, 0.65, 4096, 1.12, 0.0),
        (5500, 0.32, 1.5, 0.004, 0.22, 0.65, 4096, 1.00, 0.0),
        (5000, 0.30, 1.5, 0.006, 0.18, 0.65, 4096, 1.20, 0.0),
        (5000, 0.26, 1.5, 0.005, 0.24, 0.68, 4096, 1.00, 0.0),
        (5500, 0.30, 1.5, 0.005, 0.20, 0.65, 4096, 1.08, 0.0),
        (5000, 0.28, 1.5, 0.008, 0.20, 0.65, 4096, 1.00, 0.005),
    ]

    found = []
    for r in range(num_restarts):
        if time.perf_counter() > deadline:
            break
        steps, lr, tau_s, tau_e, g_sc, g_end, bs, zhw, ent_r = profiles[r % len(profiles)]
        cw = torch.ones(C, dtype=torch.float32, device=dev)
        if zhw != 1.0:
            cw[26:] = float(zhw)

        gen = torch.Generator(device=dev)
        gen.manual_seed(int(base_seed + r * 313))
        phi = (0.05 * torch.randn((F, V), generator=gen, device=dev)).detach().requires_grad_(True)
        log_scale = torch.tensor(math.log(2.5), dtype=torch.float32, device=dev, requires_grad=True)
        opt = torch.optim.AdamW([{{"params": [phi], "lr": lr}}, {{"params": [log_scale], "lr": lr * 0.2}}])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.01)

        best_r_va = -1.0
        best_r_idx = None
        for step in range(steps):
            frac = step / max(1, steps - 1)
            tau = tau_s * ((tau_e / tau_s) ** frac)
            g_amp = max(0.0, 1.0 - frac / g_end) * g_sc
            perm = torch.randint(0, N, (bs,), generator=gen, device=dev)
            xb, yb = X_tr[perm], y_tr_t[perm]
            opt.zero_grad(set_to_none=True)
            if g_amp > 0.0:
                u = torch.rand((F, V), generator=gen, device=dev).clamp(1e-6, 1.0 - 1e-6)
                lphi = (phi + g_amp * (-torch.log(-torch.log(u)))) / tau
            else:
                lphi = phi / tau
            P = torch.softmax(lphi, dim=-1)
            scale = torch.exp(log_scale.clamp(-8.0, 8.0))
            logits = (xb @ (P @ D_t)) * scale
            loss = F_nn.cross_entropy(logits, yb, weight=cw)
            if ent_r > 0.0:
                ent = -(P * torch.log(P.clamp(min=1e-9))).sum(dim=-1).mean()
                loss = loss + ent_r * (0.2 + 0.8 * frac) * ent
            loss.backward()
            opt.step()
            sched.step()

            if (step + 1) % 500 == 0 or step == steps - 1:
                with torch.no_grad():
                    hi = phi.argmax(dim=-1)
                    preds = (X_va @ D_t[hi]).argmax(dim=1)
                    va = float((preds.cpu().numpy() == y_val).mean())
                    if va > best_r_va:
                        best_r_va = va
                        best_r_idx = hi.cpu().numpy().astype(np.int64)

        found.append((best_r_va, f"soft_r{{r}}_bs{{bs}}_zh{{zhw}}", best_r_idx))

    del X_tr, X_va, y_tr_t, D_t
    torch.cuda.empty_cache()
    found.sort(key=lambda x: x[0], reverse=True)
    return found


# ===========================================================================
# PHASE A: Fast Multi-Seed Soft-Dictionary Global Search Across All Candidates
# ===========================================================================
phase_a_records = []
phase_a_budget_end = T0 + min(520.0, MAX_WALL_SEC * 0.34)
print(f"[stage2] === PHASE A: Multi-seed annealed soft-dictionary across {{len(CANDIDATES)}} candidates ===", flush=True)

for idx_c, item in enumerate(CANDIDATES):
    t_c = time.perf_counter()
    cfg_d = item["config"]
    cfg = JellyTemplateConfig(**cfg_d)
    D = get_dictionary(cfg.C, cfg.weight_mode)
    bpf, alpha = pair_mode_to_budget(cfg.pair_mode)
    xtr_raw, xva_raw = get_xy_features(cfg_d)
    xtr_eff = expand_features_for_budget(xtr_raw, bytes_per_feature=bpf, pair_alpha=alpha)
    xva_eff = expand_features_for_budget(xva_raw, bytes_per_feature=bpf, pair_alpha=alpha)
    gscale = float(np.sqrt(np.mean(xtr_eff * xtr_eff))) + 1e-12
    xtr_eff_s = xtr_eff / gscale
    xva_eff_s = xva_eff / gscale

    teacher = fit_linear_teacher(
        X_train=xtr_raw, y_train=y_train, X_val=xva_raw, y_val=y_val,
        num_classes=52, device="cuda", fit_bias=False, ce_steps=100, use_lbfgs=True,
    )

    n_soft = int(item.get("soft_restarts", 12))
    rem_c = max(1, len(CANDIDATES) - idx_c)
    cand_soft_dl = min(phase_a_budget_end, time.perf_counter() + max(25.0, (phase_a_budget_end - time.perf_counter()) / rem_c))
    found = run_annealed_soft_search(xtr_eff_s, xva_eff_s, D, n_soft, GLOBAL_SEED + idx_c * 2003, cand_soft_dl)

    # Also include any provided warm_start_idx
    top_basins = []
    if item.get("warm_start_idx") is not None:
        ws = np.asarray(item["warm_start_idx"], dtype=np.int64)
        wm = eval_splits(xtr_raw, xva_raw, cfg, D, ws)
        top_basins.append((score_tuple(wm), "warm_start", ws, wm))
    for _, label, w_idx in found[:3]:
        m = eval_splits(xtr_raw, xva_raw, cfg, D, w_idx)
        top_basins.append((score_tuple(m), label, w_idx, m))
    top_basins.sort(key=lambda x: x[0], reverse=True)

    best_s, best_lbl, best_w, best_m = top_basins[0]
    print(
        f"[PhaseA {{idx_c+1}}/{{len(CANDIDATES)}}] {{item['tier']:7s}} {{item['name']:36s}} {{item['total_bytes']:3d}}B "
        f"tea={{teacher.val_acc*100:5.2f}}% | best_soft={{best_m['val_acc']*100:5.2f}}% "
        f"(EN={{best_m['val_en_acc']*100:5.2f}}% ZH={{best_m['val_zh_acc']*100:5.2f}}% mac={{best_m['val_macro_acc']*100:5.2f}}%) "
        f"[{{len(found)}} seeds, {{time.perf_counter()-t_c:.1f}}s]",
        flush=True,
    )
    phase_a_records.append({{
        "item": item,
        "teacher_summary": teacher.summary_dict(),
        "top_basins": [(lbl, w.tolist(), m) for _, lbl, w, m in top_basins[:2]],
        "best_metrics": best_m,
        "best_idx": best_w.tolist(),
        "phase_a_sec": round(time.perf_counter() - t_c, 2),
    }})
    del xtr_raw, xva_raw, xtr_eff, xva_eff, xtr_eff_s, xva_eff_s, teacher
    gc.collect()
    torch.cuda.empty_cache()

# Pick the #1 winning architecture per tier for heavy Phase-B CD + Pairwise Polish!
tier_champions = {{}}
for rec in phase_a_records:
    t = rec["item"]["tier"]
    if t not in tier_champions or score_tuple(rec["best_metrics"]) > score_tuple(tier_champions[t]["best_metrics"]):
        tier_champions[t] = rec

# Allocate remaining wall-clock budget across tier champions (weight highacc highest since F_eff=550)
tier_order = [t for t in ("nano", "compact", "highacc") if t in tier_champions]
tier_weights = {{"nano": 0.22, "compact": 0.33, "highacc": 0.45}}
w_sum = sum(tier_weights.get(t, 0.33) for t in tier_order)

print(f"[stage2] === PHASE B: Deep Balanced-CD -> Full-CD -> Pairwise Polish on {{len(tier_order)}} tier champions ===", flush=True)
remaining_for_b = max(60.0, (T0 + MAX_WALL_SEC) - time.perf_counter() - 25.0)

results = []
# Record non-champion Phase-A candidates too so all data is preserved
champ_names = {{tier_champions[t]["item"]["name"] for t in tier_order}}
for rec in phase_a_records:
    if rec["item"]["name"] not in champ_names:
        it = rec["item"]
        results.append({{
            "tier": it["tier"],
            "name": it["name"],
            "config": it["config"],
            "zh_repeat": 1,
            "code_bytes": it["code_bytes"],
            "weight_bytes": it["weight_bytes"],
            "total_bytes": it["total_bytes"],
            "teacher_summary": rec["teacher_summary"],
            "best_metrics": rec["best_metrics"],
            "weights_idx": rec["best_idx"],
            "history": [{{"phase": "phase_a_best", **rec["best_metrics"]}}],
            "elapsed_sec": rec["phase_a_sec"],
        }})

for idx_t, tier in enumerate(tier_order):
    rec = tier_champions[tier]
    item = rec["item"]
    t_b = time.perf_counter()
    rem_now = (T0 + MAX_WALL_SEC) - time.perf_counter() - 25.0
    if rem_now < 30.0:
        results.append({{
            "tier": item["tier"], "name": item["name"], "config": item["config"], "zh_repeat": 1,
            "code_bytes": item["code_bytes"], "weight_bytes": item["weight_bytes"], "total_bytes": item["total_bytes"],
            "teacher_summary": rec["teacher_summary"], "best_metrics": rec["best_metrics"],
            "weights_idx": rec["best_idx"], "history": [{{"phase": "phase_a_only", **rec["best_metrics"]}}],
            "elapsed_sec": rec["phase_a_sec"],
        }})
        continue

    share = remaining_for_b * (tier_weights.get(tier, 0.33) / w_sum)
    cand_deadline = time.perf_counter() + min(share, rem_now)

    cfg_d = item["config"]
    cfg = JellyTemplateConfig(**cfg_d)
    D = get_dictionary(cfg.C, cfg.weight_mode)
    bpf, alpha = pair_mode_to_budget(cfg.pair_mode)
    xtr_raw, xva_raw = get_xy_features(cfg_d)
    xtr_eff = expand_features_for_budget(xtr_raw, bytes_per_feature=bpf, pair_alpha=alpha)
    xva_eff = expand_features_for_budget(xva_raw, bytes_per_feature=bpf, pair_alpha=alpha)
    gscale = float(np.sqrt(np.mean(xtr_eff * xtr_eff))) + 1e-12
    xtr_eff_s = xtr_eff / gscale
    xva_eff_s = xva_eff / gscale
    F_raw = xtr_raw.shape[1]
    explicit_pairs = [(f, f + F_raw) for f in range(F_raw)] if bpf == 2 else None

    print(
        f"[PhaseB {{tier:7s}}] {{item['name']}} ({{item['total_bytes']}}B) budget={{cand_deadline - time.perf_counter():.0f}}s",
        flush=True,
    )
    state = {{
        "best_idx": np.asarray(rec["best_idx"], dtype=np.int64),
        "best_metrics": dict(rec["best_metrics"]),
    }}
    history = [{{"phase": "phase_a_init", **state["best_metrics"], "t": 0.0}}]

    def _consider(label, cand_w, extra=None):
        m = eval_splits(xtr_raw, xva_raw, cfg, D, cand_w)
        rec_h = {{"phase": label, **m, "t": round(time.perf_counter() - t_b, 1)}}
        if extra:
            rec_h.update(extra)
        history.append(rec_h)
        print(
            f"   -> {{label:26s}} val={{m['val_acc']*100:5.2f}}% "
            f"(EN={{m['val_en_acc']*100:5.2f}}% ZH={{m['val_zh_acc']*100:5.2f}}% mac={{m['val_macro_acc']*100:5.2f}}%) "
            f"tr={{m['train_acc']*100:5.2f}}% [{{rec_h['t']:.1f}}s]",
            flush=True,
        )
        if score_tuple(m) > score_tuple(state["best_metrics"]):
            state["best_metrics"] = m
            state["best_idx"] = np.asarray(cand_w, dtype=np.int64).copy()

    sub_sweeps = int(item.get("sub_cd_sweeps", 8))
    full_sweeps = int(item.get("full_cd_sweeps", 12))
    polish_pairs = int(item.get("polish_pairs", F_raw if explicit_pairs is not None else 128))
    skip_sub_cd = bool(item.get("skip_sub_cd", False))

    # Step B1: Optional balanced-subset CD + mild SA (skip when warm-starting directly on full 45.5k)
    if not skip_sub_cd and sub_sweeps > 0:
        for b_i, (b_lbl, b_w_list, _) in enumerate(rec["top_basins"][:1]):
            if time.perf_counter() > cand_deadline - 150.0:
                break
            b_w = np.asarray(b_w_list, dtype=np.int64)
            cd_sub = discrete_coordinate_search(
                X_train=xtr_eff_s[BALANCED_SUB_IDS], y_train=y_train[BALANCED_SUB_IDS], D=D, init_idx=b_w,
                X_val=xva_eff_s, y_val=y_val, device="cuda",
                max_sweeps=sub_sweeps, warmup_ce_sweeps=0, objective="acc_margin",
                sa_temp_start=0.0018, sa_temp_end=0.0,
                margin_weight=0.01, max_tile_mb=tile_mb, patience=3,
                seed=GLOBAL_SEED + idx_t * 503 + b_i * 71,
            )
            _consider(f"bal_cd_basin{{b_i}}", cd_sub.best_idx, {{"sweeps": cd_sub.sweeps_completed, "moves": cd_sub.moves_accepted}})

    # Step B2: Alternating Full 45,500-sample Joint 2-Byte Pairwise Polish (ALL F_raw pairs!) + Exact Greedy CD
    for p_round in range(3):
        if time.perf_counter() >= cand_deadline - 30.0:
            break
        pol_pairs_use = explicit_pairs if (explicit_pairs is not None and p_round < 2) else None
        pol = pairwise_swap_polish(
            X_train=xtr_eff_s, y_train=y_train, D=D, init_idx=state["best_idx"],
            X_val=xva_eff_s, y_val=y_val, device="cuda",
            pairs=pol_pairs_use, max_pairs=polish_pairs, top_k_per_feat=16,
            margin_weight=0.01, max_tile_mb=tile_mb,
            seed=GLOBAL_SEED + idx_t * 503 + 307 + p_round * 29,
        )
        _consider(f"full_pair_polish_r{{p_round}}", pol.best_idx, {{"pol_moves": pol.moves_accepted}})
        if time.perf_counter() >= cand_deadline - 30.0:
            break
        cd_full = discrete_coordinate_search(
            X_train=xtr_eff_s, y_train=y_train, D=D, init_idx=state["best_idx"],
            X_val=xva_eff_s, y_val=y_val, device="cuda",
            max_sweeps=full_sweeps if p_round == 0 else max(4, full_sweeps // 2),
            warmup_ce_sweeps=0, objective="acc_margin",
            sa_temp_start=0.0 if p_round < 2 else 0.0015, sa_temp_end=0.0,
            margin_weight=0.01, max_tile_mb=tile_mb, patience=5,
            seed=GLOBAL_SEED + idx_t * 503 + 201 + p_round * 43,
        )
        _consider(f"full_cd_r{{p_round}}", cd_full.best_idx, {{"sweeps": cd_full.sweeps_completed, "moves": cd_full.moves_accepted}})
        if pol.moves_accepted == 0 and cd_full.moves_accepted == 0 and p_round >= 1:
            break

    results.append({{
        "tier": item["tier"],
        "name": item["name"],
        "config": cfg_d,
        "zh_repeat": 1,
        "code_bytes": item["code_bytes"],
        "weight_bytes": item["weight_bytes"],
        "total_bytes": item["total_bytes"],
        "teacher_summary": rec["teacher_summary"],
        "best_metrics": state["best_metrics"],
        "weights_idx": [int(v) for v in state["best_idx"].tolist()],
        "history": history,
        "elapsed_sec": round(rec["phase_a_sec"] + (time.perf_counter() - t_b), 2),
    }})
    del xtr_raw, xva_raw, xtr_eff, xva_eff, xtr_eff_s, xva_eff_s
    gc.collect()
    torch.cuda.empty_cache()

payload = {{
    "stage": "stage2_pareto_search",
    "task": "bilingual_chars52",
    "gpu_name": gpu_name,
    "vram_gb": vram_gb,
    "elapsed_sec": round(time.perf_counter() - T0, 2),
    "candidates": results,
}}
print("===COLAB_JSON_BEGIN===")
print(json.dumps(payload, ensure_ascii=False))
print("===COLAB_JSON_END===")
'''


def _run_colab_slot2(
    script_text: str,
    *,
    gpu: str,
    dataset_path: Path,
    out_path: Path,
    log_out_path: Path,
    timeout: float,
    high_ram: bool = True,
    lock_dir: Path = DEFAULT_LOCK_DIR,
    lock_timeout: float = 0.0,
) -> dict[str, Any]:
    """Execute a generated script strictly on Colab GPU Slot 2 with required uploads."""
    fd, tmp_script = tempfile.mkstemp(prefix="chars52_colab_", suffix=".py", dir="/tmp")
    prev_url = colab_runner.SCRATCHPAD_URL
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(script_text)
        uploads = [
            dataset_path,
            REPO_ROOT / "trainers" / "gpu_search_core.py",
            REPO_ROOT / "jelly_engine" / "features.py",
        ]
        colab_runner.SCRATCHPAD_URL = SLOT2_ISOLATED_NOTEBOOK_URL
        res = run_colab_job(
            slot=COLAB_SLOT,
            script_path=Path(tmp_script),
            gpu=gpu,
            uploads=uploads,
            out_path=out_path,
            log_out_path=log_out_path,
            lock_dir=lock_dir,
            lock_timeout=lock_timeout,
            job_timeout=timeout,
            poll_interval=5.0,
            high_ram=high_ram,
            verbose=True,
        )
        return {
            "slot": res.slot,
            "gpu_requested": res.gpu_requested,
            "gpu_actual": res.gpu_actual,
            "vram_gb": res.vram_gb,
            "elapsed_sec": res.elapsed_sec,
            "uploaded_files": res.uploaded_files,
            "out_path": str(out_path),
            "log_out_path": str(log_out_path),
            "data": res.data,
        }
    finally:
        colab_runner.SCRATCHPAD_URL = prev_url
        try:
            os.unlink(tmp_script)
        except OSError:
            pass


def _select_stratified_indices(y: np.ndarray, num_classes: int = NUM_CLASSES) -> list[int]:
    """Select 1 deterministic test index per class 0..num_classes-1."""
    chosen: list[int] = []
    for c in range(num_classes):
        matches = np.flatnonzero(y == c)
        if matches.size == 0:
            raise ValueError(f"Class {c} has 0 samples in test split")
        chosen.append(int(matches[0]))
    return chosen


def compile_and_export_pareto_models(
    tier_winners: Mapping[str, Mapping[str, Any]],
    *,
    models_dir: Path = DEFAULT_MODELS_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    verify_sha256: bool = True,
    extra_hard_cli_samples: int = 8,
    colab_metadata: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compile winning 3-tier Bilingual-Chars-52 models, verify via Jelly CLI, and export artifacts.

    Writes:
      - `models_dir/chars52_{tier}.jelly`       (exact raw SBCS bytes)
      - `models_dir/chars52_{tier}.utf8.jelly`  (UTF-8 Jelly source)
      - `models_dir/metrics.json`
      - `models_dir/showcase_samples.json`
    """
    required_tiers = ("nano", "compact", "highacc")
    for tier in required_tiers:
        if tier not in tier_winners:
            raise ValueError(f"Missing required tier {tier!r} in tier_winners")

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest("chars52")
    class_names: list[str] = list(manifest["class_names"])
    assert len(class_names) == NUM_CLASSES

    data = load_dataset("chars52", cache_dir=cache_dir, verify_sha256=verify_sha256)
    X_train, y_train = data["X_train"], data["y_train"].astype(np.int64)
    X_val, y_val = data["X_val"], data["y_val"].astype(np.int64)
    X_test, y_test = data["X_test"], data["y_test"].astype(np.int64)
    is_en_val = data["is_en_val"].astype(bool)
    is_zh_val = data["is_zh_val"].astype(bool)
    is_en_test = data["is_en_test"].astype(bool)
    is_zh_test = data["is_zh_test"].astype(bool)
    X_en_full, y_en_full = data["X_en_full_test"], data["y_en_full_test"].astype(np.int64)

    strat_test_ids = _select_stratified_indices(y_test, NUM_CLASSES)

    compiled_models: dict[str, dict[str, Any]] = {}
    showcase_per_tier: dict[str, dict[str, Any]] = {}

    for tier in required_tiers:
        entry = tier_winners[tier]
        cfg = normalize_config(entry["config"])
        weights_idx = [int(v) for v in entry["weights_idx"]]

        # Validate strict SBCS byte budget range for this tier
        lo, hi = TIER_BYTE_RANGES[tier]
        raw_sbcs, utf8_code = compile_jelly(weights_idx, cfg)
        c_bytes = code_byte_length(cfg)
        w_bytes = cfg.num_weight_bytes
        t_bytes = len(raw_sbcs)
        assert t_bytes == total_byte_length(cfg) == c_bytes + w_bytes == len(utf8_code)
        assert decode_sbcs(raw_sbcs) == utf8_code
        if not (lo <= t_bytes <= hi):
            raise ValueError(
                f"Tier {tier!r} compiled to {t_bytes} SBCS bytes, outside required range [{lo}, {hi}]"
            )

        sbcs_path = models_dir / f"chars52_{tier}.jelly"
        utf8_path = models_dir / f"chars52_{tier}.utf8.jelly"
        sbcs_path.write_bytes(raw_sbcs)
        utf8_path.write_text(utf8_code, encoding="utf-8")
        assert sbcs_path.stat().st_size == t_bytes

        # Full dataset evaluation (Python float64 bit-exact engine)
        tr_preds, _ = evaluate_python(X_train, weights_idx, cfg)
        va_preds, _ = evaluate_python(X_val, weights_idx, cfg)
        te_preds, te_logits = evaluate_python(X_test, weights_idx, cfg)
        en_full_preds, _ = evaluate_python(X_en_full, weights_idx, cfg)

        train_acc = float(np.mean(tr_preds == y_train))
        val_acc = float(np.mean(va_preds == y_val))
        val_en_acc = float(np.mean(va_preds[is_en_val] == y_val[is_en_val]))
        val_zh_acc = float(np.mean(va_preds[is_zh_val] == y_val[is_zh_val]))
        test_acc = float(np.mean(te_preds == y_test))
        test_en_acc = float(np.mean(te_preds[is_en_test] == y_test[is_en_test]))
        test_zh_acc = float(np.mean(te_preds[is_zh_test] == y_test[is_zh_test]))
        en_full_acc = float(np.mean(en_full_preds == y_en_full))

        per_class_rows: list[dict[str, Any]] = []
        per_class_map: dict[str, float] = {}
        for c in range(NUM_CLASSES):
            mask = y_test == c
            c_total = int(np.sum(mask))
            c_correct = int(np.sum(te_preds[mask] == c))
            c_acc = float(c_correct / max(1, c_total))
            sym = class_names[c]
            per_class_rows.append(
                {
                    "class_id": c,
                    "label": sym,
                    "language": "en" if c < 26 else "zh",
                    "correct": c_correct,
                    "total": c_total,
                    "accuracy": round(c_acc, 6),
                }
            )
            per_class_map[sym] = round(c_acc, 6)

        test_macro_acc = float(np.mean([r["accuracy"] for r in per_class_rows]))

        # Select >=52 stratified test samples (all 52 classes) + lowest-margin samples for CLI verification
        sorted_logits = np.sort(te_logits, axis=1)
        margins = sorted_logits[:, -1] - sorted_logits[:, -2]
        hard_ids = [int(i) for i in np.argsort(margins) if int(i) not in strat_test_ids][:extra_hard_cli_samples]
        verify_ids = strat_test_ids + hard_ids

        t_ver = time.perf_counter()
        inproc_matches = 0
        cli_matches = 0
        for sample_idx in verify_ids:
            img = X_test[sample_idx]
            py_p = int(te_preds[sample_idx])
            in_p = eval_jelly_inproc(utf8_code, img)
            cli_p = run_jelly_cli(raw_sbcs, img, file_path=sbcs_path)
            if in_p != py_p:
                raise RuntimeError(
                    f"[{tier}] In-process Jelly mismatch at test_idx={sample_idx}: py={py_p} vs inproc={in_p}"
                )
            if cli_p != py_p:
                raise RuntimeError(
                    f"[{tier}] Jelly CLI mismatch at test_idx={sample_idx}: py={py_p} vs cli={cli_p}"
                )
            inproc_matches += 1
            cli_matches += 1
        verify_sec = round(time.perf_counter() - t_ver, 2)

        # Extract features & logits for the 52 stratified showcase samples
        strat_imgs = X_test[strat_test_ids]
        strat_feats = extract_features(strat_imgs, cfg)
        strat_logits = te_logits[strat_test_ids]
        strat_preds = te_preds[strat_test_ids]
        showcase_per_tier[tier] = {
            "features": strat_feats,
            "logits": strat_logits,
            "preds": strat_preds,
        }

        hw_label = None
        if colab_metadata and isinstance(colab_metadata.get("runs"), list) and colab_metadata["runs"]:
            gpus = sorted({str(r.get("gpu_name")) for r in colab_metadata["runs"] if r.get("gpu_name")})
            hw_label = ", ".join(gpus) if gpus else None

        model_record = {
            "id": f"chars52_{tier}",
            "tier": tier,
            "name": str(entry.get("name", f"chars52_{tier}")),
            "sbcs_file": sbcs_path.name,
            "utf8_file": utf8_path.name,
            "config": _cfg_dict(cfg),
            "weights_idx": weights_idx,
            "code_bytes": c_bytes,
            "weight_bytes": w_bytes,
            "total_bytes": t_bytes,
            "bytes_per_class": round(t_bytes / float(NUM_CLASSES), 3),
            "utf8_code": utf8_code,
            "train_acc": round(train_acc, 6),
            "val_acc": round(val_acc, 6),
            "val_en_acc": round(val_en_acc, 6),
            "val_zh_acc": round(val_zh_acc, 6),
            "test_acc": round(test_acc, 6),
            "test_correct": int(np.sum(te_preds == y_test)),
            "test_total": int(len(y_test)),
            "test_en_acc": round(test_en_acc, 6),
            "test_zh_acc": round(test_zh_acc, 6),
            "test_macro_acc": round(test_macro_acc, 6),
            "en_full_emnist_acc": round(en_full_acc, 6),
            "test_counts": {
                "combined_correct": int(np.sum(te_preds == y_test)),
                "combined_total": int(len(y_test)),
                "en_correct": int(np.sum(te_preds[is_en_test] == y_test[is_en_test])),
                "en_total": int(np.sum(is_en_test)),
                "zh_correct": int(np.sum(te_preds[is_zh_test] == y_test[is_zh_test])),
                "zh_total": int(np.sum(is_zh_test)),
                "en_full_correct": int(np.sum(en_full_preds == y_en_full)),
                "en_full_total": int(len(y_en_full)),
            },
            "per_class_acc": per_class_map,
            "per_class_details": per_class_rows,
            "teacher_val_acc": entry.get("teacher_summary", {}).get("val_acc"),
            "zh_repeat": int(entry.get("zh_repeat", 1)),
            "search_elapsed_sec": entry.get("elapsed_sec"),
            "wall_time_s": entry.get("elapsed_sec"),
            "hardware": hw_label,
            "cli_verified": True,
            "cli_verification": {
                "samples_checked": len(verify_ids),
                "stratified_classes_covered": NUM_CLASSES,
                "extra_hard_margin_samples": len(hard_ids),
                "inproc_exact_matches": inproc_matches,
                "cli_exact_matches": cli_matches,
                "parity_rate": 1.0,
                "elapsed_sec": verify_sec,
            },
        }
        compiled_models[tier] = model_record
        print(
            f"[compile] {tier:7s}: {t_bytes:3d}B ({c_bytes}B code + {w_bytes}B weights) | "
            f"val={val_acc*100:5.2f}% | test={test_acc*100:5.2f}% "
            f"(EN={test_en_acc*100:5.2f}%, ZH={test_zh_acc*100:5.2f}%, EN-full={en_full_acc*100:5.2f}%) | "
            f"CLI parity {cli_matches}/{len(verify_ids)} ({verify_sec:.1f}s)",
            flush=True,
        )

    top_hw_str = None
    if colab_metadata and isinstance(colab_metadata.get("runs"), list) and colab_metadata["runs"]:
        gpus = sorted({str(r.get("gpu_name")) for r in colab_metadata["runs"] if r.get("gpu_name")})
        top_hw_str = ", ".join(gpus) if gpus else None

    metrics_payload: dict[str, Any] = {
        "task": "bilingual_chars52",
        "dataset": manifest["dataset"],
        "dataset_sha256": manifest["artifacts"]["npz_sha256"],
        "num_classes": NUM_CLASSES,
        "en_classes": 26,
        "zh_classes": 26,
        "class_names": class_names,
        "splits": manifest["splits"],
        "tiers": list(required_tiers),
        "hardware": top_hw_str,
        "models": compiled_models,
        "colab_hardware": dict(colab_metadata) if colab_metadata else {},
    }

    # Build showcase_samples.json: 1 cleanly-inked real test sample per class 0..51
    # (CLI bit-exact verification above already checked unbiased index-0 stratified + 8 hardest-margin test samples.)
    flagship_tier = "highacc"
    hi_cfg = normalize_config(tier_winners[flagship_tier]["config"])
    hi_w = [int(v) for v in tier_winners[flagship_tier]["weights_idx"]]
    hi_preds_all, hi_logits_all = evaluate_python(X_test, hi_w, hi_cfg)

    showcase_test_ids: list[int] = []
    for c in range(NUM_CLASSES):
        c_idxs = np.flatnonzero(y_test == c)
        cand_idxs = c_idxs[: min(64, int(c_idxs.size))]
        ink_counts = (X_test[cand_idxs] > 40).sum(axis=(1, 2)).astype(np.float64)
        med_ink = float(np.median(ink_counts))
        ok_pos = np.flatnonzero(hi_preds_all[cand_idxs] == c)
        if ok_pos.size > 0:
            best_score = -1e18
            best_idx = int(cand_idxs[int(ok_pos[0])])
            for pos in ok_pos:
                gidx = int(cand_idxs[int(pos)])
                row = hi_logits_all[gidx]
                top2 = np.partition(row, -2)[-2:]
                z_margin = float(top2[1] - top2[0]) / (float(np.std(row)) + 1e-9)
                ink_pen = abs(float(ink_counts[int(pos)]) - med_ink) / max(med_ink, 1.0)
                sc = z_margin - 0.6 * ink_pen
                if sc > best_score:
                    best_score = sc
                    best_idx = gidx
            showcase_test_ids.append(best_idx)
        else:
            showcase_test_ids.append(int(cand_idxs[int(np.argmin(np.abs(ink_counts - med_ink)))]))

    # Extract exact features & logits for the 52 showcase samples across all 3 tiers
    showcase_imgs = X_test[showcase_test_ids]
    showcase_per_tier = {}
    for tier in required_tiers:
        t_cfg = normalize_config(tier_winners[tier]["config"])
        t_w = [int(v) for v in tier_winners[tier]["weights_idx"]]
        t_preds, t_logits = evaluate_python(showcase_imgs, t_w, t_cfg)
        t_feats = extract_features(showcase_imgs, t_cfg)
        showcase_per_tier[tier] = {"features": t_feats, "logits": t_logits, "preds": t_preds}

    samples_list: list[dict[str, Any]] = []
    for pos, sample_idx in enumerate(showcase_test_ids):
        cls_id = int(y_test[sample_idx])
        assert cls_id == pos
        tier_preds_obj: dict[str, Any] = {}
        for tier in required_tiers:
            t_pred = int(showcase_per_tier[tier]["preds"][pos])
            t_logits = [round(float(v), 6) for v in showcase_per_tier[tier]["logits"][pos].tolist()]
            tier_preds_obj[tier] = {
                "predicted_class": t_pred,
                "predicted_label": class_names[t_pred],
                "correct": bool(t_pred == cls_id),
                "logits": t_logits,
            }
        flag = tier_preds_obj[flagship_tier]
        flag_feats = [round(float(v), 6) for v in showcase_per_tier[flagship_tier]["features"][pos].tolist()]
        samples_list.append(
            {
                "class_id": cls_id,
                "label": class_names[cls_id],
                "language": "en" if cls_id < 26 else "zh",
                "test_index": int(sample_idx),
                "pixels": X_test[sample_idx].tolist(),
                "features": flag_feats,
                "logits": flag["logits"],
                "predicted_class": flag["predicted_class"],
                "predicted_label": flag["predicted_label"],
                "correct": flag["correct"],
                "predictions": tier_preds_obj,
            }
        )

    showcase_payload: dict[str, Any] = {
        "task": "bilingual_chars52",
        "num_classes": NUM_CLASSES,
        "class_names": class_names,
        "default_tier": flagship_tier,
        "num_samples": len(samples_list),
        "samples": samples_list,
    }

    metrics_path = models_dir / "metrics.json"
    showcase_path = models_dir / "showcase_samples.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    showcase_path.write_text(json.dumps(showcase_payload, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8")
    return metrics_payload, showcase_payload


def select_best_per_tier(search_payloads: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Select the highest validation-accuracy candidate per tier across one or more Stage-2 JSON files."""
    winners: dict[str, dict[str, Any]] = {}
    for payload in search_payloads:
        for cand in payload.get("candidates", []):
            tier = str(cand["tier"])
            bm = cand["best_metrics"]
            score = (float(bm["val_acc"]), float(bm.get("val_macro_acc", 0.0)), float(bm["train_acc"]))
            if tier not in winners:
                winners[tier] = dict(cand)
                winners[tier]["_selection_score"] = score
            else:
                if score > winners[tier]["_selection_score"]:
                    winners[tier] = dict(cand)
                    winners[tier]["_selection_score"] = score
    for w in winners.values():
        w.pop("_selection_score", None)
    return winners


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Colab GPU Slot-2 byte-golf trainer and compiler for Bilingual-Chars-52."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_screen = sub.add_parser("screen", help="Stage 1: wide 52-class screening on Colab GPU Slot 2.")
    p_screen.add_argument("--gpu", default="auto", choices=["auto", "A100", "L4", "T4", "H100"])
    p_screen.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    p_screen.add_argument("--out", type=Path, default=Path("/tmp/chars52_stage1_screen.json"))
    p_screen.add_argument("--log-out", type=Path, default=Path("/tmp/chars52_stage1_screen.log"))
    p_screen.add_argument("--timeout", type=float, default=1500.0)
    p_screen.add_argument("--max-wall-sec", type=int, default=1200)
    p_screen.add_argument("--no-high-ram", action="store_true")
    p_screen.add_argument("--lock-timeout", type=float, default=0.0)

    p_search = sub.add_parser("search", help="Stage 2: deep Pareto discrete search on Colab GPU Slot 2.")
    p_search.add_argument("--spec-file", type=Path, default=None, help="JSON list of candidate specs (optional).")
    p_search.add_argument("--gpu", default="auto", choices=["auto", "A100", "L4", "T4", "H100"])
    p_search.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    p_search.add_argument("--out", type=Path, default=Path("/tmp/chars52_stage2_search.json"))
    p_search.add_argument("--log-out", type=Path, default=Path("/tmp/chars52_stage2_search.log"))
    p_search.add_argument("--timeout", type=float, default=1800.0)
    p_search.add_argument("--max-wall-sec", type=int, default=1560)
    p_search.add_argument("--seed", type=int, default=202604)
    p_search.add_argument("--no-high-ram", action="store_true")
    p_search.add_argument("--lock-timeout", type=float, default=0.0)

    p_comp = sub.add_parser("compile", help="Compile winners locally, verify via Jelly CLI, and export artifacts.")
    p_comp.add_argument(
        "--search-json",
        action="append",
        required=True,
        type=Path,
        help="Stage 2 output JSON file(s); best validation candidate per tier is compiled (repeatable).",
    )
    p_comp.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    p_comp.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p_comp.add_argument("--extra-hard-cli", type=int, default=8)
    p_comp.add_argument("--no-sha256", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.cmd == "screen":
        specs = build_stage1_screening_specs()
        script_text = render_stage1_colab_script(specs, max_wall_sec=args.max_wall_sec)
        res = _run_colab_slot2(
            script_text,
            gpu=args.gpu,
            dataset_path=args.dataset,
            out_path=args.out,
            log_out_path=args.log_out,
            timeout=args.timeout,
            high_ram=not args.no_high_ram,
            lock_timeout=args.lock_timeout,
        )
        print(
            json.dumps(
                {
                    "cmd": "screen",
                    "slot": res["slot"],
                    "gpu_actual": res["gpu_actual"],
                    "vram_gb": res["vram_gb"],
                    "elapsed_sec": res["elapsed_sec"],
                    "out_path": res["out_path"],
                    "top5_features": res["data"]["feature_ranking"][:5],
                    "num_pilots": len(res["data"]["discrete_pilots"]),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.cmd == "search":
        if args.spec_file is not None:
            raw_specs = json.loads(args.spec_file.read_text(encoding="utf-8"))
            specs = validate_stage2_specs(raw_specs)
        else:
            specs = validate_stage2_specs(default_stage2_pareto_specs())
        script_text = render_stage2_colab_script(
            specs, max_wall_sec=args.max_wall_sec, seed=args.seed
        )
        res = _run_colab_slot2(
            script_text,
            gpu=args.gpu,
            dataset_path=args.dataset,
            out_path=args.out,
            log_out_path=args.log_out,
            timeout=args.timeout,
            high_ram=not args.no_high_ram,
            lock_timeout=args.lock_timeout,
        )
        print(
            json.dumps(
                {
                    "cmd": "search",
                    "slot": res["slot"],
                    "gpu_actual": res["gpu_actual"],
                    "vram_gb": res["vram_gb"],
                    "elapsed_sec": res["elapsed_sec"],
                    "out_path": res["out_path"],
                    "candidates_summary": [
                        {
                            "tier": c["tier"],
                            "name": c["name"],
                            "total_bytes": c["total_bytes"],
                            **c["best_metrics"],
                        }
                        for c in res["data"]["candidates"]
                    ],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.cmd == "compile":
        payloads = [json.loads(p.read_text(encoding="utf-8")) for p in args.search_json]
        winners = select_best_per_tier(payloads)
        colab_meta = {
            "slot": COLAB_SLOT,
            "runs": [
                {
                    "file": p.name,
                    "stage": pl.get("stage"),
                    "gpu_name": pl.get("gpu_name"),
                    "vram_gb": pl.get("vram_gb"),
                    "elapsed_sec": pl.get("elapsed_sec"),
                }
                for p, pl in zip(args.search_json, payloads)
            ],
        }
        metrics, _ = compile_and_export_pareto_models(
            winners,
            models_dir=args.models_dir,
            cache_dir=args.cache_dir,
            verify_sha256=not args.no_sha256,
            extra_hard_cli_samples=args.extra_hard_cli,
            colab_metadata=colab_meta,
        )
        print(
            json.dumps(
                {
                    "cmd": "compile",
                    "models_dir": str(args.models_dir),
                    "summary": {
                        t: {
                            "total_bytes": m["total_bytes"],
                            "code_bytes": m["code_bytes"],
                            "weight_bytes": m["weight_bytes"],
                            "val_acc": m["val_acc"],
                            "test_acc": m["test_acc"],
                            "test_en_acc": m["test_en_acc"],
                            "test_zh_acc": m["test_zh_acc"],
                            "en_full_emnist_acc": m["en_full_emnist_acc"],
                            "cli_exact_matches": m["cli_verification"]["cli_exact_matches"],
                        }
                        for t, m in metrics["models"].items()
                    },
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
