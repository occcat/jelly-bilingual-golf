"""Tiered byte-size, accuracy, and bit-exact Jelly CLI equivalence tests for Bilingual-Digits-25.

Fast Tier 1/2 checks (always run, no `.npz` dataset cache required):
  - Compiled `.jelly` raw SBCS byte counts, strict Pareto ordering, SHA-256
    digests, delimiter-free weight indices (`0..249`), and compiler round-trip
    equality against `models/digits25/metrics.json`.
  - Complete reproducibility metadata schema (`JellyTemplateConfig`, Colab Slot-1
    GPU/VRAM record, 25-class EN+ZH accuracy table, bit-exact verification counts).
  - Real `jelly f` binary CLI & in-process `jelly.jelly_eval` parity across EN+ZH
    samples from `models/digits25/showcase_samples.json` for all three tiers.
  - Trainer guardrails: strict Colab Slot 1 ownership and zero test-split leakage
    in `trainers/train_digits25.py`.

Dataset-backed full-split test (runs automatically when local cache exists,
skips cleanly in offline CI environments without `bilingual_digits25.npz`):
  - Exact reproduction of `test_acc` (4,500 combined), `test_en_acc` (3,000),
    `test_zh_acc` (1,500), and `en_full_mnist10k_acc` (10,000) plus real `jelly f`
    CLI verification on the razor-thin smallest-margin test edge cases.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from jelly_engine import (
    VALID_WEIGHT_ALPHABET_SIZE,
    JellyTemplateConfig,
    code_byte_length,
    compile_jelly,
    decode_sbcs,
    encode_sbcs,
    eval_jelly_inproc,
    evaluate_python,
    extract_features,
    run_jelly_cli,
    total_byte_length,
)
from trainers.train_digits25 import (
    COLAB_SLOT_DIGITS25,
    DEFAULT_DATASET_PATH,
    TIER_BYTE_BOUNDS,
    TIER_ORDER,
    build_stage1_feature_grid,
    generate_colab_search_script,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models" / "digits25"
METRICS_PATH = MODELS_DIR / "metrics.json"
SHOWCASE_PATH = MODELS_DIR / "showcase_samples.json"

EXPECTED_CLASS_NAMES = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "零", "一", "二", "三", "四", "五", "六", "七", "八", "九",
    "十", "百", "千", "万", "亿",
]

MIN_TEST_ACC_THRESHOLDS = {
    "nano": 0.80,
    "compact": 0.88,
    "highacc": 0.92,
}

# Suppress upstream jelly/interpreter.py Python 3.12 DeprecationWarning
pytestmark = pytest.mark.filterwarnings(
    "ignore:NotImplemented should not be used in a boolean context:DeprecationWarning"
)


@pytest.fixture(scope="module")
def metrics_data() -> dict:
    assert METRICS_PATH.exists(), f"Missing {METRICS_PATH}"
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def showcase_data() -> dict:
    assert SHOWCASE_PATH.exists(), f"Missing {SHOWCASE_PATH}"
    return json.loads(SHOWCASE_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Exact SBCS Byte Size, Compilation Round-Trip, and Delimiter Safety
# ---------------------------------------------------------------------------


def test_digits25_artifacts_exist_and_exact_sbcs_bytes(metrics_data: dict) -> None:
    sizes: list[int] = []
    for tier in TIER_ORDER:
        info = metrics_data["models"][tier]
        jelly_path = MODELS_DIR / info["jelly_file"]
        utf8_path = MODELS_DIR / info["utf8_file"]
        assert jelly_path.exists(), f"Missing compiled SBCS binary: {jelly_path}"
        assert utf8_path.exists(), f"Missing UTF-8 Jelly source: {utf8_path}"

        raw_disk = jelly_path.read_bytes()
        utf8_disk = utf8_path.read_text(encoding="utf-8")

        cfg = JellyTemplateConfig(**info["template_config"])
        assert cfg.C == 25
        if tier == "nano":
            assert cfg.pair_mode == "single", "Nano tier must use 1-byte/feature pair_mode='single'"

        weights_idx = info["weights_idx"]
        assert len(weights_idx) == cfg.num_weight_bytes == info["weight_bytes"]
        assert all(isinstance(w, int) and 0 <= w < VALID_WEIGHT_ALPHABET_SIZE for w in weights_idx)

        raw_compiled, utf8_compiled = compile_jelly(weights_idx, cfg)
        assert raw_compiled == raw_disk, f"{tier}: on-disk SBCS differs from compile_jelly()"
        assert utf8_compiled == utf8_disk == info["utf8_code"]
        assert decode_sbcs(raw_disk) == utf8_disk
        assert encode_sbcs(utf8_disk) == raw_disk

        total_b = len(raw_disk)
        code_b = code_byte_length(cfg)
        assert total_b == info["total_bytes"] == total_byte_length(cfg) == code_b + info["weight_bytes"]
        assert code_b == info["code_bytes"]

        lo, hi = TIER_BYTE_BOUNDS[tier]
        assert lo <= total_b <= hi, f"{tier}: {total_b}B outside target bounds [{lo}, {hi}]"

        actual_sha = hashlib.sha256(raw_disk).hexdigest()
        assert actual_sha == info["sbcs_sha256"]
        sizes.append(total_b)

    assert sizes[0] < sizes[1] < sizes[2], f"Expected strict Pareto byte ordering, got {sizes}"


# ---------------------------------------------------------------------------
# 2. Metadata Reproducibility Schema & Pareto Accuracy Thresholds
# ---------------------------------------------------------------------------


def test_digits25_metrics_schema_and_pareto_thresholds(metrics_data: dict) -> None:
    assert metrics_data["task"] == "bilingual_digits25"
    assert metrics_data["num_classes"] == 25
    assert metrics_data["en_classes"] == 10
    assert metrics_data["zh_classes"] == 15
    assert metrics_data["class_names"] == EXPECTED_CLASS_NAMES

    colab = metrics_data["colab_run"]
    assert colab["slot"] == COLAB_SLOT_DIGITS25 == 1
    assert isinstance(colab["gpu_actual"], str) and len(colab["gpu_actual"]) > 0
    assert float(colab["vram_gb"]) > 0.0
    assert float(colab["search_wall_time_sec"]) > 0.0
    assert int(colab["stage1_candidates_screened"]) >= 50

    val_accs: list[float] = []
    test_accs: list[float] = []
    for tier in TIER_ORDER:
        info = metrics_data["models"][tier]
        assert info["test_total"] == 4500
        assert info["val_acc"] >= MIN_TEST_ACC_THRESHOLDS[tier]
        assert info["test_acc"] >= MIN_TEST_ACC_THRESHOLDS[tier]
        assert 0.0 < info["test_en_acc"] <= 1.0
        assert 0.0 < info["test_zh_acc"] <= 1.0
        assert 0.0 < info["en_full_mnist10k_acc"] <= 1.0

        per_class = info["per_class_test_accuracy"]
        assert len(per_class) == 25
        assert [row["label"] for row in per_class] == EXPECTED_CLASS_NAMES
        assert len(info["per_class_acc"]) == 25

        ver = info["verification"]
        assert ver["inproc_samples_checked"] == 4500
        assert ver["inproc_exact_matches"] == 4500
        assert ver["inproc_parity"] == 1.0
        assert ver["cli_samples_checked"] >= 50
        assert ver["cli_exact_matches"] == ver["cli_samples_checked"]
        assert ver["cli_parity"] == 1.0
        assert ver["cli_min_margin_samples_included"] >= 5

        val_accs.append(float(info["val_acc"]))
        test_accs.append(float(info["test_acc"]))

    assert val_accs[0] < val_accs[1] < val_accs[2], f"Expected monotonic val acc, got {val_accs}"
    assert test_accs[0] < test_accs[1] < test_accs[2], f"Expected monotonic test acc, got {test_accs}"
    assert metrics_data["models"]["highacc"]["test_en_acc"] >= 0.92
    assert metrics_data["models"]["highacc"]["test_zh_acc"] >= 0.90
    assert metrics_data["models"]["highacc"]["en_full_mnist10k_acc"] >= 0.93


# ---------------------------------------------------------------------------
# 3. Showcase Samples & Real `jelly f` Binary CLI Parity (Fast Tier 1/2)
# ---------------------------------------------------------------------------


def test_digits25_showcase_samples_and_real_jelly_cli_parity(
    metrics_data: dict, showcase_data: dict
) -> None:
    assert showcase_data["task"] == "bilingual_digits25"
    assert showcase_data["num_classes"] == 25
    assert showcase_data["class_names"] == EXPECTED_CLASS_NAMES
    samples = showcase_data["samples"]
    assert len(samples) == 25
    assert [s["class_id"] for s in samples] == list(range(25))
    assert [s["label"] for s in samples] == EXPECTED_CLASS_NAMES

    imgs = np.array([s["pixels"] for s in samples], dtype=np.uint8)
    assert imgs.shape == (25, 28, 28)
    # Every sample must contain real white-on-black foreground strokes
    assert np.all(imgs.max(axis=(1, 2)) >= 120)

    # Stratified subset (4 EN + 6 ZH = 10 classes) for brisk real `jelly f` CLI parity
    cli_sample_ids = [0, 3, 5, 8, 10, 11, 14, 18, 21, 24]

    for tier in TIER_ORDER:
        info = metrics_data["models"][tier]
        cfg = JellyTemplateConfig(**info["template_config"])
        weights_idx = info["weights_idx"]
        jelly_path = MODELS_DIR / info["jelly_file"]
        utf8_code = info["utf8_code"]

        preds, logits = evaluate_python(imgs, weights_idx, cfg)
        feats = extract_features(imgs, cfg)

        for i, sample in enumerate(samples):
            stored = sample["predictions"][tier]
            assert int(preds[i]) == stored["predicted_class"]
            assert EXPECTED_CLASS_NAMES[int(preds[i])] == stored["predicted_label"]
            assert np.allclose(logits[i], stored["logits"], rtol=1e-5, atol=1e-4)
            assert np.allclose(feats[i], stored["features"], rtol=1e-4, atol=1e-3)

        for i in cli_sample_ids:
            inproc_pred = eval_jelly_inproc(utf8_code, imgs[i])
            cli_pred = run_jelly_cli(b"", imgs[i], file_path=jelly_path)
            assert inproc_pred == int(preds[i]), f"{tier} sample {i}: inproc={inproc_pred} vs py={preds[i]}"
            assert cli_pred == int(preds[i]), f"{tier} sample {i}: cli={cli_pred} vs py={preds[i]}"


# ---------------------------------------------------------------------------
# 4. Trainer Slot-1 Guardrail & Strict Zero-Test-Leakage Verification
# ---------------------------------------------------------------------------


def test_digits25_trainer_slot1_and_zero_test_leakage() -> None:
    assert COLAB_SLOT_DIGITS25 == 1
    grid = build_stage1_feature_grid()
    assert len(grid) >= 60
    tiers_present = {row["tier_hints"][0] for row in grid}
    assert tiers_present == set(TIER_ORDER)

    script = generate_colab_search_script(seed=123, soft_time_budget_sec=600)
    ast.parse(script)
    # Strip comments/docstrings checking lines to confirm no test-split arrays are ever read
    code_lines = [
        line for line in script.splitlines()
        if not line.strip().startswith("#") and "STRICT ZERO-TEST-LEAKAGE" not in line
    ]
    code_body = "\n".join(code_lines)
    for forbidden in ("X_test", "y_test", "X_en_full_test", "y_en_full_test"):
        assert forbidden not in code_body, f"Test split symbol {forbidden!r} leaked into Colab script"


# ---------------------------------------------------------------------------
# 5. Full Held-Out Test Split Reproduction & Min-Margin CLI Edge Cases
# ---------------------------------------------------------------------------


def test_digits25_full_test_split_accuracy_and_min_margin_cli_parity(metrics_data: dict) -> None:
    if not DEFAULT_DATASET_PATH.exists():
        pytest.skip(f"Local dataset cache not present at {DEFAULT_DATASET_PATH}")

    with np.load(DEFAULT_DATASET_PATH, allow_pickle=False) as data:
        X_test = data["X_test"]
        y_test = data["y_test"].astype(np.int64)
        is_en_test = data["is_en_test"].astype(bool)
        is_zh_test = data["is_zh_test"].astype(bool)
        X_en_full = data["X_en_full_test"]
        y_en_full = data["y_en_full_test"].astype(np.int64)

    assert X_test.shape == (4500, 28, 28)
    assert X_en_full.shape == (10000, 28, 28)

    for tier in TIER_ORDER:
        info = metrics_data["models"][tier]
        cfg = JellyTemplateConfig(**info["template_config"])
        weights_idx = info["weights_idx"]
        jelly_path = MODELS_DIR / info["jelly_file"]

        te_preds, te_logits = evaluate_python(X_test, weights_idx, cfg)
        en10k_preds, _ = evaluate_python(X_en_full, weights_idx, cfg)

        test_acc = float(np.mean(te_preds == y_test))
        test_en_acc = float(np.mean(te_preds[is_en_test] == y_test[is_en_test]))
        test_zh_acc = float(np.mean(te_preds[is_zh_test] == y_test[is_zh_test]))
        en_full_acc = float(np.mean(en10k_preds == y_en_full))

        assert int(np.sum(te_preds == y_test)) == info["test_correct"]
        assert abs(test_acc - info["test_acc"]) < 1e-5
        assert abs(test_en_acc - info["test_en_acc"]) < 1e-5
        assert abs(test_zh_acc - info["test_zh_acc"]) < 1e-5
        assert abs(en_full_acc - info["en_full_mnist10k_acc"]) < 1e-5

        # Verify real `jelly f` binary CLI parity on the 3 tightest-margin edge cases
        sorted_logits = np.sort(te_logits, axis=1)
        margins = sorted_logits[:, -1] - sorted_logits[:, -2]
        hard_ids = [int(i) for i in np.argsort(margins)[:3]]
        for idx in hard_ids:
            cli_pred = run_jelly_cli(b"", X_test[idx], file_path=jelly_path)
            assert cli_pred == int(te_preds[idx]), (
                f"{tier} min-margin test idx={idx}: cli={cli_pred} vs py={te_preds[idx]}"
            )
