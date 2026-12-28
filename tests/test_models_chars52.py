"""Tiered byte-budget, accuracy, and bit-exact Jelly CLI equivalence tests for Bilingual-Chars-52.

Fast Tier 1/2 checks (always run, no `.npz` dataset cache required):
  - Compiled `.jelly` raw SBCS byte counts (`nano`, `compact`, `highacc`), strict
    Pareto ordering, delimiter-free weight indices (`0..249`), and compiler round-trip
    equality against `models/chars52/metrics.json`.
  - Complete reproducibility metadata schema (`JellyTemplateConfig`, Colab Slot-2
    GPU/VRAM record, 52-class EN+ZH accuracy breakdown, CLI parity verification counts).
  - Real `jelly f` binary CLI & in-process `jelly.jelly_eval` parity across stratified
    EN+ZH samples from `models/chars52/showcase_samples.json` for all three tiers.
  - Trainer guardrails: strict Colab Slot 2 ownership, bytecode-compilable Colab scripts,
    and strictly zero test-split leakage in `trainers/train_chars52.py`.

Dataset-backed full-split test (runs automatically when local cache exists,
skips cleanly in offline CI environments without `bilingual_chars52.npz`):
  - Exact reproduction of `test_acc` (8,190 combined), `test_en_acc` (6,500 A-Z),
    `test_zh_acc` (1,690 CASIA-HWDB), and `en_full_emnist_acc` (20,800 EMNIST Letters),
    plus real `jelly f` CLI verification on the smallest-margin test edge cases.
"""

from __future__ import annotations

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
from trainers.train_chars52 import (
    COLAB_SLOT,
    DEFAULT_DATASET_PATH,
    NUM_CLASSES,
    SLOT2_ISOLATED_NOTEBOOK_URL,
    TIER_BYTE_RANGES,
    build_stage1_screening_specs,
    default_stage2_pareto_specs,
    render_stage1_colab_script,
    render_stage2_colab_script,
    validate_stage2_specs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models" / "chars52"
METRICS_PATH = MODELS_DIR / "metrics.json"
SHOWCASE_PATH = MODELS_DIR / "showcase_samples.json"
TIER_ORDER = ("nano", "compact", "highacc")

EXPECTED_CLASS_NAMES = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    "中", "文", "人", "大", "天", "日", "月", "山", "水", "火", "木", "金", "土",
    "心", "手", "口", "目", "田", "力", "学", "生", "国", "家", "爱", "和", "平",
]

MIN_TEST_ACC_THRESHOLDS = {
    "nano": 0.52,
    "compact": 0.65,
    "highacc": 0.74,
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
# 1. Exact SBCS Byte Budgets, Compilation Round-Trip, and Delimiter Safety
# ---------------------------------------------------------------------------


def test_chars52_artifacts_exist_and_exact_sbcs_bytes(metrics_data: dict) -> None:
    sizes: list[int] = []
    for tier in TIER_ORDER:
        info = metrics_data["models"][tier]
        jelly_path = MODELS_DIR / info["sbcs_file"]
        utf8_path = MODELS_DIR / info["utf8_file"]
        assert jelly_path.exists(), f"Missing compiled SBCS binary: {jelly_path}"
        assert utf8_path.exists(), f"Missing UTF-8 Jelly source: {utf8_path}"

        raw_disk = jelly_path.read_bytes()
        utf8_disk = utf8_path.read_text(encoding="utf-8")

        cfg = JellyTemplateConfig(**info["config"])
        assert cfg.C == NUM_CLASSES == 52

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

        lo, hi = TIER_BYTE_RANGES[tier]
        assert lo <= total_b <= hi, f"{tier}: {total_b}B outside target bounds [{lo}, {hi}]"
        sizes.append(total_b)

    assert sizes[0] < sizes[1] < sizes[2], f"Expected strict Pareto byte ordering, got {sizes}"


# ---------------------------------------------------------------------------
# 2. Metadata Reproducibility Schema & Pareto Accuracy Thresholds
# ---------------------------------------------------------------------------


def test_chars52_metrics_schema_and_pareto_thresholds(metrics_data: dict) -> None:
    assert metrics_data["task"] == "bilingual_chars52"
    assert metrics_data["num_classes"] == 52
    assert metrics_data["en_classes"] == 26
    assert metrics_data["zh_classes"] == 26
    assert metrics_data["class_names"] == EXPECTED_CLASS_NAMES

    colab = metrics_data["colab_hardware"]
    assert colab["slot"] == COLAB_SLOT == 2
    assert isinstance(colab.get("runs"), list) and len(colab["runs"]) >= 1
    assert all(isinstance(r.get("gpu_name"), str) and r["gpu_name"] for r in colab["runs"])
    assert all(float(r.get("vram_gb", 0.0)) > 0.0 for r in colab["runs"])
    assert all(float(r.get("elapsed_sec", 0.0)) > 0.0 for r in colab["runs"])

    val_accs: list[float] = []
    test_accs: list[float] = []
    for tier in TIER_ORDER:
        info = metrics_data["models"][tier]
        assert info["test_total"] == 8190
        assert info["val_acc"] >= MIN_TEST_ACC_THRESHOLDS[tier]
        assert info["test_acc"] >= MIN_TEST_ACC_THRESHOLDS[tier]
        assert 0.0 < info["test_en_acc"] <= 1.0
        assert 0.0 < info["test_zh_acc"] <= 1.0
        assert 0.0 < info["en_full_emnist_acc"] <= 1.0

        per_class = info["per_class_details"]
        assert len(per_class) == 52
        assert [row["label"] for row in per_class] == EXPECTED_CLASS_NAMES
        assert len(info["per_class_acc"]) == 52

        ver = info["cli_verification"]
        assert ver["stratified_classes_covered"] == 52
        assert ver["samples_checked"] >= 52
        assert ver["inproc_exact_matches"] == ver["samples_checked"]
        assert ver["cli_exact_matches"] == ver["samples_checked"]
        assert ver["parity_rate"] == 1.0

        val_accs.append(float(info["val_acc"]))
        test_accs.append(float(info["test_acc"]))

    assert val_accs[0] < val_accs[1] < val_accs[2], f"Expected monotonic val acc, got {val_accs}"
    assert test_accs[0] < test_accs[1] < test_accs[2], f"Expected monotonic test acc, got {test_accs}"
    assert metrics_data["models"]["highacc"]["test_en_acc"] >= 0.75
    assert metrics_data["models"]["highacc"]["test_zh_acc"] >= 0.69
    assert metrics_data["models"]["highacc"]["en_full_emnist_acc"] >= 0.75


# ---------------------------------------------------------------------------
# 3. Showcase Samples & Real `jelly f` Binary CLI Parity (Fast Tier 1/2)
# ---------------------------------------------------------------------------


def test_chars52_showcase_samples_and_real_jelly_cli_parity(
    metrics_data: dict, showcase_data: dict
) -> None:
    assert showcase_data["task"] == "bilingual_chars52"
    assert showcase_data["num_classes"] == 52
    assert showcase_data["class_names"] == EXPECTED_CLASS_NAMES
    samples = showcase_data["samples"]
    assert len(samples) == 52
    assert [s["class_id"] for s in samples] == list(range(52))
    assert [s["label"] for s in samples] == EXPECTED_CLASS_NAMES

    imgs = np.array([s["pixels"] for s in samples], dtype=np.uint8)
    assert imgs.shape == (52, 28, 28)
    # Every showcase sample must contain authentic white-on-black handwritten strokes
    assert np.all(imgs.max(axis=(1, 2)) >= 120)

    # Stratified EN + ZH subset (6 EN + 6 ZH = 12 classes) for brisk real `jelly f` CLI parity
    cli_sample_ids = [0, 6, 12, 18, 22, 25, 26, 28, 34, 45, 49, 50]

    for tier in TIER_ORDER:
        info = metrics_data["models"][tier]
        cfg = JellyTemplateConfig(**info["config"])
        weights_idx = info["weights_idx"]
        jelly_path = MODELS_DIR / info["sbcs_file"]
        utf8_code = info["utf8_code"]

        preds, logits = evaluate_python(imgs, weights_idx, cfg)
        feats = extract_features(imgs, cfg)

        for i, sample in enumerate(samples):
            stored = sample["predictions"][tier]
            assert int(preds[i]) == stored["predicted_class"]
            assert EXPECTED_CLASS_NAMES[int(preds[i])] == stored["predicted_label"]
            assert np.allclose(logits[i], stored["logits"], rtol=1e-5, atol=1e-4)
            if tier == showcase_data.get("default_tier", "highacc"):
                assert np.allclose(feats[i], sample["features"], rtol=1e-4, atol=1e-3)

        for i in cli_sample_ids:
            inproc_pred = eval_jelly_inproc(utf8_code, imgs[i])
            cli_pred = run_jelly_cli(b"", imgs[i], file_path=jelly_path)
            assert inproc_pred == int(preds[i]), f"{tier} sample {i}: inproc={inproc_pred} vs py={preds[i]}"
            assert cli_pred == int(preds[i]), f"{tier} sample {i}: cli={cli_pred} vs py={preds[i]}"


# ---------------------------------------------------------------------------
# 4. Trainer Slot-2 Guardrail, Script Compilation & Zero-Test-Leakage Check
# ---------------------------------------------------------------------------


def test_chars52_trainer_slot2_and_zero_test_leakage() -> None:
    assert COLAB_SLOT == 2
    assert "#create=true" in SLOT2_ISOLATED_NOTEBOOK_URL

    s1 = build_stage1_screening_specs()
    assert len(s1["feature_candidates"]) >= 60
    sc1 = render_stage1_colab_script(s1, max_wall_sec=900)
    compile(sc1, "<chars52_stage1>", "exec")

    s2 = validate_stage2_specs(default_stage2_pareto_specs())
    assert {c["tier"] for c in s2} == set(TIER_ORDER)
    sc2 = render_stage2_colab_script(s2, max_wall_sec=1200)
    compile(sc2, "<chars52_stage2>", "exec")

    for label, script in (("stage1", sc1), ("stage2", sc2)):
        code_lines = [
            line for line in script.splitlines()
            if not line.strip().startswith("#") and "ZERO TEST LEAKAGE" not in line
        ]
        body = "\n".join(code_lines)
        for forbidden in ("X_test", "y_test", "X_en_full_test", "y_en_full_test"):
            assert forbidden not in body, f"{label}: test symbol {forbidden!r} leaked into Colab script"


# ---------------------------------------------------------------------------
# 5. Full Held-Out Test Split Reproduction & Min-Margin CLI Edge Cases
# ---------------------------------------------------------------------------


def test_chars52_full_test_split_accuracy_and_min_margin_cli_parity(metrics_data: dict) -> None:
    if not DEFAULT_DATASET_PATH.exists():
        pytest.skip(f"Local dataset cache not present at {DEFAULT_DATASET_PATH}")

    with np.load(DEFAULT_DATASET_PATH, allow_pickle=False) as data:
        X_test = data["X_test"]
        y_test = data["y_test"].astype(np.int64)
        is_en_test = data["is_en_test"].astype(bool)
        is_zh_test = data["is_zh_test"].astype(bool)
        X_en_full = data["X_en_full_test"]
        y_en_full = data["y_en_full_test"].astype(np.int64)

    assert X_test.shape == (8190, 28, 28)
    assert X_en_full.shape == (20800, 28, 28)

    for tier in TIER_ORDER:
        info = metrics_data["models"][tier]
        cfg = JellyTemplateConfig(**info["config"])
        weights_idx = info["weights_idx"]
        jelly_path = MODELS_DIR / info["sbcs_file"]

        te_preds, te_logits = evaluate_python(X_test, weights_idx, cfg)
        en_full_preds, _ = evaluate_python(X_en_full, weights_idx, cfg)

        test_acc = float(np.mean(te_preds == y_test))
        test_en_acc = float(np.mean(te_preds[is_en_test] == y_test[is_en_test]))
        test_zh_acc = float(np.mean(te_preds[is_zh_test] == y_test[is_zh_test]))
        en_full_acc = float(np.mean(en_full_preds == y_en_full))

        assert int(np.sum(te_preds == y_test)) == info["test_correct"]
        assert abs(test_acc - info["test_acc"]) < 1e-5
        assert abs(test_en_acc - info["test_en_acc"]) < 1e-5
        assert abs(test_zh_acc - info["test_zh_acc"]) < 1e-5
        assert abs(en_full_acc - info["en_full_emnist_acc"]) < 1e-5

        # Verify real `jelly f` binary CLI parity on the 3 tightest-margin edge cases per tier
        sorted_logits = np.sort(te_logits, axis=1)
        margins = sorted_logits[:, -1] - sorted_logits[:, -2]
        hard_ids = [int(i) for i in np.argsort(margins)[:3]]
        for idx in hard_ids:
            cli_pred = run_jelly_cli(b"", X_test[idx], file_path=jelly_path)
            assert cli_pred == int(te_preds[idx]), (
                f"{tier} min-margin test idx={idx}: cli={cli_pred} vs py={te_preds[idx]}"
            )
