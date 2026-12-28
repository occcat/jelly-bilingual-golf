"""Tier-1 unit tests for `trainers/gpu_search_core.py` and `trainers/colab_runner.py`.

Runs fast (< 5s on CPU) with synthetic multi-class problems and OS-level fcntl
lock verification — zero network or live browser calls required.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from trainers.colab_runner import (
    ColabOutputParseError,
    SlotBusyError,
    SlotLock,
    build_arg_parser,
    extract_json_block,
    is_other_slot_locked,
)
from trainers.gpu_search_core import (
    SearchConfig,
    build_trig_dictionary,
    discrete_coordinate_search,
    evaluate_discrete_float64,
    expand_features_for_budget,
    fit_linear_teacher,
    matching_pursuit_init,
    optimize_soft_dictionary,
    pair_mode_to_budget,
    pairwise_swap_polish,
    score_feature_candidates,
    search_jelly_weights,
    select_device,
)


def _make_synthetic_discrete_problem(
    n_train: int = 360,
    n_val: int = 120,
    n_features: int = 18,
    n_classes: int = 10,
    vocab_size: int = 64,
    noise_std: float = 0.25,
    seed: int = 11,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    D = build_trig_dictionary(n_classes, vocab_size=vocab_size, mode="pow_sin")
    true_idx = rng.integers(2, vocab_size, size=n_features, dtype=np.int64)
    W_true = D[true_idx]
    X_train = rng.standard_normal((n_train, n_features))
    X_val = rng.standard_normal((n_val, n_features))
    y_train = np.argmax(X_train @ W_true + noise_std * rng.standard_normal((n_train, n_classes)), axis=1)
    y_val = np.argmax(X_val @ W_true + noise_std * rng.standard_normal((n_val, n_classes)), axis=1)
    return X_train, y_train, X_val, y_val, D, true_idx


# ---------------------------------------------------------------------------
# Dictionary & Multi-Byte Budget Tests
# ---------------------------------------------------------------------------


def test_trig_dictionary_exact_python_bigint() -> None:
    for C in (10, 25, 52):
        D = build_trig_dictionary(C, vocab_size=250, mode="pow_sin")
        assert D.shape == (250, C)
        assert D.dtype == np.float64
        assert np.all(np.isfinite(D))
        assert np.all(D[0] == 0.0)
        # Spot-check exact arbitrary-precision big-int exponentiation before math.sin
        for v in (2, 73, 249):
            for c in (0, C // 2, C - 1):
                expected = math.sin(float(int(v) ** (c + 1)))
                assert D[v, c] == expected


def test_pair_mode_budget_expansion_and_float64_eval() -> None:
    rng = np.random.default_rng(3)
    X = rng.standard_normal((40, 8))
    D = build_trig_dictionary(12, vocab_size=40, mode="mul_sin")
    b1 = rng.integers(0, 40, size=8)
    b2 = rng.integers(0, 40, size=8)
    weights_2b = np.concatenate([b1, b2])

    for mode, expected_mult, expected_alpha in (
        ("single", 1, 1.0),
        ("signed", 2, -1.0),
        ("half", 2, 0.5),
        ("sum", 2, 1.0),
    ):
        bpf, alpha = pair_mode_to_budget(mode)
        assert bpf == expected_mult
        assert alpha == expected_alpha
        X_exp = expand_features_for_budget(X, bytes_per_feature=bpf, pair_alpha=alpha)
        assert X_exp.shape == (40, 8 * expected_mult)
        if bpf == 2:
            W_eff = D[b1] + alpha * D[b2]
            logits_ref = X @ W_eff
            y_ref = np.argmax(logits_ref, axis=1)
            ev = evaluate_discrete_float64(X, y_ref, D, weights_2b, bytes_per_feature=2, pair_alpha=alpha)
            assert ev["accuracy"] == 1.0
            assert ev["correct"] == 40


# ---------------------------------------------------------------------------
# Continuous Linear Teacher & Candidate Scoring Tests
# ---------------------------------------------------------------------------


def test_linear_teacher_ceiling_and_candidate_ranking() -> None:
    X_tr, y_tr, X_va, y_va, _, _ = _make_synthetic_discrete_problem(
        n_train=700, n_val=200, n_features=14, n_classes=12, noise_std=0.1, seed=21
    )
    teacher = fit_linear_teacher(
        X_tr, y_tr, X_va, y_va, num_classes=12, device="cpu", fit_bias=False, ce_steps=60, ce_wd=1e-2
    )
    assert teacher.W.shape == (14, 12)
    assert teacher.bias is None
    assert teacher.val_acc >= 0.85
    assert teacher.train_acc >= 0.90
    assert teacher.ce_val_acc >= teacher.ridge_val_acc

    # Pure noise features should rank strictly below informative features
    rng = np.random.default_rng(99)
    X_tr_noise = rng.standard_normal(X_tr.shape)
    X_va_noise = rng.standard_normal(X_va.shape)
    ranked = score_feature_candidates(
        {"informative": (X_tr, X_va), "noise": (X_tr_noise, X_va_noise)},
        y_train=y_tr,
        y_val=y_va,
        num_classes=12,
        device="cpu",
        ce_steps=40,
    )
    assert ranked[0]["name"] == "informative"
    assert ranked[0]["val_acc"] > ranked[1]["val_acc"] + 0.5


# ---------------------------------------------------------------------------
# Soft-Dictionary Annealing & Matching Pursuit Tests
# ---------------------------------------------------------------------------


def test_matching_pursuit_and_soft_dictionary_annealing() -> None:
    X_tr, y_tr, X_va, y_va, D, _ = _make_synthetic_discrete_problem(
        n_train=360, n_val=120, n_features=16, n_classes=10, vocab_size=64, noise_std=0.2, seed=31
    )
    rng = np.random.default_rng(5)
    rand_idx = rng.integers(0, D.shape[0], size=X_tr.shape[1])
    rand_acc = evaluate_discrete_float64(X_va, y_va, D, rand_idx)["accuracy"]

    teacher = fit_linear_teacher(X_tr, y_tr, X_va, y_va, num_classes=10, device="cpu", ce_steps=40)
    mp_idx = matching_pursuit_init(X_tr, teacher.W, D, device="cpu", y_train=y_tr)
    mp_ev = evaluate_discrete_float64(X_va, y_va, D, mp_idx)
    assert mp_idx.shape == (X_tr.shape[1],)
    assert np.all((mp_idx >= 0) & (mp_idx < D.shape[0]))
    assert mp_ev["accuracy"] > rand_acc + 0.25

    soft = optimize_soft_dictionary(
        X_tr,
        y_tr,
        D,
        X_val=X_va,
        y_val=y_va,
        teacher_W=teacher.W,
        device="cpu",
        steps=100,
        batch_size=128,
        use_gumbel=True,
        seed=7,
    )
    assert soft.best_hard_idx.shape == (X_tr.shape[1],)
    assert soft.learned_logit_scale > 0.0
    assert soft.best_val_acc > rand_acc + 0.30


# ---------------------------------------------------------------------------
# Vectorized Coordinate Descent, Tiling, SA & Pairwise Polishing Tests
# ---------------------------------------------------------------------------


def test_coordinate_descent_strictly_improves_and_matches_float64() -> None:
    X_tr, y_tr, X_va, y_va, D, _ = _make_synthetic_discrete_problem(
        n_train=320, n_val=120, n_features=14, n_classes=10, vocab_size=64, noise_std=0.2, seed=41
    )
    rng = np.random.default_rng(13)
    init_idx = rng.integers(0, D.shape[0], size=X_tr.shape[1])
    init_tr = evaluate_discrete_float64(X_tr, y_tr, D, init_idx)["accuracy"]
    init_va = evaluate_discrete_float64(X_va, y_va, D, init_idx)["accuracy"]

    # Force multiple sample tiles by setting tiny max_tile_mb
    cd = discrete_coordinate_search(
        X_tr,
        y_tr,
        D,
        init_idx=init_idx,
        X_val=X_va,
        y_val=y_va,
        device="cpu",
        max_sweeps=6,
        warmup_ce_sweeps=1,
        sa_temp_start=0.003,
        sa_temp_end=0.0,
        max_tile_mb=0.05,
        seed=42,
    )
    assert cd.moves_accepted > 0
    assert cd.best_train_acc > init_tr + 0.30
    assert cd.best_val_acc > init_va + 0.25

    # Exact float64 verification agrees with GPU/CPU float32 search evaluation
    ev_tr = evaluate_discrete_float64(X_tr, y_tr, D, cd.best_idx)
    ev_va = evaluate_discrete_float64(X_va, y_va, D, cd.best_idx)
    assert abs(ev_tr["accuracy"] - cd.best_train_acc) < 0.02
    assert abs(ev_va["accuracy"] - cd.best_val_acc) < 0.02


def test_pairwise_polish_and_end_to_end_1byte_vs_2byte_search() -> None:
    # Continuous Gaussian W_true (not exact dictionary rows) so 2-byte budget shows clear gain
    rng = np.random.default_rng(55)
    N_tr, N_va, F, C, V = 360, 120, 14, 12, 80
    D = build_trig_dictionary(C, vocab_size=V, mode="pow_sin")
    W_true = rng.standard_normal((F, C))
    X_tr = rng.standard_normal((N_tr, F))
    X_va = rng.standard_normal((N_va, F))
    y_tr = np.argmax(X_tr @ W_true + 0.2 * rng.standard_normal((N_tr, C)), axis=1)
    y_va = np.argmax(X_va @ W_true + 0.2 * rng.standard_normal((N_va, C)), axis=1)

    res1 = search_jelly_weights(
        X_tr,
        y_tr,
        D,
        X_val=X_va,
        y_val=y_va,
        config=SearchConfig(
            bytes_per_feature=1,
            num_restarts=2,
            soft_steps=60,
            cd_sweeps=5,
            polish_pairs=10,
            polish_top_k=8,
            device="cpu",
            seed=17,
        ),
    )
    assert len(res1.weights_idx) == F
    assert res1.num_weight_bytes == F
    assert res1.train_eval_f64["accuracy"] > 0.30

    # Verify pairwise polish never regresses validation accuracy
    pol = pairwise_swap_polish(
        X_tr,
        y_tr,
        D,
        init_idx=res1.weights_idx,
        X_val=X_va,
        y_val=y_va,
        device="cpu",
        max_pairs=12,
        top_k_per_feat=8,
        seed=19,
    )
    assert pol.best_val_acc >= res1.val_eval_f64["accuracy"] - 1e-6

    # 2-byte signed pair search
    res2 = search_jelly_weights(
        X_tr,
        y_tr,
        D,
        X_val=X_va,
        y_val=y_va,
        config=SearchConfig(
            bytes_per_feature=2,
            pair_alpha=-1.0,
            num_restarts=2,
            soft_steps=60,
            cd_sweeps=5,
            polish_pairs=10,
            polish_top_k=8,
            device="cpu",
            seed=17,
        ),
    )
    assert len(res2.weights_idx) == 2 * F
    assert res2.num_weight_bytes == 2 * F
    assert res2.train_eval_f64["accuracy"] >= res1.train_eval_f64["accuracy"]
    # Confirm SearchResult serializes cleanly to JSON
    encoded = json.dumps(res2.to_dict())
    decoded = json.loads(encoded)
    assert decoded["num_weight_bytes"] == 2 * F


def test_accelerator_device_smoke_if_available() -> None:
    dev = select_device("auto")
    if dev.type == "cpu":
        pytest.skip("No GPU/MPS accelerator available on this host")
    X_tr, y_tr, X_va, y_va, D, _ = _make_synthetic_discrete_problem(
        n_train=200, n_val=80, n_features=10, n_classes=8, vocab_size=48, noise_std=0.2, seed=71
    )
    rng = np.random.default_rng(71)
    init_idx = rng.integers(0, D.shape[0], size=10)
    cd = discrete_coordinate_search(
        X_tr, y_tr, D, init_idx=init_idx, X_val=X_va, y_val=y_va, device=dev, max_sweeps=4, seed=71
    )
    assert cd.best_val_acc > 0.50


# ---------------------------------------------------------------------------
# Colab Runner 2-Slot Concurrency Lock & Parser Unit Tests (No Browser Calls)
# ---------------------------------------------------------------------------


def test_slot_lock_enforces_strict_concurrency_2(tmp_path: Path) -> None:
    # Slots outside {1, 2} must be rejected
    with pytest.raises(ValueError):
        SlotLock(slot=0, lock_dir=tmp_path)
    with pytest.raises(ValueError):
        SlotLock(slot=3, lock_dir=tmp_path)

    # Slots 1 and 2 can be acquired concurrently
    with SlotLock(slot=1, lock_dir=tmp_path, metadata={"owner": "digits"}) as lock1:
        assert lock1.lock_path.exists()
        assert not is_other_slot_locked(1, lock_dir=tmp_path)
        assert is_other_slot_locked(2, lock_dir=tmp_path)

        # Verify OS-level fcntl exclusivity from a separate child Python process
        probe_code = (
            "import sys; from pathlib import Path; "
            f"sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r}); "
            "from trainers.colab_runner import SlotLock, SlotBusyError; "
            f"lock = SlotLock(1, lock_dir=Path({str(tmp_path)!r}), timeout=0.0)\n"
            "try:\n"
            "    lock.acquire()\n"
            "    sys.exit(0)\n"
            "except SlotBusyError:\n"
            "    sys.exit(42)\n"
        )
        proc = subprocess.run([sys.executable, "-c", probe_code], capture_output=True, text=True)
        assert proc.returncode == 42, f"Expected child lock contention (42), got rc={proc.returncode} {proc.stderr}"

        # Slot 2 remains free and acquirable simultaneously
        with SlotLock(slot=2, lock_dir=tmp_path, metadata={"owner": "chars"}):
            assert is_other_slot_locked(1, lock_dir=tmp_path)
            assert is_other_slot_locked(2, lock_dir=tmp_path)

    # After exiting context, slot 1 is unlocked and re-acquirable
    assert not is_other_slot_locked(2, lock_dir=tmp_path)
    with SlotLock(slot=1, lock_dir=tmp_path):
        pass


def test_extract_json_block_and_cli_args() -> None:
    noisy_stdout = (
        "Epoch 1...\n"
        "===COLAB_JSON_BEGIN===\n{\"stale\": true}\n===COLAB_JSON_END===\n"
        "Epoch 2...\n"
        "===COLAB_JSON_BEGIN===\n{\"acc\": 0.9612, \"bytes\": 96}\n===COLAB_JSON_END===\n"
    )
    parsed = extract_json_block(noisy_stdout)
    assert parsed == {"acc": 0.9612, "bytes": 96}

    with pytest.raises(ColabOutputParseError):
        extract_json_block("no markers here")

    with pytest.raises(ColabOutputParseError):
        extract_json_block("===COLAB_JSON_BEGIN===\n{bad json\n===COLAB_JSON_END===")

    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--slot", "2",
            "--script", "train.py",
            "--upload", "data.npz",
            "--upload", "trainers/gpu_search_core.py",
            "--out", "res.json",
            "--gpu", "L4",
        ]
    )
    assert args.slot == 2
    assert args.gpu == "L4"
    assert len(args.upload) == 2

    with pytest.raises(SystemExit):
        parser.parse_args(["--slot", "3", "--script", "train.py"])
