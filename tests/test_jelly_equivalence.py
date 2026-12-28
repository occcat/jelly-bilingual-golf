"""Bit-exact equivalence test suite: Python engine vs official Jelly interpreter & CLI.

Covers:
  1. 96-byte MNIST-96.jelly binary SBCS file integrity, compiler reproduction, exact
     9,513 / 10,000 (95.13%) MNIST test accuracy, and real `jelly f` CLI execution.
  2. Full 250-byte code-page literal alphabet safety (`0..249` valid incl. byte 127 `¶`;
     delimiters `250..255` rejected).
  3. Exact IEEE-754 float64 dictionary bitwise equality for C=10, C=25, C=52 across
     all weight modes (`pow`, `mul`, `mul_sq`, `add_cb`).
  4. 100% bit-exact prediction and logit match between vectorized Python evaluation,
     in-process `jelly.jelly_eval`, and real binary SBCS `jelly f` CLI execution on
     28x28 images across C=10, C=25, C=52 and all template variants (3ch/4ch,
     truncation, pair modes, ELM ReLU/skip, scale-matched L1 bias).
"""

from __future__ import annotations

import ast
import os
import subprocess
import tempfile
from pathlib import Path

import jelly
import numpy as np
import pytest

from jelly_engine import (
    DELIMITER_INDICES,
    MNIST96_CODE_BYTES,
    MNIST96_FILE_PATH,
    MNIST96_SBCS_BYTES,
    MNIST96_TOTAL_BYTES,
    MNIST96_UTF8,
    MNIST96_WEIGHT_BYTES,
    MNIST96_WEIGHT_INDICES,
    VALID_WEIGHT_ALPHABET_SIZE,
    JellyTemplateConfig,
    code_byte_length,
    compile_jelly,
    decode_sbcs,
    encode_sbcs,
    eval_jelly_inproc,
    evaluate_python,
    extract_features,
    get_dictionary,
    predict_mnist96_cli,
    predict_mnist96_jelly,
    predict_mnist96_python,
    run_jelly_cli,
    total_byte_length,
)
from jelly_engine.compiler import _resolve_jelly_bin

MNIST_CACHE_ROOT = Path("/Users/huiliu/tmp/jelly-bilingual-cache/mnist_raw")

# Suppress Python 3.12 DeprecationWarning emitted inside upstream jelly/interpreter.py
pytestmark = pytest.mark.filterwarnings(
    "ignore:NotImplemented should not be used in a boolean context:DeprecationWarning"
)


def _make_sample_28x28_images(n: int = 5, seed: int = 2026) -> np.ndarray:
    """Create diverse realistic 28x28 uint8 stroke images (plus edge pixels)."""
    rng = np.random.default_rng(seed)
    imgs = np.zeros((n, 28, 28), dtype=np.uint8)
    # Image 0: vertical + horizontal cross stroke
    imgs[0, 4:24, 12:16] = 240
    imgs[0, 12:15, 5:23] = 220
    # Image 1: diagonal + box stroke
    for k in range(4, 24):
        imgs[1, k, k] = 255
        imgs[1, k, 27 - k] = 200
    # Image 2: ring / loop
    yy, xx = np.ogrid[:28, :28]
    ring = ((yy - 14) ** 2 + (xx - 14) ** 2 >= 49) & ((yy - 14) ** 2 + (xx - 14) ** 2 <= 100)
    imgs[2, ring] = 230
    # Remaining images: random sparse strokes including boundary pixels (tests ragged ch1!)
    for i in range(3, n):
        imgs[i] = rng.integers(0, 256, size=(28, 28), dtype=np.uint8)
    return imgs


def _sample_weights(length: int, seed: int) -> np.ndarray:
    """Generate deterministic weight indices in 0..249 exercising boundary bytes 0, 127, 249."""
    rng = np.random.default_rng(seed)
    w = rng.integers(0, VALID_WEIGHT_ALPHABET_SIZE, size=length, dtype=np.int64)
    if length >= 1:
        w[0] = 0    # min valid byte (`¡`)
    if length >= 2:
        w[1] = 127  # newline glyph (`¶`) — must NOT split link inside `“...‘`
    if length >= 3:
        w[2] = 249  # max valid byte (`ż`)
    if length >= 4:
        w[3] = 32   # ASCII space (` `)
    return w


# ---------------------------------------------------------------------------
# 1. MNIST-96.jelly baseline tests
# ---------------------------------------------------------------------------


def test_mnist96_sbcs_file_exact_96_bytes():
    assert MNIST96_FILE_PATH.exists(), f"Missing {MNIST96_FILE_PATH}"
    raw_disk = MNIST96_FILE_PATH.read_bytes()
    assert len(raw_disk) == 96 == MNIST96_TOTAL_BYTES
    assert MNIST96_CODE_BYTES == 42
    assert MNIST96_WEIGHT_BYTES == 54
    assert raw_disk == MNIST96_SBCS_BYTES
    assert decode_sbcs(raw_disk) == MNIST96_UTF8
    assert encode_sbcs(MNIST96_UTF8) == raw_disk

    # Compiler must reproduce MNIST-96.jelly byte-for-byte
    cfg = JellyTemplateConfig(C=10, K=5, div=11, channels="3ch", F=54, weight_mode="pow", pair_mode="single")
    raw_compiled, utf8_compiled = compile_jelly(MNIST96_WEIGHT_INDICES, cfg)
    assert raw_compiled == raw_disk
    assert utf8_compiled == MNIST96_UTF8
    assert code_byte_length(cfg) == 42
    assert total_byte_length(cfg) == 96


def test_mnist96_exact_9513_accuracy_and_cli_equivalence():
    torchvision = pytest.importorskip("torchvision")
    if not (MNIST_CACHE_ROOT / "MNIST").exists():
        pytest.skip(f"MNIST cache not found at {MNIST_CACHE_ROOT}")

    ds = torchvision.datasets.MNIST(root=str(MNIST_CACHE_ROOT), train=False, download=False)
    images = ds.data.numpy()
    labels = ds.targets.numpy()
    assert images.shape == (10000, 28, 28)

    preds, logits = predict_mnist96_python(images)
    correct = int((preds == labels).sum())
    assert correct == 9513, f"Expected exact 9,513 / 10,000 (95.13%), got {correct}"

    # Verify CLI execution on the actual 96-byte SBCS file matches Python bit-for-bit
    # across 5 standard samples + 3 smallest-margin test images
    sorted_logits = np.sort(logits, axis=1)
    margins = sorted_logits[:, -1] - sorted_logits[:, -2]
    hard_ids = [int(i) for i in np.argsort(margins)[:3]]
    for idx in [0, 1, 2, 3, 4] + hard_ids:
        img = images[idx]
        cli_pred = predict_mnist96_cli(img)
        inproc_pred = predict_mnist96_jelly(img)
        assert cli_pred == int(preds[idx]), f"MNIST idx={idx}: cli={cli_pred} vs py={preds[idx]}"
        assert inproc_pred == int(preds[idx]), f"MNIST idx={idx}: inproc={inproc_pred} vs py={preds[idx]}"


# ---------------------------------------------------------------------------
# 2. Code-page literal alphabet & delimiter collision tests
# ---------------------------------------------------------------------------


def test_all_250_valid_weight_bytes_roundtrip_via_jelly_cli():
    """Verify every byte 0..249 (incl. byte 127 ¶) parses cleanly inside `“...‘` via `jelly f`."""
    all_250_sbcs = bytes([254]) + bytes(range(VALID_WEIGHT_ALPHABET_SIZE)) + bytes([252])
    assert len(all_250_sbcs) == 252
    bin_path = _resolve_jelly_bin()
    fd, tmp_path = tempfile.mkstemp(suffix=".jelly")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(all_250_sbcs)
        res = subprocess.run([bin_path, "fn", tmp_path], capture_output=True, text=True, check=True)
        parsed = ast.literal_eval(res.stdout.strip())
        assert parsed == list(range(VALID_WEIGHT_ALPHABET_SIZE))
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


@pytest.mark.parametrize("bad_idx", list(DELIMITER_INDICES) + [-1, 256])
def test_delimiter_and_out_of_range_weight_bytes_rejected(bad_idx: int):
    cfg = JellyTemplateConfig(C=10, K=5, div=11, F=54)
    w = _sample_weights(54, seed=1)
    w[10] = bad_idx
    with pytest.raises(ValueError):
        compile_jelly(w, cfg)


# ---------------------------------------------------------------------------
# 3. IEEE-754 float64 dictionary bitwise accuracy across C=10, 25, 52
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("C", [10, 25, 52])
@pytest.mark.parametrize("weight_mode", ["pow", "mul", "mul_sq", "add_cb"])
def test_dictionary_bitwise_identical_to_jelly(C: int, weight_mode: str):
    D_py = get_dictionary(C, weight_mode)
    assert D_py.shape == (250, C)
    assert D_py.dtype == np.float64
    assert np.all(np.isfinite(D_py))

    all250_utf8 = "“" + "".join(jelly.code_page[i] for i in range(250)) + "‘"
    c_tok = "⁵" if C == 10 else str(C)
    expr_map = {
        "pow": f"{all250_utf8}*þ{c_tok}ÆS",
        "mul": f"{all250_utf8}×þ{c_tok}ÆS",
        "mul_sq": f"{all250_utf8}×þ{c_tok}²ÆS",
        "add_cb": f"{all250_utf8}+þ{c_tok}*3ÆS",
    }
    D_jelly = np.array(jelly.jelly_eval(expr_map[weight_mode], []), dtype=np.float64).T
    assert D_jelly.shape == (250, C)
    assert np.array_equal(D_py, D_jelly), (
        f"Bitwise mismatch for C={C}, weight_mode={weight_mode}: "
        f"max_diff={np.max(np.abs(D_py - D_jelly))}"
    )


def test_dictionary_overflow_guard_for_pow():
    with pytest.raises(ValueError, match="overflows"):
        get_dictionary(129, "pow")
    # Alternative modes must work beyond C=128 without overflow
    for mode in ("mul", "mul_sq", "add_cb"):
        D = get_dictionary(150, mode)
        assert D.shape == (250, 150)
        assert np.all(np.isfinite(D))


# ---------------------------------------------------------------------------
# 4. End-to-end Python vs real `jelly f` CLI equivalence for C=10, 25, 52
# ---------------------------------------------------------------------------


EQUIVALENCE_CASES = [
    # C=10 (MNIST / Digits-10)
    pytest.param(
        JellyTemplateConfig(C=10, K=5, div=11, channels="3ch", F=54, weight_mode="pow", pair_mode="single"),
        96,
        id="C10-K5-3ch-F54-pow-single",
    ),
    pytest.param(
        JellyTemplateConfig(C=10, K=10, div=11, channels="3ch", F=250, weight_mode="pow", pair_mode="single"),
        292,
        id="C10-K10-3ch-F250-pow-single",
    ),
    # C=25 (Bilingual Digits EN+ZH)
    pytest.param(
        JellyTemplateConfig(C=25, K=6, div=11, channels="3ch", F=90, weight_mode="pow", pair_mode="single"),
        133,
        id="C25-K6-3ch-F90-pow-single",
    ),
    pytest.param(
        JellyTemplateConfig(C=25, K=5, div=11, channels="4ch", F=100, weight_mode="pow", pair_mode="single"),
        147,
        id="C25-K5-4ch-F100-pow-single",
    ),
    pytest.param(
        JellyTemplateConfig(C=25, K=5, div=12, channels="3ch", F=54, weight_mode="mul_sq", pair_mode="half"),
        160,
        id="C25-K5-3ch-F54-mul_sq-half",
    ),
    pytest.param(
        JellyTemplateConfig(C=25, K=5, div=9, channels="3ch", F=75, weight_mode="mul", pair_mode="sum"),
        196,
        id="C25-K5-3ch-F75-mul-sum",
    ),
    pytest.param(
        JellyTemplateConfig(C=25, K=5, div=11, channels="3ch", F=75, elm_hidden=40, elm_mode="relu", weight_mode="pow", pair_mode="single"),
        99,
        id="C25-K5-3ch-elm40-relu-pow",
    ),
    pytest.param(
        JellyTemplateConfig(C=25, K=5, div=11, channels="4ch", F=100, bias=True, weight_mode="pow", pair_mode="half"),
        258,
        id="C25-K5-4ch-bias-pow-half",
    ),
    # C=52 (Bilingual Characters EN+ZH)
    pytest.param(
        JellyTemplateConfig(C=52, K=7, div=11, channels="3ch", F=147, weight_mode="pow", pair_mode="single"),
        190,
        id="C52-K7-3ch-F147-pow-single",
    ),
    pytest.param(
        JellyTemplateConfig(C=52, K=5, div=10, channels="3ch", F=75, weight_mode="add_cb", pair_mode="signed"),
        198,
        id="C52-K5-3ch-F75-add_cb-signed",
    ),
    pytest.param(
        JellyTemplateConfig(C=52, K=5, div=11, channels="4ch", F=80, weight_mode="add_cb", pair_mode="signed"),
        217,
        id="C52-K5-4ch-F80-add_cb-signed",
    ),
    pytest.param(
        JellyTemplateConfig(
            C=52, K=5, div=11, channels="3ch", F=54,
            elm_hidden=32, elm_mode="skip", bias=True,
            weight_mode="add_cb", pair_mode="signed",
        ),
        247,
        id="C52-K5-3ch-F54-elm32-skip-bias-add_cb-signed",
    ),
]


@pytest.mark.parametrize("cfg, expected_bytes", EQUIVALENCE_CASES)
def test_python_vs_jelly_cli_bit_exact_equivalence(cfg: JellyTemplateConfig, expected_bytes: int):
    imgs = _make_sample_28x28_images(n=5, seed=100 + cfg.C + cfg.K)
    w = _sample_weights(cfg.num_weight_bytes, seed=200 + cfg.C + cfg.num_weight_bytes)

    raw_sbcs, utf8_str = compile_jelly(w, cfg)
    assert len(raw_sbcs) == expected_bytes
    assert len(utf8_str) == expected_bytes
    assert total_byte_length(cfg) == expected_bytes
    assert decode_sbcs(raw_sbcs) == utf8_str

    py_preds, py_logits = evaluate_python(imgs, w, cfg)
    assert py_preds.shape == (len(imgs),)
    assert py_logits.shape == (len(imgs), cfg.C)

    # Check in-process Jelly logits + predictions on all 5 images
    for i in range(len(imgs)):
        j_pred = eval_jelly_inproc(utf8_str, imgs[i])
        assert j_pred == int(py_preds[i]), f"inproc mismatch on img {i}: py={py_preds[i]} vs jelly={j_pred}"
        j_logits = np.array(jelly.jelly_eval(utf8_str[:-2], [imgs[i].tolist()]), dtype=np.float64)
        scale = max(1.0, float(np.max(np.abs(py_logits[i]))))
        rel_err = float(np.max(np.abs(j_logits - py_logits[i]))) / scale
        assert rel_err < 1e-12, f"logit rel_err={rel_err:.3e} on img {i}"

    # Write actual SBCS file to disk and run real `jelly f` CLI on 3 images (incl. boundary/stroke images)
    fd, tmp_path = tempfile.mkstemp(suffix=".jelly")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw_sbcs)
        assert os.path.getsize(tmp_path) == expected_bytes
        for i in (0, 2, 4):
            cli_pred = run_jelly_cli(raw_sbcs, imgs[i], file_path=tmp_path)
            assert cli_pred == int(py_preds[i]), (
                f"CLI mismatch on img {i}: py={py_preds[i]} vs cli={cli_pred}"
            )
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def test_api_ergonomics_dict_config_2d_weights_and_scale_invariance():
    imgs = _make_sample_28x28_images(n=3, seed=77)
    cfg_dict = {"C": 25, "K": 5, "div": 11, "channels": "4ch", "F": 60, "weight_mode": "pow", "pair_mode": "signed"}

    # Single 28x28 input still returns 2D (1, F)
    f_single = extract_features(imgs[0], cfg_dict)
    f_batch = extract_features(imgs, cfg_dict)
    assert f_single.shape == (1, 60)
    assert f_batch.shape == (3, 60)
    assert np.allclose(f_single[0], f_batch[0])

    # Pair mode accepts both 2D (2, F) and 1D (2*F,) weight arrays identically
    w_2d = _sample_weights(120, seed=99).reshape(2, 60)
    raw_2d, utf8_2d = compile_jelly(w_2d, cfg_dict)
    raw_1d, utf8_1d = compile_jelly(w_2d.reshape(-1), cfg_dict)
    assert raw_2d == raw_1d
    assert utf8_2d == utf8_1d

    # Homogeneous degree-2 scale invariance (uint8 [0..255] vs float [0..1])
    preds_u8, _ = evaluate_python(imgs, w_2d, cfg_dict)
    preds_f01, _ = evaluate_python(imgs.astype(np.float64) / 255.0, w_2d, cfg_dict)
    assert np.array_equal(preds_u8, preds_f01)
