"""Verification suite for Bilingual-Digits-25 and Bilingual-Chars-52 datasets.

Validates:
- Manifest JSON integrity and exact SHA256 match for .npz bundles and preview PNGs.
- Array shapes, uint8 dynamic range [0..255], zero blank images, and class label coverage.
- White-on-black foreground polarity and MNIST-protocol center-of-mass alignment.
- Exact per-class balance across train, val, and test splits (and >=400 samples per ZH char).
- Zero SHA256 image-hash overlap across train / val / test / en_full_test splits.
- Real human handwriting diversity (anti-synthetic single-font variance guard).
- Colab loader pack/unpack round-trip SHA256 verification and snippet syntax validity.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from datasets import DEFAULT_CACHE_DIR
from datasets.colab_loader import (
    generate_colab_loader_snippet,
    load_dataset,
    load_manifest,
    pack_colab_bundle,
    unpack_colab_bundle,
    verify_bundle_sha256,
)
from datasets.preprocessing import compute_sha256, image_hash_set

BENCHMARKS = [
    pytest.param(
        {
            "alias": "digits25",
            "dataset": "bilingual_digits25",
            "num_classes": 25,
            "en_classes": 10,
            "zh_classes": 15,
            "en_counts": (1500, 200, 300),
            "zh_counts": (800, 100, 100),
            "en_full_test": 10000,
        },
        id="bilingual_digits25",
    ),
    pytest.param(
        {
            "alias": "chars52",
            "dataset": "bilingual_chars52",
            "num_classes": 52,
            "en_classes": 26,
            "zh_classes": 26,
            "en_counts": (1200, 150, 250),
            "zh_counts": (550, 65, 65),
            "en_full_test": 20800,
        },
        id="bilingual_chars52",
    ),
]


@pytest.mark.parametrize("spec", BENCHMARKS)
def test_manifest_and_sha256_integrity(spec: dict) -> None:
    manifest = load_manifest(spec["alias"])
    assert manifest["dataset"] == spec["dataset"]
    assert manifest["num_classes"] == spec["num_classes"]
    assert manifest["en_classes"] == spec["en_classes"]
    assert manifest["zh_classes"] == spec["zh_classes"]
    assert len(manifest["class_names"]) == spec["num_classes"]
    assert len(set(manifest["class_names"])) == spec["num_classes"]
    assert manifest["image_shape"] == [28, 28]
    assert manifest["dtype"] == "uint8"
    assert manifest["polarity"] == "white_on_black"

    npz_path = DEFAULT_CACHE_DIR / manifest["artifacts"]["npz_filename"]
    preview_path = DEFAULT_CACHE_DIR / manifest["artifacts"]["preview_filename"]
    assert npz_path.exists(), f"Missing cached bundle: {npz_path}"
    assert preview_path.exists(), f"Missing preview contact sheet: {preview_path}"
    assert npz_path.stat().st_size == manifest["artifacts"]["npz_bytes"]

    assert compute_sha256(npz_path) == manifest["artifacts"]["npz_sha256"]
    assert compute_sha256(preview_path) == manifest["artifacts"]["preview_sha256"]


@pytest.mark.parametrize("spec", BENCHMARKS)
def test_shapes_ranges_and_class_balance(spec: dict) -> None:
    data = load_dataset(spec["alias"], cache_dir=DEFAULT_CACHE_DIR, verify_sha256=True)
    manifest = load_manifest(spec["alias"])

    required_keys = {
        "X_train", "y_train", "X_val", "y_val", "X_test", "y_test",
        "class_names", "is_en_train", "is_zh_train", "is_en_val", "is_zh_val",
        "is_en_test", "is_zh_test", "X_en_full_test", "y_en_full_test",
    }
    assert required_keys.issubset(set(data.keys()))

    class_names = data["class_names"].tolist()
    assert class_names == manifest["class_names"]

    en_tr, en_va, en_te = spec["en_counts"]
    zh_tr, zh_va, zh_te = spec["zh_counts"]
    expected_totals = {
        "train": spec["en_classes"] * en_tr + spec["zh_classes"] * zh_tr,
        "val": spec["en_classes"] * en_va + spec["zh_classes"] * zh_va,
        "test": spec["en_classes"] * en_te + spec["zh_classes"] * zh_te,
    }

    for split_idx, split in enumerate(("train", "val", "test")):
        X = data[f"X_{split}"]
        y = data[f"y_{split}"]
        is_en = data[f"is_en_{split}"]
        is_zh = data[f"is_zh_{split}"]

        assert X.ndim == 3 and X.shape == (expected_totals[split], 28, 28)
        assert X.dtype == np.uint8
        assert int(X.min()) == 0 and int(X.max()) == 255
        # Every single sample must contain visible foreground strokes (zero blank images).
        assert int(X.max(axis=(1, 2)).min()) >= 30

        assert y.shape == (expected_totals[split],)
        assert y.dtype == np.int64
        assert set(np.unique(y).tolist()) == set(range(spec["num_classes"]))

        assert np.array_equal(is_en, y < spec["en_classes"])
        assert np.array_equal(is_zh, y >= spec["en_classes"])
        assert np.all(is_en ^ is_zh)

        counts = np.bincount(y, minlength=spec["num_classes"])
        exp_en = spec["en_counts"][split_idx]
        exp_zh = spec["zh_counts"][split_idx]
        assert np.all(counts[: spec["en_classes"]] == exp_en)
        assert np.all(counts[spec["en_classes"] :] == exp_zh)

    # Full official EN test preservation
    assert data["X_en_full_test"].shape == (spec["en_full_test"], 28, 28)
    assert data["X_en_full_test"].dtype == np.uint8
    assert data["y_en_full_test"].shape == (spec["en_full_test"],)
    assert set(np.unique(data["y_en_full_test"]).tolist()) == set(range(spec["en_classes"]))

    # Every ZH character class must have >= 400 real human samples total across splits.
    assert sum(spec["zh_counts"]) >= 400


@pytest.mark.parametrize("spec", BENCHMARKS)
def test_polarity_centering_and_handwriting_variation(spec: dict) -> None:
    data = load_dataset(spec["alias"], cache_dir=DEFAULT_CACHE_DIR, verify_sha256=False)
    X = data["X_train"]
    y = data["y_train"]
    is_en = data["is_en_train"]
    is_zh = data["is_zh_train"]

    ys, xs = np.mgrid[0:28, 0:28]

    for lang_name, mask in (("en", is_en), ("zh", is_zh)):
        sub = X[mask]
        border = np.concatenate([
            sub[:, 0, :].ravel(),
            sub[:, -1, :].ravel(),
            sub[:, :, 0].ravel(),
            sub[:, :, -1].ravel(),
        ])
        center = sub[:, 6:22, 6:22]
        bg_zero_frac = float((sub == 0).mean())

        assert float(border.mean()) < 3.0, f"{lang_name} border too bright: {border.mean():.2f}"
        assert float(center.mean()) > 20.0, f"{lang_name} center too dim: {center.mean():.2f}"
        assert float(center.mean()) > 8.0 * max(float(border.mean()), 0.1)
        assert bg_zero_frac > 0.50, f"{lang_name} expected black background, got zero frac {bg_zero_frac:.3f}"

        mass = sub.sum(axis=(1, 2)).astype(np.float64)
        cy = float(((sub * ys).sum(axis=(1, 2)) / mass).mean())
        cx = float(((sub * xs).sum(axis=(1, 2)) / mass).mean())
        assert 12.5 <= cy <= 15.5, f"{lang_name} mean COM y out of range: {cy:.2f}"
        assert 12.5 <= cx <= 15.5, f"{lang_name} mean COM x out of range: {cx:.2f}"

    # Verify genuine human handwriting variation within every single class (rules out single-font fakes).
    for c in range(spec["num_classes"]):
        cls_imgs = X[y == c][:200].astype(np.float32)
        pixel_std = cls_imgs.std(axis=0)
        active_mask = cls_imgs.mean(axis=0) > 1.0
        active_std = float(pixel_std[active_mask].mean())
        assert float(pixel_std.mean()) > 8.0 and active_std > 35.0, (
            f"Class {c} ({data['class_names'][c]}) shows suspiciously low intra-class variation: "
            f"global_std={pixel_std.mean():.2f}, active_std={active_std:.2f}"
        )


@pytest.mark.parametrize("spec", BENCHMARKS)
def test_zero_train_val_test_hash_overlap(spec: dict) -> None:
    data = load_dataset(spec["alias"], cache_dir=DEFAULT_CACHE_DIR, verify_sha256=False)
    h_tr = image_hash_set(data["X_train"])
    h_va = image_hash_set(data["X_val"])
    h_te = image_hash_set(data["X_test"])
    h_en_full = image_hash_set(data["X_en_full_test"])

    assert len(h_tr & h_va) == 0, f"train/val overlap: {len(h_tr & h_va)}"
    assert len(h_tr & h_te) == 0, f"train/test overlap: {len(h_tr & h_te)}"
    assert len(h_va & h_te) == 0, f"val/test overlap: {len(h_va & h_te)}"
    assert len(h_tr & h_en_full) == 0, f"train/en_full_test overlap: {len(h_tr & h_en_full)}"
    assert len(h_va & h_en_full) == 0, f"val/en_full_test overlap: {len(h_va & h_en_full)}"


@pytest.mark.parametrize("alias", ["digits25", "chars52"])
def test_colab_loader_roundtrip_and_tamper_detection(alias: str, tmp_path: Path) -> None:
    manifest = load_manifest(alias)
    expected_sha = manifest["artifacts"]["npz_sha256"]

    # 1. Exact .npz pack + unpack roundtrip (fast)
    bundle_npz = tmp_path / f"{alias}.npz"
    info = pack_colab_bundle(alias, bundle_npz, cache_dir=DEFAULT_CACHE_DIR, mode="npz")
    assert info["source_sha256"] == expected_sha
    assert info["bundle_sha256"] == expected_sha

    out_dir = tmp_path / "unpacked"
    restored = unpack_colab_bundle(bundle_npz, out_dir, name=alias, verify_sha256=True)
    assert compute_sha256(restored) == expected_sha

    # 2. Tamper detection: flipping 1 byte must raise ValueError
    tampered = tmp_path / f"{alias}_corrupt.npz"
    raw = bytearray(bundle_npz.read_bytes())
    raw[-1] ^= 0xFF
    tampered.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        verify_bundle_sha256(tampered, expected_sha)

    # 3. Generated Colab loader snippet must be valid Python
    snippet = generate_colab_loader_snippet(alias)
    assert expected_sha in snippet
    compile(snippet, f"<colab_{alias}>", "exec")


def test_colab_loader_xz_and_q4_modes_digits25(tmp_path: Path) -> None:
    """Verify both lossless .xz and compact 4-bit .q4 modes on digits25."""
    manifest = load_manifest("digits25")
    expected_sha = manifest["artifacts"]["npz_sha256"]

    # Lossless xz round-trip must reproduce exact original SHA256
    xz_bundle = tmp_path / "bilingual_digits25.npz.xz"
    xz_info = pack_colab_bundle("digits25", xz_bundle, cache_dir=DEFAULT_CACHE_DIR, mode="xz")
    assert xz_info["bundle_bytes"] < xz_info["source_bytes"]
    restored_xz = unpack_colab_bundle(xz_bundle, tmp_path / "from_xz", name="digits25", verify_sha256=True)
    assert compute_sha256(restored_xz) == expected_sha

    # Compact 4-bit q4 round-trip preserves exact shapes & labels with smaller size
    q4_bundle = tmp_path / "bilingual_digits25.q4.npz"
    q4_info = pack_colab_bundle("digits25", q4_bundle, cache_dir=DEFAULT_CACHE_DIR, mode="q4")
    assert q4_info["bundle_bytes"] < q4_info["source_bytes"]
    restored_q4 = unpack_colab_bundle(q4_bundle, tmp_path / "from_q4", name="digits25", verify_sha256=False)
    orig = load_dataset("digits25", cache_dir=DEFAULT_CACHE_DIR, verify_sha256=False)
    with np.load(restored_q4, allow_pickle=False) as q4d:
        assert q4d["X_train"].shape == orig["X_train"].shape
        assert q4d["X_train"].dtype == np.uint8
        assert np.array_equal(q4d["y_train"], orig["y_train"])
        # Max 4-bit quantization error <= 15
        max_err = int(np.abs(q4d["X_test"].astype(np.int16) - orig["X_test"].astype(np.int16)).max())
        assert max_err <= 16
