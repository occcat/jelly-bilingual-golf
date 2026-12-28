"""Build Bilingual-Digits-25: 10 EN Arabic digits (MNIST) + 15 ZH handwritten numerals (Chinese-MNIST).

Classes:
  0..9  : English/Arabic digits '0'..'9' from official MNIST (1,500 train / 200 val / 300 test per class,
          plus X_en_full_test / y_en_full_test preserving all 10,000 official MNIST test images).
  10..24: Authentic Chinese handwritten numerals '零','一','二','三','四','五','六','七','八','九',
          '十','百','千','万','亿' from Newcastle University Chinese-MNIST (15,000 images across
          100 real writers x 10 repetitions x 15 classes; writer-disjoint split:
          80 writers = 800 train / 10 writers = 100 val / 10 writers = 100 test per class).

All images are normalized to 28x28 uint8 [0..255], white foreground stroke on black 0 background,
MNIST-protocol aspect-preserving 20x20 inner box + 28x28 center-of-mass centering.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
import torchvision

from datasets import DEFAULT_CACHE_DIR
from datasets.preprocessing import (
    compute_sha256,
    image_hash_set,
    normalize_handwritten_image,
    save_contact_sheet,
)

FIGSHARE_CMNIST_RAW_URL = "https://ndownloader.figshare.com/files/18617384"

EN_DIGIT_NAMES = [str(i) for i in range(10)]
ZH_NUMERAL_NAMES = [
    "零", "一", "二", "三", "四", "五", "六", "七", "八", "九",
    "十", "百", "千", "万", "亿",
]
CLASS_NAMES_25 = EN_DIGIT_NAMES + ZH_NUMERAL_NAMES

EN_TRAIN_PER_CLASS = 1500
EN_VAL_PER_CLASS = 200
EN_TEST_PER_CLASS = 300

ZH_TRAIN_WRITERS = 80   # 80 * 10 = 800 / class
ZH_VAL_WRITERS = 10     # 10 * 10 = 100 / class
ZH_TEST_WRITERS = 10    # 10 * 10 = 100 / class

SEED = 20260401


def ensure_chinese_mnist_raw(cache_dir: Path) -> Path:
    """Ensure official Newcastle Figshare Chinese-MNIST raw 15,000 images are extracted."""
    raw_root = cache_dir / "raw" / "figshare_cmnist"
    extracted_dir = raw_root / "extracted_raw" / "Raw Dataset"
    if extracted_dir.exists() and len(list(extracted_dir.glob("*.jpg"))) == 15000:
        return extracted_dir

    raw_root.mkdir(parents=True, exist_ok=True)
    archive_path = raw_root / "raw.7z"
    if not archive_path.exists() or archive_path.stat().st_size < 2_000_000:
        print(f"Downloading official Newcastle Chinese-MNIST from {FIGSHARE_CMNIST_RAW_URL}...")
        req = urllib.request.Request(FIGSHARE_CMNIST_RAW_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(archive_path, "wb") as out:
            out.write(resp.read())

    out_dir = raw_root / "extracted_raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["7z", "x", "-y", f"-o{out_dir}", str(archive_path)], check=True, stdout=subprocess.DEVNULL)
    assert extracted_dir.exists() and len(list(extracted_dir.glob("*.jpg"))) == 15000, (
        f"Expected 15,000 Chinese-MNIST JPG files in {extracted_dir}"
    )
    return extracted_dir


def load_mnist_splits(cache_dir: Path, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Load official MNIST and create stratified balanced train/val/test + full 10k test."""
    tv_root = cache_dir / "raw" / "torchvision"
    m_train = torchvision.datasets.MNIST(str(tv_root), train=True, download=True)
    m_test = torchvision.datasets.MNIST(str(tv_root), train=False, download=True)

    raw_tr_x = m_train.data.numpy().astype(np.uint8)
    raw_tr_y = m_train.targets.numpy().astype(np.int64)
    raw_te_x = m_test.data.numpy().astype(np.uint8)
    raw_te_y = m_test.targets.numpy().astype(np.int64)

    test_hashes = image_hash_set(raw_te_x)
    seen_hashes = set(test_hashes)

    tr_x_list, tr_y_list = [], []
    va_x_list, va_y_list = [], []
    te_x_list, te_y_list = [], []

    for c in range(10):
        # Balanced test subset from official MNIST test set
        c_te_idx = np.where(raw_te_y == c)[0]
        rng.shuffle(c_te_idx)
        chosen_te = c_te_idx[:EN_TEST_PER_CLASS]
        te_x_list.append(raw_te_x[chosen_te])
        te_y_list.append(np.full(len(chosen_te), c, dtype=np.int64))

        # Train + Val from official MNIST train set, ensuring 0 hash overlap with test and each other
        c_tr_idx = np.where(raw_tr_y == c)[0]
        rng.shuffle(c_tr_idx)
        valid_tr = []
        for idx in c_tr_idx:
            h = hashlib.sha256(raw_tr_x[idx].tobytes()).digest()
            if h not in seen_hashes:
                seen_hashes.add(h)
                valid_tr.append(idx)
                if len(valid_tr) >= EN_TRAIN_PER_CLASS + EN_VAL_PER_CLASS:
                    break
        assert len(valid_tr) == EN_TRAIN_PER_CLASS + EN_VAL_PER_CLASS, (
            f"Not enough unique MNIST samples for class {c}"
        )
        tr_idx = np.array(valid_tr[:EN_TRAIN_PER_CLASS])
        va_idx = np.array(valid_tr[EN_TRAIN_PER_CLASS : EN_TRAIN_PER_CLASS + EN_VAL_PER_CLASS])
        tr_x_list.append(raw_tr_x[tr_idx])
        tr_y_list.append(np.full(len(tr_idx), c, dtype=np.int64))
        va_x_list.append(raw_tr_x[va_idx])
        va_y_list.append(np.full(len(va_idx), c, dtype=np.int64))

    return {
        "X_train": np.concatenate(tr_x_list, axis=0),
        "y_train": np.concatenate(tr_y_list, axis=0),
        "X_val": np.concatenate(va_x_list, axis=0),
        "y_val": np.concatenate(va_y_list, axis=0),
        "X_test": np.concatenate(te_x_list, axis=0),
        "y_test": np.concatenate(te_y_list, axis=0),
        "X_en_full_test": raw_te_x,
        "y_en_full_test": raw_te_y,
    }


def load_chinese_mnist_splits(
    cache_dir: Path,
    rng: np.random.Generator,
    existing_hashes: set[bytes],
) -> dict[str, np.ndarray]:
    """Load all 15,000 Chinese-MNIST images, normalize to MNIST protocol, and split writer-disjoint."""
    extracted_dir = ensure_chinese_mnist_raw(cache_dir)
    files = sorted(glob.glob(str(extracted_dir / "*.jpg")))
    pat = re.compile(r"Locate\{(\d+),(\d+),(\d+)\}\.jpg$")

    # Deterministic writer-disjoint split across 100 real writers (suite_id 1..100).
    writers = np.arange(1, 101, dtype=np.int64)
    rng.shuffle(writers)
    train_writers = set(writers[:ZH_TRAIN_WRITERS].tolist())
    val_writers = set(writers[ZH_TRAIN_WRITERS : ZH_TRAIN_WRITERS + ZH_VAL_WRITERS].tolist())
    test_writers = set(writers[ZH_TRAIN_WRITERS + ZH_VAL_WRITERS :].tolist())
    assert len(train_writers) == 80 and len(val_writers) == 10 and len(test_writers) == 10

    splits = {
        "train": ([], [], []),  # X, y, writer_id
        "val": ([], [], []),
        "test": ([], [], []),
    }

    # Normalize every image deterministically; verify zero cross-split byte-hash collision.
    split_hashes: dict[str, set[bytes]] = {"train": set(), "val": set(), "test": set()}

    for fpath in files:
        m = pat.search(os.path.basename(fpath))
        if not m:
            continue
        suite_id, _sample_id, code = map(int, m.groups())
        label = 10 + (code - 1)  # code 1..15 -> class 10..24
        with Image.open(fpath) as im:
            norm = normalize_handwritten_image(
                im,
                target_size=28,
                inner_box=20,
                invert=False,
                denoise_floor=12.0,
                com_target=14.0,
                contrast_percentile=92.0,
                gamma=0.78,
                min_stroke_px=2,
            )

        if suite_id in train_writers:
            sp = "train"
        elif suite_id in val_writers:
            sp = "val"
        else:
            sp = "test"

        h = hashlib.sha256(norm.tobytes()).digest()
        assert h not in existing_hashes, "Unexpected hash collision between EN and ZH images"
        split_hashes[sp].add(h)
        splits[sp][0].append(norm)
        splits[sp][1].append(label)
        splits[sp][2].append(suite_id)

    assert len(split_hashes["train"] & split_hashes["val"]) == 0, "ZH train/val hash overlap!"
    assert len(split_hashes["train"] & split_hashes["test"]) == 0, "ZH train/test hash overlap!"
    assert len(split_hashes["val"] & split_hashes["test"]) == 0, "ZH val/test hash overlap!"

    return {
        "X_train": np.stack(splits["train"][0], axis=0).astype(np.uint8),
        "y_train": np.array(splits["train"][1], dtype=np.int64),
        "w_train": np.array(splits["train"][2], dtype=np.int64),
        "X_val": np.stack(splits["val"][0], axis=0).astype(np.uint8),
        "y_val": np.array(splits["val"][1], dtype=np.int64),
        "w_val": np.array(splits["val"][2], dtype=np.int64),
        "X_test": np.stack(splits["test"][0], axis=0).astype(np.uint8),
        "y_test": np.array(splits["test"][1], dtype=np.int64),
        "w_test": np.array(splits["test"][2], dtype=np.int64),
        "train_writers": sorted(train_writers),
        "val_writers": sorted(val_writers),
        "test_writers": sorted(test_writers),
    }


def _shuffle_split(
    X: np.ndarray,
    y: np.ndarray,
    is_en: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    perm = rng.permutation(len(y))
    is_en_s = is_en[perm]
    return X[perm], y[perm], is_en_s, ~is_en_s


def build_digits25(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    manifest_path: Path | None = None,
    seed: int = SEED,
) -> dict:
    """Build Bilingual-Digits-25 .npz bundle, preview contact sheet, and JSON manifest."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if manifest_path is None:
        manifest_path = Path(__file__).resolve().parent / "digits25_manifest.json"

    rng = np.random.default_rng(seed)

    en = load_mnist_splits(cache_dir, rng)
    en_hashes = (
        image_hash_set(en["X_train"])
        | image_hash_set(en["X_val"])
        | image_hash_set(en["X_test"])
        | image_hash_set(en["X_en_full_test"])
    )
    zh = load_chinese_mnist_splits(cache_dir, rng, en_hashes)

    # Combine EN + ZH and shuffle each split deterministically.
    X_train_raw = np.concatenate([en["X_train"], zh["X_train"]], axis=0)
    y_train_raw = np.concatenate([en["y_train"], zh["y_train"]], axis=0)
    is_en_tr_raw = np.concatenate([
        np.ones(len(en["y_train"]), dtype=bool),
        np.zeros(len(zh["y_train"]), dtype=bool),
    ])
    X_train, y_train, is_en_train, is_zh_train = _shuffle_split(X_train_raw, y_train_raw, is_en_tr_raw, rng)

    X_val_raw = np.concatenate([en["X_val"], zh["X_val"]], axis=0)
    y_val_raw = np.concatenate([en["y_val"], zh["y_val"]], axis=0)
    is_en_va_raw = np.concatenate([
        np.ones(len(en["y_val"]), dtype=bool),
        np.zeros(len(zh["y_val"]), dtype=bool),
    ])
    X_val, y_val, is_en_val, is_zh_val = _shuffle_split(X_val_raw, y_val_raw, is_en_va_raw, rng)

    X_test_raw = np.concatenate([en["X_test"], zh["X_test"]], axis=0)
    y_test_raw = np.concatenate([en["y_test"], zh["y_test"]], axis=0)
    is_en_te_raw = np.concatenate([
        np.ones(len(en["y_test"]), dtype=bool),
        np.zeros(len(zh["y_test"]), dtype=bool),
    ])
    X_test, y_test, is_en_test, is_zh_test = _shuffle_split(X_test_raw, y_test_raw, is_en_te_raw, rng)

    # Final global zero-overlap verification across train / val / test.
    h_tr = image_hash_set(X_train)
    h_va = image_hash_set(X_val)
    h_te = image_hash_set(X_test)
    h_en_full = image_hash_set(en["X_en_full_test"])
    assert len(h_tr & h_va) == 0, "train/val overlap"
    assert len(h_tr & h_te) == 0, "train/test overlap"
    assert len(h_va & h_te) == 0, "val/test overlap"
    assert len(h_tr & h_en_full) == 0, "train/en_full_test overlap"
    assert len(h_va & h_en_full) == 0, "val/en_full_test overlap"

    npz_path = cache_dir / "bilingual_digits25.npz"
    np.savez_compressed(
        npz_path,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        class_names=np.array(CLASS_NAMES_25),
        is_en_train=is_en_train,
        is_zh_train=is_zh_train,
        is_en_val=is_en_val,
        is_zh_val=is_zh_val,
        is_en_test=is_en_test,
        is_zh_test=is_zh_test,
        en_class_indices=np.arange(0, 10, dtype=np.int64),
        zh_class_indices=np.arange(10, 25, dtype=np.int64),
        X_en_full_test=en["X_en_full_test"],
        y_en_full_test=en["y_en_full_test"],
    )

    # Per-class counts and stats for manifest + contact sheet.
    split_counts: dict[int, tuple[int, int, int]] = {}
    per_class = []
    for c, name in enumerate(CLASS_NAMES_25):
        ntr = int((y_train == c).sum())
        nva = int((y_val == c).sum())
        nte = int((y_test == c).sum())
        split_counts[c] = (ntr, nva, nte)
        per_class.append({
            "class_id": c,
            "label": name,
            "language": "en" if c < 10 else "zh",
            "source": "MNIST" if c < 10 else "Chinese-MNIST (Newcastle Figshare 10280831)",
            "train": ntr,
            "val": nva,
            "test": nte,
        })

    preview_path = cache_dir / "preview_digits25.png"
    save_contact_sheet(
        X_test,
        y_test,
        CLASS_NAMES_25,
        preview_path,
        samples_per_class=12,
        tile_scale=2,
        seed=seed,
        title="Bilingual-Digits-25 Test Preview (EN 0-9 + ZH 15, 28x28 uint8)",
        split_counts=split_counts,
    )

    npz_sha256 = compute_sha256(npz_path)
    preview_sha256 = compute_sha256(preview_path)

    manifest = {
        "dataset": "bilingual_digits25",
        "version": "1.0.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "num_classes": 25,
        "en_classes": 10,
        "zh_classes": 15,
        "class_names": CLASS_NAMES_25,
        "image_shape": [28, 28],
        "dtype": "uint8",
        "polarity": "white_on_black",
        "normalization": {
            "en": "Official MNIST 28x28 (20x20 aspect-preserving inner box, COM-centered at 14.0)",
            "zh": "MNIST-protocol 28x28 (20x20 aspect-preserving inner box, COM-centered at 14.0, contrast p92, gamma 0.78)",
        },
        "sources": {
            "en": "torchvision.datasets.MNIST (official Yann LeCun / NIST)",
            "zh": "Newcastle University Handwritten Chinese Numbers (Figshare 10280831, 100 writers x 10 reps x 15 numerals = 15,000 images)",
        },
        "splits": {
            "train": {
                "total": int(len(y_train)),
                "en": int(is_en_train.sum()),
                "zh": int(is_zh_train.sum()),
            },
            "val": {
                "total": int(len(y_val)),
                "en": int(is_en_val.sum()),
                "zh": int(is_zh_val.sum()),
            },
            "test": {
                "total": int(len(y_test)),
                "en": int(is_en_test.sum()),
                "zh": int(is_zh_test.sum()),
            },
            "en_full_test": {
                "total": int(len(en["y_en_full_test"])),
            },
        },
        "zh_writer_disjoint_split": {
            "train_writers": zh["train_writers"],
            "val_writers": zh["val_writers"],
            "test_writers": zh["test_writers"],
        },
        "pixel_stats": {
            "en_train_mean": round(float(X_train[is_en_train].mean()), 3),
            "zh_train_mean": round(float(X_train[is_zh_train].mean()), 3),
            "en_train_nonzero_mean": round(float(X_train[is_en_train][X_train[is_en_train] > 0].mean()), 2),
            "zh_train_nonzero_mean": round(float(X_train[is_zh_train][X_train[is_zh_train] > 0].mean()), 2),
            "border_mean": round(float(np.concatenate([
                X_train[:, 0, :].ravel(),
                X_train[:, -1, :].ravel(),
                X_train[:, :, 0].ravel(),
                X_train[:, :, -1].ravel(),
            ]).mean()), 4),
        },
        "artifacts": {
            "npz_filename": npz_path.name,
            "npz_bytes": int(npz_path.stat().st_size),
            "npz_sha256": npz_sha256,
            "preview_filename": preview_path.name,
            "preview_sha256": preview_sha256,
        },
        "per_class": per_class,
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Bilingual-Digits-25 dataset.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    manifest = build_digits25(cache_dir=args.cache_dir, manifest_path=args.manifest, seed=args.seed)
    print(json.dumps({
        "dataset": manifest["dataset"],
        "splits": manifest["splits"],
        "pixel_stats": manifest["pixel_stats"],
        "artifacts": manifest["artifacts"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
