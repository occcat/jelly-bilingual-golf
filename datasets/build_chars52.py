"""Build Bilingual-Chars-52: 26 EN EMNIST Letters (A-Z) + 26 ZH offline CASIA-HWDB characters.

Classes:
  0..25 : English handwritten letters 'A'..'Z' from official EMNIST Letters (transposed `.T`
          so glyphs are upright and left-to-right, normalized to 28x28 uint8 white-on-black
          with aspect-preserving 22x22 inner box + COM centering; stratified split:
          1,200 train / 150 val / 250 test per class, plus X_en_full_test / y_en_full_test).
  26..51: 26 authentic offline pen-on-paper handwritten Chinese characters from CASIA-HWDB 1.0 + 1.1
          (OrkaZeta/HWDB1 on HuggingFace Hub; 720 distinct real human writers):
          中, 文, 人, 大, 天, 日, 月, 山, 水, 火, 木, 金, 土, 心, 手, 口, 目, 田, 力, 学, 生, 国, 家, 爱, 和, 平
          Normalized to 28x28 uint8 white-on-black (inverted from dark ink on white paper,
          aspect-preserving 22x22 inner box + COM centering). Writer-disjoint split respecting
          CASIA's official held-out test writers (~80% train / ~10% val / ~10% test).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import struct
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from datasets import DEFAULT_CACHE_DIR
from datasets.preprocessing import (
    compute_sha256,
    image_hash_set,
    normalize_handwritten_image,
    save_contact_sheet,
)

EMNIST_HF_BASE = "https://huggingface.co/datasets/Royc30ne/emnist-letters/resolve/main"
EMNIST_FILES = [
    "emnist-letters-mapping.txt",
    "emnist-letters-train-images-idx3-ubyte.gz",
    "emnist-letters-train-labels-idx1-ubyte.gz",
    "emnist-letters-test-images-idx3-ubyte.gz",
    "emnist-letters-test-labels-idx1-ubyte.gz",
]

CASIA_HF_BASE = "https://huggingface.co/datasets/OrkaZeta/HWDB1/resolve/main"
CASIA_TRAIN_ZIPS = [
    "Gnt1.0TrainPart1.zip",
    "Gnt1.0TrainPart2.zip",
    "Gnt1.0TrainPart3.zip",
    "Gnt1.1TrainPart1.zip",
    "Gnt1.1TrainPart2.zip",
]
CASIA_TEST_ZIPS = [
    "Gnt1.0Test.zip",
    "Gnt1.1Test.zip",
]

EN_LETTER_NAMES = [chr(ord("A") + i) for i in range(26)]
ZH_CHAR_NAMES = [
    "中", "文", "人", "大", "天", "日", "月", "山", "水", "火",
    "木", "金", "土", "心", "手", "口", "目", "田", "力", "学",
    "生", "国", "家", "爱", "和", "平",
]
CLASS_NAMES_52 = EN_LETTER_NAMES + ZH_CHAR_NAMES

EN_TRAIN_PER_CLASS = 1200
EN_VAL_PER_CLASS = 150
EN_TEST_PER_CLASS = 250

# Balanced writer-disjoint counts for ZH (across 576 official train + 144 official test writers = 720)
# 550 train / 65 val / 65 test = 680/class (~80.9% / 9.6% / 9.6%)
ZH_TRAIN_PER_CLASS = 550
ZH_VAL_PER_CLASS = 65
ZH_TEST_PER_CLASS = 65

SEED = 20260402


def _download_file(url: str, dst: Path, timeout: int = 300) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(part, "wb") as out:
        while True:
            buf = resp.read(1 << 20)
            if not buf:
                break
            out.write(buf)
    os.replace(part, dst)
    return dst


def ensure_emnist_raw(cache_dir: Path) -> Path:
    """Ensure official EMNIST Letters IDX files are downloaded."""
    raw_dir = cache_dir / "raw" / "emnist_letters"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for fn in EMNIST_FILES:
        dst = raw_dir / fn
        if not dst.exists() or dst.stat().st_size == 0:
            print(f"Downloading {fn} from {EMNIST_HF_BASE}...")
            _download_file(f"{EMNIST_HF_BASE}/{fn}", dst)
    return raw_dir


def _read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, f"Unexpected IDX image magic {magic} in {path}"
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(n, rows, cols)


def _read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        assert magic == 2049, f"Unexpected IDX label magic {magic} in {path}"
        return np.frombuffer(f.read(), dtype=np.uint8)


def load_emnist_splits(cache_dir: Path, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Load EMNIST Letters, transpose `.T` to upright left-to-right, normalize 22x22 in 28x28."""
    raw_dir = ensure_emnist_raw(cache_dir)

    raw_tr_x = _read_idx_images(raw_dir / "emnist-letters-train-images-idx3-ubyte.gz")
    raw_tr_y = _read_idx_labels(raw_dir / "emnist-letters-train-labels-idx1-ubyte.gz").astype(np.int64) - 1
    raw_te_x = _read_idx_images(raw_dir / "emnist-letters-test-images-idx3-ubyte.gz")
    raw_te_y = _read_idx_labels(raw_dir / "emnist-letters-test-labels-idx1-ubyte.gz").astype(np.int64) - 1

    # CRITICAL: NIST EMNIST IDX arrays are stored transposed (column-major). Apply .T per image!
    tr_x_upright = np.transpose(raw_tr_x, (0, 2, 1))
    te_x_upright = np.transpose(raw_te_x, (0, 2, 1))

    def _norm_en(img: np.ndarray) -> np.ndarray:
        return normalize_handwritten_image(
            img,
            target_size=28,
            inner_box=22,
            invert=False,
            denoise_floor=4.0,
            com_target=14.0,
            contrast_percentile=98.0,
            gamma=1.0,
            min_stroke_px=2,
        )

    # Normalize full official test set first so we can verify zero overlap with train/val.
    full_te_norm = np.stack([_norm_en(te_x_upright[i]) for i in range(len(te_x_upright))], axis=0)
    seen_hashes = image_hash_set(full_te_norm)

    tr_x_list, tr_y_list = [], []
    va_x_list, va_y_list = [], []
    te_x_list, te_y_list = [], []

    for c in range(26):
        c_te_idx = np.where(raw_te_y == c)[0]
        rng.shuffle(c_te_idx)
        chosen_te = c_te_idx[:EN_TEST_PER_CLASS]
        te_x_list.append(full_te_norm[chosen_te])
        te_y_list.append(np.full(len(chosen_te), c, dtype=np.int64))

        c_tr_idx = np.where(raw_tr_y == c)[0]
        rng.shuffle(c_tr_idx)
        chosen_imgs = []
        for idx in c_tr_idx:
            norm = _norm_en(tr_x_upright[idx])
            h = hashlib.sha256(norm.tobytes()).digest()
            if h not in seen_hashes:
                seen_hashes.add(h)
                chosen_imgs.append(norm)
                if len(chosen_imgs) >= EN_TRAIN_PER_CLASS + EN_VAL_PER_CLASS:
                    break
        assert len(chosen_imgs) == EN_TRAIN_PER_CLASS + EN_VAL_PER_CLASS, (
            f"Not enough unique EMNIST samples for class {EN_LETTER_NAMES[c]}"
        )
        arr_c = np.stack(chosen_imgs, axis=0)
        tr_x_list.append(arr_c[:EN_TRAIN_PER_CLASS])
        tr_y_list.append(np.full(EN_TRAIN_PER_CLASS, c, dtype=np.int64))
        va_x_list.append(arr_c[EN_TRAIN_PER_CLASS : EN_TRAIN_PER_CLASS + EN_VAL_PER_CLASS])
        va_y_list.append(np.full(EN_VAL_PER_CLASS, c, dtype=np.int64))

    return {
        "X_train": np.concatenate(tr_x_list, axis=0),
        "y_train": np.concatenate(tr_y_list, axis=0),
        "X_val": np.concatenate(va_x_list, axis=0),
        "y_val": np.concatenate(va_y_list, axis=0),
        "X_test": np.concatenate(te_x_list, axis=0),
        "y_test": np.concatenate(te_y_list, axis=0),
        "X_en_full_test": full_te_norm,
        "y_en_full_test": raw_te_y,
    }


def _is_valid_zip(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with zipfile.ZipFile(path) as zf:
            return len(zf.namelist()) > 0
    except Exception:
        return False


def ensure_casia_zips(cache_dir: Path) -> Path:
    """Ensure CASIA-HWDB 1.0 + 1.1 offline `.gnt` zip archives are downloaded."""
    casia_dir = cache_dir / "raw" / "casia_hwdb"
    casia_dir.mkdir(parents=True, exist_ok=True)
    all_zips = CASIA_TRAIN_ZIPS + CASIA_TEST_ZIPS
    missing = [fn for fn in all_zips if not _is_valid_zip(casia_dir / fn)]
    if missing:
        print(f"Downloading {len(missing)} CASIA-HWDB zips from {CASIA_HF_BASE}...")
        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(lambda fn: _download_file(f"{CASIA_HF_BASE}/{fn}", casia_dir / fn), missing))
    return casia_dir


def _extract_casia_26_from_zips(cache_dir: Path) -> dict[str, np.ndarray]:
    """Parse CASIA-HWDB 1.0 + 1.1 .gnt files directly from zip archives for the 26 target chars.

    Caches the normalized 28x28 arrays + writer IDs + official split tags into a compact
    `casia_hwdb_26chars_normalized.npz` (~5 MB) so subsequent rebuilds take < 2 seconds.
    """
    casia_dir = cache_dir / "raw" / "casia_hwdb"
    extracted_cache = casia_dir / "casia_hwdb_26chars_normalized.npz"
    if extracted_cache.exists():
        data = np.load(extracted_cache, allow_pickle=False)
        if list(data["char_names"].tolist()) == ZH_CHAR_NAMES:
            return {k: data[k] for k in data.files}

    ensure_casia_zips(cache_dir)
    char_to_idx = {ch: i for i, ch in enumerate(ZH_CHAR_NAMES)}

    images_list: list[np.ndarray] = []
    labels_list: list[int] = []
    writers_list: list[str] = []
    official_split_list: list[str] = []  # "train" or "test"

    zip_plan = [(fn, "train") for fn in CASIA_TRAIN_ZIPS] + [(fn, "test") for fn in CASIA_TEST_ZIPS]

    for fn, off_split in zip_plan:
        zpath = casia_dir / fn
        hwdb_ver = "hwdb1.0" if "1.0" in fn else "hwdb1.1"
        with zipfile.ZipFile(zpath) as zf:
            gnts = sorted(n for n in zf.namelist() if n.lower().endswith(".gnt"))
            for gname in gnts:
                writer_key = f"{hwdb_ver}:{off_split}:{os.path.basename(gname)}"
                buf = zf.read(gname)
                pos = 0
                blen = len(buf)
                while pos + 10 <= blen:
                    sample_size = struct.unpack_from("<I", buf, pos)[0]
                    if sample_size < 10 or pos + sample_size > blen:
                        break
                    tag_bytes = buf[pos + 4 : pos + 6]
                    w, h = struct.unpack_from("<HH", buf, pos + 6)
                    if w > 0 and h > 0 and pos + 10 + w * h <= pos + sample_size:
                        try:
                            ch = tag_bytes.rstrip(b"\x00").decode("gb18030")
                        except Exception:
                            ch = ""
                        if ch in char_to_idx:
                            raw_crop = np.frombuffer(
                                buf, dtype=np.uint8, count=w * h, offset=pos + 10
                            ).reshape(h, w)
                            norm = normalize_handwritten_image(
                                raw_crop,
                                target_size=28,
                                inner_box=22,
                                invert=True,
                                invert_bg=255.0,
                                denoise_floor=10.0,
                                com_target=14.0,
                                contrast_percentile=92.0,
                                gamma=0.80,
                                min_stroke_px=2,
                            )
                            if int(norm.max()) > 30:
                                images_list.append(norm)
                                labels_list.append(char_to_idx[ch])
                                writers_list.append(writer_key)
                                official_split_list.append(off_split)
                    pos += sample_size

    out = {
        "images": np.stack(images_list, axis=0).astype(np.uint8),
        "labels": np.array(labels_list, dtype=np.int64),
        "writers": np.array(writers_list),
        "official_splits": np.array(official_split_list),
        "char_names": np.array(ZH_CHAR_NAMES),
    }
    np.savez_compressed(extracted_cache, **out)
    return out


def load_casia_splits(
    cache_dir: Path,
    rng: np.random.Generator,
    existing_hashes: set[bytes],
) -> dict[str, np.ndarray]:
    """Build writer-disjoint balanced train/val/test splits for 26 CASIA-HWDB characters."""
    extracted = _extract_casia_26_from_zips(cache_dir)

    images = extracted["images"]
    labels = extracted["labels"]  # 0..25
    writers = extracted["writers"]
    official_splits = extracted["official_splits"]

    # Partition writers cleanly:
    # - Official CASIA train writers -> train pool
    # - Official CASIA test writers -> split 50/50 writer-disjoint into val pool & test pool
    train_writers_all = sorted(set(writers[official_splits == "train"].tolist()))
    test_writers_all = sorted(set(writers[official_splits == "test"].tolist()))

    test_writers_arr = np.array(test_writers_all)
    rng.shuffle(test_writers_arr)
    half = len(test_writers_arr) // 2
    val_writer_set = set(test_writers_arr[:half].tolist())
    test_writer_set = set(test_writers_arr[half:].tolist())
    train_writer_set = set(train_writers_all)
    assert len(train_writer_set & val_writer_set) == 0
    assert len(train_writer_set & test_writer_set) == 0
    assert len(val_writer_set & test_writer_set) == 0

    is_tr_w = np.array([w in train_writer_set for w in writers], dtype=bool)
    is_va_w = np.array([w in val_writer_set for w in writers], dtype=bool)
    is_te_w = np.array([w in test_writer_set for w in writers], dtype=bool)

    seen_hashes = set(existing_hashes)

    # First reserve test, then val, then train so zero byte-hash overlap is guaranteed.
    def _sample_class_pool(
        pool_mask: np.ndarray, target_n: int
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        xs, ys = [], []
        for c in range(26):
            idxs = np.where(pool_mask & (labels == c))[0]
            rng.shuffle(idxs)
            chosen = []
            for idx in idxs:
                im = images[idx]
                h = hashlib.sha256(im.tobytes()).digest()
                if h not in seen_hashes:
                    seen_hashes.add(h)
                    chosen.append(im)
                    if len(chosen) >= target_n:
                        break
            assert len(chosen) == target_n, (
                f"Char {ZH_CHAR_NAMES[c]} only had {len(chosen)} unique samples (needed {target_n})"
            )
            xs.append(np.stack(chosen, axis=0))
            ys.append(np.full(target_n, 26 + c, dtype=np.int64))
        return xs, ys

    te_x_list, te_y_list = _sample_class_pool(is_te_w, ZH_TEST_PER_CLASS)
    va_x_list, va_y_list = _sample_class_pool(is_va_w, ZH_VAL_PER_CLASS)
    tr_x_list, tr_y_list = _sample_class_pool(is_tr_w, ZH_TRAIN_PER_CLASS)

    return {
        "X_train": np.concatenate(tr_x_list, axis=0),
        "y_train": np.concatenate(tr_y_list, axis=0),
        "X_val": np.concatenate(va_x_list, axis=0),
        "y_val": np.concatenate(va_y_list, axis=0),
        "X_test": np.concatenate(te_x_list, axis=0),
        "y_test": np.concatenate(te_y_list, axis=0),
        "num_train_writers": len(train_writer_set),
        "num_val_writers": len(val_writer_set),
        "num_test_writers": len(test_writer_set),
        "raw_total_samples": int(len(labels)),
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


def build_chars52(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    manifest_path: Path | None = None,
    seed: int = SEED,
) -> dict:
    """Build Bilingual-Chars-52 .npz bundle, preview contact sheet, and JSON manifest."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if manifest_path is None:
        manifest_path = Path(__file__).resolve().parent / "chars52_manifest.json"

    rng = np.random.default_rng(seed)

    en = load_emnist_splits(cache_dir, rng)
    en_hashes = (
        image_hash_set(en["X_train"])
        | image_hash_set(en["X_val"])
        | image_hash_set(en["X_test"])
        | image_hash_set(en["X_en_full_test"])
    )
    zh = load_casia_splits(cache_dir, rng, en_hashes)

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

    # Final global zero-overlap check.
    h_tr = image_hash_set(X_train)
    h_va = image_hash_set(X_val)
    h_te = image_hash_set(X_test)
    h_en_full = image_hash_set(en["X_en_full_test"])
    assert len(h_tr & h_va) == 0, "train/val overlap"
    assert len(h_tr & h_te) == 0, "train/test overlap"
    assert len(h_va & h_te) == 0, "val/test overlap"
    assert len(h_tr & h_en_full) == 0, "train/en_full_test overlap"
    assert len(h_va & h_en_full) == 0, "val/en_full_test overlap"

    npz_path = cache_dir / "bilingual_chars52.npz"
    np.savez_compressed(
        npz_path,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        class_names=np.array(CLASS_NAMES_52),
        is_en_train=is_en_train,
        is_zh_train=is_zh_train,
        is_en_val=is_en_val,
        is_zh_val=is_zh_val,
        is_en_test=is_en_test,
        is_zh_test=is_zh_test,
        en_class_indices=np.arange(0, 26, dtype=np.int64),
        zh_class_indices=np.arange(26, 52, dtype=np.int64),
        X_en_full_test=en["X_en_full_test"],
        y_en_full_test=en["y_en_full_test"],
    )

    split_counts: dict[int, tuple[int, int, int]] = {}
    per_class = []
    for c, name in enumerate(CLASS_NAMES_52):
        ntr = int((y_train == c).sum())
        nva = int((y_val == c).sum())
        nte = int((y_test == c).sum())
        split_counts[c] = (ntr, nva, nte)
        per_class.append({
            "class_id": c,
            "label": name,
            "language": "en" if c < 26 else "zh",
            "source": "EMNIST Letters (.T transposed)" if c < 26 else "CASIA-HWDB 1.0+1.1 offline (OrkaZeta/HWDB1)",
            "train": ntr,
            "val": nva,
            "test": nte,
        })

    preview_path = cache_dir / "preview_chars52.png"
    save_contact_sheet(
        X_test,
        y_test,
        CLASS_NAMES_52,
        preview_path,
        samples_per_class=12,
        tile_scale=2,
        seed=seed,
        title="Bilingual-Chars-52 Test Preview (EN A-Z EMNIST + ZH 26 CASIA-HWDB, 28x28 uint8)",
        split_counts=split_counts,
    )

    npz_sha256 = compute_sha256(npz_path)
    preview_sha256 = compute_sha256(preview_path)

    manifest = {
        "dataset": "bilingual_chars52",
        "version": "1.0.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "num_classes": 52,
        "en_classes": 26,
        "zh_classes": 26,
        "class_names": CLASS_NAMES_52,
        "image_shape": [28, 28],
        "dtype": "uint8",
        "polarity": "white_on_black",
        "normalization": {
            "en": "EMNIST Letters transposed (.T) -> 28x28 (22x22 aspect-preserving inner box, COM-centered at 14.0)",
            "zh": "CASIA-HWDB 1.0+1.1 inverted dark-on-white -> 28x28 (22x22 aspect-preserving inner box, COM-centered at 14.0, contrast p92, gamma 0.80)",
        },
        "sources": {
            "en": "EMNIST Letters (NIST Special Database 19 via HF Royc30ne/emnist-letters)",
            "zh": "CASIA-HWDB 1.0 + 1.1 Offline Chinese Handwriting Database (720 writers via HF OrkaZeta/HWDB1)",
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
            "train_writers": zh["num_train_writers"],
            "val_writers": zh["num_val_writers"],
            "test_writers": zh["num_test_writers"],
            "raw_extracted_samples": zh["raw_total_samples"],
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
    parser = argparse.ArgumentParser(description="Build Bilingual-Chars-52 dataset.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    manifest = build_chars52(cache_dir=args.cache_dir, manifest_path=args.manifest, seed=args.seed)
    print(json.dumps({
        "dataset": manifest["dataset"],
        "splits": manifest["splits"],
        "zh_writer_disjoint_split": manifest["zh_writer_disjoint_split"],
        "pixel_stats": manifest["pixel_stats"],
        "artifacts": manifest["artifacts"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
