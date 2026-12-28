"""Fast Colab data bundler and SHA256-verified dataset loader.

Provides:
- `load_dataset(name, cache_dir, verify_sha256=True)` for deterministic local or Colab loading
  validated against committed `datasets/*_manifest.json` SHA256 digests.
- `pack_colab_bundle` / `unpack_colab_bundle` supporting exact `.npz`, lossless LZMA `.npz.xz`,
  and compact 4-bit quantized `.q4.npz` transfer bundles.
- `generate_colab_loader_snippet` producing a zero-dependency Python loader block ready to embed
  inside Colab GPU training cells.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from datasets import DEFAULT_CACHE_DIR
from datasets.preprocessing import compute_sha256

DATASETS_DIR = Path(__file__).resolve().parent

DATASET_ALIASES: dict[str, tuple[str, str]] = {
    "digits25": ("bilingual_digits25.npz", "digits25_manifest.json"),
    "bilingual_digits25": ("bilingual_digits25.npz", "digits25_manifest.json"),
    "chars52": ("bilingual_chars52.npz", "chars52_manifest.json"),
    "bilingual_chars52": ("bilingual_chars52.npz", "chars52_manifest.json"),
}


def resolve_dataset_spec(name: str) -> tuple[str, Path]:
    """Resolve canonical dataset alias to (npz_filename, manifest_path)."""
    key = name.strip().lower()
    if key not in DATASET_ALIASES:
        raise ValueError(f"Unknown dataset '{name}'. Expected one of: {sorted(DATASET_ALIASES)}")
    npz_name, manifest_name = DATASET_ALIASES[key]
    return npz_name, DATASETS_DIR / manifest_name


def load_manifest(name: str) -> dict[str, Any]:
    """Load committed JSON manifest for a bilingual benchmark dataset."""
    _, manifest_path = resolve_dataset_spec(name)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def verify_bundle_sha256(path: str | Path, expected_sha256: str) -> str:
    """Verify exact SHA256 digest of a file, raising ValueError on mismatch."""
    actual = compute_sha256(path)
    if actual.lower() != expected_sha256.lower():
        raise ValueError(
            f"SHA256 mismatch for {path}: expected {expected_sha256}, got {actual}"
        )
    return actual


def load_dataset(
    name: str,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    *,
    verify_sha256: bool = True,
) -> dict[str, np.ndarray]:
    """Load a bilingual benchmark .npz bundle with optional SHA256 manifest verification."""
    npz_name, _ = resolve_dataset_spec(name)
    manifest = load_manifest(name)
    npz_path = Path(cache_dir) / npz_name
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Dataset archive not found at {npz_path}. Build it first with datasets/build_*.py."
        )
    if verify_sha256:
        expected = manifest["artifacts"]["npz_sha256"]
        verify_bundle_sha256(npz_path, expected)

    with np.load(npz_path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def _pack_u4_images(images: np.ndarray) -> np.ndarray:
    """Pack (N, 28, 28) uint8 images into compact 4-bit nibbles (N, 392) uint8."""
    flat = np.ascontiguousarray(images, dtype=np.uint8).reshape(len(images), -1)
    q = (flat >> 4).astype(np.uint8)
    packed = (q[:, 0::2] << 4) | q[:, 1::2]
    return packed


def _unpack_u4_images(packed: np.ndarray, shape: tuple[int, int] = (28, 28)) -> np.ndarray:
    """Unpack (N, 392) 4-bit nibbles back to approximate (N, 28, 28) uint8 images."""
    hi = (packed >> 4) & 0x0F
    lo = packed & 0x0F
    flat = np.empty((len(packed), packed.shape[1] * 2), dtype=np.uint8)
    flat[:, 0::2] = hi * 17
    flat[:, 1::2] = lo * 17
    return flat.reshape(len(packed), shape[0], shape[1])


def pack_colab_bundle(
    name: str,
    out_path: str | Path,
    *,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    mode: str = "xz",
) -> dict[str, Any]:
    """Package a dataset for fast Colab GPU upload.

    Modes:
      - "npz"  : Direct verified copy of exact `bilingual_*.npz` (fastest unpack, bit-identical).
      - "xz"   : Lossless LZMA-compressed exact `bilingual_*.npz.xz` (smaller upload, bit-identical unpack).
      - "q4"   : Compact 4-bit quantized `.npz` (~2x smaller; approximate intensities, exact labels).
    """
    npz_name, _ = resolve_dataset_spec(name)
    manifest = load_manifest(name)
    src_npz = Path(cache_dir) / npz_name
    expected_sha = manifest["artifacts"]["npz_sha256"]
    verify_bundle_sha256(src_npz, expected_sha)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if mode == "npz":
        shutil.copyfile(src_npz, out_path)
    elif mode == "xz":
        with open(src_npz, "rb") as fin, lzma.open(out_path, "wb", preset=6) as fout:
            shutil.copyfileobj(fin, fout, length=1 << 20)
    elif mode == "q4":
        arrays = load_dataset(name, cache_dir=cache_dir, verify_sha256=False)
        packed_dict: dict[str, Any] = {
            "source_npz_sha256": np.array(expected_sha),
            "quant_bits": np.array(4, dtype=np.int64),
        }
        for k, v in arrays.items():
            if k.startswith("X_") and v.ndim == 3 and v.dtype == np.uint8:
                packed_dict[k + "_q4"] = _pack_u4_images(v)
            else:
                packed_dict[k] = v
        np.savez_compressed(out_path, **packed_dict)
    else:
        raise ValueError(f"Unsupported pack mode '{mode}'. Use 'npz', 'xz', or 'q4'.")

    out_sha = compute_sha256(out_path)
    return {
        "dataset": manifest["dataset"],
        "mode": mode,
        "source_bytes": int(src_npz.stat().st_size),
        "source_sha256": expected_sha,
        "bundle_path": str(out_path),
        "bundle_bytes": int(out_path.stat().st_size),
        "bundle_sha256": out_sha,
        "compression_ratio": round(src_npz.stat().st_size / max(out_path.stat().st_size, 1), 3),
    }


def unpack_colab_bundle(
    bundle_path: str | Path,
    dest_dir: str | Path,
    *,
    name: str,
    verify_sha256: bool = True,
) -> Path:
    """Unpack a Colab bundle (.npz, .npz.xz, or .q4.npz) and verify SHA256."""
    bundle_path = Path(bundle_path)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    npz_name, _ = resolve_dataset_spec(name)
    manifest = load_manifest(name)
    expected_sha = manifest["artifacts"]["npz_sha256"]
    dest_npz = dest_dir / npz_name

    if bundle_path.suffix == ".xz":
        with lzma.open(bundle_path, "rb") as fin, open(dest_npz, "wb") as fout:
            shutil.copyfileobj(fin, fout, length=1 << 20)
        if verify_sha256:
            verify_bundle_sha256(dest_npz, expected_sha)
        return dest_npz

    with np.load(bundle_path, allow_pickle=False) as data:
        if "quant_bits" in data.files:
            unpacked: dict[str, Any] = {}
            for k in data.files:
                if k.endswith("_q4"):
                    unpacked[k[:-3]] = _unpack_u4_images(data[k])
                elif k not in ("quant_bits", "source_npz_sha256"):
                    unpacked[k] = data[k]
            np.savez_compressed(dest_npz, **unpacked)
            return dest_npz

    shutil.copyfile(bundle_path, dest_npz)
    if verify_sha256:
        verify_bundle_sha256(dest_npz, expected_sha)
    return dest_npz


def generate_colab_loader_snippet(name: str) -> str:
    """Return a self-contained zero-dependency Python snippet for Colab GPU notebooks."""
    npz_name, _ = resolve_dataset_spec(name)
    manifest = load_manifest(name)
    expected_sha = manifest["artifacts"]["npz_sha256"]
    return f'''"""Auto-generated self-contained Colab loader for {manifest["dataset"]}."""
import hashlib, lzma, shutil
from pathlib import Path
import numpy as np

EXPECTED_NPZ = "{npz_name}"
EXPECTED_SHA256 = "{expected_sha}"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_verified_colab_dataset(search_dirs=("/content", "/tmp", ".")):
    """Locate, optionally decompress (.xz), SHA256-verify, and load {manifest["dataset"]}."""
    for d in search_dirs:
        p = Path(d) / EXPECTED_NPZ
        if p.exists():
            actual = _sha256(p)
            if actual != EXPECTED_SHA256:
                raise ValueError(f"SHA256 mismatch for {{p}}: expected {{EXPECTED_SHA256}}, got {{actual}}")
            with np.load(p, allow_pickle=False) as z:
                return {{k: z[k] for k in z.files}}
        pxz = Path(d) / (EXPECTED_NPZ + ".xz")
        if pxz.exists():
            out = Path("/tmp") / EXPECTED_NPZ
            with lzma.open(pxz, "rb") as fin, open(out, "wb") as fout:
                shutil.copyfileobj(fin, fout, length=1 << 20)
            actual = _sha256(out)
            if actual != EXPECTED_SHA256:
                raise ValueError(f"SHA256 mismatch after unpack: expected {{EXPECTED_SHA256}}, got {{actual}}")
            with np.load(out, allow_pickle=False) as z:
                return {{k: z[k] for k in z.files}}
    raise FileNotFoundError(f"Could not locate {{EXPECTED_NPZ}} or {{EXPECTED_NPZ}}.xz in {{search_dirs}}")
'''


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab bilingual dataset bundler and verifier.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_verify = sub.add_parser("verify", help="Verify local .npz SHA256 against manifest.")
    p_verify.add_argument("dataset", choices=["digits25", "chars52"])
    p_verify.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)

    p_pack = sub.add_parser("pack", help="Package dataset for Colab transfer.")
    p_pack.add_argument("dataset", choices=["digits25", "chars52"])
    p_pack.add_argument("--mode", choices=["npz", "xz", "q4"], default="xz")
    p_pack.add_argument("--out", type=Path, required=True)
    p_pack.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)

    p_unpack = sub.add_parser("unpack", help="Unpack and verify a Colab bundle.")
    p_unpack.add_argument("dataset", choices=["digits25", "chars52"])
    p_unpack.add_argument("--bundle", type=Path, required=True)
    p_unpack.add_argument("--dest", type=Path, required=True)

    p_snip = sub.add_parser("snippet", help="Print self-contained Colab loader snippet.")
    p_snip.add_argument("dataset", choices=["digits25", "chars52"])

    args = parser.parse_args()
    if args.cmd == "verify":
        data = load_dataset(args.dataset, cache_dir=args.cache_dir, verify_sha256=True)
        print(json.dumps({
            "dataset": args.dataset,
            "verified": True,
            "shapes": {k: list(v.shape) for k, v in data.items()},
        }, indent=2))
    elif args.cmd == "pack":
        info = pack_colab_bundle(args.dataset, args.out, cache_dir=args.cache_dir, mode=args.mode)
        print(json.dumps(info, indent=2))
    elif args.cmd == "unpack":
        dest = unpack_colab_bundle(args.bundle, args.dest, name=args.dataset, verify_sha256=True)
        print(json.dumps({"unpacked": str(dest), "verified": True}, indent=2))
    elif args.cmd == "snippet":
        print(generate_colab_loader_snippet(args.dataset))


if __name__ == "__main__":
    main()
