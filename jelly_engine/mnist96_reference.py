"""Exact reverse-engineering and bit-exact Python reference for MNIST-96.jelly.

Inspired by https://x.com/ke_vgeniy/status/2137493021813768583
("MNIST in 96 bytes — 95.13% test accuracy: 42 code bytes + 54 weight bytes").

Glyph-by-glyph verification against lossless video frames of the original tweet
identified six subtle diacritic/hook glyphs compared to naive OCR:
  - weight[4]  (pos 36): `ŀ` (U+0140, cp 238), not `ḷ` (cp 218)
  - weight[6]  (pos 38): `ỵ` (U+1EF5, cp 228), not `y` (cp 121)
  - weight[16] (pos 48): `Ƙ` (U+0198, cp 148), not `K` (cp 75)
  - weight[19] (pos 51): `Ƭ` (U+01AC, cp 152), not `T` (cp 84)
  - weight[38] (pos 70): `Ɓ` (U+0181, cp 143), not `B` (cp 66)
  - weight[53] (pos 85): `ṫ` (U+1E6B, cp 245), not `t` (cp 116)

With all 96 SBCS bytes verified, both the official Jelly interpreter and this
vectorized float64 Python port achieve literally 9,513 / 10,000 (95.13%) on the
official MNIST test set with 0/10,000 prediction discrepancies.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import jelly
import numpy as np

MNIST96_PREFIX = ",Zµ+ƝZIḊ¹Zƭ)ŒċP€µ⁹×þ5÷11ÆSḋ€µ⁺µ“"
MNIST96_WEIGHT_CHARS = "U÷Ẓ²ŀzỵḊĊẇæ7ƭr[⁾Ƙ-eƬĖ⁴Ƥ+}DṂUṭƓĊ4@ṁḥsḷaƁAaqṀ<wK_W[pḞyṠṫ"
MNIST96_SUFFIX = "‘*þ⁵ÆSḋFM’"
MNIST96_UTF8 = MNIST96_PREFIX + MNIST96_WEIGHT_CHARS + MNIST96_SUFFIX

assert len(MNIST96_PREFIX) == 32
assert len(MNIST96_WEIGHT_CHARS) == 54
assert len(MNIST96_SUFFIX) == 10
assert len(MNIST96_UTF8) == 96

MNIST96_CODE_BYTES = len(MNIST96_PREFIX) + len(MNIST96_SUFFIX)  # 42
MNIST96_WEIGHT_BYTES = len(MNIST96_WEIGHT_CHARS)  # 54
MNIST96_TOTAL_BYTES = len(MNIST96_UTF8)  # 96

MNIST96_SBCS_BYTES = bytes(jelly.code_page.index(ch) for ch in MNIST96_UTF8)
MNIST96_WEIGHT_INDICES = [jelly.code_page.index(ch) for ch in MNIST96_WEIGHT_CHARS]

MNIST96_FILE_PATH = Path(__file__).resolve().parent / "MNIST-96.jelly"

# Structured chain-by-chain mathematical dissection of MNIST-96.jelly.
DISSECTION: list[dict[str, Any]] = [
    {
        "chain": 1,
        "code": ",Z",
        "bytes": 2,
        "role": "Pair image with its transpose: [I, I^T] -> shape (2, 28, 28).",
    },
    {
        "chain": 2,
        "code": "µ+ƝZIḊ¹Zƭ)ŒċP€",
        "bytes": 14,
        "role": (
            "Map (+Ɲ Z I Ḋ) over [I, I^T] with ¹Zƭ alternating identity (el 0) and "
            "transpose (el 1). Algebraically +Ɲ sums adjacent rows (27x28), Z transposes "
            "(28x27), I takes adjacent row diffs -> exact 2-step central finite difference "
            "I[r+2,c]-I[r,c] (28x26), Ḋ drops row 0 (27x26). Thus el 0 = gy (27x26) and "
            "el 1 = gx (26x27), aligned at pixel (r+1, c+1) on the 26x26 interior. "
            "Œċ forms combinations with replacement [(gy,gy), (gy,gx), (gx,gx)] and P€ "
            "multiplies each pair (with Jelly's ragged-tail preservation on gy*gx) to form "
            "the 3-channel oriented structure tensor [gy^2, gy*gx, gx^2]."
        ),
    },
    {
        "chain": 3,
        "code": "µ⁹×þ5÷11ÆSḋ€",
        "bytes": 12,
        "role": (
            "Build 5x256 spatial sine basis B[k, i] = sin((k+1)*(i+1)/11) using ⁹=256, "
            "outer product ×þ5, ÷11, and ÆS (math.sin). ḋ€ computes truncated dot products "
            "along the innermost axis of each channel -> shape 5 (k1) x 3 (ch) x (27,27,26)."
        ),
    },
    {
        "chain": 4,
        "code": "µ⁺",
        "bytes": 2,
        "role": (
            "Repeat the entire previous link (5-frequency sine projection) along the remaining "
            "spatial axis -> 2D spatial-frequency structure tensor of shape 5(k2) x 5(k1) x 3(ch) "
            "(75 features total when flattened in row-major order)."
        ),
    },
    {
        "chain": 5,
        "code": "µ“<54 weight bytes>‘*þ⁵ÆSḋFM’",
        "bytes": 66,
        "role": (
            "Decode 54 code-page indices w[0..53] in {0..249}, build 10x54 chaotic codebook "
            "W[c-1, f] = math.sin(int(w[f]) ** c) for c=1..10 (⁵=10). In Jelly's 2,1-chain "
            "rule, `W ḋ F` computes dot_product(W[c], F(X), truncate=True), which automatically "
            "uses only the first 54 low/mid-frequency features of F(X) (dropping the 21 highest "
            "frequency features at zero byte cost!). M returns 1-indexed argmax list and ’ "
            "decrements by 1 to yield the 0-indexed digit prediction [0..9]."
        ),
    },
]

_BASIS_5X27 = np.array(
    [[math.sin((k + 1) * (i + 1) / 11.0) for i in range(27)] for k in range(5)],
    dtype=np.float64,
)


def mnist96_weight_matrix() -> np.ndarray:
    """Return exact (10, 54) float64 weight matrix W[c, f] = sin(int(w[f]) ** (c+1)).

    IMPORTANT: Uses exact Python integer exponentiation `int(w) ** (c + 1)` before
    `math.sin(...)` to match Jelly bit-for-bit. Using float64 `pow` diverges on
    large exponents due to 1-ULP rounding before trigonometric range reduction.
    """
    return np.array(
        [[math.sin(int(w) ** (c + 1)) for w in MNIST96_WEIGHT_INDICES] for c in range(10)],
        dtype=np.float64,
    )


def extract_mnist96_features(images: np.ndarray, truncate: int | None = 54) -> np.ndarray:
    """Bit-exact vectorized Python port of the MNIST-96.jelly feature extractor.

    Args:
        images: Array of shape (28, 28) or (N, 28, 28) (uint8 or float).
        truncate: Number of leading features to keep (default 54; None or 75 keeps all).

    Returns:
        float64 array of shape (N, F) (or (F,) if a single 28x28 image was passed).
    """
    single = images.ndim == 2
    if single:
        X = images[None, :, :].astype(np.float64)
    elif images.ndim == 3 and images.shape[1:] == (28, 28):
        X = images.astype(np.float64)
    else:
        raise ValueError(f"Expected shape (28, 28) or (N, 28, 28), got {images.shape}")

    # Element 0 of `,Zµ+ƝZIḊ¹Zƭ)`: gy of shape (N, 27, 26)
    s0 = X[:, :-1, :] + X[:, 1:, :]       # (N, 27, 28)
    t0 = np.swapaxes(s0, 1, 2)            # (N, 28, 27)
    d0 = t0[:, :, 1:] - t0[:, :, :-1]     # (N, 28, 26)
    gy = d0[:, 1:, :]                     # (N, 27, 26)

    # Element 1 of `,Zµ+ƝZIḊ¹Zƭ)`: gx of shape (N, 26, 27)
    XT = np.swapaxes(X, 1, 2)             # (N, 28, 28)
    s1 = XT[:, :-1, :] + XT[:, 1:, :]     # (N, 27, 28)
    t1 = np.swapaxes(s1, 1, 2)            # (N, 28, 27)
    d1 = t1[:, :, 1:] - t1[:, :, :-1]     # (N, 28, 26)
    gx = np.swapaxes(d1[:, 1:, :], 1, 2)  # (N, 26, 27)

    ch0 = gy * gy  # (N, 27, 26)
    ch2 = gx * gx  # (N, 26, 27)

    B26 = _BASIS_5X27[:, :26]
    B27 = _BASIS_5X27[:, :27]

    # First 1D sine projection along innermost axis
    p1_ch0 = np.einsum("nrc,kc->nkr", ch0, B26)  # (N, 5, 27)
    p1_ch2 = np.einsum("nrc,kc->nkr", ch2, B27)  # (N, 5, 26)

    # Channel 1 is Jelly's ragged elementwise product P([gy (27x26), gx (26x27)]):
    #   rows 0..25 have length 27: cols 0..25 = gy*gx, col 26 = gx[:, :26, 26]
    #   row 26 has length 26: gy[:, 26, :26]
    ch1_top = np.empty((X.shape[0], 26, 27), dtype=np.float64)
    ch1_top[:, :, :26] = gy[:, :26, :26] * gx[:, :26, :26]
    ch1_top[:, :, 26] = gx[:, :26, 26]
    p1_ch1_top = np.einsum("nrc,kc->nkr", ch1_top, B27)     # (N, 5, 26)
    p1_ch1_bot = np.einsum("nc,kc->nk", gy[:, 26, :], B26)  # (N, 5)
    p1_ch1 = np.concatenate([p1_ch1_top, p1_ch1_bot[:, :, None]], axis=2)  # (N, 5, 27)

    # Second 1D sine projection (µ⁺) -> (N, 5(k2), 5(k1), 3(ch))
    p2_ch0 = np.einsum("nkr,mr->nmk", p1_ch0, B27)
    p2_ch1 = np.einsum("nkr,mr->nmk", p1_ch1, B27)
    p2_ch2 = np.einsum("nkr,mr->nmk", p1_ch2, B26)

    feats = np.stack([p2_ch0, p2_ch1, p2_ch2], axis=-1).reshape(X.shape[0], 75)
    if truncate is not None:
        feats = feats[:, :truncate]
    return feats[0] if single else feats


def predict_mnist96_python(images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run vectorized Python MNIST-96 inference returning (predictions, logits)."""
    single = images.ndim == 2
    feats = extract_mnist96_features(images, truncate=54)
    if single:
        feats = feats[None, :]
    W = mnist96_weight_matrix()  # (10, 54)
    logits = feats @ W.T         # (N, 10)
    preds = logits.argmax(axis=1).astype(np.int64)
    if single:
        return preds[0], logits[0]
    return preds, logits


def predict_mnist96_jelly(image_28x28: np.ndarray) -> int:
    """Evaluate MNIST-96.jelly on one 28x28 image via official jelly.jelly_eval."""
    out = jelly.jelly_eval(MNIST96_UTF8, [np.asarray(image_28x28).tolist()])
    return int(out[0])


def _resolve_jelly_bin(jelly_bin: str | None = None) -> str:
    if jelly_bin:
        return jelly_bin
    # Do NOT call .resolve() on sys.executable because venv python is a symlink
    # to the system interpreter outside the venv's bin/ directory.
    candidate = Path(sys.executable).parent / "jelly"
    if candidate.exists():
        return str(candidate)
    found = shutil.which("jelly")
    if found:
        return found
    raise FileNotFoundError("Could not locate `jelly` CLI executable.")


def predict_mnist96_cli(image_28x28: np.ndarray, jelly_bin: str | None = None) -> int:
    """Execute the 96-byte binary SBCS MNIST-96.jelly via official `jelly f` CLI."""
    bin_path = _resolve_jelly_bin(jelly_bin)
    if not MNIST96_FILE_PATH.exists():
        raise FileNotFoundError(f"Missing SBCS file: {MNIST96_FILE_PATH}")
    if MNIST96_FILE_PATH.stat().st_size != 96:
        raise ValueError(
            f"Expected {MNIST96_FILE_PATH} to be 96 bytes, got {MNIST96_FILE_PATH.stat().st_size}"
        )
    res = subprocess.run(
        [bin_path, "f", str(MNIST96_FILE_PATH), str(np.asarray(image_28x28).tolist())],
        capture_output=True,
        text=True,
        check=True,
    )
    return int(res.stdout.strip())


def write_mnist96_sbcs_file(path: Path | str = MNIST96_FILE_PATH) -> Path:
    """Write the exact 96-byte SBCS-encoded MNIST-96.jelly binary file."""
    out_path = Path(path)
    out_path.write_bytes(MNIST96_SBCS_BYTES)
    assert out_path.stat().st_size == 96
    return out_path


def _eval_jelly_chunk(chunk_imgs: np.ndarray) -> list[int]:
    return [int(jelly.jelly_eval(MNIST96_UTF8, [arr.tolist()])[0]) for arr in chunk_imgs]


def verify_mnist96(
    mnist_root: str = "/Users/huiliu/tmp/jelly-bilingual-cache/mnist_raw",
    verify_all_jelly: bool = False,
    num_workers: int | None = None,
) -> dict[str, Any]:
    """Verify MNIST-96.jelly accuracy on MNIST 10,000 test images."""
    import torchvision

    ds = torchvision.datasets.MNIST(root=mnist_root, train=False, download=True)
    images = ds.data.numpy()
    labels = ds.targets.numpy()

    py_preds, py_logits = predict_mnist96_python(images)
    py_correct = int((py_preds == labels).sum())

    report: dict[str, Any] = {
        "sbcs_bytes": len(MNIST96_SBCS_BYTES),
        "code_bytes": MNIST96_CODE_BYTES,
        "weight_bytes": MNIST96_WEIGHT_BYTES,
        "total_images": int(len(labels)),
        "python_correct": py_correct,
        "python_accuracy": py_correct / len(labels),
    }

    if verify_all_jelly:
        workers = num_workers or max(1, (os.cpu_count() or 4))
        chunks = np.array_split(images, workers * 4)
        jelly_preds: list[int] = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for chunk_out in ex.map(_eval_jelly_chunk, chunks):
                jelly_preds.extend(chunk_out)
        jelly_arr = np.array(jelly_preds, dtype=np.int64)
        report["jelly_correct"] = int((jelly_arr == labels).sum())
        report["jelly_accuracy"] = report["jelly_correct"] / len(labels)
        report["python_vs_jelly_mismatches"] = int((jelly_arr != py_preds).sum())

    return report


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Verify MNIST-96.jelly reference")
    parser.add_argument("--write-sbcs", action="store_true", help="Write 96-byte MNIST-96.jelly")
    parser.add_argument("--all-jelly", action="store_true", help="Verify all 10k images in Jelly")
    parser.add_argument(
        "--mnist-root",
        default="/Users/huiliu/tmp/jelly-bilingual-cache/mnist_raw",
        help="Path to torchvision MNIST cache",
    )
    args = parser.parse_args()

    if args.write_sbcs or not MNIST96_FILE_PATH.exists():
        write_mnist96_sbcs_file()

    res = verify_mnist96(mnist_root=args.mnist_root, verify_all_jelly=args.all_jelly)
    print(json.dumps(res, indent=2))
