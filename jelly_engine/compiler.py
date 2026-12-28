"""SBCS byte compiler, Python evaluator, and Jelly CLI runner for multi-class classifiers.

Compiles any `JellyTemplateConfig` + discrete weight index array `weights_idx` (values
in `0..249`) into an exact single-byte-character-set (SBCS) `.jelly` binary program and
UTF-8 source string, guaranteeing zero delimiter collisions (indices `250..255` are
forbidden inside `“...‘` literals) and bit-exact equivalence between vectorized Python
matrix evaluation and the official `jelly` interpreter CLI.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import jelly
import numpy as np

from jelly_engine.features import (
    VALID_WEIGHT_ALPHABET_SIZE,
    JellyTemplateConfig,
    expand_features_for_pairs,
    extract_features,
    get_dictionary,
    normalize_config,
)

# Jelly string delimiters at indices 250..255 cannot appear inside `“...‘` literals.
DELIMITER_INDICES: tuple[int, ...] = (250, 251, 252, 253, 254, 255)
DELIMITER_CHARS: tuple[str, ...] = tuple(jelly.code_page[i] for i in DELIMITER_INDICES)

_CHAR_TO_BYTE: dict[str, int] = {ch: i for i, ch in enumerate(jelly.code_page)}


def encode_sbcs(utf8_code: str) -> bytes:
    """Encode a Jelly UTF-8 source string to official 1-byte-per-glyph SBCS bytes."""
    out = bytearray(len(utf8_code))
    for i, ch in enumerate(utf8_code):
        idx = _CHAR_TO_BYTE.get(ch)
        if idx is None:
            raise ValueError(
                f"Character {ch!r} (U+{ord(ch):04X}) at pos {i} is not in Jelly's 256-byte code page"
            )
        out[i] = idx
    return bytes(out)


def decode_sbcs(raw_bytes: bytes) -> str:
    """Decode official Jelly SBCS bytes back to UTF-8 Jelly glyphs."""
    return "".join(jelly.code_page[b] for b in raw_bytes)


def encode_weight_indices(weights_idx: Sequence[int] | np.ndarray) -> str:
    """Convert integer weight indices in `0..249` to a delimiter-safe Jelly string body."""
    arr = np.asarray(weights_idx)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D weight index sequence, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"weights_idx must contain integers, got dtype {arr.dtype}")
    if arr.size == 0:
        raise ValueError("weights_idx must be non-empty")
    min_v, max_v = int(arr.min()), int(arr.max())
    if min_v < 0 or max_v >= VALID_WEIGHT_ALPHABET_SIZE:
        raise ValueError(
            f"All weight indices must be in [0, {VALID_WEIGHT_ALPHABET_SIZE - 1}] "
            f"(indices 250..255 are Jelly string delimiters); got range [{min_v}, {max_v}]"
        )
    return "".join(jelly.code_page[int(v)] for v in arr)


def decode_weight_chars(weight_chars: str) -> list[int]:
    """Decode a Jelly weight string body back to integer indices in `0..249`."""
    indices = []
    for i, ch in enumerate(weight_chars):
        idx = _CHAR_TO_BYTE.get(ch)
        if idx is None or idx >= VALID_WEIGHT_ALPHABET_SIZE:
            raise ValueError(
                f"Invalid weight character {ch!r} (index {idx}) at position {i}; "
                f"must be in code_page[0..249]"
            )
        indices.append(idx)
    return indices


def _jelly_int(n: int) -> str:
    """Format a positive integer into its shortest 1-arg-safe Jelly token.

    Safe 1-byte shortcuts when a Jelly program receives 1 CLI argument (image):
      - 10 -> `⁵` (arg 3 default)
      - 16 -> `⁴` (arg 2 default)
      - 256 -> `⁹` (right chain arg default)
    NOTE: `³` (=100 when 0 args) is bound to CLI arg 1, so NEVER emit `³` for 100!
    """
    if n < 0:
        raise ValueError(f"Expected non-negative integer, got {n}")
    if n == 10:
        return "⁵"
    if n == 16:
        return "⁴"
    if n == 256:
        return "⁹"
    return str(n)


def _dict_suffix(C: int, weight_mode: str) -> str:
    c_tok = _jelly_int(C)
    if weight_mode == "pow":
        return f"*þ{c_tok}ÆS"
    if weight_mode == "mul":
        return f"×þ{c_tok}ÆS"
    if weight_mode == "mul_sq":
        return f"×þ{c_tok}²ÆS"
    if weight_mode == "add_cb":
        return f"+þ{c_tok}*3ÆS"
    raise ValueError(f"Unknown weight_mode: {weight_mode!r}")


def _normalize_weights_1d(
    weights_idx: Sequence[int] | np.ndarray,
    cfg: JellyTemplateConfig,
) -> np.ndarray:
    """Validate and flatten weights_idx into canonical 1D int64[cfg.num_weight_bytes]."""
    arr = np.asarray(weights_idx)
    if arr.ndim == 2 and cfg.pair_mode != "single" and arr.shape == (2, cfg.effective_feature_dim):
        arr = np.concatenate([arr[0], arr[1]], axis=0)
    if arr.ndim != 1:
        raise ValueError(
            f"weights_idx must be 1D of length {cfg.num_weight_bytes} "
            f"(or shape (2, {cfg.effective_feature_dim}) for pair_mode={cfg.pair_mode!r}); "
            f"got shape {arr.shape}"
        )
    if arr.shape[0] != cfg.num_weight_bytes:
        raise ValueError(
            f"Expected {cfg.num_weight_bytes} weight bytes for config {cfg}, got {arr.shape[0]}"
        )
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"weights_idx must be integer dtype, got {arr.dtype}")
    arr = arr.astype(np.int64, copy=False)
    if int(arr.min()) < 0 or int(arr.max()) >= VALID_WEIGHT_ALPHABET_SIZE:
        raise ValueError(
            f"Weight indices must be in [0, {VALID_WEIGHT_ALPHABET_SIZE - 1}], "
            f"got [{int(arr.min())}, {int(arr.max())}]"
        )
    return arr


def build_template_parts(
    template_cfg: JellyTemplateConfig | Mapping[str, Any] | None = None,
) -> tuple[str, str]:
    """Return `(prefix_utf8, suffix_utf8)` surrounding the weight string literal body.

    The complete Jelly program is `prefix_utf8 + weight_chars + suffix_utf8`, where
    `prefix_utf8` ends with `“` and `suffix_utf8` begins with `‘`.
    """
    cfg = normalize_config(template_cfg)
    k_tok = _jelly_int(cfg.K)
    div_tok = _jelly_int(cfg.div)

    # Stage 1: oriented structure tensor (+ optional 4th channel I^2) & 2D sine projection
    if cfg.channels == "3ch":
        parts = [f",Zµ+ƝZIḊ¹Zƭ)ŒċP€µ⁹×þ{k_tok}÷{div_tok}ÆSḋ€µ⁺"]
    else:
        parts = [f",Zµ+ƝZIḊ¹Zƭ)ŒċP€¶²ṭÇµ⁹×þ{k_tok}÷{div_tok}ÆSḋ€µ⁺"]

    truncated_base = cfg.F is not None and cfg.F < cfg.full_base_feature_dim

    # Stage 2: optional flattening / truncation / ELM / L1 bias / pair expansion
    is_flat = False
    if cfg.elm_hidden > 0:
        # Flatten (and truncate if needed) before fixed chaotic ReLU projection
        if truncated_base:
            parts.append(f"µFḣ{_jelly_int(cfg.base_feature_dim)}")
        else:
            parts.append("µF")
        h_tok = _jelly_int(cfg.elm_hidden)
        if cfg.elm_mode == "relu":
            parts.append(f"µ⁹+þ{h_tok}*3ÆSḋ¹»0")
        else:
            parts.append(f"µ⁹+þ{h_tok}*3ÆSḋ¹»0;⁸")
        is_flat = True
    elif cfg.bias or (cfg.pair_mode != "single" and truncated_base):
        if truncated_base:
            parts.append(f"µFḣ{_jelly_int(cfg.base_feature_dim)}")
        else:
            parts.append("µF")
        is_flat = True

    if cfg.bias:
        parts.append("µASṭ")
        is_flat = True

    if cfg.pair_mode != "single":
        op = {"signed": "N", "half": "H", "sum": "F"}[cfg.pair_mode]
        if is_flat:
            parts.append(f"µ;{op}")
        else:
            # Ultra-compact path when tensor is still nested and untruncated:
            # `µF;N` concatenates flat `F(X)` with nested `-X`, and the final `ḋF`
            # flattens both into `[fx, -fx]` for only 4 code bytes!
            parts.append(f"µF;{op}")

    # Stage 3: weight literal, chaotic dictionary, truncated dot product, argmax - 1
    parts.append("µ“")
    prefix = "".join(parts)
    suffix = f"‘{_dict_suffix(cfg.C, cfg.weight_mode)}ḋFM’"
    return prefix, suffix


def code_byte_length(
    template_cfg: JellyTemplateConfig | Mapping[str, Any] | None = None,
) -> int:
    """Return exact SBCS code-byte overhead (excluding weight bytes) for a template."""
    prefix, suffix = build_template_parts(template_cfg)
    return len(prefix) + len(suffix)


def total_byte_length(
    template_cfg: JellyTemplateConfig | Mapping[str, Any] | None = None,
) -> int:
    """Return exact total SBCS file size (code bytes + weight bytes) for a template."""
    cfg = normalize_config(template_cfg)
    return code_byte_length(cfg) + cfg.num_weight_bytes


def compile_jelly(
    weights_idx: Sequence[int] | np.ndarray,
    template_cfg: JellyTemplateConfig | Mapping[str, Any] | None = None,
) -> tuple[bytes, str]:
    """Compile discrete weight indices + template config into `(raw_sbcs_bytes, utf8_str)`.

    Args:
        weights_idx: 1D integer array/sequence of length `cfg.num_weight_bytes`
            (with values in `0..249`), or shape `(2, cfg.effective_feature_dim)`
            when `cfg.pair_mode != "single"`.
        template_cfg: `JellyTemplateConfig`, dict, or None (defaults to MNIST-96).

    Returns:
        `(raw_sbcs_bytes, utf8_str)` where `len(raw_sbcs_bytes) == len(utf8_str)`
        and `decode_sbcs(raw_sbcs_bytes) == utf8_str`.
    """
    cfg = normalize_config(template_cfg)
    w_arr = _normalize_weights_1d(weights_idx, cfg)
    w_chars = encode_weight_indices(w_arr)
    prefix, suffix = build_template_parts(cfg)
    utf8_str = prefix + w_chars + suffix
    raw_sbcs_bytes = encode_sbcs(utf8_str)
    assert len(raw_sbcs_bytes) == len(utf8_str) == total_byte_length(cfg)
    return raw_sbcs_bytes, utf8_str


def evaluate_python(
    images_28x28: np.ndarray,
    weights_idx: Sequence[int] | np.ndarray,
    template_cfg: JellyTemplateConfig | Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Bit-exact Python float64 evaluation matching the compiled Jelly program.

    Args:
        images_28x28: Array of shape `(N, 28, 28)` or `(28, 28)`.
        weights_idx: Discrete weight byte indices in `0..249`.
        template_cfg: `JellyTemplateConfig`, dict, or None (MNIST-96).

    Returns:
        `(preds, logits)` where `preds` has shape `(N,)` int64 and `logits` has
        shape `(N, C)` float64.
    """
    cfg = normalize_config(template_cfg)
    w_arr = _normalize_weights_1d(weights_idx, cfg)
    X = extract_features(images_28x28, cfg)                  # (N, F_eff)
    X_exp = expand_features_for_pairs(X, cfg.pair_mode)      # (N, num_weight_bytes)
    D = get_dictionary(cfg.C, cfg.weight_mode)               # (250, C)
    W = D[w_arr]                                             # (num_weight_bytes, C)
    logits = X_exp @ W                                       # (N, C)
    preds = logits.argmax(axis=1).astype(np.int64)
    return preds, logits


def eval_jelly_inproc(utf8_str: str, image_28x28: np.ndarray) -> int:
    """Evaluate a compiled Jelly program in-process via `jelly.jelly_eval`."""
    arr = np.asarray(image_28x28)
    if arr.shape != (28, 28):
        raise ValueError(f"Expected single (28, 28) image, got {arr.shape}")
    out = jelly.jelly_eval(utf8_str, [arr.tolist()])
    if isinstance(out, list):
        if len(out) == 0:
            raise RuntimeError("Jelly program returned an empty list")
        return int(out[0])
    return int(out)


def _resolve_jelly_bin(jelly_bin: str | None = None) -> str:
    if jelly_bin:
        return jelly_bin
    # Do NOT resolve sys.executable symlink so venv/bin/jelly is found reliably.
    candidate = Path(sys.executable).parent / "jelly"
    if candidate.exists():
        return str(candidate)
    found = shutil.which("jelly")
    if found:
        return found
    raise FileNotFoundError("Could not locate `jelly` CLI executable.")


def run_jelly_cli(
    raw_sbcs_bytes: bytes,
    image_28x28: np.ndarray,
    jelly_bin: str | None = None,
    file_path: Path | str | None = None,
) -> int:
    """Execute a raw SBCS `.jelly` program via the official `jelly f` CLI binary.

    Writes `raw_sbcs_bytes` to disk (unless `file_path` is provided and already written)
    and invokes `jelly f <file> <28x28_nested_list>`, verifying exact binary SBCS execution.
    """
    arr = np.asarray(image_28x28)
    if arr.shape != (28, 28):
        raise ValueError(f"Expected single (28, 28) image, got {arr.shape}")

    bin_path = _resolve_jelly_bin(jelly_bin)
    tmp_path: str | None = None
    try:
        if file_path is not None:
            target_path = str(file_path)
        else:
            fd, tmp_path = tempfile.mkstemp(suffix=".jelly")
            with os.fdopen(fd, "wb") as f:
                f.write(raw_sbcs_bytes)
            target_path = tmp_path

        res = subprocess.run(
            [bin_path, "f", target_path, str(arr.tolist())],
            capture_output=True,
            text=True,
            check=True,
        )
        stdout = res.stdout.strip()
        return int(stdout)
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            os.unlink(tmp_path)
