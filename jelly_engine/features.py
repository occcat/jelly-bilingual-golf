"""Generalized multi-class Jelly feature extractors and chaotic weight dictionaries.

Supports the full family of ultra-compact Jelly spatial-frequency structure-tensor
classifiers generalizing MNIST-96.jelly to arbitrary spatial frequencies K, divisors,
channel sets (3ch structure tensor or 4ch + intensity^2), optional fixed zero-weight
ReLU ELM expansion, optional scale-matched L1 bias, arbitrary class counts C
(specifically C=10, C=25 Bilingual Digits, C=52 Bilingual Chars), chaotic weight
dictionaries, and 1-byte or 2-byte pair weight modes.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, Mapping

import numpy as np

VALID_WEIGHT_ALPHABET_SIZE = 250  # Code-page indices 0..249 (250..255 are delimiters)
VALID_CHANNELS = ("3ch", "4ch")
VALID_ELM_MODES = ("skip", "relu")
VALID_WEIGHT_MODES = ("pow", "mul", "mul_sq", "add_cb")
VALID_PAIR_MODES = ("single", "signed", "half", "sum")


@dataclass(frozen=True)
class JellyTemplateConfig:
    """Configuration for a compiled Jelly neural classifier program.

    Attributes:
        C: Number of output classes (e.g. 10, 25, 52).
        K: Number of 1D sine frequencies per spatial axis (default 5; K=1..10 uses 1 byte).
        div: Spatial sine divisor in `sin((k+1)*(i+1)/div)` (default 11).
        channels: `"3ch"` for [gy^2, gy*gx, gx^2], `"4ch"` for [gy^2, gy*gx, gx^2, I^2].
        F: Optional truncation of base spatial-frequency features (`<= n_ch * K * K`).
            None keeps all `n_ch * K * K` base features.
        elm_hidden: If > 0, adds a fixed zero-weight-byte random ReLU projection
            `h = ReLU(R @ x)` with `R[h, i] = sin(((i+1)+(h+1))**3)`.
            Requires `base_feature_dim <= 256` (since Jelly's `⁹ = 256`).
        elm_mode: `"skip"` concatenates `[ReLU(R @ x), x]`; `"relu"` uses `ReLU(R @ x)` only.
        bias: If True, appends a scale-matched strictly-positive L1 bias feature `sum(|x|)`
            via `µASṭ` (4 extra code bytes).
        weight_mode: Chaotic dictionary formula mapping byte `w in 0..249` and class `c in 1..C`:
            - `"pow"`:    `sin(int(w) ** c)`     (`*þ<C>ÆS`, valid for C <= 128)
            - `"mul"`:    `sin(int(w) * c)`      (`×þ<C>ÆS`, valid for all C >= 1)
            - `"mul_sq"`: `sin((int(w) * c)**2)` (`×þ<C>²ÆS`, valid for all C >= 1)
            - `"add_cb"`: `sin((int(w) + c)**3)` (`+þ<C>*3ÆS`, valid for all C >= 1)
        pair_mode: Weight encoding per effective feature:
            - `"single"`: 1 byte/feature  -> `D[w]`
            - `"signed"`: 2 bytes/feature -> `D[w1] - D[w2]`
            - `"half"`:   2 bytes/feature -> `D[w1] + 0.5 * D[w2]`
            - `"sum"`:    2 bytes/feature -> `D[w1] + D[w2]`
    """

    C: int = 10
    K: int = 5
    div: int = 11
    channels: str = "3ch"
    F: int | None = None
    elm_hidden: int = 0
    elm_mode: str = "skip"
    bias: bool = False
    weight_mode: str = "pow"
    pair_mode: str = "single"

    def __post_init__(self) -> None:
        if self.C < 2:
            raise ValueError(f"C must be >= 2, got {self.C}")
        if self.K < 1 or self.K > 256:
            raise ValueError(f"K must be in [1, 256], got {self.K}")
        if self.div < 1:
            raise ValueError(f"div must be >= 1, got {self.div}")
        if self.channels not in VALID_CHANNELS:
            raise ValueError(f"channels must be in {VALID_CHANNELS}, got {self.channels!r}")
        full_base = self.full_base_feature_dim
        if self.F is not None and not (1 <= self.F <= full_base):
            raise ValueError(f"F must be in [1, {full_base}], got {self.F}")
        if self.elm_hidden < 0:
            raise ValueError(f"elm_hidden must be >= 0, got {self.elm_hidden}")
        if self.elm_mode not in VALID_ELM_MODES:
            raise ValueError(f"elm_mode must be in {VALID_ELM_MODES}, got {self.elm_mode!r}")
        if self.elm_hidden > 0 and self.base_feature_dim > 256:
            raise ValueError(
                f"elm_hidden > 0 requires base_feature_dim <= 256 (Jelly ⁹=256), "
                f"got {self.base_feature_dim}"
            )
        if self.weight_mode not in VALID_WEIGHT_MODES:
            raise ValueError(
                f"weight_mode must be in {VALID_WEIGHT_MODES}, got {self.weight_mode!r}"
            )
        if self.weight_mode == "pow" and self.C > 128:
            raise ValueError(
                f"weight_mode='pow' overflows IEEE-754 float64 for C > 128 (249**129 > 1.79e308); "
                f"use weight_mode='add_cb' or 'mul_sq' for C={self.C}"
            )
        if self.pair_mode not in VALID_PAIR_MODES:
            raise ValueError(f"pair_mode must be in {VALID_PAIR_MODES}, got {self.pair_mode!r}")

    @property
    def num_channels(self) -> int:
        return 3 if self.channels == "3ch" else 4

    @property
    def full_base_feature_dim(self) -> int:
        return self.num_channels * self.K * self.K

    @property
    def base_feature_dim(self) -> int:
        return self.full_base_feature_dim if self.F is None else self.F

    @property
    def effective_feature_dim(self) -> int:
        """Feature dimension returned by `extract_features(images, cfg)`."""
        if self.elm_hidden == 0:
            dim = self.base_feature_dim
        elif self.elm_mode == "relu":
            dim = self.elm_hidden
        else:
            dim = self.elm_hidden + self.base_feature_dim
        return dim + (1 if self.bias else 0)

    @property
    def pair_multiplier(self) -> int:
        return 1 if self.pair_mode == "single" else 2

    @property
    def num_weight_bytes(self) -> int:
        """Exact number of weight bytes expected by `compile_jelly`."""
        return self.effective_feature_dim * self.pair_multiplier

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_config(
    template_cfg: JellyTemplateConfig | Mapping[str, Any] | None = None,
) -> JellyTemplateConfig:
    """Convert None / dict / JellyTemplateConfig into a validated JellyTemplateConfig."""
    if template_cfg is None:
        return JellyTemplateConfig(C=10, K=5, div=11, channels="3ch", F=54)
    if isinstance(template_cfg, JellyTemplateConfig):
        return template_cfg
    if isinstance(template_cfg, Mapping):
        return JellyTemplateConfig(**dict(template_cfg))
    raise TypeError(f"Unsupported template_cfg type: {type(template_cfg).__name__}")


@lru_cache(maxsize=64)
def _spatial_sine_basis(K: int, div: int, length: int = 28) -> np.ndarray:
    """Exact Jelly spatial sine basis B[k, i] = math.sin((k+1) * (i+1) / div)."""
    arr = np.array(
        [[math.sin((k + 1) * (i + 1) / float(div)) for i in range(length)] for k in range(K)],
        dtype=np.float64,
    )
    arr.setflags(write=False)
    return arr


@lru_cache(maxsize=32)
def _elm_projection_matrix(H: int, F_base: int) -> np.ndarray:
    """Exact Jelly fixed chaotic projection R[h, i] = math.sin(((i+1) + (h+1)) ** 3)."""
    arr = np.array(
        [[math.sin((i + h) ** 3) for i in range(1, F_base + 1)] for h in range(1, H + 1)],
        dtype=np.float64,
    )
    arr.setflags(write=False)
    return arr


@lru_cache(maxsize=64)
def get_dictionary(C: int, weight_mode: str = "pow") -> np.ndarray:
    """Return bit-exact Jelly chaotic weight codebook D of shape float64[250, C].

    Row `w` (for `w in 0..249`, all non-delimiter bytes in Jelly's 256-byte codepage)
    holds the class-weight vector generated by Jelly for character `code_page[w]`:
      - `"pow"`:    `math.sin(int(w) ** (c + 1))`
      - `"mul"`:    `math.sin(int(w) * (c + 1))`
      - `"mul_sq"`: `math.sin((int(w) * (c + 1)) ** 2)`
      - `"add_cb"`: `math.sin((int(w) + (c + 1)) ** 3)`

    CRITICAL: Uses exact Python arbitrary-precision integer arithmetic prior to
    `math.sin(...)` to guarantee 0.0 bitwise discrepancy vs the Jelly interpreter.
    Returns a read-only cached float64 array (copy if mutating).
    """
    if C < 1:
        raise ValueError(f"C must be >= 1, got {C}")
    if weight_mode not in VALID_WEIGHT_MODES:
        raise ValueError(f"weight_mode must be in {VALID_WEIGHT_MODES}, got {weight_mode!r}")
    if weight_mode == "pow" and C > 128:
        raise ValueError(
            f"weight_mode='pow' overflows float64 for C={C} > 128; use 'add_cb' or 'mul_sq'"
        )

    if weight_mode == "pow":
        D = np.array(
            [
                [math.sin(w ** c) for c in range(1, C + 1)]
                for w in range(VALID_WEIGHT_ALPHABET_SIZE)
            ],
            dtype=np.float64,
        )
    elif weight_mode == "mul":
        D = np.array(
            [
                [math.sin(w * c) for c in range(1, C + 1)]
                for w in range(VALID_WEIGHT_ALPHABET_SIZE)
            ],
            dtype=np.float64,
        )
    elif weight_mode == "mul_sq":
        D = np.array(
            [
                [math.sin((w * c) ** 2) for c in range(1, C + 1)]
                for w in range(VALID_WEIGHT_ALPHABET_SIZE)
            ],
            dtype=np.float64,
        )
    else:  # add_cb
        D = np.array(
            [
                [math.sin((w + c) ** 3) for c in range(1, C + 1)]
                for w in range(VALID_WEIGHT_ALPHABET_SIZE)
            ],
            dtype=np.float64,
        )
    D.setflags(write=False)
    return D


def expand_features_for_pairs(features: np.ndarray, pair_mode: str = "single") -> np.ndarray:
    """Expand feature matrix (N, F) according to `pair_mode` into (N, F * mult).

    Allows any 1-byte-per-feature optimizer to optimize 2-byte pair modes seamlessly:
      - `"single"`: X           -> (N, F)
      - `"signed"`: [X, -X]     -> (N, 2F)  => W1 @ X - W2 @ X
      - `"half"`:   [X, 0.5*X]  -> (N, 2F)  => W1 @ X + 0.5 * W2 @ X
      - `"sum"`:    [X, X]      -> (N, 2F)  => W1 @ X + W2 @ X
    """
    if pair_mode not in VALID_PAIR_MODES:
        raise ValueError(f"pair_mode must be in {VALID_PAIR_MODES}, got {pair_mode!r}")
    X = np.asarray(features, dtype=np.float64)
    if X.ndim == 1:
        X = X[None, :]
    if pair_mode == "single":
        return X
    if pair_mode == "signed":
        return np.concatenate([X, -X], axis=1)
    if pair_mode == "half":
        return np.concatenate([X, 0.5 * X], axis=1)
    return np.concatenate([X, X], axis=1)


def extract_features(
    images_28x28: np.ndarray,
    template_cfg: JellyTemplateConfig | Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Extract bit-exact Jelly features `float64[N, F_eff]` from 28x28 images.

    Args:
        images_28x28: Array of shape `(N, 28, 28)` or `(28, 28)` (uint8 or float).
            If a single `(28, 28)` image is provided, it is treated as `N=1` and
            the return shape is `(1, F_eff)`.
        template_cfg: `JellyTemplateConfig`, dict of config fields, or None (MNIST-96).

    Returns:
        `np.ndarray` of dtype `float64` and shape `(N, cfg.effective_feature_dim)`.
        Note: Does NOT apply `pair_mode` doubling; use `expand_features_for_pairs`
        or `evaluate_python` when applying 2-byte pair weights.
    """
    cfg = normalize_config(template_cfg)
    arr = np.asarray(images_28x28, dtype=np.float64)
    if arr.ndim == 2 and arr.shape == (28, 28):
        X = arr[None, :, :]
    elif arr.ndim == 3 and arr.shape[1:] == (28, 28):
        X = arr
    else:
        raise ValueError(f"Expected images of shape (N, 28, 28) or (28, 28), got {arr.shape}")

    N = X.shape[0]
    B = _spatial_sine_basis(cfg.K, cfg.div, length=28)
    B26 = B[:, :26]
    B27 = B[:, :27]
    B28 = B[:, :28]

    # Exact central-difference gradient pair from `,Zµ+ƝZIḊ¹Zƭ)`
    s0 = X[:, :-1, :] + X[:, 1:, :]       # (N, 27, 28)
    t0 = np.swapaxes(s0, 1, 2)            # (N, 28, 27)
    d0 = t0[:, :, 1:] - t0[:, :, :-1]     # (N, 28, 26)
    gy = d0[:, 1:, :]                     # (N, 27, 26)

    XT = np.swapaxes(X, 1, 2)             # (N, 28, 28)
    s1 = XT[:, :-1, :] + XT[:, 1:, :]     # (N, 27, 28)
    t1 = np.swapaxes(s1, 1, 2)            # (N, 28, 27)
    d1 = t1[:, :, 1:] - t1[:, :, :-1]     # (N, 28, 26)
    gx = np.swapaxes(d1[:, 1:, :], 1, 2)  # (N, 26, 27)

    # 3-channel oriented structure tensor: [gy^2, ragged(gy*gx), gx^2]
    ch0 = gy * gy  # (N, 27, 26)
    ch2 = gx * gx  # (N, 26, 27)

    p1_ch0 = np.einsum("nrc,kc->nkr", ch0, B26)  # (N, K, 27)
    p1_ch2 = np.einsum("nrc,kc->nkr", ch2, B27)  # (N, K, 26)

    ch1_top = np.empty((N, 26, 27), dtype=np.float64)
    ch1_top[:, :, :26] = gy[:, :26, :26] * gx[:, :26, :26]
    ch1_top[:, :, 26] = gx[:, :26, 26]
    p1_ch1_top = np.einsum("nrc,kc->nkr", ch1_top, B27)     # (N, K, 26)
    p1_ch1_bot = np.einsum("nc,kc->nk", gy[:, 26, :], B26)  # (N, K)
    p1_ch1 = np.concatenate([p1_ch1_top, p1_ch1_bot[:, :, None]], axis=2)  # (N, K, 27)

    p2_ch0 = np.einsum("nkr,mr->nmk", p1_ch0, B27)  # (N, K, K)
    p2_ch1 = np.einsum("nkr,mr->nmk", p1_ch1, B27)  # (N, K, K)
    p2_ch2 = np.einsum("nkr,mr->nmk", p1_ch2, B26)  # (N, K, K)

    if cfg.channels == "3ch":
        feats = np.stack([p2_ch0, p2_ch1, p2_ch2], axis=-1).reshape(N, 3 * cfg.K * cfg.K)
    else:
        # 4th channel: I^2 (28x28) appended via `¶²ṭÇ`
        ch3 = X * X
        p1_ch3 = np.einsum("nrc,kc->nkr", ch3, B28)  # (N, K, 28)
        p2_ch3 = np.einsum("nkr,mr->nmk", p1_ch3, B28)  # (N, K, K)
        feats = np.stack([p2_ch0, p2_ch1, p2_ch2, p2_ch3], axis=-1).reshape(
            N, 4 * cfg.K * cfg.K
        )

    # Optional truncation of base features
    if cfg.F is not None:
        feats = feats[:, : cfg.F]

    # Optional zero-weight-byte fixed chaotic ReLU ELM layer
    if cfg.elm_hidden > 0:
        R = _elm_projection_matrix(cfg.elm_hidden, feats.shape[1])  # (H, F_base)
        h = np.maximum(feats @ R.T, 0.0)  # (N, H)
        if cfg.elm_mode == "relu":
            feats = h
        else:
            feats = np.concatenate([h, feats], axis=1)

    # Optional scale-matched L1 bias (`µASṭ`)
    if cfg.bias:
        l1_bias = np.sum(np.abs(feats), axis=1, keepdims=True)
        feats = np.concatenate([feats, l1_bias], axis=1)

    return np.ascontiguousarray(feats, dtype=np.float64)
