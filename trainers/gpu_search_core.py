#!/usr/bin/env python3
"""PyTorch GPU discrete byte-dictionary optimizer core for ultra-compact Jelly classifiers.

In `ke_vgeniy`'s 96-byte Jelly MNIST paradigm, a tiny parameter-free Jelly feature
extractor maps each 28x28 image to F real features X in R^{N x F}, and F discrete
weight bytes b_1, ..., b_F in {0, ..., V-1} (V <= 250 valid Jelly string-literal
code-page bytes) index rows of a chaotic trigonometric dictionary D in R^{V x C}
(e.g., D[v, c] = sin(v^(c+1))) so class logits are:

    Z = sum_{f=1}^F X[:, f] * D[b_f, :]  in R^{N x C}

For higher byte budgets along the byte-vs-accuracy Pareto frontier, 2-byte-per-feature
models use signed or additive byte pairs:

    Z = sum_{f=1}^F X[:, f] * (D[b_{f,1}, :] + alpha * D[b_{f,2}, :])

This module is intentionally self-contained (stdlib + NumPy + PyTorch only) so Wave 2
training jobs can upload it directly into Google Colab `/content/gpu_search_core.py`
and run seamlessly on CUDA (A100/L4/T4), Apple MPS, or CPU.

Core components:
  1. Continuous Linear Teacher Solver (`fit_linear_teacher`):
     Closed-form Ridge sweep + Cross-Entropy L-BFGS/AdamW upper bound (<0.5s on GPU).
  2. Logit-Space Greedy Matching Pursuit (`matching_pursuit_init`) and
     Differentiable Annealed Soft-Dictionary / Gumbel-Softmax (`optimize_soft_dictionary`):
     Continuous-to-discrete warm-starts with learnable logit temperature scaling.
  3. Vectorized GPU Batched Coordinate Descent (`discrete_coordinate_search`),
     Simulated Annealing, and Joint Pairwise Swap Polishing (`pairwise_swap_polish`):
     Evaluates all V <= 250 candidates simultaneously in tiled `[V, B, C]` GPU passes
     using incremental residual logits Z_res = Z - x_f * D[b_f].
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F_nn


# ---------------------------------------------------------------------------
# Device & Trigonometric Dictionary Helpers
# ---------------------------------------------------------------------------


def select_device(preferred: str = "auto") -> torch.device:
    """Select the fastest available PyTorch compute device (`cuda` -> `mps` -> `cpu`)."""
    pref = preferred.lower()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(pref)


def build_trig_dictionary(
    num_classes: int,
    vocab_size: int = 250,
    mode: Literal["pow_sin", "mul_sin", "pow_cos", "mul_cos"] = "pow_sin",
    byte_values: Optional[Sequence[int]] = None,
    freq_scale: float = 1.0,
) -> np.ndarray:
    """Build exact IEEE-754 float64 Jelly chaotic trigonometric dictionary D[v, c].

    Matches Jelly's `*þ<C>ÆS` semantics (`math.sin(int(v) ** (c + 1))` for c=0..C-1)
    using exact arbitrary-precision Python integers before trigonometric evaluation.
    """
    if num_classes <= 0:
        raise ValueError(f"num_classes must be positive, got {num_classes}")
    values = list(range(vocab_size)) if byte_values is None else [int(v) for v in byte_values]
    V = len(values)
    D = np.empty((V, num_classes), dtype=np.float64)
    for row_idx, v in enumerate(values):
        iv = int(v)
        for c in range(num_classes):
            exp = c + 1
            if mode == "pow_sin":
                arg = float(iv ** exp) * freq_scale
                D[row_idx, c] = math.sin(arg)
            elif mode == "pow_cos":
                arg = float(iv ** exp) * freq_scale
                D[row_idx, c] = math.cos(arg)
            elif mode == "mul_sin":
                arg = float(iv * exp) * freq_scale
                D[row_idx, c] = math.sin(arg)
            elif mode == "mul_cos":
                arg = float(iv * exp) * freq_scale
                D[row_idx, c] = math.cos(arg)
            else:
                raise ValueError(f"Unsupported dictionary mode: {mode!r}")
    return D


PAIR_MODE_BUDGETS: dict[str, tuple[int, float]] = {
    "single": (1, 1.0),
    "signed": (2, -1.0),
    "half": (2, 0.5),
    "sum": (2, 1.0),
}


def pair_mode_to_budget(pair_mode: str) -> tuple[int, float]:
    """Map `jelly_engine` pair_mode ('single'|'signed'|'half'|'sum') to (bytes_per_feature, pair_alpha)."""
    if pair_mode not in PAIR_MODE_BUDGETS:
        raise ValueError(f"Unsupported pair_mode {pair_mode!r}; expected one of {list(PAIR_MODE_BUDGETS)}")
    return PAIR_MODE_BUDGETS[pair_mode]


def expand_features_for_budget(
    X: np.ndarray,
    bytes_per_feature: int = 1,
    pair_alpha: float = -1.0,
) -> np.ndarray:
    """Expand feature matrix X (N, F) for multi-byte-per-feature linear budgets.

    - bytes_per_feature == 1: returns X unchanged with shape (N, F).
    - bytes_per_feature == 2: returns [X, pair_alpha * X] with shape (N, 2F), so
      sum_f X[:, f] * (D[b1_f] + pair_alpha * D[b2_f]) is exact 1-byte linear algebra.
    - bytes_per_feature > 2: powers of pair_alpha [X, alpha*X, alpha^2*X, ...].
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if bytes_per_feature == 1:
        return X_arr
    if bytes_per_feature < 1:
        raise ValueError(f"bytes_per_feature must be >= 1, got {bytes_per_feature}")
    blocks = [X_arr * (pair_alpha ** k) for k in range(bytes_per_feature)]
    return np.concatenate(blocks, axis=1)


def evaluate_discrete_float64(
    X: np.ndarray,
    y: np.ndarray,
    D: np.ndarray,
    weights_idx: Sequence[int],
    bytes_per_feature: int = 1,
    pair_alpha: float = -1.0,
) -> dict[str, float]:
    """Exact IEEE-754 float64 evaluation matching Jelly's native dot-product arithmetic."""
    X_eff = expand_features_for_budget(X, bytes_per_feature=bytes_per_feature, pair_alpha=pair_alpha)
    D64 = np.asarray(D, dtype=np.float64)
    idx = np.asarray(weights_idx, dtype=np.int64)
    y_arr = np.asarray(y, dtype=np.int64)
    if idx.shape[0] != X_eff.shape[1]:
        raise ValueError(
            f"weights_idx length ({idx.shape[0]}) != effective feature dim ({X_eff.shape[1]})"
        )
    W64 = D64[idx]  # (F_eff, C)
    logits = X_eff @ W64  # (N, C)
    preds = np.argmax(logits, axis=1)
    acc = float(np.mean(preds == y_arr))

    # Compute exact top-1 vs best-other margin
    n = logits.shape[0]
    true_logits = logits[np.arange(n), y_arr]
    masked = logits.copy()
    masked[np.arange(n), y_arr] = -np.inf
    other_max = np.max(masked, axis=1)
    margins = true_logits - other_max

    # Macro accuracy across present classes
    classes = np.unique(y_arr)
    macro_acc = float(np.mean([np.mean(preds[y_arr == c] == c) for c in classes]))
    return {
        "accuracy": acc,
        "macro_accuracy": macro_acc,
        "correct": int(np.sum(preds == y_arr)),
        "total": int(n),
        "mean_margin": float(np.mean(margins)),
        "median_margin": float(np.median(margins)),
    }


def _to_float32_tensor(arr: np.ndarray | torch.Tensor, device: torch.device) -> torch.Tensor:
    if isinstance(arr, torch.Tensor):
        return arr.to(device=device, dtype=torch.float32, non_blocking=True).contiguous()
    return torch.as_tensor(np.asarray(arr, dtype=np.float32), dtype=torch.float32, device=device).contiguous()


def _to_long_tensor(arr: np.ndarray | torch.Tensor, device: torch.device) -> torch.Tensor:
    if isinstance(arr, torch.Tensor):
        return arr.to(device=device, dtype=torch.long, non_blocking=True).contiguous()
    return torch.as_tensor(np.asarray(arr, dtype=np.int64), dtype=torch.long, device=device).contiguous()


def _compute_tile_size(
    num_samples: int,
    vocab_size: int,
    num_classes: int,
    device: torch.device,
    max_tile_mb: Optional[float] = None,
) -> int:
    """Choose sample batch tile size B so `[V, B, C]` float32 tensors stay cache/VRAM friendly."""
    if max_tile_mb is None:
        max_tile_mb = 128.0 if device.type == "cuda" else 32.0
    bytes_per_sample = max(1, vocab_size * num_classes * 4)
    target_bytes = int(max_tile_mb * 1024 * 1024)
    tile = max(128, target_bytes // bytes_per_sample)
    return min(num_samples, tile)


# ---------------------------------------------------------------------------
# 1. Continuous Linear Teacher Solver
# ---------------------------------------------------------------------------


@dataclass
class LinearTeacherResult:
    """Continuous linear upper-bound classifier on features X."""

    W: np.ndarray  # (F, C) float64
    bias: Optional[np.ndarray]  # (C,) float64 or None
    train_acc: float
    val_acc: float
    train_loss: float
    val_loss: float
    ridge_val_acc: float
    ce_val_acc: float
    best_ridge_lambda: float
    elapsed_sec: float

    def summary_dict(self) -> dict[str, Any]:
        return {
            "train_acc": round(self.train_acc, 6),
            "val_acc": round(self.val_acc, 6),
            "train_loss": round(self.train_loss, 6),
            "val_loss": round(self.val_loss, 6),
            "ridge_val_acc": round(self.ridge_val_acc, 6),
            "ce_val_acc": round(self.ce_val_acc, 6),
            "best_ridge_lambda": self.best_ridge_lambda,
            "elapsed_sec": round(self.elapsed_sec, 4),
        }


def fit_linear_teacher(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    num_classes: Optional[int] = None,
    device: str | torch.device = "auto",
    fit_bias: bool = False,
    ridge_lambdas: Sequence[float] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0),
    ce_steps: int = 120,
    ce_wd: float = 1e-4,
    ce_lr: float = 0.05,
    use_lbfgs: bool = True,
) -> LinearTeacherResult:
    """Fit Ridge + Cross-Entropy continuous linear teacher to score Jelly features rapidly.

    Features are internally column-scaled for numerical conditioning and unscaled back
    to original feature coordinates so `X @ W (+ bias)` directly matches raw features.
    """
    t0 = time.perf_counter()
    dev = select_device(device) if isinstance(device, str) else device

    X_tr = _to_float32_tensor(X_train, dev)
    y_tr = _to_long_tensor(y_train, dev)
    N, F = X_tr.shape
    C = int(num_classes) if num_classes is not None else int(y_tr.max().item()) + 1

    has_val = X_val is not None and y_val is not None
    X_va = _to_float32_tensor(X_val, dev) if has_val else X_tr
    y_va = _to_long_tensor(y_val, dev) if has_val else y_tr

    # Column RMS scaling (without centering if fit_bias=False so zero-bias holds exactly)
    col_rms = torch.sqrt(torch.mean(X_tr * X_tr, dim=0) + 1e-8).clamp(min=1e-4)
    X_tr_s = X_tr / col_rms
    X_va_s = X_va / col_rms

    if fit_bias:
        ones_tr = torch.ones((N, 1), dtype=torch.float32, device=dev)
        ones_va = torch.ones((X_va_s.shape[0], 1), dtype=torch.float32, device=dev)
        A_tr = torch.cat([X_tr_s, ones_tr], dim=1)
        A_va = torch.cat([X_va_s, ones_va], dim=1)
    else:
        A_tr = X_tr_s
        A_va = X_va_s

    F_aug = A_tr.shape[1]
    # Solve Ridge on CPU/CUDA (MPS linalg.solve fallback to CPU for exactness)
    solve_dev = dev if dev.type != "mps" else torch.device("cpu")
    A_tr_d = A_tr.to(solve_dev)
    A_va_d = A_va.to(solve_dev)
    y_tr_d = y_tr.to(solve_dev)
    y_va_d = y_va.to(solve_dev)

    Y_oh = F_nn.one_hot(y_tr_d, num_classes=C).to(dtype=torch.float32)
    AtA = A_tr_d.T @ A_tr_d
    AtY = A_tr_d.T @ Y_oh
    eye = torch.eye(F_aug, dtype=torch.float32, device=solve_dev)
    if fit_bias:
        eye[-1, -1] = 0.0  # Do not regularize bias term

    best_ridge_acc = -1.0
    best_ridge_lam = float(ridge_lambdas[0])
    best_W_ridge: Optional[torch.Tensor] = None

    for lam in ridge_lambdas:
        reg = float(lam) * float(N)
        try:
            W_cand = torch.linalg.solve(AtA + reg * eye, AtY)
        except RuntimeError:
            W_cand = torch.linalg.lstsq(AtA + reg * eye, AtY).solution
        with torch.no_grad():
            preds = (A_va_d @ W_cand).argmax(dim=1)
            acc = float((preds == y_va_d).float().mean().item())
        if acc > best_ridge_acc:
            best_ridge_acc = acc
            best_ridge_lam = float(lam)
            best_W_ridge = W_cand

    assert best_W_ridge is not None
    # Calibrate Ridge logit scale for Cross-Entropy warm-start
    W_init = best_W_ridge.to(dev)
    with torch.no_grad():
        init_logits = A_tr @ W_init
        std = init_logits.std().clamp(min=1e-4)
        W_init = W_init * (2.5 / std)

    # Cross-Entropy refinement (AdamW + optional L-BFGS on CUDA/CPU)
    W_param = W_init.detach().contiguous().clone().requires_grad_(True)
    best_ce_val_acc = -1.0
    best_ce_W = W_init.detach().contiguous().clone()

    def _eval_and_track(W_cur: torch.Tensor) -> tuple[float, float]:
        nonlocal best_ce_val_acc, best_ce_W
        with torch.no_grad():
            va_logits = A_va @ W_cur
            va_loss = float(F_nn.cross_entropy(va_logits, y_va).item())
            va_acc = float((va_logits.argmax(dim=1) == y_va).float().mean().item())
            if va_acc >= best_ce_val_acc:
                best_ce_val_acc = va_acc
                best_ce_W = W_cur.detach().clone()
            return va_acc, va_loss

    _eval_and_track(W_param)

    if ce_steps > 0:
        if use_lbfgs and dev.type != "mps" and N <= 100_000:
            lbfgs_iters = max(15, min(60, ce_steps // 2))
            opt_lbfgs = torch.optim.LBFGS(
                [W_param],
                lr=1.0,
                max_iter=lbfgs_iters,
                history_size=20,
                line_search_fn="strong_wolfe",
            )

            def _closure() -> torch.Tensor:
                opt_lbfgs.zero_grad(set_to_none=True)
                logits = A_tr @ W_param
                loss = F_nn.cross_entropy(logits, y_tr)
                if ce_wd > 0:
                    w_reg = W_param[:-1] if fit_bias else W_param
                    loss = loss + 0.5 * ce_wd * torch.sum(w_reg * w_reg) / F
                loss.backward()
                return loss

            opt_lbfgs.step(_closure)
            _eval_and_track(W_param)
        else:
            opt = torch.optim.AdamW([W_param], lr=ce_lr, weight_decay=ce_wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, ce_steps))
            for step in range(ce_steps):
                opt.zero_grad(set_to_none=True)
                logits = A_tr @ W_param
                loss = F_nn.cross_entropy(logits, y_tr)
                loss.backward()
                opt.step()
                sched.step()
                if (step + 1) % 20 == 0 or step == ce_steps - 1:
                    _eval_and_track(W_param)

    # Pick whichever teacher (CE vs Ridge) achieved higher validation accuracy
    W_best_aug = best_ce_W if best_ce_val_acc >= best_ridge_acc else W_init
    with torch.no_grad():
        tr_logits = A_tr @ W_best_aug
        va_logits = A_va @ W_best_aug
        train_acc = float((tr_logits.argmax(dim=1) == y_tr).float().mean().item())
        val_acc = float((va_logits.argmax(dim=1) == y_va).float().mean().item())
        train_loss = float(F_nn.cross_entropy(tr_logits, y_tr).item())
        val_loss = float(F_nn.cross_entropy(va_logits, y_va).item())

    # Map weights back to unscaled raw feature coordinates
    W_cpu = W_best_aug.detach().cpu().numpy().astype(np.float64)
    rms_cpu = col_rms.detach().cpu().numpy().astype(np.float64)
    if fit_bias:
        W_raw = W_cpu[:-1, :] / rms_cpu[:, None]
        bias_raw: Optional[np.ndarray] = W_cpu[-1, :].copy()
    else:
        W_raw = W_cpu / rms_cpu[:, None]
        bias_raw = None

    return LinearTeacherResult(
        W=W_raw,
        bias=bias_raw,
        train_acc=train_acc,
        val_acc=val_acc,
        train_loss=train_loss,
        val_loss=val_loss,
        ridge_val_acc=best_ridge_acc,
        ce_val_acc=best_ce_val_acc,
        best_ridge_lambda=best_ridge_lam,
        elapsed_sec=time.perf_counter() - t0,
    )


def score_feature_candidates(
    candidates: dict[str, tuple[np.ndarray, np.ndarray]],
    y_train: np.ndarray,
    y_val: np.ndarray,
    num_classes: Optional[int] = None,
    device: str | torch.device = "auto",
    fit_bias: bool = False,
    ce_steps: int = 80,
) -> list[dict[str, Any]]:
    """Rapidly rank candidate Jelly feature extractors by continuous linear upper bound.

    Args:
        candidates: Mapping `name -> (X_train, X_val)`.
    Returns:
        List of dicts sorted by descending `val_acc`.
    """
    rows: list[dict[str, Any]] = []
    for name, (x_tr, x_va) in candidates.items():
        res = fit_linear_teacher(
            X_train=x_tr,
            y_train=y_train,
            X_val=x_va,
            y_val=y_val,
            num_classes=num_classes,
            device=device,
            fit_bias=fit_bias,
            ce_steps=ce_steps,
        )
        rows.append(
            {
                "name": name,
                "num_features": int(np.asarray(x_tr).shape[1]),
                **res.summary_dict(),
            }
        )
    rows.sort(key=lambda r: (r["val_acc"], r["train_acc"]), reverse=True)
    return rows


# ---------------------------------------------------------------------------
# 2. Greedy Logit-Space Matching Pursuit & Soft-Dictionary Annealing
# ---------------------------------------------------------------------------


def matching_pursuit_init(
    X_train: np.ndarray,
    teacher_W: np.ndarray,
    D: np.ndarray,
    device: str | torch.device = "auto",
    num_sweeps: int = 5,
    scale_grid: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
    y_train: Optional[np.ndarray] = None,
    noise_std: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Initialize discrete byte indices via cyclic logit-space matching pursuit.

    Matches continuous teacher logits `gamma * (X @ teacher_W)` using `sum_f X[:,f] * D[b_f]`
    with an O(N*C + V*C) closed-form score per feature. Sweeps `gamma` over `scale_grid`
    and returns the discrete byte vector `b` in `{0, ..., V-1}^F`.
    """
    dev = select_device(device) if isinstance(device, str) else device
    X = _to_float32_tensor(X_train, dev)  # (N, F)
    D_t = _to_float32_tensor(D, dev)  # (V, C)
    W_t = _to_float32_tensor(teacher_W, dev)  # (F_w, C)

    N, F = X.shape
    V, C = D_t.shape
    if W_t.shape[0] != F:
        # Handle expanded multi-byte feature matrices where teacher_W has original F0 rows
        if F % W_t.shape[0] == 0:
            reps = F // W_t.shape[0]
            W_eff = W_t.repeat(reps, 1) / float(reps)
        else:
            raise ValueError(f"teacher_W shape {W_t.shape} incompatible with X shape {X.shape}")
    else:
        W_eff = W_t

    Z_target_base = X @ W_eff  # (N, C)
    # Normalize target logits scale to match typical dictionary magnitude
    col_norms_sq = torch.sum(X * X, dim=0).clamp(min=1e-12)  # (F,)
    d_norms_sq = torch.sum(D_t * D_t, dim=1)  # (V,)
    expected_z_rms = torch.sqrt(torch.mean(col_norms_sq) * torch.mean(d_norms_sq) * F / C).clamp(min=1e-6)
    target_rms = torch.sqrt(torch.mean(Z_target_base * Z_target_base)).clamp(min=1e-6)
    base_scale = float((expected_z_rms / target_rms).item())

    # Order features by descending teacher impact
    impact = torch.sqrt(col_norms_sq) * torch.linalg.norm(W_eff, dim=1)
    feat_order = torch.argsort(impact, descending=True).tolist()

    y_t = _to_long_tensor(y_train, dev) if y_train is not None else None
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))

    best_score = -float("inf")
    best_idx: Optional[np.ndarray] = None

    with torch.no_grad():
        for mult in scale_grid:
            Z_target = Z_target_base * (base_scale * float(mult))
            idx = torch.zeros(F, dtype=torch.long, device=dev)
            Z_cur = torch.zeros((N, C), dtype=torch.float32, device=dev)

            for sweep in range(max(1, num_sweeps)):
                for f in feat_order:
                    xf = X[:, f]  # (N,)
                    if sweep > 0:
                        Z_cur = Z_cur - xf.unsqueeze(1) * D_t[idx[f]].unsqueeze(0)
                    R = Z_target - Z_cur  # (N, C)
                    # Minimize ||R - xf * D[v]||^2 <=> maximize 2 (xf^T R) @ D^T - ||xf||^2 ||D||^2
                    g = xf @ R  # (C,)
                    scores = 2.0 * (D_t @ g) - col_norms_sq[f] * d_norms_sq
                    if noise_std > 0.0 and sweep == 0:
                        noise = torch.randn(V, generator=gen, device=dev, dtype=torch.float32)
                        scores = scores + noise * (noise_std * scores.std().clamp(min=1e-6))
                    best_v = int(torch.argmax(scores).item())
                    idx[f] = best_v
                    Z_cur = Z_cur + xf.unsqueeze(1) * D_t[best_v].unsqueeze(0)

            if y_t is not None:
                score = float((Z_cur.argmax(dim=1) == y_t).float().mean().item())
            else:
                # Negative normalized MSE
                mse = float(torch.mean((Z_target - Z_cur) ** 2).item())
                score = -mse / (float(torch.mean(Z_target ** 2).item()) + 1e-8)

            if score > best_score:
                best_score = score
                best_idx = idx.cpu().numpy().astype(np.int64)

    assert best_idx is not None
    return best_idx


@dataclass
class SoftDictionaryResult:
    """Output from differentiable annealed soft-dictionary / Gumbel-Softmax search."""

    best_hard_idx: np.ndarray  # (F,) int64
    final_hard_idx: np.ndarray  # (F,) int64
    best_val_acc: float
    best_train_acc: float
    final_soft_loss: float
    learned_logit_scale: float
    elapsed_sec: float


def optimize_soft_dictionary(
    X_train: np.ndarray,
    y_train: np.ndarray,
    D: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    teacher_W: Optional[np.ndarray] = None,
    device: str | torch.device = "auto",
    steps: int = 400,
    batch_size: int = 2048,
    lr: float = 0.15,
    tau_start: float = 2.0,
    tau_end: float = 0.08,
    use_gumbel: bool = True,
    straight_through: bool = False,
    entropy_reg: float = 1e-3,
    label_smoothing: float = 0.0,
    eval_every: int = 25,
    seed: int = 42,
) -> SoftDictionaryResult:
    """Optimize relaxed byte selection P in Delta_V^F via annealed Gumbel-Softmax.

    Includes a learnable output logit scale `exp(log_scale)` so cross-entropy
    sharpens cleanly despite the fixed amplitude of the trigonometric dictionary D.
    Periodically projects P -> argmax to retain the strongest discrete byte vector.
    """
    t0 = time.perf_counter()
    dev = select_device(device) if isinstance(device, str) else device
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))

    X_tr = _to_float32_tensor(X_train, dev)
    y_tr = _to_long_tensor(y_train, dev)
    D_t = _to_float32_tensor(D, dev)
    N, F = X_tr.shape
    V, C = D_t.shape

    has_val = X_val is not None and y_val is not None
    X_va = _to_float32_tensor(X_val, dev) if has_val else X_tr
    y_va = _to_long_tensor(y_val, dev) if has_val else y_tr

    # Initialize selection logits Phi (F, V)
    if teacher_W is not None:
        W_t = _to_float32_tensor(teacher_W, dev)
        if W_t.shape[0] != F and F % W_t.shape[0] == 0:
            reps = F // W_t.shape[0]
            W_t = W_t.repeat(reps, 1) / float(reps)
        # Cosine similarity warm-start
        W_norm = F_nn.normalize(W_t, dim=1, eps=1e-6)
        D_norm = F_nn.normalize(D_t, dim=1, eps=1e-6)
        phi_init = (W_norm @ D_norm.T) * 2.5
        phi_init = phi_init + 0.15 * torch.randn((F, V), generator=gen, device=dev, dtype=torch.float32)
    else:
        phi_init = 0.1 * torch.randn((F, V), generator=gen, device=dev, dtype=torch.float32)

    # Estimate initial logit scale so typical logits have std ~ 2.0
    with torch.no_grad():
        sample_n = min(N, 1024)
        p0 = torch.softmax(phi_init / tau_start, dim=-1)
        z0 = X_tr[:sample_n] @ (p0 @ D_t)
        init_scale = float((2.0 / z0.std().clamp(min=1e-4)).clamp(0.01, 100.0).item())

    phi = phi_init.detach().clone().requires_grad_(True)
    log_scale = torch.tensor(math.log(init_scale), dtype=torch.float32, device=dev, requires_grad=True)

    opt = torch.optim.AdamW(
        [{"params": [phi], "lr": lr}, {"params": [log_scale], "lr": lr * 0.25}],
        weight_decay=0.0,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.05)

    best_val_acc = -1.0
    best_train_acc = -1.0
    best_hard_idx = torch.argmax(phi.detach(), dim=-1).cpu().numpy().astype(np.int64)
    final_loss = float("inf")

    def _eval_hard() -> None:
        nonlocal best_val_acc, best_train_acc, best_hard_idx
        with torch.no_grad():
            hard_idx = torch.argmax(phi, dim=-1)
            W_hard = D_t[hard_idx]
            va_acc = float(((X_va @ W_hard).argmax(dim=1) == y_va).float().mean().item())
            if va_acc > best_val_acc:
                tr_acc = float(((X_tr @ W_hard).argmax(dim=1) == y_tr).float().mean().item())
                best_val_acc = va_acc
                best_train_acc = tr_acc
                best_hard_idx = hard_idx.cpu().numpy().astype(np.int64)
            elif va_acc == best_val_acc:
                tr_acc = float(((X_tr @ W_hard).argmax(dim=1) == y_tr).float().mean().item())
                if tr_acc > best_train_acc:
                    best_train_acc = tr_acc
                    best_hard_idx = hard_idx.cpu().numpy().astype(np.int64)

    _eval_hard()
    use_minibatch = batch_size > 0 and batch_size < N

    for step in range(steps):
        frac = step / max(1, steps - 1)
        tau = tau_start * ((tau_end / max(tau_start, 1e-6)) ** frac)
        # Decay Gumbel exploration noise to 0 in the final 25% of steps
        gumbel_amp = max(0.0, 1.0 - frac / 0.75) if use_gumbel else 0.0

        if use_minibatch:
            perm = torch.randint(0, N, (batch_size,), generator=gen, device=dev)
            xb = X_tr[perm]
            yb = y_tr[perm]
        else:
            xb = X_tr
            yb = y_tr

        opt.zero_grad(set_to_none=True)
        if gumbel_amp > 0.0:
            u = torch.rand((F, V), generator=gen, device=dev, dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6)
            gumbel = -torch.log(-torch.log(u))
            logits_phi = (phi + gumbel_amp * gumbel) / tau
        else:
            logits_phi = phi / tau

        P = torch.softmax(logits_phi, dim=-1)
        if straight_through:
            idx_st = P.argmax(dim=-1)
            P_hard = F_nn.one_hot(idx_st, num_classes=V).to(dtype=torch.float32)
            P_eff = (P_hard - P).detach() + P
        else:
            P_eff = P

        W_soft = P_eff @ D_t  # (F, C)
        scale = torch.exp(log_scale.clamp(-8.0, 8.0))
        logits = (xb @ W_soft) * scale
        ce_loss = F_nn.cross_entropy(logits, yb, label_smoothing=label_smoothing)

        if entropy_reg > 0.0:
            # Gradually ramp entropy penalty to encourage crisp one-hot selection
            ent = -torch.sum(P * torch.log(P.clamp(min=1e-9)), dim=-1).mean()
            loss = ce_loss + (entropy_reg * (0.2 + 0.8 * frac)) * ent
        else:
            loss = ce_loss

        loss.backward()
        opt.step()
        sched.step()
        final_loss = float(ce_loss.item())

        if (step + 1) % max(1, eval_every) == 0 or step == steps - 1:
            _eval_hard()

    final_hard_idx = torch.argmax(phi.detach(), dim=-1).cpu().numpy().astype(np.int64)
    return SoftDictionaryResult(
        best_hard_idx=best_hard_idx,
        final_hard_idx=final_hard_idx,
        best_val_acc=best_val_acc,
        best_train_acc=best_train_acc,
        final_soft_loss=final_loss,
        learned_logit_scale=float(torch.exp(log_scale.detach().clamp(-8.0, 8.0)).item()),
        elapsed_sec=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# 3. Vectorized GPU Batched Coordinate Descent + SA + Pairwise Swap Polishing
# ---------------------------------------------------------------------------


def _score_candidates_tiled(
    Z_res: torch.Tensor,  # (N, C)
    x_feat: torch.Tensor,  # (N,)
    D_cand: torch.Tensor,  # (K, C)
    y: torch.Tensor,  # (N,)
    tile_n: int,
    objective: Literal["acc_margin", "ce", "hybrid"],
    margin_scale: float,
    ce_temp: float,
    margin_weight: float = 0.01,
    ce_weight: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate K candidate rows simultaneously via tiled `[K, B, C]` GPU tensors.

    Returns `(primary_score[K], acc[K], mean_tanh_margin[K])`.
    """
    N, C = Z_res.shape
    K = D_cand.shape[0]
    dev = Z_res.device

    correct_counts = torch.zeros(K, dtype=torch.float32, device=dev)
    margin_sum = torch.zeros(K, dtype=torch.float32, device=dev)
    ce_sum = torch.zeros(K, dtype=torch.float32, device=dev) if objective in ("ce", "hybrid") else None

    D_exp = D_cand.unsqueeze(1)  # (K, 1, C)
    inv_margin_scale = 1.0 / max(margin_scale, 1e-6)

    for s in range(0, N, tile_n):
        e = min(N, s + tile_n)
        B = e - s
        yb = y[s:e]  # (B,)
        xb = x_feat[s:e].view(1, B, 1)  # (1, B, 1)
        cand = Z_res[s:e].unsqueeze(0) + xb * D_exp  # (K, B, C)

        # Exact classification accuracy
        preds = cand.argmax(dim=2)  # (K, B)
        correct_counts += (preds == yb.unsqueeze(0)).float().sum(dim=1)

        # True-class vs strongest rival class margin
        idx_y = yb.view(1, B, 1).expand(K, B, 1)
        true_logits = cand.gather(2, idx_y).squeeze(2)  # (K, B)

        if ce_sum is not None:
            scaled = cand * ce_temp
            lse = torch.logsumexp(scaled, dim=2)
            ce_sum += (lse - true_logits * ce_temp).sum(dim=1)

        # Mask true class with -inf in-place on `cand` (we are done with raw `cand`!)
        cand.scatter_(2, idx_y, -float("inf"))
        other_max = cand.max(dim=2).values  # (K, B)
        margins = (true_logits - other_max) * inv_margin_scale
        margin_sum += torch.tanh(margins).sum(dim=1)

    acc = correct_counts / float(N)
    mean_margin = margin_sum / float(N)

    if objective == "acc_margin":
        primary = acc + margin_weight * mean_margin
    elif objective == "ce":
        assert ce_sum is not None
        primary = -(ce_sum / float(N))
    elif objective == "hybrid":
        assert ce_sum is not None
        primary = acc + margin_weight * mean_margin - ce_weight * (ce_sum / float(N))
    else:
        raise ValueError(f"Unknown objective: {objective!r}")

    return primary, acc, mean_margin


def _estimate_logit_scale(Z: torch.Tensor) -> float:
    std = float(Z.std().item())
    return max(std, 1e-4)


@dataclass
class CoordinateSearchResult:
    """Result returned by vectorized GPU coordinate descent + simulated annealing."""

    best_idx: np.ndarray  # (F,) int64
    final_idx: np.ndarray  # (F,) int64
    best_train_acc: float
    best_val_acc: float
    best_train_margin: float
    sweeps_completed: int
    moves_accepted: int
    elapsed_sec: float


def discrete_coordinate_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    D: np.ndarray,
    init_idx: Sequence[int],
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    device: str | torch.device = "auto",
    max_sweeps: int = 20,
    warmup_ce_sweeps: int = 2,
    objective: Literal["acc_margin", "ce", "hybrid"] = "acc_margin",
    sa_temp_start: float = 0.0,
    sa_temp_end: float = 0.0,
    ce_temp: Optional[float] = None,
    margin_weight: float = 0.01,
    max_tile_mb: Optional[float] = None,
    patience: int = 3,
    seed: int = 0,
) -> CoordinateSearchResult:
    """Vectorized GPU batched coordinate descent with optional SA & CE warm-up sweeps.

    For every feature f, computes incremental residual logits `Z_res = Z - x_f * D[b_f]`
    and evaluates all V dictionary candidates simultaneously in tiled `[V, B, C]` passes.
    """
    t0 = time.perf_counter()
    dev = select_device(device) if isinstance(device, str) else device
    rng = np.random.default_rng(int(seed))

    X_tr = _to_float32_tensor(X_train, dev)
    y_tr = _to_long_tensor(y_train, dev)
    D_t = _to_float32_tensor(D, dev)
    N, F = X_tr.shape
    V, C = D_t.shape

    has_val = X_val is not None and y_val is not None
    X_va = _to_float32_tensor(X_val, dev) if has_val else None
    y_va = _to_long_tensor(y_val, dev) if has_val else None

    idx = torch.as_tensor(np.asarray(init_idx, dtype=np.int64), dtype=torch.long, device=dev).clone()
    if idx.shape[0] != F:
        raise ValueError(f"init_idx len {idx.shape[0]} != feature count {F}")

    tile_n = _compute_tile_size(N, V, C, dev, max_tile_mb=max_tile_mb)

    with torch.no_grad():
        Z = X_tr @ D_t[idx]  # (N, C)
        Z_va = (X_va @ D_t[idx]) if has_val else None

        def _eval_current() -> tuple[float, float, float]:
            tr_preds = Z.argmax(dim=1)
            tr_acc = float((tr_preds == y_tr).float().mean().item())
            # Exact average margin
            n_idx = torch.arange(N, device=dev)
            true_l = Z[n_idx, y_tr]
            Z_tmp = Z.clone()
            Z_tmp[n_idx, y_tr] = -float("inf")
            margin = float((true_l - Z_tmp.max(dim=1).values).mean().item())
            if has_val and Z_va is not None and y_va is not None:
                va_acc = float((Z_va.argmax(dim=1) == y_va).float().mean().item())
            else:
                va_acc = tr_acc
            return tr_acc, va_acc, margin

        best_train_acc, best_val_acc, best_margin = _eval_current()
        best_idx = idx.clone()

        moves_accepted = 0
        no_improve_sweeps = 0
        sweeps_completed = 0
        total_sweeps = max(1, max_sweeps)

        for sweep in range(total_sweeps):
            sweeps_completed = sweep + 1
            cur_obj: Literal["acc_margin", "ce", "hybrid"] = (
                "ce" if sweep < warmup_ce_sweeps else objective
            )
            margin_scale = _estimate_logit_scale(Z)
            eff_ce_temp = float(ce_temp) if ce_temp is not None else (2.5 / margin_scale)

            # Annealed SA temperature for this sweep (0.0 => strict greedy ascent)
            sa_temp = 0.0
            if sa_temp_start > 0.0 and sweep >= warmup_ce_sweeps:
                sa_sweeps = max(1, total_sweeps - warmup_ce_sweeps - 1)
                frac = min(1.0, (sweep - warmup_ce_sweeps) / float(sa_sweeps))
                sa_end = max(sa_temp_end, 1e-6)
                sa_temp = sa_temp_start * ((sa_end / sa_temp_start) ** frac)
                if sweep == total_sweeps - 1 and sa_temp_end == 0.0:
                    sa_temp = 0.0  # Final sweep always greedy polish

            order = rng.permutation(F)
            sweep_moves = 0

            for f_int in order:
                f = int(f_int)
                old_v = int(idx[f].item())
                xf = X_tr[:, f]
                Z_res = Z - xf.unsqueeze(1) * D_t[old_v].unsqueeze(0)

                scores, accs, _ = _score_candidates_tiled(
                    Z_res=Z_res,
                    x_feat=xf,
                    D_cand=D_t,
                    y=y_tr,
                    tile_n=tile_n,
                    objective=cur_obj,
                    margin_scale=margin_scale,
                    ce_temp=eff_ce_temp,
                    margin_weight=margin_weight,
                )

                cur_score = float(scores[old_v].item())
                best_v = int(torch.argmax(scores).item())
                best_v_score = float(scores[best_v].item())

                chosen_v = old_v
                if best_v != old_v and best_v_score > cur_score + 1e-9:
                    chosen_v = best_v
                elif sa_temp > 0.0:
                    # Sample an alternative candidate via Boltzmann / Metropolis step
                    delta = (scores - cur_score) / max(sa_temp, 1e-9)
                    delta[old_v] = -float("inf")
                    # Sample from top-16 highest-delta alternatives for efficiency
                    top_k = min(16, V - 1)
                    top_vals, top_idxs = torch.topk(delta, k=top_k)
                    probs = torch.softmax(top_vals.clamp(min=-40.0, max=40.0), dim=0).cpu().numpy()
                    pick_pos = int(rng.choice(top_k, p=probs))
                    cand_v = int(top_idxs[pick_pos].item())
                    raw_diff = float(scores[cand_v].item()) - cur_score
                    if raw_diff >= 0.0 or rng.random() < math.exp(max(-50.0, raw_diff / sa_temp)):
                        chosen_v = cand_v

                if chosen_v != old_v:
                    idx[f] = chosen_v
                    Z = Z_res + xf.unsqueeze(1) * D_t[chosen_v].unsqueeze(0)
                    if has_val and Z_va is not None and X_va is not None:
                        Z_va = Z_va + X_va[:, f].unsqueeze(1) * (D_t[chosen_v] - D_t[old_v]).unsqueeze(0)
                    sweep_moves += 1
                    moves_accepted += 1

            # Refresh exact logits at end of sweep to eliminate floating-point drift
            Z = X_tr @ D_t[idx]
            if has_val and X_va is not None:
                Z_va = X_va @ D_t[idx]

            tr_acc, va_acc, margin = _eval_current()
            improved = (
                (va_acc > best_val_acc + 1e-9)
                or (abs(va_acc - best_val_acc) <= 1e-9 and tr_acc > best_train_acc + 1e-9)
                or (
                    abs(va_acc - best_val_acc) <= 1e-9
                    and abs(tr_acc - best_train_acc) <= 1e-9
                    and margin > best_margin + 1e-6
                )
            )
            if improved:
                best_val_acc = va_acc
                best_train_acc = tr_acc
                best_margin = margin
                best_idx = idx.clone()
                no_improve_sweeps = 0
            else:
                no_improve_sweeps += 1

            # Stop early once greedy phase reaches a fixed point
            if sweep >= warmup_ce_sweeps and sa_temp == 0.0:
                if sweep_moves == 0 or no_improve_sweeps >= patience:
                    break

    return CoordinateSearchResult(
        best_idx=best_idx.cpu().numpy().astype(np.int64),
        final_idx=idx.cpu().numpy().astype(np.int64),
        best_train_acc=best_train_acc,
        best_val_acc=best_val_acc,
        best_train_margin=best_margin,
        sweeps_completed=sweeps_completed,
        moves_accepted=moves_accepted,
        elapsed_sec=time.perf_counter() - t0,
    )


def pairwise_swap_polish(
    X_train: np.ndarray,
    y_train: np.ndarray,
    D: np.ndarray,
    init_idx: Sequence[int],
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    device: str | torch.device = "auto",
    pairs: Optional[Sequence[tuple[int, int]]] = None,
    max_pairs: int = 64,
    top_k_per_feat: int = 16,
    margin_weight: float = 0.01,
    max_tile_mb: Optional[float] = None,
    seed: int = 0,
) -> CoordinateSearchResult:
    """Escape 1-opt local minima via joint 2-feature byte search + direct byte swaps.

    For each feature pair (f1, f2):
      1. Finds the top-`top_k_per_feat` promising dictionary bytes for f1 and f2
         individually around the joint residual Z_res = Z - x1*D[b1] - x2*D[b2].
      2. Evaluates all K^2 candidate pairs (u, v) simultaneously in a single tiled GPU
         pass (e.g., K=16 -> 256 pairs, matching the cost of one 1D coordinate step).
      3. Accepts any move that improves train accuracy (+ margin tie-breaker) without
         regressing validation accuracy (when X_val is provided).
    """
    t0 = time.perf_counter()
    dev = select_device(device) if isinstance(device, str) else device
    rng = np.random.default_rng(int(seed))

    X_tr = _to_float32_tensor(X_train, dev)
    y_tr = _to_long_tensor(y_train, dev)
    D_t = _to_float32_tensor(D, dev)
    N, F = X_tr.shape
    V, C = D_t.shape

    has_val = X_val is not None and y_val is not None
    X_va = _to_float32_tensor(X_val, dev) if has_val else None
    y_va = _to_long_tensor(y_val, dev) if has_val else None

    idx = torch.as_tensor(np.asarray(init_idx, dtype=np.int64), dtype=torch.long, device=dev).clone()
    K = min(int(top_k_per_feat), V)
    num_pair_cands = K * K
    tile_1d = _compute_tile_size(N, V, C, dev, max_tile_mb=max_tile_mb)
    tile_2d = _compute_tile_size(N, num_pair_cands, C, dev, max_tile_mb=max_tile_mb)

    # Build candidate feature pairs if not explicitly provided
    if pairs is None:
        all_pairs: list[tuple[int, int]] = []
        if F >= 2:
            # Pick pairs with highest absolute feature correlation first, plus random pairs
            with torch.no_grad():
                Xc = X_tr - X_tr.mean(dim=0, keepdim=True)
                Xn = F_nn.normalize(Xc, dim=0, eps=1e-6)
                corr = torch.abs(Xn.T @ Xn)
                corr.fill_diagonal_(-1.0)
                tri = torch.triu(corr, diagonal=1)
                flat_k = min(max_pairs, (F * (F - 1)) // 2)
                top_flat = torch.topk(tri.reshape(-1), k=flat_k).indices.tolist()
                for flat_i in top_flat:
                    f1, f2 = divmod(int(flat_i), F)
                    all_pairs.append((f1, f2))
        pair_list = all_pairs
    else:
        pair_list = [(int(a), int(b)) for a, b in pairs if 0 <= a < F and 0 <= b < F and a != b]
        if len(pair_list) > max_pairs:
            sel = rng.choice(len(pair_list), size=max_pairs, replace=False)
            pair_list = [pair_list[int(i)] for i in sel]

    with torch.no_grad():
        Z = X_tr @ D_t[idx]
        Z_va = (X_va @ D_t[idx]) if has_val else None
        margin_scale = _estimate_logit_scale(Z)
        inv_margin_scale = 1.0 / max(margin_scale, 1e-6)

        def _metrics(Z_cur: torch.Tensor, Z_va_cur: Optional[torch.Tensor]) -> tuple[float, float, float]:
            tr_acc = float((Z_cur.argmax(dim=1) == y_tr).float().mean().item())
            n_idx = torch.arange(N, device=dev)
            true_l = Z_cur[n_idx, y_tr]
            tmp = Z_cur.clone()
            tmp[n_idx, y_tr] = -float("inf")
            mean_m = float(torch.tanh((true_l - tmp.max(dim=1).values) * inv_margin_scale).mean().item())
            va_acc = (
                float((Z_va_cur.argmax(dim=1) == y_va).float().mean().item())
                if (has_val and Z_va_cur is not None and y_va is not None)
                else tr_acc
            )
            return tr_acc, va_acc, mean_m

        cur_tr_acc, cur_va_acc, cur_margin = _metrics(Z, Z_va)
        best_tr_acc, best_va_acc, best_margin = cur_tr_acc, cur_va_acc, cur_margin
        best_idx = idx.clone()
        moves_accepted = 0

        # Step A: Direct swaps b[f1] <-> b[f2] on candidate pairs
        for f1, f2 in pair_list:
            b1, b2 = int(idx[f1].item()), int(idx[f2].item())
            if b1 == b2:
                continue
            delta_x = (X_tr[:, f1] - X_tr[:, f2]).unsqueeze(1)
            Z_swap = Z + delta_x * (D_t[b2] - D_t[b1]).unsqueeze(0)
            Z_va_swap = (
                Z_va + (X_va[:, f1] - X_va[:, f2]).unsqueeze(1) * (D_t[b2] - D_t[b1]).unsqueeze(0)
                if (has_val and Z_va is not None and X_va is not None)
                else None
            )
            tr_a, va_a, m_a = _metrics(Z_swap, Z_va_swap)
            if (tr_a + margin_weight * m_a) > (cur_tr_acc + margin_weight * cur_margin + 1e-9) and va_a >= cur_va_acc - 1e-9:
                idx[f1], idx[f2] = b2, b1
                Z, Z_va = Z_swap, Z_va_swap
                cur_tr_acc, cur_va_acc, cur_margin = tr_a, va_a, m_a
                moves_accepted += 1
                if va_a > best_va_acc or (abs(va_a - best_va_acc) <= 1e-9 and tr_a > best_tr_acc):
                    best_tr_acc, best_va_acc, best_margin = tr_a, va_a, m_a
                    best_idx = idx.clone()

        # Step B: Joint K x K candidate evaluation on each pair (f1, f2)
        for f1, f2 in pair_list:
            b1, b2 = int(idx[f1].item()), int(idx[f2].item())
            x1 = X_tr[:, f1]
            x2 = X_tr[:, f2]
            Z_res = Z - x1.unsqueeze(1) * D_t[b1].unsqueeze(0) - x2.unsqueeze(1) * D_t[b2].unsqueeze(0)

            # Screen top-K candidates for f1 (keeping b2 fixed) and for f2 (keeping b1 fixed)
            s1, _, _ = _score_candidates_tiled(
                Z_res=Z_res + x2.unsqueeze(1) * D_t[b2].unsqueeze(0),
                x_feat=x1,
                D_cand=D_t,
                y=y_tr,
                tile_n=tile_1d,
                objective="acc_margin",
                margin_scale=margin_scale,
                ce_temp=1.0,
                margin_weight=margin_weight,
            )
            s2, _, _ = _score_candidates_tiled(
                Z_res=Z_res + x1.unsqueeze(1) * D_t[b1].unsqueeze(0),
                x_feat=x2,
                D_cand=D_t,
                y=y_tr,
                tile_n=tile_1d,
                objective="acc_margin",
                margin_scale=margin_scale,
                ce_temp=1.0,
                margin_weight=margin_weight,
            )
            cand1 = torch.topk(s1, k=K).indices
            cand2 = torch.topk(s2, k=K).indices
            # Guarantee current (b1, b2) is included in candidate sets
            if not bool((cand1 == b1).any().item()):
                cand1[-1] = b1
            if not bool((cand2 == b2).any().item()):
                cand2[-1] = b2

            D1 = D_t[cand1]  # (K, C)
            D2 = D_t[cand2]  # (K, C)

            # Evaluate all K*K pairs simultaneously across tiled sample chunks
            correct_2d = torch.zeros(num_pair_cands, dtype=torch.float32, device=dev)
            margin_2d = torch.zeros(num_pair_cands, dtype=torch.float32, device=dev)

            for s in range(0, N, tile_2d):
                e = min(N, s + tile_2d)
                B = e - s
                yb = y_tr[s:e]
                # Build (K, K, B, C) -> reshape to (K*K, B, C)
                p1 = x1[s:e].view(1, B, 1) * D1.unsqueeze(1)  # (K, B, C)
                p2 = x2[s:e].view(1, B, 1) * D2.unsqueeze(1)  # (K, B, C)
                cand_logits = (
                    Z_res[s:e].view(1, 1, B, C) + p1.unsqueeze(1) + p2.unsqueeze(0)
                ).reshape(num_pair_cands, B, C)

                preds = cand_logits.argmax(dim=2)
                correct_2d += (preds == yb.unsqueeze(0)).float().sum(dim=1)

                idx_y = yb.view(1, B, 1).expand(num_pair_cands, B, 1)
                true_l = cand_logits.gather(2, idx_y).squeeze(2)
                cand_logits.scatter_(2, idx_y, -float("inf"))
                other_l = cand_logits.max(dim=2).values
                margin_2d += torch.tanh((true_l - other_l) * inv_margin_scale).sum(dim=1)

            acc_2d = correct_2d / float(N)
            m_2d = margin_2d / float(N)
            score_2d = acc_2d + margin_weight * m_2d
            best_flat = int(torch.argmax(score_2d).item())
            i1, i2 = divmod(best_flat, K)
            new_b1 = int(cand1[i1].item())
            new_b2 = int(cand2[i2].item())

            if (new_b1 != b1 or new_b2 != b2) and float(score_2d[best_flat].item()) > (
                cur_tr_acc + margin_weight * cur_margin + 1e-9
            ):
                Z_new = Z_res + x1.unsqueeze(1) * D_t[new_b1].unsqueeze(0) + x2.unsqueeze(1) * D_t[new_b2].unsqueeze(0)
                Z_va_new = (
                    Z_va
                    + X_va[:, f1].unsqueeze(1) * (D_t[new_b1] - D_t[b1]).unsqueeze(0)
                    + X_va[:, f2].unsqueeze(1) * (D_t[new_b2] - D_t[b2]).unsqueeze(0)
                    if (has_val and Z_va is not None and X_va is not None)
                    else None
                )
                tr_a, va_a, m_a = _metrics(Z_new, Z_va_new)
                if va_a >= cur_va_acc - 1e-9:
                    idx[f1] = new_b1
                    idx[f2] = new_b2
                    Z, Z_va = Z_new, Z_va_new
                    cur_tr_acc, cur_va_acc, cur_margin = tr_a, va_a, m_a
                    moves_accepted += 1
                    if va_a > best_va_acc or (abs(va_a - best_va_acc) <= 1e-9 and tr_a > best_tr_acc):
                        best_tr_acc, best_va_acc, best_margin = tr_a, va_a, m_a
                        best_idx = idx.clone()

    return CoordinateSearchResult(
        best_idx=best_idx.cpu().numpy().astype(np.int64),
        final_idx=idx.cpu().numpy().astype(np.int64),
        best_train_acc=best_tr_acc,
        best_val_acc=best_va_acc,
        best_train_margin=best_margin,
        sweeps_completed=1,
        moves_accepted=moves_accepted,
        elapsed_sec=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# 4. End-to-End Multi-Restart Pareto Optimizer
# ---------------------------------------------------------------------------


@dataclass
class SearchConfig:
    """Hyperparameters for `search_jelly_weights`."""

    bytes_per_feature: int = 1
    pair_alpha: float = -1.0
    num_restarts: int = 4
    soft_steps: int = 300
    soft_batch_size: int = 2048
    soft_lr: float = 0.15
    cd_sweeps: int = 15
    cd_warmup_ce_sweeps: int = 2
    sa_temp_start: float = 0.004
    sa_temp_end: float = 0.0
    polish_pairs: int = 48
    polish_top_k: int = 16
    margin_weight: float = 0.01
    max_tile_mb: Optional[float] = None
    seed: int = 42
    device: str = "auto"


@dataclass
class SearchResult:
    """Complete JSON-serializable result from `search_jelly_weights`."""

    weights_idx: list[int]
    bytes_per_feature: int
    pair_alpha: float
    num_features_raw: int
    num_weight_bytes: int
    num_classes: int
    vocab_size: int
    device_used: str
    teacher_summary: dict[str, Any]
    train_eval_f64: dict[str, float]
    val_eval_f64: dict[str, float]
    restart_history: list[dict[str, Any]] = field(default_factory=list)
    elapsed_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def search_jelly_weights(
    X_train: np.ndarray,
    y_train: np.ndarray,
    D: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    config: Optional[SearchConfig] = None,
) -> SearchResult:
    """Run full continuous-teacher + soft-dict + multi-restart GPU discrete search.

    Supports both 1-byte-per-feature (`bytes_per_feature=1`) and 2-byte-per-feature
    (`bytes_per_feature=2`, e.g., `D[b1] - D[b2]` with `pair_alpha=-1.0`) budgets,
    returning exact IEEE-754 float64 verified metrics and byte indices.
    """
    t0 = time.perf_counter()
    cfg = config or SearchConfig()
    dev = select_device(cfg.device)

    X_tr_raw = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.int64)
    D64 = np.asarray(D, dtype=np.float64)
    V, C = D64.shape
    F_raw = X_tr_raw.shape[1]

    has_val = X_val is not None and y_val is not None
    X_va_raw = np.asarray(X_val, dtype=np.float64) if has_val else X_tr_raw
    y_va = np.asarray(y_val, dtype=np.int64) if has_val else y_tr

    # Step 1: Continuous linear teacher on raw features
    teacher = fit_linear_teacher(
        X_train=X_tr_raw,
        y_train=y_tr,
        X_val=X_va_raw if has_val else None,
        y_val=y_va if has_val else None,
        num_classes=C,
        device=dev,
        fit_bias=False,
    )

    # Expand features for multi-byte budget (F_eff = F_raw * bytes_per_feature)
    X_tr_eff = expand_features_for_budget(
        X_tr_raw, bytes_per_feature=cfg.bytes_per_feature, pair_alpha=cfg.pair_alpha
    )
    X_va_eff = expand_features_for_budget(
        X_va_raw, bytes_per_feature=cfg.bytes_per_feature, pair_alpha=cfg.pair_alpha
    )
    F_eff = X_tr_eff.shape[1]

    # For 2-byte models, explicitly prioritize paired feature slots (f, f + F_raw) during polishing
    explicit_pairs: Optional[list[tuple[int, int]]] = None
    if cfg.bytes_per_feature == 2:
        explicit_pairs = [(f, f + F_raw) for f in range(F_raw)]

    best_overall_idx: Optional[np.ndarray] = None
    best_overall_val = -1.0
    best_overall_train = -1.0
    history: list[dict[str, Any]] = []
    rng = np.random.default_rng(int(cfg.seed))

    for r in range(max(1, cfg.num_restarts)):
        r_seed = int(cfg.seed + r * 1009)
        r_t0 = time.perf_counter()

        if r == 0:
            init_strategy = "matching_pursuit"
            init_idx = matching_pursuit_init(
                X_train=X_tr_eff,
                teacher_W=teacher.W,
                D=D64,
                device=dev,
                num_sweeps=5,
                y_train=y_tr,
                noise_std=0.0,
                seed=r_seed,
            )
            use_sa = False
        elif r == 1:
            init_strategy = "soft_gumbel_teacher"
            soft_res = optimize_soft_dictionary(
                X_train=X_tr_eff,
                y_train=y_tr,
                D=D64,
                X_val=X_va_eff if has_val else None,
                y_val=y_va if has_val else None,
                teacher_W=teacher.W,
                device=dev,
                steps=cfg.soft_steps,
                batch_size=cfg.soft_batch_size,
                lr=cfg.soft_lr,
                use_gumbel=True,
                seed=r_seed,
            )
            init_idx = soft_res.best_hard_idx
            use_sa = cfg.sa_temp_start > 0.0
        elif r % 2 == 0:
            init_strategy = "noisy_matching_pursuit_sa"
            init_idx = matching_pursuit_init(
                X_train=X_tr_eff,
                teacher_W=teacher.W,
                D=D64,
                device=dev,
                num_sweeps=4,
                y_train=y_tr,
                noise_std=0.35 + 0.15 * (r // 2),
                seed=r_seed,
            )
            use_sa = cfg.sa_temp_start > 0.0
        else:
            init_strategy = "random_sa"
            init_idx = rng.integers(0, V, size=F_eff, dtype=np.int64)
            use_sa = cfg.sa_temp_start > 0.0

        # Coordinate descent (+ optional SA)
        cd_res = discrete_coordinate_search(
            X_train=X_tr_eff,
            y_train=y_tr,
            D=D64,
            init_idx=init_idx,
            X_val=X_va_eff if has_val else None,
            y_val=y_va if has_val else None,
            device=dev,
            max_sweeps=cfg.cd_sweeps,
            warmup_ce_sweeps=cfg.cd_warmup_ce_sweeps,
            objective="acc_margin",
            sa_temp_start=cfg.sa_temp_start if use_sa else 0.0,
            sa_temp_end=cfg.sa_temp_end,
            margin_weight=cfg.margin_weight,
            max_tile_mb=cfg.max_tile_mb,
            seed=r_seed,
        )

        # Pairwise swap + joint 2D polishing
        cand_idx = cd_res.best_idx
        if cfg.polish_pairs > 0 and F_eff >= 2:
            pol_res = pairwise_swap_polish(
                X_train=X_tr_eff,
                y_train=y_tr,
                D=D64,
                init_idx=cand_idx,
                X_val=X_va_eff if has_val else None,
                y_val=y_va if has_val else None,
                device=dev,
                pairs=explicit_pairs,
                max_pairs=cfg.polish_pairs,
                top_k_per_feat=cfg.polish_top_k,
                margin_weight=cfg.margin_weight,
                max_tile_mb=cfg.max_tile_mb,
                seed=r_seed + 7,
            )
            cand_idx = pol_res.best_idx
            # Final 2-sweep greedy coordinate cleanup if polishing moved anything
            if pol_res.moves_accepted > 0:
                cd2 = discrete_coordinate_search(
                    X_train=X_tr_eff,
                    y_train=y_tr,
                    D=D64,
                    init_idx=cand_idx,
                    X_val=X_va_eff if has_val else None,
                    y_val=y_va if has_val else None,
                    device=dev,
                    max_sweeps=3,
                    warmup_ce_sweeps=0,
                    objective="acc_margin",
                    sa_temp_start=0.0,
                    margin_weight=cfg.margin_weight,
                    max_tile_mb=cfg.max_tile_mb,
                    seed=r_seed + 13,
                )
                cand_idx = cd2.best_idx

        tr_f64 = evaluate_discrete_float64(
            X_tr_raw, y_tr, D64, cand_idx,
            bytes_per_feature=cfg.bytes_per_feature, pair_alpha=cfg.pair_alpha,
        )
        va_f64 = evaluate_discrete_float64(
            X_va_raw, y_va, D64, cand_idx,
            bytes_per_feature=cfg.bytes_per_feature, pair_alpha=cfg.pair_alpha,
        )

        history.append(
            {
                "restart": r,
                "strategy": init_strategy,
                "train_acc": round(tr_f64["accuracy"], 6),
                "val_acc": round(va_f64["accuracy"], 6),
                "cd_sweeps": cd_res.sweeps_completed,
                "cd_moves": cd_res.moves_accepted,
                "elapsed_sec": round(time.perf_counter() - r_t0, 3),
            }
        )

        if (va_f64["accuracy"] > best_overall_val + 1e-9) or (
            abs(va_f64["accuracy"] - best_overall_val) <= 1e-9
            and tr_f64["accuracy"] > best_overall_train + 1e-9
        ):
            best_overall_val = va_f64["accuracy"]
            best_overall_train = tr_f64["accuracy"]
            best_overall_idx = cand_idx.copy()

    assert best_overall_idx is not None
    final_tr_f64 = evaluate_discrete_float64(
        X_tr_raw, y_tr, D64, best_overall_idx,
        bytes_per_feature=cfg.bytes_per_feature, pair_alpha=cfg.pair_alpha,
    )
    final_va_f64 = evaluate_discrete_float64(
        X_va_raw, y_va, D64, best_overall_idx,
        bytes_per_feature=cfg.bytes_per_feature, pair_alpha=cfg.pair_alpha,
    )

    return SearchResult(
        weights_idx=[int(v) for v in best_overall_idx.tolist()],
        bytes_per_feature=cfg.bytes_per_feature,
        pair_alpha=cfg.pair_alpha,
        num_features_raw=F_raw,
        num_weight_bytes=F_eff,
        num_classes=C,
        vocab_size=V,
        device_used=str(dev),
        teacher_summary=teacher.summary_dict(),
        train_eval_f64=final_tr_f64,
        val_eval_f64=final_va_f64,
        restart_history=history,
        elapsed_sec=round(time.perf_counter() - t0, 3),
    )
