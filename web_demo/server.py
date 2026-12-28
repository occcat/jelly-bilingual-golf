"""Zero-dependency stdlib HTTP server for the Bilingual Jelly Classifier Showcase.

Run locally via:
    python -m web_demo.server --port 8765

Features:
- Auto-discovers the verified 96-byte MNIST-96.jelly baseline plus any trained
  Bilingual-Digits-25 (`models/digits25/`) and Bilingual-Chars-52 (`models/chars52/`)
  Pareto checkpoints (`metrics.json`, `showcase_samples.json`, `*.jelly`) with
  mtime-based hot reload so newly trained models appear immediately on refresh.
- Serves real handwritten EN + ZH samples from `showcase_samples.json` or local
  `/Users/huiliu/tmp/jelly-bilingual-cache/*.npz` caches, with clean procedural
  fallbacks if offline caches are absent.
- Exposes `GET /api/models`, `POST /api/predict` (using `jelly_engine` with
  optional bit-exact `jelly f` CLI verification), and raw SBCS `.jelly` download.
"""

from __future__ import annotations

import argparse
import json
import math
import mimetypes
import os
import re
import time
from dataclasses import dataclass, fields
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import parse_qs, unquote, urlparse

import jelly
import numpy as np

from jelly_engine.compiler import (
    _resolve_jelly_bin,
    build_template_parts,
    compile_jelly,
    decode_sbcs,
    decode_weight_chars,
    evaluate_python,
    run_jelly_cli,
)
from jelly_engine.features import JellyTemplateConfig, extract_features
from jelly_engine.mnist96_reference import (
    DISSECTION as MNIST96_DISSECTION,
    MNIST96_CODE_BYTES,
    MNIST96_FILE_PATH,
    MNIST96_TOTAL_BYTES,
    MNIST96_WEIGHT_BYTES,
    MNIST96_WEIGHT_INDICES,
)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
DEFAULT_CACHE_DIR = Path("/Users/huiliu/tmp/jelly-bilingual-cache")
SOFTMAX_Z_TEMP = 1.6

_REPO_ROOT = Path(__file__).resolve().parent.parent
_STATIC_DIR = Path(__file__).resolve().parent / "static"

_CONFIG_FIELD_NAMES = {f.name for f in fields(JellyTemplateConfig)}
_TIER_SORT_ORDER = {"baseline": 0, "nano": 1, "compact": 2, "highacc": 3}

_DEFAULT_DIGITS25_CLASSES = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "零", "一", "二", "三", "四", "五", "六", "七", "八", "九",
    "十", "百", "千", "万", "亿",
]

_DEFAULT_CHARS52_CLASSES = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    "中", "文", "人", "大", "天", "日", "月", "山", "水", "火", "木", "金", "土",
    "心", "手", "口", "目", "田", "力", "学", "生", "国", "家", "爱", "和", "平",
]

_TASK_DEFAULTS: dict[str, dict[str, Any]] = {
    "mnist96": {
        "id": "mnist96",
        "name_en": "MNIST-96 (Baseline)",
        "name_zh": "MNIST-96（基线）",
        "short_en": "MNIST-96",
        "short_zh": "MNIST-96",
        "headline_en": "MNIST",
        "headline_zh": "MNIST 手写数字",
        "subtitle_en": "10 handwritten Arabic digits (0–9) in 96 raw Jelly SBCS bytes",
        "subtitle_zh": "96 字节 Jelly SBCS 独立手写数字（0–9）分类器",
        "num_classes": 10,
        "en_classes": 10,
        "zh_classes": 0,
        "class_names": [str(i) for i in range(10)],
        "class_languages": ["en"] * 10,
        "inner_box": 20,
        "manifest_file": None,
        "models_subdir": None,
        "npz_filename": "bilingual_digits25.npz",
    },
    "digits25": {
        "id": "digits25",
        "name_en": "Bilingual-Digits-25",
        "name_zh": "双语手写数字 · 25类",
        "short_en": "Digits-25",
        "short_zh": "双语数字 25",
        "headline_en": "Bilingual-Digits-25",
        "headline_zh": "中英手写数字 25 类",
        "subtitle_en": "English 0–9 + Chinese 零一二三四五六七八九十百千万亿 (25 classes)",
        "subtitle_zh": "阿拉伯数字 0–9 + 中文手写数字 零–亿（共 25 类）",
        "num_classes": 25,
        "en_classes": 10,
        "zh_classes": 15,
        "class_names": list(_DEFAULT_DIGITS25_CLASSES),
        "class_languages": ["en"] * 10 + ["zh"] * 15,
        "inner_box": 20,
        "manifest_file": "digits25_manifest.json",
        "models_subdir": "digits25",
        "npz_filename": "bilingual_digits25.npz",
    },
    "chars52": {
        "id": "chars52",
        "name_en": "Bilingual-Chars-52",
        "name_zh": "双语手写字符 · 52类",
        "short_en": "Chars-52",
        "short_zh": "双语字符 52",
        "headline_en": "Bilingual-Chars-52",
        "headline_zh": "中英手写字符 52 类",
        "subtitle_en": "26 English letters A–Z + 26 handwritten Chinese characters (52 classes)",
        "subtitle_zh": "26 个英文字母 A–Z + 26 个真实手写汉字（共 52 类）",
        "num_classes": 52,
        "en_classes": 26,
        "zh_classes": 26,
        "class_names": list(_DEFAULT_CHARS52_CLASSES),
        "class_languages": ["en"] * 26 + ["zh"] * 26,
        "inner_box": 22,
        "manifest_file": "chars52_manifest.json",
        "models_subdir": "chars52",
        "npz_filename": "bilingual_chars52.npz",
    },
}

_TIER_LABELS: dict[str, tuple[str, str]] = {
    "baseline": ("Baseline (96B)", "96 字节基线"),
    "nano": ("Nano", "极致压缩 Nano"),
    "compact": ("Compact", "均衡旗舰 Compact"),
    "highacc": ("High-Acc", "高精度 High-Acc"),
}


def logits_to_probabilities(logits: np.ndarray | list[float]) -> list[float]:
    """Scale-invariant, argmax-preserving softmax probabilities for Jelly logits.

    Because Jelly's quadratic structure-tensor features scale up to ~1e6–1e7,
    naive exp(logits) collapses to a 1-hot vector. Standardizing by per-sample
    mean/std with fixed temperature `SOFTMAX_Z_TEMP` produces smooth, informative
    class distributions while preserving strict argmax ordering and returning a
    uniform distribution on blank (all-zero) canvases.
    """
    arr = np.asarray(logits, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return []
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if not math.isfinite(std) or std <= 1e-12:
        return [1.0 / n] * n
    scaled = ((arr - mean) / std) * SOFTMAX_Z_TEMP
    scaled -= float(np.max(scaled))
    ex = np.exp(scaled)
    denom = float(np.sum(ex))
    if not math.isfinite(denom) or denom <= 0.0:
        return [1.0 / n] * n
    return [float(v / denom) for v in ex]


def _normalize_rate(val: Any) -> float | None:
    """Normalize an accuracy metric to a [0.0, 1.0] fraction (accepts 0..1 or 0..100)."""
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num < 0.0:
        return None
    if num > 1.0 + 1e-9:
        num /= 100.0
    return max(0.0, min(1.0, num))


def _canonical_tier_key(raw_key: str, task_id: str) -> str:
    """Normalize tier keys such as 'digits25_high_acc' or 'High-Acc' -> 'highacc'."""
    key = raw_key.strip().lower()
    for prefix in (f"{task_id}_", f"{task_id}-"):
        if key.startswith(prefix):
            key = key[len(prefix) :]
    key = key.replace("-", "_").replace(" ", "_")
    if key in ("high_acc", "highacc", "high_accuracy", "max_acc", "large"):
        return "highacc"
    if key in ("nano", "tiny", "ultra_compact", "mini"):
        return "nano"
    if key in ("compact", "balanced", "flagship", "medium"):
        return "compact"
    if key in ("baseline", "mnist96", "reference"):
        return "baseline"
    return re.sub(r"[^a-z0-9_]+", "_", key).strip("_") or "model"


def _extract_weights_from_utf8(utf8_code: str) -> list[int] | None:
    """Recover weight byte indices from the `“...‘` literal inside Jelly UTF-8 source."""
    start = utf8_code.find("“")
    if start < 0:
        return None
    end = utf8_code.find("‘", start + 1)
    if end < 0:
        return None
    body = utf8_code[start + 1 : end]
    if not body:
        return None
    try:
        return decode_weight_chars(body)
    except ValueError:
        return None


def _parse_template_cfg(entry: Mapping[str, Any], default_c: int) -> JellyTemplateConfig | None:
    """Extract and validate a JellyTemplateConfig from a flexible metrics entry dict."""
    raw_cfg: Mapping[str, Any] | None = None
    for key in ("template_cfg", "template_config", "config", "template", "cfg"):
        candidate = entry.get(key)
        if isinstance(candidate, Mapping):
            raw_cfg = candidate
            break
    if raw_cfg is None:
        raw_cfg = entry

    filtered: dict[str, Any] = {}
    for field_name in _CONFIG_FIELD_NAMES:
        if field_name in raw_cfg and raw_cfg[field_name] is not None:
            filtered[field_name] = raw_cfg[field_name]
        elif field_name == "F" and field_name in raw_cfg and raw_cfg[field_name] is None:
            filtered["F"] = None

    filtered.setdefault("C", default_c)
    try:
        if "C" in filtered:
            filtered["C"] = int(filtered["C"])
        if "K" in filtered:
            filtered["K"] = int(filtered["K"])
        if "div" in filtered:
            filtered["div"] = int(filtered["div"])
        if "F" in filtered and filtered["F"] is not None:
            filtered["F"] = int(filtered["F"])
        if "elm_hidden" in filtered:
            filtered["elm_hidden"] = int(filtered["elm_hidden"])
        if "bias" in filtered:
            filtered["bias"] = bool(filtered["bias"])
        return JellyTemplateConfig(**filtered)
    except (TypeError, ValueError):
        return None


def _normalize_image_28x28(raw_image: Any) -> np.ndarray:
    """Validate and convert an incoming 28x28 nested list or 784 flat array to uint8[28, 28]."""
    arr = np.asarray(raw_image, dtype=np.float64)
    if arr.ndim == 1 and arr.size == 784:
        arr = arr.reshape(28, 28)
    elif arr.ndim != 2 or arr.shape != (28, 28):
        raise ValueError(f"Expected 28x28 (or flat 784) image array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Image array contains NaN or Inf values")
    # Support either [0, 1] normalized floats or [0, 255] grayscale values.
    if arr.size > 0 and float(arr.max()) <= 1.0 and float(arr.max()) > 0.0 and arr.dtype.kind == "f":
        if np.any((arr > 0.0) & (arr < 1.0)):
            arr = arr * 255.0
    return np.rint(np.clip(arr, 0.0, 255.0)).astype(np.uint8)


def _center_image_mnist(image_28x28: np.ndarray, inner_box: int = 20) -> np.ndarray:
    """Apply MNIST-protocol center-of-mass centering to a 28x28 uint8 stroke image."""
    if float(image_28x28.max()) <= 0.0:
        return image_28x28.copy()
    try:
        from datasets.preprocessing import normalize_handwritten_image

        return normalize_handwritten_image(
            image_28x28,
            target_size=28,
            inner_box=inner_box,
            invert=False,
            denoise_floor=4.0,
            com_target=14.0,
            contrast_percentile=98.0,
            gamma=1.0,
        )
    except Exception:
        # Pure-NumPy fallback COM shift without Pillow
        arr = image_28x28.astype(np.float64)
        total = float(arr.sum())
        if total <= 1e-6:
            return image_28x28.copy()
        yy, xx = np.mgrid[0:28, 0:28]
        dy = int(round(14.0 - float((arr * yy).sum() / total)))
        dx = int(round(14.0 - float((arr * xx).sum() / total)))
        out = np.zeros((28, 28), dtype=np.uint8)
        for r in range(28):
            sr = r - dy
            if 0 <= sr < 28:
                for c in range(28):
                    sc = c - dx
                    if 0 <= sc < 28:
                        out[r, c] = image_28x28[sr, sc]
        return out


def _procedural_fallback_digit(digit: int) -> np.ndarray:
    """Create a clean deterministic 28x28 fallback digit glyph when no .npz cache is present."""
    grid = np.zeros((28, 28), dtype=np.float64)

    def draw_seg(y0: float, x0: float, y1: float, x1: float, radius: float = 1.65) -> None:
        steps = max(int(math.hypot(y1 - y0, x1 - x0) * 3), 1)
        for s in range(steps + 1):
            t = s / steps
            cy = y0 + (y1 - y0) * t
            cx = x0 + (x1 - x0) * t
            for r in range(max(0, int(cy - 3)), min(28, int(cy + 4))):
                for c in range(max(0, int(cx - 3)), min(28, int(cx + 4))):
                    d = math.hypot(r - cy, c - cx)
                    if d <= radius + 1.0:
                        val = max(0.0, min(1.0, (radius + 1.0 - d) / 1.4)) * 255.0
                        if val > grid[r, c]:
                            grid[r, c] = val

    def draw_arc(
        cy: float, cx: float, ry: float, rx: float, a0: float, a1: float, radius: float = 1.6
    ) -> None:
        steps = 48
        pts = [
            (cy + ry * math.sin(a0 + (a1 - a0) * i / steps), cx + rx * math.cos(a0 + (a1 - a0) * i / steps))
            for i in range(steps + 1)
        ]
        for (y0, x0), (y1, x1) in zip(pts, pts[1:]):
            draw_seg(y0, x0, y1, x1, radius=radius)

    if digit == 0:
        draw_arc(14, 14, 8.5, 6.2, 0, 2 * math.pi)
    elif digit == 1:
        draw_seg(6, 15, 22, 13)
        draw_seg(8, 12, 6, 15)
    elif digit == 2:
        draw_arc(10, 14, 4.5, 5.5, -math.pi * 0.9, math.pi * 0.15)
        draw_seg(11.5, 19, 22, 8.5)
        draw_seg(22, 8.5, 22, 20)
    elif digit == 3:
        draw_arc(10, 14, 4.2, 5.2, -math.pi * 0.85, math.pi * 0.5)
        draw_arc(18, 14, 4.5, 5.5, -math.pi * 0.5, math.pi * 0.9)
    elif digit == 4:
        draw_seg(6, 15, 16, 8)
        draw_seg(16, 8, 16, 20.5)
        draw_seg(6, 16.5, 22.5, 16)
    elif digit == 5:
        draw_seg(6.5, 19, 6.5, 10)
        draw_seg(6.5, 10, 13, 9.5)
        draw_arc(17.5, 14, 4.8, 5.5, -math.pi * 0.65, math.pi * 0.85)
    elif digit == 6:
        draw_arc(14, 15, 8.2, 6.0, math.pi * 0.65, math.pi * 1.45)
        draw_arc(18, 14, 4.4, 5.2, 0, 2 * math.pi)
    elif digit == 7:
        draw_seg(6.5, 8, 6.5, 20)
        draw_seg(6.5, 20, 22.5, 12.5)
    elif digit == 8:
        draw_arc(10, 14, 4.0, 4.6, 0, 2 * math.pi)
        draw_arc(18, 14, 4.5, 5.4, 0, 2 * math.pi)
    else:  # 9
        draw_arc(10.5, 14, 4.5, 5.2, 0, 2 * math.pi)
        draw_seg(10.5, 19.2, 22.5, 14.5)

    return np.rint(np.clip(grid, 0, 255)).astype(np.uint8)


@dataclass(frozen=True)
class LoadedCheckpoint:
    """In-memory representation of a compiled, inference-ready Jelly model checkpoint."""

    model_id: str
    task_id: str
    tier: str
    label_en: str
    label_zh: str
    filename: str
    template_cfg: JellyTemplateConfig
    weights_idx: tuple[int, ...]
    prefix_utf8: str
    suffix_utf8: str
    utf8_code: str
    raw_sbcs_bytes: bytes
    code_bytes: int
    weight_bytes: int
    total_bytes: int
    jelly_file_path: Path | None
    metrics: dict[str, Any]
    dissection: list[dict[str, Any]] | None = None

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "task_id": self.task_id,
            "tier": self.tier,
            "label_en": self.label_en,
            "label_zh": self.label_zh,
            "filename": self.filename,
            "template_cfg": self.template_cfg.to_dict(),
            "weights_idx": list(self.weights_idx),
            "prefix_utf8": self.prefix_utf8,
            "suffix_utf8": self.suffix_utf8,
            "utf8_code": self.utf8_code,
            "sbcs_bytes": list(self.raw_sbcs_bytes),
            "code_bytes": self.code_bytes,
            "weight_bytes": self.weight_bytes,
            "total_bytes": self.total_bytes,
            "weight_start_index": len(self.prefix_utf8),
            "weight_end_index": len(self.prefix_utf8) + len(self.weights_idx),
            "effective_feature_dim": self.template_cfg.effective_feature_dim,
            "base_feature_dim": self.template_cfg.base_feature_dim,
            "has_disk_jelly": bool(self.jelly_file_path and self.jelly_file_path.exists()),
            "metrics": self.metrics,
            "dissection": self.dissection,
        }


class ModelRegistry:
    """Dynamic mtime-aware registry for MNIST-96 and bilingual Jelly checkpoints + samples."""

    def __init__(
        self,
        *,
        repo_root: Path | str | None = None,
        models_dir: Path | str | None = None,
        datasets_dir: Path | str | None = None,
        cache_dir: Path | str | None = None,
        jelly_bin: str | None = None,
    ) -> None:
        self.repo_root = Path(repo_root) if repo_root is not None else _REPO_ROOT
        self.models_dir = Path(models_dir) if models_dir is not None else (self.repo_root / "models")
        self.datasets_dir = (
            Path(datasets_dir) if datasets_dir is not None else (self.repo_root / "datasets")
        )
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
        self.jelly_bin = jelly_bin

        self._snapshot_sig: tuple[Any, ...] | None = None
        self._tasks_cache: dict[str, dict[str, Any]] = {}
        self._checkpoints: dict[str, LoadedCheckpoint] = {}
        self._samples_cache: dict[tuple[str, Any], list[dict[str, Any]]] = {}

    def jelly_cli_available(self) -> bool:
        try:
            _resolve_jelly_bin(self.jelly_bin)
            return True
        except FileNotFoundError:
            return False

    def _compute_signature(self) -> tuple[Any, ...]:
        """Fast filesystem fingerprint so hot-reloading detects newly trained models."""
        sig: list[Any] = []
        for task_id in ("digits25", "chars52"):
            tdir = self.models_dir / task_id
            if tdir.exists():
                entries = sorted(
                    (p.name, p.stat().st_mtime_ns, p.stat().st_size)
                    for p in tdir.iterdir()
                    if p.is_file()
                )
                sig.append((task_id, tuple(entries)))
            else:
                sig.append((task_id, None))
            npz_name = _TASK_DEFAULTS[task_id]["npz_filename"]
            npz_path = self.cache_dir / npz_name
            if npz_path.exists():
                st = npz_path.stat()
                sig.append((f"npz:{task_id}", st.st_mtime_ns, st.st_size))
            else:
                sig.append((f"npz:{task_id}", None))
        return tuple(sig)

    def _load_manifest(self, task_id: str) -> dict[str, Any]:
        default = _TASK_DEFAULTS[task_id]
        manifest_name = default["manifest_file"]
        if manifest_name:
            mpath = self.datasets_dir / manifest_name
            if mpath.exists():
                try:
                    return json.loads(mpath.read_text(encoding="utf-8"))
                except Exception:
                    pass
        return {}

    def _build_mnist96_checkpoint(self) -> LoadedCheckpoint:
        cfg = JellyTemplateConfig(
            C=10, K=5, div=11, channels="3ch", F=54, weight_mode="pow", pair_mode="single"
        )
        raw_bytes, utf8_code = compile_jelly(MNIST96_WEIGHT_INDICES, cfg)
        prefix, suffix = build_template_parts(cfg)
        jelly_path = MNIST96_FILE_PATH if MNIST96_FILE_PATH.exists() else None
        return LoadedCheckpoint(
            model_id="mnist96:baseline",
            task_id="mnist96",
            tier="baseline",
            label_en=_TIER_LABELS["baseline"][0],
            label_zh=_TIER_LABELS["baseline"][1],
            filename="MNIST-96.jelly",
            template_cfg=cfg,
            weights_idx=tuple(int(w) for w in MNIST96_WEIGHT_INDICES),
            prefix_utf8=prefix,
            suffix_utf8=suffix,
            utf8_code=utf8_code,
            raw_sbcs_bytes=raw_bytes,
            code_bytes=MNIST96_CODE_BYTES,
            weight_bytes=MNIST96_WEIGHT_BYTES,
            total_bytes=MNIST96_TOTAL_BYTES,
            jelly_file_path=jelly_path,
            metrics={
                "test_acc": 0.9513,
                "test_correct": 9513,
                "test_total": 10000,
                "test_en_acc": 0.9513,
                "test_zh_acc": None,
                "en_full_test_acc": 0.9513,
                "reference_source": "ke_vgeniy MNIST-96.jelly (verified 9,513 / 10,000 exact)",
            },
            dissection=MNIST96_DISSECTION,
        )

    def _discover_task_checkpoints(
        self, task_id: str, manifest: Mapping[str, Any]
    ) -> tuple[list[LoadedCheckpoint], dict[str, Any]]:
        """Discover Pareto checkpoints in `models/<task_id>/metrics.json`."""
        default = _TASK_DEFAULTS[task_id]
        tdir = self.models_dir / default["models_subdir"]
        metrics_path = tdir / "metrics.json"
        meta: dict[str, Any] = {
            "models_dir": str(tdir),
            "metrics_file_present": metrics_path.exists(),
            "jelly_files": sorted(p.name for p in tdir.glob("*.jelly")) if tdir.exists() else [],
            "hardware": None,
        }
        if not metrics_path.exists():
            return [], meta

        try:
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception as exc:
            meta["parse_error"] = str(exc)
            return [], meta

        if not isinstance(payload, Mapping):
            meta["parse_error"] = "metrics.json root must be a JSON object"
            return [], meta

        top_hw = payload.get("hardware") or payload.get("gpu") or payload.get("device")
        if top_hw is not None:
            meta["hardware"] = top_hw

        # Locate tier entries across multiple possible JSON layouts.
        raw_entries: list[tuple[str, Mapping[str, Any]]] = []
        for container_key in ("models", "tiers", "checkpoints", "pareto", "results"):
            container = payload.get(container_key)
            if isinstance(container, Mapping):
                for k, v in container.items():
                    if isinstance(v, Mapping):
                        raw_entries.append((str(k), v))
                break
            if isinstance(container, list):
                for idx, item in enumerate(container):
                    if isinstance(item, Mapping):
                        k = str(
                            item.get("tier")
                            or item.get("name")
                            or item.get("id")
                            or f"tier_{idx}"
                        )
                        raw_entries.append((k, item))
                break

        if not raw_entries:
            # Fallback: tier dicts directly at top level.
            skip_keys = {
                "dataset", "task", "num_classes", "class_names", "hardware", "gpu",
                "device", "created_utc", "stage1_screening", "screening", "summary",
                "metadata", "splits",
            }
            for k, v in payload.items():
                if k in skip_keys or not isinstance(v, Mapping):
                    continue
                if any(
                    fld in v
                    for fld in (
                        "weights_idx", "weights", "weight_indices", "template_cfg",
                        "config", "utf8_code", "test_acc", "val_acc",
                    )
                ):
                    raw_entries.append((str(k), v))

        test_total_default = None
        splits = manifest.get("splits")
        if isinstance(splits, Mapping) and isinstance(splits.get("test"), Mapping):
            test_total_default = splits["test"].get("total")

        checkpoints: list[LoadedCheckpoint] = []
        seen_tiers: set[str] = set()
        for raw_key, entry in raw_entries:
            tier = _canonical_tier_key(str(entry.get("tier") or raw_key), task_id)
            if tier in seen_tiers:
                tier = f"{tier}_{len(seen_tiers)}"
            seen_tiers.add(tier)

            cfg = _parse_template_cfg(entry, default_c=default["num_classes"])
            if cfg is None:
                continue

            # Resolve optional on-disk .jelly file
            jelly_path: Path | None = None
            for pkey in ("jelly_file", "sbcs_file", "file", "path"):
                pval = entry.get(pkey)
                if isinstance(pval, str) and pval:
                    cand = Path(pval)
                    if not cand.is_absolute():
                        if (tdir / cand).exists():
                            cand = tdir / cand
                        elif (self.repo_root / cand).exists():
                            cand = self.repo_root / cand
                    if cand.exists():
                        jelly_path = cand
                        break
            if jelly_path is None:
                for cand_name in (f"{task_id}_{tier}.jelly", f"{tier}.jelly", f"{raw_key}.jelly"):
                    cand = tdir / cand_name
                    if cand.exists():
                        jelly_path = cand
                        break

            # Resolve weights_idx directly or via UTF-8 / on-disk SBCS fallback
            raw_weights = (
                entry.get("weights_idx")
                or entry.get("weight_indices")
                or entry.get("weights")
            )
            weights_list: list[int] | None = None
            if isinstance(raw_weights, list) and len(raw_weights) > 0:
                if isinstance(raw_weights[0], list):
                    # Handle 2D pair weights [[w1...], [w2...]]
                    weights_list = [int(v) for row in raw_weights for v in row]
                else:
                    weights_list = [int(v) for v in raw_weights]
            if weights_list is None:
                utf8_candidate = entry.get("utf8_code") or entry.get("code")
                if isinstance(utf8_candidate, str):
                    weights_list = _extract_weights_from_utf8(utf8_candidate)
            if weights_list is None and jelly_path is not None and jelly_path.exists():
                weights_list = _extract_weights_from_utf8(decode_sbcs(jelly_path.read_bytes()))
            if weights_list is None:
                continue

            try:
                raw_bytes, utf8_code = compile_jelly(weights_list, cfg)
            except (TypeError, ValueError):
                continue

            prefix, suffix = build_template_parts(cfg)
            label_en, label_zh = _TIER_LABELS.get(
                tier, (tier.replace("_", " ").title(), tier.replace("_", " ").title())
            )
            filename = jelly_path.name if jelly_path is not None else f"{task_id}_{tier}.jelly"

            test_acc = _normalize_rate(
                entry.get("test_acc")
                if entry.get("test_acc") is not None
                else entry.get("test_accuracy")
            )
            val_acc = _normalize_rate(
                entry.get("val_acc")
                if entry.get("val_acc") is not None
                else entry.get("val_accuracy")
            )
            train_acc = _normalize_rate(
                entry.get("train_acc")
                if entry.get("train_acc") is not None
                else entry.get("train_accuracy")
            )
            test_en_acc = _normalize_rate(
                entry.get("test_en_acc")
                if entry.get("test_en_acc") is not None
                else entry.get("en_test_acc", entry.get("en_acc"))
            )
            test_zh_acc = _normalize_rate(
                entry.get("test_zh_acc")
                if entry.get("test_zh_acc") is not None
                else entry.get("zh_test_acc", entry.get("zh_acc"))
            )
            en_full_test_acc = _normalize_rate(
                entry.get("en_full_mnist10k_acc")
                if entry.get("en_full_mnist10k_acc") is not None
                else entry.get("en_full_emnist_acc", entry.get("en_full_test_acc"))
            )

            test_total = entry.get("test_total") or test_total_default
            test_correct = entry.get("test_correct")
            if test_correct is None and test_acc is not None and isinstance(test_total, int):
                test_correct = int(round(test_acc * test_total))

            per_class_raw = entry.get("per_class_acc") or entry.get("per_class")
            per_class_acc: list[float | None] | None = None
            if isinstance(per_class_raw, list):
                per_class_acc = [_normalize_rate(v) for v in per_class_raw]
            elif isinstance(per_class_raw, Mapping):
                class_names = manifest.get("class_names") or default["class_names"]
                per_class_acc = []
                for idx, cname in enumerate(class_names):
                    v = per_class_raw.get(cname, per_class_raw.get(str(idx)))
                    if isinstance(v, Mapping):
                        v = v.get("acc", v.get("accuracy", v.get("test_acc")))
                    per_class_acc.append(_normalize_rate(v))

            tier_metrics: dict[str, Any] = {
                "train_acc": train_acc,
                "val_acc": val_acc,
                "test_acc": test_acc,
                "test_correct": test_correct,
                "test_total": test_total,
                "test_en_acc": test_en_acc,
                "test_zh_acc": test_zh_acc,
                "en_full_test_acc": en_full_test_acc,
                "per_class_acc": per_class_acc,
                "hardware": entry.get("hardware") or entry.get("gpu") or top_hw,
                "wall_time_s": entry.get("wall_time_s") or entry.get("train_time_s"),
                "cli_verified": entry.get("cli_verified"),
            }

            checkpoints.append(
                LoadedCheckpoint(
                    model_id=f"{task_id}:{tier}",
                    task_id=task_id,
                    tier=tier,
                    label_en=label_en,
                    label_zh=label_zh,
                    filename=filename,
                    template_cfg=cfg,
                    weights_idx=tuple(weights_list),
                    prefix_utf8=prefix,
                    suffix_utf8=suffix,
                    utf8_code=utf8_code,
                    raw_sbcs_bytes=raw_bytes,
                    code_bytes=len(prefix) + len(suffix),
                    weight_bytes=len(weights_list),
                    total_bytes=len(raw_bytes),
                    jelly_file_path=jelly_path,
                    metrics=tier_metrics,
                )
            )

        checkpoints.sort(key=lambda c: (_TIER_SORT_ORDER.get(c.tier, 99), c.total_bytes))
        return checkpoints, meta

    def _parse_showcase_samples_json(
        self, path: Path, class_names: list[str], class_languages: list[str]
    ) -> list[dict[str, Any]] | None:
        """Load pre-exported real showcase samples from `models/<task>/showcase_samples.json`."""
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

        raw_list: list[Mapping[str, Any]] = []
        if isinstance(payload, list):
            raw_list = [x for x in payload if isinstance(x, Mapping)]
        elif isinstance(payload, Mapping):
            if isinstance(payload.get("samples"), list):
                raw_list = [x for x in payload["samples"] if isinstance(x, Mapping)]
            elif isinstance(payload.get("by_class"), Mapping):
                for k, v in payload["by_class"].items():
                    if isinstance(v, Mapping):
                        item = dict(v)
                        item.setdefault("class_id", k)
                        raw_list.append(item)
            else:
                # Could be keyed by tier (e.g. {"compact": [...], "highacc": [...]})
                for tier_key in ("compact", "highacc", "nano", "baseline"):
                    cand = payload.get(tier_key)
                    if isinstance(cand, list):
                        raw_list = [x for x in cand if isinstance(x, Mapping)]
                        break
                    if isinstance(cand, Mapping) and isinstance(cand.get("samples"), list):
                        raw_list = [x for x in cand["samples"] if isinstance(x, Mapping)]
                        break

        samples: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_list):
            pixels_raw = (
                item.get("pixels")
                if item.get("pixels") is not None
                else item.get("image", item.get("image_28x28", item.get("img")))
            )
            if pixels_raw is None:
                continue
            try:
                img = _normalize_image_28x28(pixels_raw)
            except ValueError:
                continue

            cid_raw = (
                item.get("class_id")
                if item.get("class_id") is not None
                else item.get("label_idx", item.get("y", item.get("true_label", idx)))
            )
            try:
                cid = int(cid_raw)
            except (TypeError, ValueError):
                cid = idx
            if not (0 <= cid < len(class_names)):
                continue

            label = str(item.get("label") or class_names[cid])
            lang = str(
                item.get("language")
                or (class_languages[cid] if cid < len(class_languages) else "en")
            )
            samples.append(
                {
                    "class_id": cid,
                    "label": label,
                    "language": lang,
                    "source": "showcase_samples.json",
                    "pixels": img.tolist(),
                }
            )

        if not samples:
            return None
        samples.sort(key=lambda s: s["class_id"])
        return samples

    def _load_samples_from_npz(
        self,
        task_id: str,
        class_names: list[str],
        class_languages: list[str],
        preferred_ckpt: LoadedCheckpoint | None,
    ) -> list[dict[str, Any]] | None:
        """Select one crisp, authentic test sample per class from local `.npz` cache."""
        npz_name = _TASK_DEFAULTS[task_id]["npz_filename"]
        npz_path = self.cache_dir / npz_name
        if not npz_path.exists():
            return None

        try:
            with np.load(npz_path) as data:
                if task_id == "mnist96" and "X_en_full_test" in data and "y_en_full_test" in data:
                    X = np.asarray(data["X_en_full_test"], dtype=np.uint8)
                    y = np.asarray(data["y_en_full_test"], dtype=np.int64)
                else:
                    X = np.asarray(data["X_test"], dtype=np.uint8)
                    y = np.asarray(data["y_test"], dtype=np.int64)
        except Exception:
            return None

        samples: list[dict[str, Any]] = []
        for cid, label in enumerate(class_names):
            idxs = np.where(y == cid)[0]
            if idxs.size == 0:
                continue
            cand_idxs = idxs[: min(48, int(idxs.size))]
            cand_imgs = X[cand_idxs]
            # Prefer cleanly inked samples near median foreground density
            ink_counts = (cand_imgs > 40).sum(axis=(1, 2)).astype(np.float64)
            med_ink = float(np.median(ink_counts))

            chosen_pos = int(np.argmin(np.abs(ink_counts - med_ink)))
            if preferred_ckpt is not None:
                try:
                    preds, logits = evaluate_python(
                        cand_imgs, preferred_ckpt.weights_idx, preferred_ckpt.template_cfg
                    )
                    correct_positions = np.where(preds == cid)[0]
                    if correct_positions.size > 0:
                        # Score by strong margin + clean stroke density
                        best_score = -1e18
                        for pos in correct_positions:
                            row = logits[pos]
                            top2 = np.partition(row, -2)[-2:]
                            margin = float(top2[1] - top2[0])
                            std = float(np.std(row)) + 1e-9
                            z_margin = margin / std
                            ink_pen = abs(float(ink_counts[pos]) - med_ink) / max(med_ink, 1.0)
                            score = z_margin - 0.6 * ink_pen
                            if score > best_score:
                                best_score = score
                                chosen_pos = int(pos)
                except Exception:
                    pass

            samples.append(
                {
                    "class_id": cid,
                    "label": label,
                    "language": class_languages[cid] if cid < len(class_languages) else "en",
                    "source": npz_name,
                    "pixels": cand_imgs[chosen_pos].tolist(),
                }
            )
        return samples if samples else None

    def _get_task_samples(
        self,
        task_id: str,
        class_names: list[str],
        class_languages: list[str],
        preferred_ckpt: LoadedCheckpoint | None,
    ) -> list[dict[str, Any]]:
        default = _TASK_DEFAULTS[task_id]
        showcase_path = (
            (self.models_dir / default["models_subdir"] / "showcase_samples.json")
            if default["models_subdir"]
            else None
        )
        npz_path = self.cache_dir / default["npz_filename"]

        cache_key = (
            task_id,
            showcase_path.stat().st_mtime_ns if showcase_path and showcase_path.exists() else None,
            npz_path.stat().st_mtime_ns if npz_path.exists() else None,
            preferred_ckpt.model_id if preferred_ckpt else None,
        )
        if cache_key in self._samples_cache:
            return self._samples_cache[cache_key]

        samples: list[dict[str, Any]] | None = None
        if showcase_path is not None:
            samples = self._parse_showcase_samples_json(showcase_path, class_names, class_languages)
        if samples is None:
            samples = self._load_samples_from_npz(
                task_id, class_names, class_languages, preferred_ckpt
            )
        if samples is None and task_id == "mnist96":
            samples = [
                {
                    "class_id": d,
                    "label": str(d),
                    "language": "en",
                    "source": "procedural_fallback",
                    "pixels": _procedural_fallback_digit(d).tolist(),
                }
                for d in range(10)
            ]
        result = samples or []
        self._samples_cache[cache_key] = result
        return result

    def refresh(self, force: bool = False) -> None:
        """Reload models and sample metadata whenever `models/` or cache files change."""
        sig = self._compute_signature()
        if not force and sig == self._snapshot_sig and self._tasks_cache:
            return

        tasks: dict[str, dict[str, Any]] = {}
        checkpoints: dict[str, LoadedCheckpoint] = {}

        # 1. Always-available MNIST-96 baseline
        m96_def = _TASK_DEFAULTS["mnist96"]
        m96_ckpt = self._build_mnist96_checkpoint()
        checkpoints[m96_ckpt.model_id] = m96_ckpt
        m96_samples = self._get_task_samples(
            "mnist96", m96_def["class_names"], m96_def["class_languages"], m96_ckpt
        )
        tasks["mnist96"] = {
            "id": "mnist96",
            "name_en": m96_def["name_en"],
            "name_zh": m96_def["name_zh"],
            "short_en": m96_def["short_en"],
            "short_zh": m96_def["short_zh"],
            "headline_en": m96_def["headline_en"],
            "headline_zh": m96_def["headline_zh"],
            "subtitle_en": m96_def["subtitle_en"],
            "subtitle_zh": m96_def["subtitle_zh"],
            "status": "ready",
            "status_message_en": "Verified 96-byte Jelly SBCS baseline (9,513 / 10,000 exact).",
            "status_message_zh": "已验证 96 字节 Jelly SBCS 基线（9,513 / 10,000 精确匹配）。",
            "num_classes": 10,
            "en_classes": 10,
            "zh_classes": 0,
            "class_names": list(m96_def["class_names"]),
            "class_languages": list(m96_def["class_languages"]),
            "inner_box": m96_def["inner_box"],
            "default_tier": "baseline",
            "tiers": [m96_ckpt.to_public_dict()],
            "samples": m96_samples,
            "discovery": {
                "models_dir": str(MNIST96_FILE_PATH.parent),
                "metrics_file_present": True,
                "jelly_files": ["MNIST-96.jelly"] if MNIST96_FILE_PATH.exists() else [],
            },
        }

        # 2. Dynamically discovered bilingual tasks (digits25, chars52)
        for task_id in ("digits25", "chars52"):
            tdef = _TASK_DEFAULTS[task_id]
            manifest = self._load_manifest(task_id)
            class_names = list(manifest.get("class_names") or tdef["class_names"])
            en_count = int(manifest.get("en_classes", tdef["en_classes"]))
            zh_count = int(manifest.get("zh_classes", tdef["zh_classes"]))
            if isinstance(manifest.get("per_class"), list) and len(manifest["per_class"]) == len(
                class_names
            ):
                class_languages = [
                    str(item.get("language", "en" if i < en_count else "zh"))
                    for i, item in enumerate(manifest["per_class"])
                ]
            else:
                class_languages = ["en"] * en_count + ["zh"] * (len(class_names) - en_count)

            found_ckpts, disc_meta = self._discover_task_checkpoints(task_id, manifest)
            for ckpt in found_ckpts:
                checkpoints[ckpt.model_id] = ckpt

            if found_ckpts:
                status = "ready"
                default_tier = next(
                    (c.tier for c in found_ckpts if c.tier == "compact"), found_ckpts[0].tier
                )
                preferred_ckpt = next(
                    (c for c in found_ckpts if c.tier == default_tier), found_ckpts[0]
                )
                status_msg_en = (
                    f"{len(found_ckpts)} compiled Jelly Pareto tier(s) loaded from "
                    f"models/{task_id}/metrics.json."
                )
                status_msg_zh = (
                    f"已从 models/{task_id}/metrics.json 自动加载 {len(found_ckpts)} 个编译完成的 "
                    f"Jelly 帕累托模型档位。"
                )
            else:
                status = "pending"
                default_tier = None
                preferred_ckpt = None
                status_msg_en = (
                    f"Awaiting compiled models in models/{task_id}/metrics.json. "
                    f"Once training completes, click Rescan Models to load immediately."
                )
                status_msg_zh = (
                    f"正在等待 models/{task_id}/metrics.json 生成编译模型。"
                    f"训练落盘后点击「重新扫描模型」即可自动加载。"
                )

            samples = self._get_task_samples(task_id, class_names, class_languages, preferred_ckpt)
            tasks[task_id] = {
                "id": task_id,
                "name_en": tdef["name_en"],
                "name_zh": tdef["name_zh"],
                "short_en": tdef["short_en"],
                "short_zh": tdef["short_zh"],
                "headline_en": tdef["headline_en"],
                "headline_zh": tdef["headline_zh"],
                "subtitle_en": tdef["subtitle_en"],
                "subtitle_zh": tdef["subtitle_zh"],
                "status": status,
                "status_message_en": status_msg_en,
                "status_message_zh": status_msg_zh,
                "num_classes": len(class_names),
                "en_classes": en_count,
                "zh_classes": zh_count,
                "class_names": class_names,
                "class_languages": class_languages,
                "inner_box": tdef["inner_box"],
                "default_tier": default_tier,
                "tiers": [c.to_public_dict() for c in found_ckpts],
                "samples": samples,
                "discovery": disc_meta,
            }

        self._tasks_cache = tasks
        self._checkpoints = checkpoints
        self._snapshot_sig = sig

    def get_models_payload(self, *, force_rescan: bool = False) -> dict[str, Any]:
        self.refresh(force=force_rescan)
        ordered_tasks = [self._tasks_cache[k] for k in ("mnist96", "digits25", "chars52")]
        return {
            "status": "ok",
            "jelly_cli_available": self.jelly_cli_available(),
            "code_page": jelly.code_page,
            "softmax_z_temp": SOFTMAX_Z_TEMP,
            "tasks": ordered_tasks,
            "ready_model_ids": list(self._checkpoints.keys()),
        }

    def get_checkpoint(
        self, model_id: str | None = None, *, task: str | None = None, tier: str | None = None
    ) -> LoadedCheckpoint:
        self.refresh()
        if model_id and model_id in self._checkpoints:
            return self._checkpoints[model_id]
        if task:
            tinfo = self._tasks_cache.get(task)
            if tinfo is None:
                raise KeyError(f"Unknown task: {task!r}")
            chosen_tier = tier or tinfo.get("default_tier")
            if chosen_tier:
                key = f"{task}:{chosen_tier}"
                if key in self._checkpoints:
                    return self._checkpoints[key]
            raise KeyError(f"No compiled model checkpoint ready for task={task!r}, tier={tier!r}")
        raise KeyError(f"Unknown or unavailable model_id: {model_id!r}")

    def predict(
        self,
        *,
        image: Any,
        model_id: str | None = None,
        task: str | None = None,
        tier: str | None = None,
        auto_center: bool = False,
        verify_cli: bool = False,
        top_k: int = 10,
    ) -> dict[str, Any]:
        ckpt = self.get_checkpoint(model_id=model_id, task=task, tier=tier)
        tinfo = self._tasks_cache[ckpt.task_id]
        img = _normalize_image_28x28(image)
        if auto_center:
            img = _center_image_mnist(img, inner_box=int(tinfo["inner_box"]))

        t0 = time.perf_counter()
        feats = extract_features(img, ckpt.template_cfg)[0]
        preds, logits_2d = evaluate_python(img, ckpt.weights_idx, ckpt.template_cfg)
        py_ms = (time.perf_counter() - t0) * 1000.0

        pred_idx = int(preds[0])
        logits = logits_2d[0]
        probs = logits_to_probabilities(logits)
        class_names: list[str] = tinfo["class_names"]
        class_languages: list[str] = tinfo["class_languages"]

        order = np.argsort(-logits)
        k_limit = min(max(1, int(top_k)), len(class_names))
        top_items = [
            {
                "index": int(idx),
                "label": class_names[int(idx)],
                "language": class_languages[int(idx)] if int(idx) < len(class_languages) else "en",
                "logit": float(logits[int(idx)]),
                "probability": float(probs[int(idx)]),
            }
            for idx in order[:k_limit]
        ]

        result: dict[str, Any] = {
            "model_id": ckpt.model_id,
            "task_id": ckpt.task_id,
            "tier": ckpt.tier,
            "predicted_index": pred_idx,
            "predicted_label": class_names[pred_idx],
            "predicted_language": (
                class_languages[pred_idx] if pred_idx < len(class_languages) else "en"
            ),
            "confidence": float(probs[pred_idx]),
            "features": [float(v) for v in feats],
            "logits": [float(v) for v in logits],
            "probabilities": probs,
            "top_k": top_items,
            "python_latency_ms": round(py_ms, 3),
            "sbcs_bytes": ckpt.total_bytes,
        }
        if auto_center:
            result["normalized_image"] = img.tolist()

        if verify_cli:
            t_cli = time.perf_counter()
            try:
                file_path = (
                    ckpt.jelly_file_path
                    if (ckpt.jelly_file_path and ckpt.jelly_file_path.exists())
                    else None
                )
                cli_pred = run_jelly_cli(
                    ckpt.raw_sbcs_bytes,
                    img,
                    jelly_bin=self.jelly_bin,
                    file_path=file_path,
                )
                cli_ms = (time.perf_counter() - t_cli) * 1000.0
                result["cli_verification"] = {
                    "requested": True,
                    "verified": True,
                    "cli_predicted_index": int(cli_pred),
                    "cli_predicted_label": (
                        class_names[int(cli_pred)] if 0 <= int(cli_pred) < len(class_names) else str(cli_pred)
                    ),
                    "matches_python": int(cli_pred) == pred_idx,
                    "cli_latency_ms": round(cli_ms, 2),
                    "sbcs_bytes": ckpt.total_bytes,
                    "program_file": ckpt.filename,
                }
            except Exception as exc:
                cli_ms = (time.perf_counter() - t_cli) * 1000.0
                result["cli_verification"] = {
                    "requested": True,
                    "verified": False,
                    "matches_python": False,
                    "cli_latency_ms": round(cli_ms, 2),
                    "sbcs_bytes": ckpt.total_bytes,
                    "program_file": ckpt.filename,
                    "error": str(exc),
                }

        return result


def _make_handler(registry: ModelRegistry, static_dir: Path, quiet: bool = False):
    static_root = static_dir.resolve()

    class ShowcaseHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            if not quiet:
                super().log_message(format, *args)

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(
            self,
            data: bytes,
            content_type: str,
            status: int = HTTPStatus.OK,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _serve_static(self, rel_path: str) -> None:
            clean = unquote(rel_path).lstrip("/")
            if clean == "" or clean == "index.html":
                clean = "index.html"
            elif clean.startswith("static/"):
                clean = clean[len("static/") :]

            target = (static_root / clean).resolve()
            try:
                target.relative_to(static_root)
            except ValueError:
                self._send_json({"error": "Forbidden path"}, status=HTTPStatus.FORBIDDEN)
                return

            if not target.exists() or not target.is_file():
                self._send_json({"error": f"Not found: /{clean}"}, status=HTTPStatus.NOT_FOUND)
                return

            ctype, _ = mimetypes.guess_type(str(target))
            if target.suffix == ".js":
                ctype = "application/javascript; charset=utf-8"
            elif target.suffix == ".css":
                ctype = "text/css; charset=utf-8"
            elif target.suffix == ".html":
                ctype = "text/html; charset=utf-8"
            elif ctype is None:
                ctype = "application/octet-stream"

            self._send_bytes(
                target.read_bytes(),
                ctype,
                extra_headers={"Cache-Control": "no-cache"},
            )

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path == "/api/health":
                self._send_json(
                    {
                        "status": "ok",
                        "jelly_cli_available": registry.jelly_cli_available(),
                    }
                )
                return

            if path == "/api/models":
                force = qs.get("rescan", ["0"])[0] in ("1", "true", "yes")
                self._send_json(registry.get_models_payload(force_rescan=force))
                return

            # GET /api/models/<task>/<tier>/download -> raw SBCS .jelly file
            m = re.fullmatch(r"/api/models/([a-z0-9_]+)/([a-z0-9_]+)/download", path)
            if m:
                task_id, tier = m.group(1), m.group(2)
                try:
                    ckpt = registry.get_checkpoint(task=task_id, tier=tier)
                except KeyError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_bytes(
                    ckpt.raw_sbcs_bytes,
                    "application/octet-stream",
                    extra_headers={
                        "Content-Disposition": f'attachment; filename="{ckpt.filename}"',
                        "Cache-Control": "no-store",
                    },
                )
                return

            self._serve_static(path)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/api/predict":
                self._send_json({"error": f"Unknown endpoint: {parsed.path}"}, status=HTTPStatus.NOT_FOUND)
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json({"error": "Invalid Content-Length"}, status=HTTPStatus.BAD_REQUEST)
                return
            if length <= 0 or length > 2 * 1024 * 1024:
                self._send_json(
                    {"error": "Request body empty or exceeds 2 MiB limit"},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return

            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception as exc:
                self._send_json({"error": f"Invalid JSON payload: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return

            if not isinstance(body, Mapping) or "image" not in body:
                self._send_json(
                    {"error": "Request JSON must be an object containing an 'image' field"},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return

            try:
                resp = registry.predict(
                    image=body["image"],
                    model_id=body.get("model_id"),
                    task=body.get("task") or body.get("task_id"),
                    tier=body.get("tier"),
                    auto_center=bool(body.get("auto_center", False)),
                    verify_cli=bool(body.get("verify_cli", False)),
                    top_k=int(body.get("top_k", 10)),
                )
            except KeyError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                return
            except (TypeError, ValueError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            self._send_json(resp)

    return ShowcaseHandler


def create_server(
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    registry: ModelRegistry | None = None,
    static_dir: Path | str | None = None,
    quiet: bool = False,
) -> tuple[ThreadingHTTPServer, ModelRegistry]:
    """Create a configured ThreadingHTTPServer + ModelRegistry without starting the loop."""
    reg = registry or ModelRegistry()
    sdir = Path(static_dir) if static_dir is not None else _STATIC_DIR
    handler_cls = _make_handler(reg, sdir, quiet=quiet)
    server = ThreadingHTTPServer((host, port), handler_cls)
    return server, reg


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Serve the Interactive Bilingual Jelly Classifier Showcase."
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Bind address (default {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Port (default {DEFAULT_PORT})")
    parser.add_argument("--models-dir", type=Path, default=None, help="Override models/ directory")
    parser.add_argument("--datasets-dir", type=Path, default=None, help="Override datasets/ directory")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Override local .npz cache dir")
    parser.add_argument("--jelly-bin", default=None, help="Optional explicit path to `jelly` CLI")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-request HTTP logs")
    args = parser.parse_args(argv)

    reg = ModelRegistry(
        models_dir=args.models_dir,
        datasets_dir=args.datasets_dir,
        cache_dir=args.cache_dir,
        jelly_bin=args.jelly_bin,
    )
    reg.refresh()
    server, _ = create_server(host=args.host, port=args.port, registry=reg, quiet=args.quiet)
    bound_host, bound_port = server.server_address[:2]
    print(f"Bilingual Jelly Showcase running at http://{bound_host}:{bound_port}")
    print(f"Ready models: {', '.join(reg.get_models_payload()['ready_model_ids'])}")
    print(f"Jelly CLI verification available: {reg.jelly_cli_available()}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
