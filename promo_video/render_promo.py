"""60 fps editorial promotional video generator for Bilingual Jelly Classifiers.

Modeled after the clean white-card layout and progressive stroke-reveal choreography
of `MNIST in 96 bytes`, elevated for bilingual Chinese + English sub-1KB Jelly SBCS
classifiers (`Bilingual-Digits-25` and `Bilingual-Chars-52`).

Every heatmap tile activation and live class probability bar is computed directly
from `jelly_engine.features.extract_features` and `jelly_engine.compiler.evaluate_python`
on the live partially-drawn 28x28 handwritten strokes — zero faked activations.

Usage:
    python -m promo_video.render_promo \\
        --output assets/jelly_bilingual_promo.mp4 \\
        --gif assets/jelly_bilingual_showcase.gif
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from jelly_engine.compiler import decode_weight_chars, evaluate_python
from jelly_engine.features import JellyTemplateConfig, extract_features
from jelly_engine.mnist96_reference import (
    MNIST96_CODE_BYTES,
    MNIST96_TOTAL_BYTES,
    MNIST96_UTF8,
    MNIST96_WEIGHT_BYTES,
    MNIST96_WEIGHT_INDICES,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = Path("/Users/huiliu/tmp/jelly-bilingual-cache")
SOFTMAX_Z_TEMP = 1.6

# Editorial color palette matching crisp Swiss/Apple print aesthetic
COLOR_BG = (255, 255, 255)
COLOR_INK = (17, 24, 39)           # #111827 primary dark ink
COLOR_INK_SOFT = (31, 41, 55)      # #1f2937 secondary dark
COLOR_MUTED = (100, 116, 139)      # #64748b slate muted caption
COLOR_MUTED_LIGHT = (148, 163, 184)  # #94a3b8 arrows / separators
COLOR_RULE_DARK = (17, 24, 39)     # #111827 top header rule
COLOR_RULE_LIGHT = (226, 232, 240)  # #e2e8f0 section dividers
COLOR_BLUE = (26, 76, 255)         # #1a4cff primary cobalt accent
COLOR_BLUE_MID = (59, 130, 246)    # #3b82f6 mid cobalt
COLOR_BLUE_SOFT = (147, 197, 253)  # #93c5fd light cobalt
COLOR_BLUE_PALE = (219, 234, 254)  # #dbeafe halo
COLOR_BAR_IDLE = (186, 194, 206)   # #bac2ce neutral bar
COLOR_EMERALD = (4, 120, 87)       # #047857 weight bytes & verified accent
COLOR_EMERALD_BG = (236, 253, 245)  # #ecfdf5 confidence pill bg
COLOR_EMERALD_BD = (167, 243, 208)  # #a7f3d0 confidence pill border
COLOR_PURPLE = (124, 58, 237)      # #7c3aed chain combinators
COLOR_CRIMSON = (220, 38, 38)      # #dc2626 string delimiters
COLOR_BUILTIN = (29, 78, 216)      # #1d4ed8 Jelly math/array builtins
COLOR_TAG_ZH_BG = (239, 246, 255)  # #eff6ff subtle blue badge
COLOR_TAG_EN_BG = (241, 245, 249)  # #f1f5f9 subtle slate badge

_CONFIG_FIELD_NAMES = {f.name for f in fields(JellyTemplateConfig)}

# Curated bilingual sample ordering for maximum visual variety & crisp handwriting (alternating EN + ZH)
DEFAULT_SHOWCASE_LABELS: dict[str, list[str]] = {
    "digits25": ["9", "万", "6", "零", "8", "亿", "7", "五"],
    "chars52": ["中", "A", "爱", "G", "国", "R", "和", "M"],
    "mnist96": ["9", "6", "0", "1", "2", "3", "4", "5"],
}

_JELLY_CHAIN_GLYPHS = set("µ⁺¶Ç")
_JELLY_BUILTIN_GLYPHS = set("ƝƭŒċþÆSḋḊṭ»ḣFM’NHA")
_JELLY_DELIM_GLYPHS = set("“‘”«»")


def _is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x3000 <= cp <= 0x303F
        or 0xFF00 <= cp <= 0xFFEF
    )


def _ease_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def _ease_in_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    if x < 0.5:
        return 4.0 * x * x * x
    return 1.0 - ((-2.0 * x + 2.0) ** 3) / 2.0


def _ease_out_back(x: float) -> float:
    x = max(0.0, min(1.0, x))
    c1 = 1.35
    c3 = c1 + 1.0
    return 1.0 + c3 * ((x - 1.0) ** 3) + c1 * ((x - 1.0) ** 2)


def logits_to_probabilities(logits: np.ndarray) -> np.ndarray:
    """Scale-invariant, argmax-preserving softmax matching `web_demo/server.py`."""
    arr = np.asarray(logits, dtype=np.float64)
    n = arr.size
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if not math.isfinite(std) or std <= 1e-12:
        return np.full((n,), 1.0 / n, dtype=np.float64)
    scaled = ((arr - mean) / std) * SOFTMAX_Z_TEMP
    scaled -= float(np.max(scaled))
    ex = np.exp(scaled)
    denom = float(np.sum(ex))
    if not math.isfinite(denom) or denom <= 0.0:
        return np.full((n,), 1.0 / n, dtype=np.float64)
    return ex / denom


# ---------------------------------------------------------------------------
# Font discovery & mixed Latin/CJK typography
# ---------------------------------------------------------------------------

class FontBank:
    """Deterministic macOS/Linux font loader guaranteeing 100% Jelly & CJK glyph coverage."""

    def __init__(self) -> None:
        self._cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
        self.paths: dict[str, tuple[str, int]] = self._discover_fonts()

    @staticmethod
    def _first_existing(candidates: Sequence[tuple[str, int]]) -> tuple[str, int]:
        for path, idx in candidates:
            if os.path.exists(path):
                return path, idx
        raise FileNotFoundError(
            f"Could not find any usable font among: {[c[0] for c in candidates]}"
        )

    @classmethod
    def _discover_fonts(cls) -> dict[str, tuple[str, int]]:
        pingfang_matches = sorted(
            glob.glob("/System/Library/AssetsV2/**/PingFang*.ttc", recursive=True)
        )
        pingfang_path = pingfang_matches[0] if pingfang_matches else ""

        cjk_bold_candidates: list[tuple[str, int]] = []
        cjk_med_candidates: list[tuple[str, int]] = []
        cjk_reg_candidates: list[tuple[str, int]] = []
        if pingfang_path:
            # Verified indices in macOS PingFang.ttc:
            #   3 = PingFang SC Regular, 7 = PingFang SC Medium, 11 = PingFang SC Semibold
            cjk_bold_candidates.append((pingfang_path, 11))
            cjk_med_candidates.append((pingfang_path, 7))
            cjk_reg_candidates.append((pingfang_path, 3))

        cjk_bold_candidates.extend([
            ("/System/Library/Fonts/Hiragino Sans GB.ttc", 2),   # W6 Bold
            ("/System/Library/Fonts/STHeiti Medium.ttc", 1),     # Heiti SC Medium
            ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 0),
            ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 2),
        ])
        cjk_med_candidates.extend([
            ("/System/Library/Fonts/Hiragino Sans GB.ttc", 2),
            ("/System/Library/Fonts/STHeiti Medium.ttc", 1),
            ("/System/Library/Fonts/Hiragino Sans GB.ttc", 0),
            ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 0),
        ])
        cjk_reg_candidates.extend([
            ("/System/Library/Fonts/Hiragino Sans GB.ttc", 0),   # W3 Regular
            ("/System/Library/Fonts/STHeiti Light.ttc", 1),
            ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 0),
        ])

        return {
            "sans_bold": cls._first_existing([
                ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
                ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0),
                ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
            ]),
            "sans_medium": cls._first_existing([
                ("/System/Library/Fonts/HelveticaNeue.ttc", 10),
                ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
                ("/System/Library/Fonts/Supplemental/Arial.ttf", 0),
                ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
            ]),
            "sans_regular": cls._first_existing([
                ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
                ("/System/Library/Fonts/Supplemental/Arial.ttf", 0),
                ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
            ]),
            "cjk_bold": cls._first_existing(cjk_bold_candidates),
            "cjk_medium": cls._first_existing(cjk_med_candidates),
            "cjk_regular": cls._first_existing(cjk_reg_candidates),
            # Menlo.ttc covers 256 / 256 (100%) of Jelly's SBCS code page!
            "mono_bold": cls._first_existing([
                ("/System/Library/Fonts/Menlo.ttc", 1),
                ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 0),
                ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 0),
            ]),
            "mono_regular": cls._first_existing([
                ("/System/Library/Fonts/Menlo.ttc", 0),
                ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
                ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 0),
            ]),
        }

    def get(self, role: str, size: int) -> ImageFont.FreeTypeFont:
        size_i = max(8, int(round(size)))
        key = (role, size_i)
        font = self._cache.get(key)
        if font is None:
            path, idx = self.paths[role]
            font = ImageFont.truetype(path, size=size_i, index=idx)
            self._cache[key] = font
        return font

    def split_runs(self, text: str) -> list[tuple[str, bool]]:
        """Split a string into contiguous `(substring, is_cjk)` runs."""
        if not text:
            return []
        runs: list[tuple[str, bool]] = []
        buf = [text[0]]
        cur_cjk = _is_cjk_char(text[0])
        for ch in text[1:]:
            cjk = _is_cjk_char(ch)
            if cjk == cur_cjk:
                buf.append(ch)
            else:
                runs.append(("".join(buf), cur_cjk))
                buf = [ch]
                cur_cjk = cjk
        runs.append(("".join(buf), cur_cjk))
        return runs

    def measure_mixed(
        self,
        text: str,
        size: int,
        weight: str = "regular",
    ) -> float:
        latin_role = f"sans_{weight}"
        cjk_role = f"cjk_{weight}"
        cjk_size = max(8, int(round(size * 0.94)))
        width = 0.0
        for run, is_cjk in self.split_runs(text):
            f = self.get(cjk_role if is_cjk else latin_role, cjk_size if is_cjk else size)
            width += f.getlength(run)
        return width

    def draw_mixed(
        self,
        draw: ImageDraw.ImageDraw,
        xy: tuple[float, float],
        text: str,
        size: int,
        fill: tuple[int, int, int] | tuple[int, int, int, int],
        weight: str = "regular",
        anchor: str = "la",
    ) -> float:
        """Draw mixed Latin + CJK text with clean optical baseline alignment."""
        x0, y0 = xy
        total_w = self.measure_mixed(text, size, weight=weight)
        if anchor.startswith("r"):
            x = x0 - total_w
        elif anchor.startswith("m"):
            x = x0 - total_w * 0.5
        else:
            x = x0

        latin_role = f"sans_{weight}"
        cjk_role = f"cjk_{weight}"
        latin_font = self.get(latin_role, size)
        cjk_size = max(8, int(round(size * 0.94)))
        cjk_font = self.get(cjk_role, cjk_size)

        # Compute consistent baseline y from anchor
        ascent, descent = latin_font.getmetrics()
        if anchor.endswith("m"):
            baseline_y = y0 + (ascent - descent) * 0.42
        elif anchor.endswith("s"):
            baseline_y = y0
        elif anchor.endswith("d"):
            baseline_y = y0 - descent
        else:  # 'a' or 't' (top/ascender)
            baseline_y = y0 + ascent

        for run, is_cjk in self.split_runs(text):
            font = cjk_font if is_cjk else latin_font
            dy = -int(round(size * 0.03)) if is_cjk else 0
            draw.text((x, baseline_y + dy), run, font=font, fill=fill, anchor="ls")
            x += font.getlength(run)
        return total_w

    def has_glyph(self, role: str, ch: str) -> bool:
        """Return True if the selected font renders a real non-missing glyph for `ch`."""
        font = self.get(role, 36)
        if ch == " ":
            return True
        mask = font.getmask(ch)
        bbox = mask.getbbox()
        return bbox is not None


# ---------------------------------------------------------------------------
# Data models & checkpoint loading
# ---------------------------------------------------------------------------

@dataclass
class SampleSpec:
    class_id: int
    label: str
    language: str
    pixels: np.ndarray  # uint8 (28, 28) white-on-black
    test_index: int = -1


@dataclass
class ModelBundle:
    task_id: str
    tier: str
    model_name: str
    jelly_filename: str
    headline_prefix: str
    subtitle: str
    class_names: list[str]
    class_languages: list[str]
    template_config: JellyTemplateConfig
    weights_idx: list[int]
    utf8_code: str
    code_bytes: int
    weight_bytes: int
    total_bytes: int
    test_acc: float
    test_correct: int
    test_total: int
    test_en_acc: float | None
    test_zh_acc: float | None
    samples: list[SampleSpec]


@dataclass
class ActSpec:
    task_id: str
    tier: str
    sample_labels: list[str] | None = None
    num_samples: int = 6
    headline_prefix: str | None = None
    subtitle: str | None = None


@dataclass
class RenderConfig:
    size: int = 1080
    fps: int = 60
    sample_duration_sec: float = 1.50
    draw_fraction: float = 0.48
    morph_fraction: float = 0.16
    crossfade_sec: float = 0.35
    crf: int = 17
    preset: str = "medium"
    start_on_held_first: bool = True


def _normalize_rate(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v) or v < 0.0:
        return None
    return v / 100.0 if v > 1.0 + 1e-9 else v


def _parse_template_config(raw: Mapping[str, Any], default_c: int) -> JellyTemplateConfig:
    src = (
        raw.get("template_config")
        or raw.get("template_cfg")
        or raw.get("config")
        or raw
    )
    filtered: dict[str, Any] = {}
    for name in _CONFIG_FIELD_NAMES:
        if name in src:
            filtered[name] = src[name]
    filtered.setdefault("C", default_c)
    return JellyTemplateConfig(**filtered)


def _extract_weights_from_utf8(utf8_code: str) -> list[int]:
    s = utf8_code.find("“")
    e = utf8_code.find("‘", s + 1)
    if s < 0 or e < 0:
        raise ValueError("Could not locate `“...‘` weight literal in Jelly source")
    return decode_weight_chars(utf8_code[s + 1 : e])


def _load_samples_for_task(
    task_id: str,
    models_dir: Path,
    class_names: list[str],
    class_languages: list[str],
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> list[SampleSpec]:
    showcase_path = models_dir / "showcase_samples.json"
    if showcase_path.exists():
        data = json.loads(showcase_path.read_text(encoding="utf-8"))
        out: list[SampleSpec] = []
        for row in data.get("samples", []):
            cid = int(row["class_id"])
            if cid < 0 or cid >= len(class_names):
                continue
            arr = np.asarray(row["pixels"], dtype=np.uint8)
            if arr.shape != (28, 28):
                continue
            out.append(
                SampleSpec(
                    class_id=cid,
                    label=str(row.get("label") or class_names[cid]),
                    language=str(row.get("language") or class_languages[cid]),
                    pixels=arr,
                    test_index=int(row.get("test_index", -1)),
                )
            )
        if out:
            return out

    # Fallback: pick clean test samples from local .npz cache
    npz_map = {
        "mnist96": "bilingual_digits25.npz",
        "digits25": "bilingual_digits25.npz",
        "chars52": "bilingual_chars52.npz",
    }
    npz_path = cache_dir / npz_map[task_id]
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Neither {showcase_path} nor {npz_path} exists for task {task_id!r}"
        )
    bundle = np.load(npz_path)
    X_test = bundle["X_test"]
    y_test = bundle["y_test"]
    out = []
    for cid in range(len(class_names)):
        idxs = np.where(y_test == cid)[0]
        if idxs.size == 0:
            continue
        idx = int(idxs[0])
        out.append(
            SampleSpec(
                class_id=cid,
                label=class_names[cid],
                language=class_languages[cid],
                pixels=np.asarray(X_test[idx], dtype=np.uint8),
                test_index=idx,
            )
        )
    return out


def _pick_correct_samples_from_cache(
    task_id: str,
    class_names: list[str],
    class_languages: list[str],
    weights_idx: Sequence[int],
    template_cfg: JellyTemplateConfig,
    existing_samples: list[SampleSpec],
    desired_labels: Sequence[str] | None,
    num_samples: int,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> list[SampleSpec]:
    """Select showcased samples guaranteed to be predicted correctly by the model."""
    by_label: dict[str, SampleSpec] = {}
    for s in existing_samples:
        preds, _ = evaluate_python(s.pixels, weights_idx, template_cfg)
        if int(preds[0]) == s.class_id:
            by_label[s.label] = s

    # Determine desired label order
    order: list[str] = []
    if desired_labels:
        order.extend(desired_labels)
    else:
        default_order = DEFAULT_SHOWCASE_LABELS.get(task_id, [])
        order.extend(default_order)

    # Supplement missing desired labels from .npz cache if available
    missing = [lbl for lbl in order if lbl not in by_label]
    if missing:
        npz_map = {
            "mnist96": "bilingual_digits25.npz",
            "digits25": "bilingual_digits25.npz",
            "chars52": "bilingual_chars52.npz",
        }
        npz_path = cache_dir / npz_map.get(task_id, "")
        if npz_path.exists():
            data = np.load(npz_path)
            X_test = data["X_test"]
            y_test = data["y_test"]
            for lbl in missing:
                if lbl not in class_names:
                    continue
                cid = class_names.index(lbl)
                cand_idxs = np.where(y_test == cid)[0][:80]
                if cand_idxs.size == 0:
                    continue
                imgs = np.asarray(X_test[cand_idxs], dtype=np.uint8)
                preds, logits = evaluate_python(imgs, weights_idx, template_cfg)
                ok_mask = preds == cid
                if not np.any(ok_mask):
                    continue
                # Pick a clean, confident, well-inked handwriting sample
                ok_local = np.where(ok_mask)[0]
                best_j = ok_local[0]
                best_score = -1e18
                for j in ok_local:
                    probs = logits_to_probabilities(logits[j])
                    ink = float((imgs[j] > 25).sum())
                    ink_bonus = 1.0 if 60 <= ink <= 220 else 0.7
                    score = float(probs[cid]) * ink_bonus
                    if score > best_score:
                        best_score = score
                        best_j = j
                chosen_idx = int(cand_idxs[best_j])
                by_label[lbl] = SampleSpec(
                    class_id=cid,
                    label=lbl,
                    language=class_languages[cid],
                    pixels=imgs[best_j],
                    test_index=chosen_idx,
                )

    selected: list[SampleSpec] = []
    seen_labels: set[str] = set()
    for lbl in order:
        if lbl in by_label and lbl not in seen_labels:
            selected.append(by_label[lbl])
            seen_labels.add(lbl)
        if len(selected) >= num_samples:
            break

    # If still fewer than num_samples, interleave remaining EN and ZH correct samples
    if len(selected) < num_samples:
        en_rem = [s for s in by_label.values() if s.language == "en" and s.label not in seen_labels]
        zh_rem = [s for s in by_label.values() if s.language == "zh" and s.label not in seen_labels]
        i_en = i_zh = 0
        while len(selected) < num_samples and (i_en < len(en_rem) or i_zh < len(zh_rem)):
            if i_zh < len(zh_rem):
                selected.append(zh_rem[i_zh])
                i_zh += 1
            if len(selected) < num_samples and i_en < len(en_rem):
                selected.append(en_rem[i_en])
                i_en += 1

    if not selected:
        raise RuntimeError(f"No correctly predicted showcase samples found for {task_id}")
    return selected


def load_model_bundle(
    task_id: str,
    tier: str = "highacc",
    repo_root: Path = REPO_ROOT,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    sample_labels: Sequence[str] | None = None,
    num_samples: int = 6,
    headline_prefix: str | None = None,
    subtitle: str | None = None,
) -> ModelBundle:
    """Load a verified compiled Jelly model + real handwritten showcase samples."""
    if task_id == "mnist96":
        class_names = [str(i) for i in range(10)]
        class_langs = ["en"] * 10
        cfg = JellyTemplateConfig(C=10, K=5, div=11, channels="3ch", F=54)
        samples = _load_samples_for_task(
            "mnist96",
            repo_root / "models" / "digits25",
            class_names,
            class_langs,
            cache_dir=cache_dir,
        )
        samples = [s for s in samples if s.class_id < 10]
        picked = _pick_correct_samples_from_cache(
            "mnist96",
            class_names,
            class_langs,
            MNIST96_WEIGHT_INDICES,
            cfg,
            samples,
            sample_labels,
            num_samples,
            cache_dir=cache_dir,
        )
        return ModelBundle(
            task_id="mnist96",
            tier="baseline",
            model_name="MNIST-96",
            jelly_filename="MNIST-96.jelly",
            headline_prefix=headline_prefix or "MNIST",
            subtitle=subtitle or "10 handwritten Arabic digits (0–9) · verified baseline",
            class_names=class_names,
            class_languages=class_langs,
            template_config=cfg,
            weights_idx=list(MNIST96_WEIGHT_INDICES),
            utf8_code=MNIST96_UTF8,
            code_bytes=MNIST96_CODE_BYTES,
            weight_bytes=MNIST96_WEIGHT_BYTES,
            total_bytes=MNIST96_TOTAL_BYTES,
            test_acc=0.9513,
            test_correct=9513,
            test_total=10000,
            test_en_acc=0.9513,
            test_zh_acc=None,
            samples=picked,
        )

    models_dir = repo_root / "models" / task_id
    metrics_path = models_dir / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing model metrics file: {metrics_path}")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    models_map = metrics.get("models", {})
    if tier not in models_map:
        # Flexible fallback if tier name differs slightly
        available = list(models_map.keys())
        raise KeyError(f"Tier {tier!r} not in {metrics_path}; available: {available}")
    entry = models_map[tier]

    class_names = list(metrics["class_names"])
    en_count = int(metrics.get("en_classes", 10 if task_id == "digits25" else 26))
    class_langs = ["en"] * en_count + ["zh"] * (len(class_names) - en_count)

    cfg = _parse_template_config(entry, default_c=len(class_names))
    utf8_code = entry.get("utf8_code")
    if not utf8_code:
        utf8_file = entry.get("utf8_file")
        if utf8_file and (models_dir / utf8_file).exists():
            utf8_code = (models_dir / utf8_file).read_text(encoding="utf-8")
        else:
            raise ValueError(f"Missing utf8_code in {metrics_path} for tier {tier!r}")

    weights_idx = entry.get("weights_idx")
    if weights_idx is None:
        weights_idx = _extract_weights_from_utf8(utf8_code)
    weights_idx = [int(v) for v in weights_idx]

    code_bytes = int(entry.get("code_bytes", len(utf8_code) - len(weights_idx)))
    weight_bytes = int(entry.get("weight_bytes", len(weights_idx)))
    total_bytes = int(entry.get("total_bytes", len(utf8_code)))
    jelly_filename = str(
        entry.get("jelly_file") or entry.get("sbcs_file") or f"{task_id}_{tier}.jelly"
    )

    # Verify exact binary SBCS size on disk when file exists
    sbcs_path = models_dir / jelly_filename
    if sbcs_path.exists():
        disk_bytes = sbcs_path.stat().st_size
        if disk_bytes != total_bytes:
            raise ValueError(
                f"Disk SBCS size mismatch for {sbcs_path}: {disk_bytes} != {total_bytes}"
            )

    test_acc = _normalize_rate(entry.get("test_acc")) or 0.0
    dataset_obj = metrics.get("dataset")
    fallback_total = 0
    if isinstance(dataset_obj, Mapping):
        fallback_total = int(dataset_obj.get("splits", {}).get("test", 0) or 0)
    elif isinstance(metrics.get("splits"), Mapping):
        test_split = metrics["splits"].get("test")
        if isinstance(test_split, Mapping):
            fallback_total = int(test_split.get("total", 0) or 0)
        elif isinstance(test_split, int):
            fallback_total = test_split
    test_total = int(entry.get("test_total") or fallback_total)
    test_correct = int(entry.get("test_correct") or round(test_acc * test_total))
    test_en_acc = _normalize_rate(entry.get("test_en_acc"))
    test_zh_acc = _normalize_rate(entry.get("test_zh_acc"))

    # Construct crisp editorial headlines & subtitles
    if headline_prefix is None:
        if task_id == "digits25":
            headline_prefix = "Bilingual Digits"
        elif task_id == "chars52":
            headline_prefix = "52 EN+ZH Chars"
        else:
            headline_prefix = task_id

    if subtitle is None:
        other_tiers: list[str] = []
        for k in ("compact", "highacc", "nano"):
            if k != tier and k in models_map:
                o = models_map[k]
                oa = (_normalize_rate(o.get("test_acc")) or 0.0) * 100.0
                other_tiers.append(f"{o['total_bytes']}B @ {oa:.1f}%")
        extra = f" · also {' / '.join(other_tiers[:2])}" if other_tiers else ""
        if task_id == "digits25":
            subtitle = f"25 classes (EN 0–9 + ZH 零–亿){extra}"
        elif task_id == "chars52":
            subtitle = f"52 classes (EN A–Z + ZH 中–平){extra}"
        else:
            subtitle = f"{len(class_names)} classes · standalone Jelly SBCS"

    raw_samples = _load_samples_for_task(
        task_id, models_dir, class_names, class_langs, cache_dir=cache_dir
    )
    picked = _pick_correct_samples_from_cache(
        task_id,
        class_names,
        class_langs,
        weights_idx,
        cfg,
        raw_samples,
        sample_labels,
        num_samples,
        cache_dir=cache_dir,
    )

    return ModelBundle(
        task_id=task_id,
        tier=tier,
        model_name=str(entry.get("name", f"{task_id}_{tier}")),
        jelly_filename=jelly_filename,
        headline_prefix=headline_prefix,
        subtitle=subtitle,
        class_names=class_names,
        class_languages=class_langs,
        template_config=cfg,
        weights_idx=weights_idx,
        utf8_code=utf8_code,
        code_bytes=code_bytes,
        weight_bytes=weight_bytes,
        total_bytes=total_bytes,
        test_acc=test_acc,
        test_correct=test_correct,
        test_total=test_total,
        test_en_acc=test_en_acc,
        test_zh_acc=test_zh_acc,
        samples=picked,
    )


def build_default_acts(repo_root: Path = REPO_ROOT) -> list[ActSpec]:
    """Build the default showcase act playlist based on merged models."""
    chars52_ready = (repo_root / "models" / "chars52" / "metrics.json").exists()
    if chars52_ready:
        # Full dual-benchmark showcase (~18.3s @ 60fps: 6 digits25 + 6 chars52)
        chars_metrics = json.loads(
            (repo_root / "models" / "chars52" / "metrics.json").read_text(encoding="utf-8")
        )
        chars_models = chars_metrics.get("models", {})
        chars_tier = (
            "highacc"
            if "highacc" in chars_models
            else ("compact" if "compact" in chars_models else next(iter(chars_models)))
        )
        return [
            ActSpec(
                task_id="digits25",
                tier="highacc",
                sample_labels=["9", "万", "6", "零", "8", "亿"],
                num_samples=6,
            ),
            ActSpec(
                task_id="chars52",
                tier=chars_tier,
                sample_labels=["中", "A", "爱", "Z", "和", "M"],
                num_samples=6,
            ),
        ]

    # Single-benchmark bilingual preview (Compact 250B + HighAcc 443B, ~18.0s, 6 EN+ZH samples each)
    return [
        ActSpec(
            task_id="digits25",
            tier="compact",
            sample_labels=["9", "万", "6", "零", "4", "九"],
            num_samples=6,
        ),
        ActSpec(
            task_id="digits25",
            tier="highacc",
            sample_labels=["8", "亿", "7", "五", "0", "六"],
            num_samples=6,
        ),
    ]


# ---------------------------------------------------------------------------
# Progressive stroke-order reveal engine
# ---------------------------------------------------------------------------

@dataclass
class StrokeSchedule:
    reveal_time: np.ndarray  # float32 (28, 28) in [0, 1], >1 for empty background
    waypoints: np.ndarray    # float32 (M, 2) as (x_col, y_row) in pixel coords
    waypoint_t: np.ndarray   # float32 (M,) in [0, 1]


def compute_stroke_schedule(img_28x28: np.ndarray) -> StrokeSchedule:
    """Compute a smooth, natural handwriting stroke-order reveal schedule.

    Groups foreground ink into 8-connected components ordered top-to-bottom /
    left-to-right (matching standard Latin and Chinese stroke order), then traces
    each component with a directional brush-sweep trajectory so strokes appear
    fluidly rather than pixel-by-pixel zig-zagging.
    """
    img = np.asarray(img_28x28, dtype=np.float32)
    ink_mask = img >= 22.0
    ink_coords = np.argwhere(ink_mask)  # (N, 2) as (r, c)

    if ink_coords.shape[0] == 0:
        return StrokeSchedule(
            reveal_time=np.full((28, 28), 2.0, dtype=np.float32),
            waypoints=np.array([[14.0, 14.0]], dtype=np.float32),
            waypoint_t=np.array([0.0], dtype=np.float32),
        )

    # 8-connected components via BFS
    ink_set = {(int(r), int(c)) for r, c in ink_coords}
    visited_cc: set[tuple[int, int]] = set()
    components: list[list[tuple[int, int]]] = []
    for pt in sorted(ink_set):
        if pt in visited_cc:
            continue
        comp: list[tuple[int, int]] = []
        queue = [pt]
        visited_cc.add(pt)
        while queue:
            r, c = queue.pop(0)
            comp.append((r, c))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nb = (r + dr, c + dc)
                    if nb in ink_set and nb not in visited_cc:
                        visited_cc.add(nb)
                        queue.append(nb)
        components.append(comp)

    # Order components top-to-bottom, then left-to-right (natural CJK & digit stroke order)
    components.sort(
        key=lambda pts: (
            0.72 * min(p[0] for p in pts) + 0.28 * min(p[1] for p in pts),
            sum(p[0] for p in pts) / len(pts),
        )
    )

    # Trace brush waypoints inside each component with momentum and brush-radius sweeping
    waypoints: list[tuple[float, float]] = []
    brush_r = 2.15
    brush_r2 = brush_r * brush_r

    for comp in components:
        remaining = set(comp)
        cur = min(remaining, key=lambda p: 0.68 * p[0] + 0.32 * p[1])
        vel = (0.0, 1.0)  # slight initial left-to-right stroke preference

        while remaining:
            # Compute local weighted centroid of ink near `cur` for clean centerline tracking
            local = [
                p
                for p in remaining
                if (p[0] - cur[0]) ** 2 + (p[1] - cur[1]) ** 2 <= brush_r2
            ]
            if not local:
                local = [cur]
            w_sum = sum(float(img[r, c]) for r, c in local) + 1e-6
            cy = sum(r * float(img[r, c]) for r, c in local) / w_sum
            cx = sum(c * float(img[r, c]) for r, c in local) / w_sum
            waypoints.append((cx, cy))

            for p in local:
                remaining.discard(p)
            if not remaining:
                break

            # Choose next point along continuous stroke direction if nearby, else start new sub-stroke
            best_pt = None
            best_cost = 1e18
            for p in remaining:
                dr = p[0] - cy
                dc = p[1] - cx
                dist = math.hypot(dr, dc)
                if dist <= 4.8:
                    # Reward directional continuity along current pen velocity
                    dot = (dr * vel[0] + dc * vel[1]) / (dist + 1e-6)
                    cost = dist - 0.85 * dot
                    if cost < best_cost:
                        best_cost = cost
                        best_pt = p
            if best_pt is None:
                # Pen lift to top-leftmost remaining sub-stroke in this component
                best_pt = min(remaining, key=lambda p: 0.68 * p[0] + 0.32 * p[1])
                vel = (0.0, 1.0)
            else:
                dr = best_pt[0] - cy
                dc = best_pt[1] - cx
                norm = math.hypot(dr, dc) + 1e-6
                vel = (0.55 * vel[0] + 0.45 * (dr / norm), 0.55 * vel[1] + 0.45 * (dc / norm))
                vnorm = math.hypot(vel[0], vel[1]) + 1e-6
                vel = (vel[0] / vnorm, vel[1] / vnorm)
            cur = best_pt

    wp_arr = np.asarray(waypoints, dtype=np.float32)  # (M, 2) as (x, y)
    m = wp_arr.shape[0]
    if m == 1:
        wp_t = np.array([0.0], dtype=np.float32)
    else:
        # Parameterize by clamped step length so pen lifts don't hog duration
        diffs = np.diff(wp_arr, axis=0)
        dists = np.hypot(diffs[:, 0], diffs[:, 1])
        step_costs = np.minimum(dists, 3.2) + 0.35
        cum = np.concatenate([[0.0], np.cumsum(step_costs)])
        wp_t = (cum / max(float(cum[-1]), 1e-6)).astype(np.float32)

    # Assign every non-zero pixel its exact sweep reveal timestamp based on closest waypoint
    reveal_time = np.full((28, 28), 2.0, dtype=np.float32)
    nz_coords = np.argwhere(img > 0.0)
    if nz_coords.shape[0] > 0:
        py = nz_coords[:, 0].astype(np.float32)[:, None]  # (K, 1)
        px = nz_coords[:, 1].astype(np.float32)[:, None]  # (K, 1)
        d2 = (px - wp_arr[None, :, 0]) ** 2 + (py - wp_arr[None, :, 1]) ** 2
        nearest_idx = np.argmin(d2, axis=1)
        ts = wp_t[nearest_idx]
        # Scale slightly into [0.02, 0.96] so ramp finishes smoothly by progress=1.0
        ts = 0.02 + 0.92 * ts
        reveal_time[nz_coords[:, 0], nz_coords[:, 1]] = ts

    return StrokeSchedule(reveal_time=reveal_time, waypoints=wp_arr, waypoint_t=wp_t)


def render_partial_image(
    img_28x28: np.ndarray,
    schedule: StrokeSchedule,
    progress: float,
) -> tuple[np.ndarray, tuple[float, float] | None]:
    """Return `(partial_uint8_28x28, pen_xy)` at draw progress in `[0.0, 1.0]`."""
    if progress >= 1.0:
        return np.asarray(img_28x28, dtype=np.uint8).copy(), None
    if progress <= 0.0:
        x0, y0 = float(schedule.waypoints[0, 0]), float(schedule.waypoints[0, 1])
        return np.zeros((28, 28), dtype=np.uint8), (x0, y0)

    ramp = 0.065
    alpha = np.clip((progress - schedule.reveal_time + ramp) / ramp, 0.0, 1.0)
    partial = np.rint(img_28x28.astype(np.float32) * alpha).astype(np.uint8)

    # Interpolate pen tip smoothly along waypoints
    idx = int(np.searchsorted(schedule.waypoint_t, progress, side="right")) - 1
    idx = max(0, min(idx, schedule.waypoints.shape[0] - 1))
    if idx + 1 < schedule.waypoints.shape[0]:
        t0 = float(schedule.waypoint_t[idx])
        t1 = float(schedule.waypoint_t[idx + 1])
        frac = (progress - t0) / max(t1 - t0, 1e-6)
        frac = max(0.0, min(1.0, frac))
        px = float(schedule.waypoints[idx, 0] * (1.0 - frac) + schedule.waypoints[idx + 1, 0] * frac)
        py = float(schedule.waypoints[idx, 1] * (1.0 - frac) + schedule.waypoints[idx + 1, 1] * frac)
    else:
        px = float(schedule.waypoints[idx, 0])
        py = float(schedule.waypoints[idx, 1])
    return partial, (px, py)


# ---------------------------------------------------------------------------
# Heatmap & Jelly syntax helpers
# ---------------------------------------------------------------------------

def choose_heatmap_grid(num_features: int) -> tuple[int, int]:
    """Choose a visually balanced `(rows, cols)` grid matching ~4:3 aspect ratio."""
    if num_features <= 0:
        return 1, 1
    target_ratio = 1.32  # cols / rows
    best_exact: tuple[float, int, int] | None = None
    for r in range(1, int(math.sqrt(num_features)) + 1):
        if num_features % r == 0:
            c = num_features // r
            ratio = c / r
            score = abs(math.log(ratio / target_ratio))
            if best_exact is None or score < best_exact[0]:
                best_exact = (score, r, c)
    if best_exact is not None and best_exact[0] <= 0.52:
        return best_exact[1], best_exact[2]

    # Fallback: near-square compact grid with minimal padding
    rows = max(1, int(round(math.sqrt(num_features / target_ratio))))
    cols = int(math.ceil(num_features / rows))
    return rows, cols


def features_to_heatmap_colors(feats: np.ndarray, scale: float) -> np.ndarray:
    """Map feature activations to crisp editorial cobalt-blue / cool-slate RGB colors.

    Positive values -> `#eef2f7` -> `#93c5fd` -> `#3b82f6` -> `#1a4cff`
    Negative values -> `#eef2f7` -> `#94a3b8` -> `#475569` -> `#1e293b`
    """
    norm = np.tanh(np.asarray(feats, dtype=np.float64) / max(scale, 1e-6))
    n = norm.shape[0]
    rgb = np.empty((n, 3), dtype=np.uint8)

    neutral = np.array([234.0, 239.0, 246.0])
    pos_mid = np.array([125.0, 168.0, 252.0])
    pos_hi = np.array([26.0, 76.0, 255.0])
    neg_mid = np.array([148.0, 163.0, 184.0])
    neg_hi = np.array([30.0, 41.0, 59.0])

    pos_mask = norm >= 0.0
    if np.any(pos_mask):
        t = norm[pos_mask][:, None]  # [0, 1]
        c_lo = neutral + (pos_mid - neutral) * np.clip(t * 2.0, 0.0, 1.0)
        c_hi = pos_mid + (pos_hi - pos_mid) * np.clip((t - 0.5) * 2.0, 0.0, 1.0)
        rgb[pos_mask] = np.where(t < 0.5, c_lo, c_hi).astype(np.uint8)

    neg_mask = ~pos_mask
    if np.any(neg_mask):
        t = (-norm[neg_mask])[:, None]  # [0, 1]
        c_lo = neutral + (neg_mid - neutral) * np.clip(t * 2.0, 0.0, 1.0)
        c_hi = neg_mid + (neg_hi - neg_mid) * np.clip((t - 0.5) * 2.0, 0.0, 1.0)
        rgb[neg_mask] = np.where(t < 0.5, c_lo, c_hi).astype(np.uint8)

    return rgb


def classify_jelly_token_colors(utf8_code: str) -> list[tuple[int, int, int]]:
    """Assign syntax-highlighting RGB color to every glyph of a `.jelly` program."""
    start_w = utf8_code.find("“")
    end_w = utf8_code.find("‘", start_w + 1) if start_w >= 0 else -1

    colors: list[tuple[int, int, int]] = []
    for i, ch in enumerate(utf8_code):
        if start_w >= 0 and end_w > start_w:
            if i == start_w or i == end_w:
                colors.append(COLOR_CRIMSON)
                continue
            if start_w < i < end_w:
                colors.append(COLOR_EMERALD)
                continue
        if ch in _JELLY_DELIM_GLYPHS:
            colors.append(COLOR_CRIMSON)
        elif ch in _JELLY_CHAIN_GLYPHS:
            colors.append(COLOR_PURPLE)
        elif ch in _JELLY_BUILTIN_GLYPHS:
            colors.append(COLOR_BUILTIN)
        else:
            colors.append(COLOR_INK)
    return colors


# ---------------------------------------------------------------------------
# Precomputed per-sample authentic inference timeline
# ---------------------------------------------------------------------------

@dataclass
class SampleTimeline:
    sample: SampleSpec
    schedule: StrokeSchedule
    partial_imgs: list[np.ndarray]          # len = n_draw + 1
    pen_positions: list[tuple[float, float] | None]
    features: np.ndarray                    # (n_draw + 1, F)
    feature_scale: float
    probs_smooth: np.ndarray                # (n_draw + 1, C)
    pred_ids: np.ndarray                    # (n_draw + 1,) int64
    final_pred_id: int
    final_confidence: float
    bar_class_ids: list[int]                # fixed <=10 classes shown in bar chart


def precompute_sample_timeline(
    bundle: ModelBundle,
    sample: SampleSpec,
    n_draw_frames: int,
    act_showcase_cids: Sequence[int],
) -> SampleTimeline:
    """Run authentic `jelly_engine` inference on every stroke-reveal frame in one batch."""
    schedule = compute_stroke_schedule(sample.pixels)
    partial_imgs: list[np.ndarray] = []
    pen_positions: list[tuple[float, float] | None] = []

    for f in range(n_draw_frames + 1):
        prog = f / max(n_draw_frames, 1)
        # Mild ease-in-out on stroke speed for organic pen rhythm
        eased_prog = 0.25 * prog + 0.75 * _ease_in_out_cubic(prog)
        if f == n_draw_frames:
            eased_prog = 1.0
        p_img, pen_xy = render_partial_image(sample.pixels, schedule, eased_prog)
        partial_imgs.append(p_img)
        pen_positions.append(pen_xy)

    batch = np.stack(partial_imgs, axis=0)  # (n_draw+1, 28, 28)
    feats = extract_features(batch, bundle.template_config)  # (n_draw+1, F)
    preds, logits = evaluate_python(batch, bundle.weights_idx, bundle.template_config)

    raw_probs = np.stack([logits_to_probabilities(logits[i]) for i in range(batch.shape[0])], axis=0)
    # Gentle exponential smoothing on bars for silky 60fps movement while locking exact end state
    probs_smooth = np.empty_like(raw_probs)
    probs_smooth[0] = raw_probs[0]
    beta = 0.34
    for i in range(1, raw_probs.shape[0]):
        probs_smooth[i] = (1.0 - beta) * probs_smooth[i - 1] + beta * raw_probs[i]
    probs_smooth[-1] = raw_probs[-1]

    final_pred_id = int(preds[-1])
    final_confidence = float(raw_probs[-1, final_pred_id])
    final_feats = feats[-1]
    feature_scale = float(max(np.percentile(np.abs(final_feats), 90), 1e-6))

    # Choose up to 10 rock-steady bar slots for this sample:
    # Always include final_pred_id + every intermediate live argmax + top competitors + showcase chars
    num_classes = len(bundle.class_names)
    if num_classes <= 10:
        bar_cids = list(range(num_classes))
    else:
        chosen: set[int] = {sample.class_id, final_pred_id}
        # Include live argmax classes seen after 15% of drawing
        start_k = max(1, n_draw_frames // 7)
        for k in range(start_k, n_draw_frames + 1):
            chosen.add(int(np.argmax(probs_smooth[k])))
        # Include top-3 final runners-up
        top_final = np.argsort(-raw_probs[-1])[:4]
        for cid in top_final:
            if len(chosen) < 10:
                chosen.add(int(cid))
        # Pad remaining slots cleanly from the act's bilingual showcase classes
        for cid in act_showcase_cids:
            if len(chosen) >= 10:
                break
            chosen.add(int(cid))
        # Ensure up to 10 slots if act had fewer
        for cid in range(num_classes):
            if len(chosen) >= 10:
                break
            chosen.add(cid)
        # If more than 10 (rare if stroke jumped wildly), keep highest peak probability classes
        if len(chosen) > 10:
            peak_score = {
                cid: (10.0 if cid in (sample.class_id, final_pred_id) else float(np.max(probs_smooth[:, cid])))
                for cid in chosen
            }
            chosen = set(sorted(chosen, key=lambda c: -peak_score[c])[:10])
        bar_cids = sorted(chosen)

    return SampleTimeline(
        sample=sample,
        schedule=schedule,
        partial_imgs=partial_imgs,
        pen_positions=pen_positions,
        features=feats,
        feature_scale=feature_scale,
        probs_smooth=probs_smooth,
        pred_ids=preds,
        final_pred_id=final_pred_id,
        final_confidence=final_confidence,
        bar_class_ids=bar_cids,
    )


# ---------------------------------------------------------------------------
# High-speed 1080x1080 editorial act renderer
# ---------------------------------------------------------------------------

class ActRenderer:
    """Fast, crisp, cached-backdrop frame compositor for one model act."""

    def __init__(
        self,
        bundle: ModelBundle,
        fonts: FontBank,
        cfg: RenderConfig,
    ) -> None:
        self.bundle = bundle
        self.fonts = fonts
        self.cfg = cfg
        self.S = cfg.size
        self.sc = cfg.size / 1080.0

        self.frames_per_sample = max(12, int(round(cfg.sample_duration_sec * cfg.fps)))
        self.n_draw_frames = max(6, int(round(self.frames_per_sample * cfg.draw_fraction)))
        self.n_morph_frames = max(4, int(round(self.frames_per_sample * cfg.morph_fraction)))

        # Layout coordinates (designed at 1080x1080 and scaled cleanly by `self.sc`)
        self.margin_x = self._p(54)
        self.inner_w = self.S - 2 * self.margin_x

        self.top_rule_y = self._p(148)
        self.mid_top = self._p(190)
        self.mid_h = self._p(236)
        self.mid_center_y = self.mid_top + self.mid_h // 2
        self.caption_y = self._p(452)

        self.code_rule_y = self._p(494)
        self.code_hdr_y = self._p(514)
        self.code_box_top = self._p(558)
        self.code_box_bot = self._p(944)

        self.bot_rule_y = self._p(956)
        self.bot_center_y = self._p(1014)

        # Middle 3 columns
        self.input_box = (self.margin_x, self.mid_top, self._p(236), self.mid_h)
        self.heat_box = (self.margin_x + self._p(312), self.mid_top, self._p(322), self.mid_h)
        self.pred_box = (
            self.margin_x + self._p(710),
            self.mid_top,
            (self.S - self.margin_x) - (self.margin_x + self._p(710)),
            self.mid_h,
        )

        # Heatmap grid layout geometry (precomputed once for blazing-fast NumPy writes)
        self.num_features = bundle.template_config.effective_feature_dim
        self.hm_rows, self.hm_cols = choose_heatmap_grid(self.num_features)
        self._hm_cell_rects = self._compute_heatmap_rects()

        # Center arrows cleanly between actual rendered input box, heatmap grid bounds, and prediction box
        hm_left = min(r[0] for r in self._hm_cell_rects)
        hm_right = max(r[2] for r in self._hm_cell_rects)
        gap1_mid = (self.input_box[0] + self.input_box[2] + hm_left) * 0.5
        gap2_mid = (hm_right + self.pred_box[0]) * 0.5
        arrow_half = self._p(26)
        self.arrow1_x0 = int(round(gap1_mid - arrow_half))
        self.arrow1_x1 = int(round(gap1_mid + arrow_half))
        self.arrow2_x0 = int(round(gap2_mid - arrow_half))
        self.arrow2_x1 = int(round(gap2_mid + arrow_half))

        # Precompute authentic inference timelines for every showcased sample
        act_cids = [s.class_id for s in bundle.samples]
        self.timelines: list[SampleTimeline] = [
            precompute_sample_timeline(bundle, s, self.n_draw_frames, act_cids)
            for s in bundle.samples
        ]

        # Pre-render static backdrop, giant prediction glyphs, confidence pills, and bottom strip thumbnails
        self.backdrop_rgb = np.asarray(self._build_backdrop(), dtype=np.uint8)
        self.pred_glyph_layers: list[Image.Image] = []
        self.pred_pill_layers: list[Image.Image] = []
        for tl in self.timelines:
            g_layer, p_layer = self._build_prediction_layers(tl)
            self.pred_glyph_layers.append(g_layer)
            self.pred_pill_layers.append(p_layer)
        self.thumb_active: list[np.ndarray] = []
        self.thumb_idle: list[np.ndarray] = []
        self.thumb_size = self._p(46)
        for s in bundle.samples:
            self.thumb_active.append(self._make_thumb(s.pixels, contrast=1.0))
            self.thumb_idle.append(self._make_thumb(s.pixels, contrast=0.38))

        # Bottom strip horizontal placement
        n_samp = len(bundle.samples)
        strip_right = self.S - self.margin_x
        strip_max_w = self._p(556)
        slot_step = min(self._p(64), max(self.thumb_size + self._p(6), strip_max_w // max(n_samp, 1)))
        total_strip_w = (n_samp - 1) * slot_step + self.thumb_size
        strip_x0 = strip_right - total_strip_w
        self.thumb_xs = [strip_x0 + i * slot_step for i in range(n_samp)]
        self.thumb_y = self.bot_center_y - self.thumb_size // 2 - self._p(5)

    def _p(self, v: float) -> int:
        return int(round(v * self.sc))

    def _compute_heatmap_rects(self) -> list[tuple[int, int, int, int]]:
        bx, by, bw, bh = self.heat_box
        pad_x = self._p(4)
        pad_y = self._p(4)
        aw = bw - 2 * pad_x
        ah = bh - 2 * pad_y
        gap = max(2, self._p(5 if self.hm_cols <= 12 else (4 if self.hm_cols <= 16 else 3)))
        cell_w = (aw - gap * (self.hm_cols - 1)) / self.hm_cols
        cell_h = (ah - gap * (self.hm_rows - 1)) / self.hm_rows
        # Keep cells pleasingly near-square while filling the box generously
        cell_w = min(cell_w, cell_h * 1.28)
        cell_h = min(cell_h, cell_w * 1.28)
        grid_w = cell_w * self.hm_cols + gap * (self.hm_cols - 1)
        grid_h = cell_h * self.hm_rows + gap * (self.hm_rows - 1)
        ox = bx + (bw - grid_w) * 0.5
        oy = by + (bh - grid_h) * 0.5
        rects: list[tuple[int, int, int, int]] = []
        for r in range(self.hm_rows):
            for c in range(self.hm_cols):
                x0 = int(round(ox + c * (cell_w + gap)))
                y0 = int(round(oy + r * (cell_h + gap)))
                x1 = int(round(ox + c * (cell_w + gap) + cell_w))
                y1 = int(round(oy + r * (cell_h + gap) + cell_h))
                rects.append((x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)))
        return rects

    def _make_thumb(self, pixels_28: np.ndarray, contrast: float) -> np.ndarray:
        """Convert 28x28 white-on-black image to dark-on-white square RGB thumbnail."""
        # Enhance dark ink slightly so tiny Chinese strokes read crisply at 46px
        f = np.clip(pixels_28.astype(np.float32) / 255.0, 0.0, 1.0)
        ink = np.power(f, 0.85) * contrast
        gray = np.clip(255.0 - ink * 238.0, 14.0, 255.0).astype(np.uint8)
        pil = Image.fromarray(gray, mode="L").resize(
            (self.thumb_size, self.thumb_size), Image.Resampling.BILINEAR
        )
        return np.asarray(pil.convert("RGB"), dtype=np.uint8)

    def _build_backdrop(self) -> Image.Image:
        img = Image.new("RGB", (self.S, self.S), COLOR_BG)
        draw = ImageDraw.Draw(img)

        # 1. Top Header
        # Auto-fit bold headline so it never collides with the right accuracy stat
        right_stat_str = f"{self.bundle.test_acc * 100:.2f}%"
        stat_font = self.fonts.get("sans_bold", self._p(50))
        stat_w = stat_font.getlength(right_stat_str)
        max_hl_w = self.inner_w - stat_w - self._p(34)

        part1 = f"{self.bundle.headline_prefix} in "
        part2 = f"{self.bundle.total_bytes} bytes"
        hl_size = self._p(56)
        while hl_size > self._p(36):
            f_hl = self.fonts.get("sans_bold", hl_size)
            if f_hl.getlength(part1) + f_hl.getlength(part2) <= max_hl_w:
                break
            hl_size -= 2
        f_hl = self.fonts.get("sans_bold", hl_size)
        hl_y = self._p(34)
        draw.text((self.margin_x, hl_y), part1, font=f_hl, fill=COLOR_INK, anchor="la")
        w1 = f_hl.getlength(part1)
        draw.text((self.margin_x + w1, hl_y), part2, font=f_hl, fill=COLOR_BLUE, anchor="la")

        # Subtitle directly below headline (supports mixed Latin + CJK)
        self.fonts.draw_mixed(
            draw,
            (self.margin_x, self._p(103)),
            self.bundle.subtitle,
            size=self._p(21),
            fill=COLOR_MUTED,
            weight="medium",
            anchor="la",
        )

        # Right-aligned accuracy stat
        right_x = self.S - self.margin_x
        draw.text((right_x, self._p(34)), right_stat_str, font=stat_font, fill=COLOR_INK, anchor="ra")
        sub_stat_font = self.fonts.get("sans_regular", self._p(20))
        draw.text(
            (right_x, self._p(96)),
            "test accuracy",
            font=sub_stat_font,
            fill=COLOR_MUTED,
            anchor="ra",
        )

        # Crisp dark editorial divider rule
        draw.line(
            [(self.margin_x, self.top_rule_y), (right_x, self.top_rule_y)],
            fill=COLOR_RULE_DARK,
            width=max(2, self._p(3)),
        )

        # 2. Middle Row Static Elements: Corner Viewfinder Brackets, Arrows, Captions
        bx, by, bw, bh = self.input_box
        arm = self._p(28)
        bw_line = max(2, self._p(3))
        # Top-left
        draw.line([(bx, by + arm), (bx, by), (bx + arm, by)], fill=COLOR_INK, width=bw_line)
        # Top-right
        draw.line([(bx + bw - arm, by), (bx + bw, by), (bx + bw, by + arm)], fill=COLOR_INK, width=bw_line)
        # Bottom-left
        draw.line([(bx, by + bh - arm), (bx, by + bh), (bx + arm, by + bh)], fill=COLOR_INK, width=bw_line)
        # Bottom-right
        draw.line(
            [(bx + bw - arm, by + bh), (bx + bw, by + bh), (bx + bw, by + bh - arm)],
            fill=COLOR_INK,
            width=bw_line,
        )

        # Slender arrows between columns
        for ax0, ax1 in ((self.arrow1_x0, self.arrow1_x1), (self.arrow2_x0, self.arrow2_x1)):
            ay = self.mid_center_y
            draw.line([(ax0, ay), (ax1, ay)], fill=COLOR_MUTED_LIGHT, width=max(2, self._p(2.5)))
            ah = self._p(8)
            draw.line([(ax1 - ah, ay - ah), (ax1, ay), (ax1 - ah, ay + ah)], fill=COLOR_MUTED_LIGHT, width=max(2, self._p(2.5)))

        # Middle column captions
        cap_font = self.fonts.get("sans_medium", self._p(23))
        draw.text(
            (bx + bw * 0.5, self.caption_y),
            "28 × 28 pixels",
            font=cap_font,
            fill=COLOR_INK_SOFT,
            anchor="ma",
        )
        hx, _, hw, _ = self.heat_box
        draw.text(
            (hx + hw * 0.5, self.caption_y),
            f"{self.num_features} features",
            font=cap_font,
            fill=COLOR_INK_SOFT,
            anchor="ma",
        )
        px, _, pw, _ = self.pred_box
        draw.text(
            (px + pw * 0.5, self.caption_y),
            "Prediction",
            font=cap_font,
            fill=COLOR_INK_SOFT,
            anchor="ma",
        )

        # 3. Code & Byte Breakdown Section
        draw.line(
            [(self.margin_x, self.code_rule_y), (right_x, self.code_rule_y)],
            fill=COLOR_RULE_LIGHT,
            width=max(1, self._p(2)),
        )

        # Filename (left) & byte breakdown (right)
        fname_font = self.fonts.get("mono_bold", self._p(24))
        draw.text(
            (self.margin_x, self.code_hdr_y),
            self.bundle.jelly_filename,
            font=fname_font,
            fill=COLOR_INK,
            anchor="la",
        )

        b_font = self.fonts.get("sans_medium", self._p(22))
        b_bold = self.fonts.get("sans_bold", self._p(22))
        seg_code = f"{self.bundle.code_bytes} code bytes"
        seg_plus = "  +  "
        seg_wt = f"{self.bundle.weight_bytes} weight bytes"
        w_wt = b_bold.getlength(seg_wt)
        w_plus = b_font.getlength(seg_plus)
        draw.text((right_x, self.code_hdr_y), seg_wt, font=b_bold, fill=COLOR_EMERALD, anchor="ra")
        draw.text((right_x - w_wt, self.code_hdr_y), seg_plus, font=b_font, fill=COLOR_MUTED_LIGHT, anchor="ra")
        draw.text(
            (right_x - w_wt - w_plus, self.code_hdr_y),
            seg_code,
            font=b_font,
            fill=COLOR_INK_SOFT,
            anchor="ra",
        )

        # Full syntax-highlighted `.jelly` SBCS program in Menlo Bold (256/256 glyph coverage!)
        self._draw_jelly_source(draw)

        # 4. Bottom Strip Static Elements
        draw.line(
            [(self.margin_x, self.bot_rule_y), (right_x, self.bot_rule_y)],
            fill=COLOR_RULE_LIGHT,
            width=max(1, self._p(2)),
        )

        score_num = f"{self.bundle.test_correct:,} / {self.bundle.test_total:,}"
        score_tail = " correct"
        f_score_b = self.fonts.get("sans_bold", self._p(27))
        f_score_r = self.fonts.get("sans_medium", self._p(25))
        score_y = self._p(980)
        draw.text((self.margin_x, score_y), score_num, font=f_score_b, fill=COLOR_BLUE, anchor="la")
        draw.text(
            (self.margin_x + f_score_b.getlength(score_num), score_y + self._p(2)),
            score_tail,
            font=f_score_r,
            fill=COLOR_INK_SOFT,
            anchor="la",
        )

        # EN / ZH accuracy split line under score
        if self.bundle.test_en_acc is not None and self.bundle.test_zh_acc is not None:
            split_txt = (
                f"EN {self.bundle.test_en_acc * 100:.1f}%  ·  "
                f"ZH {self.bundle.test_zh_acc * 100:.1f}%  ·  "
                f"{len(self.bundle.class_names)} classes"
            )
        else:
            split_txt = f"{len(self.bundle.class_names)} classes · bit-exact Jelly SBCS"
        self.fonts.draw_mixed(
            draw,
            (self.margin_x, self._p(1020)),
            split_txt,
            size=self._p(17),
            fill=COLOR_MUTED,
            weight="regular",
            anchor="la",
        )

        return img

    def _draw_jelly_source(self, draw: ImageDraw.ImageDraw) -> None:
        """Render every single glyph of the compiled `.jelly` program cleanly."""
        code = self.bundle.utf8_code
        colors = classify_jelly_token_colors(code)
        n = len(code)
        box_w = self.inner_w
        box_h = self.code_box_bot - self.code_box_top

        # Pick largest clean monospace grid fitting all `n` glyphs with generous breathing room
        best_layout: tuple[int, int, int, float, float] | None = None
        for font_px in range(self._p(42), self._p(13), -1):
            cell_w = font_px * 0.88
            cell_h = font_px * 1.44
            cols = max(1, int(box_w // cell_w))
            rows = int(math.ceil(n / cols))
            if rows * cell_h <= box_h:
                best_layout = (font_px, cols, rows, cell_w, cell_h)
                break
        if best_layout is None:
            font_px = max(10, self._p(13))
            cols = max(1, int(box_w // (font_px * 0.78)))
            rows = int(math.ceil(n / cols))
            cell_w = box_w / cols
            cell_h = box_h / max(rows, 1)
        else:
            font_px, cols, rows, cell_w, cell_h = best_layout
            # Distribute horizontally across full inner width for crisp print justification
            cell_w = box_w / cols

        # Center vertically inside the code box
        total_h = rows * cell_h
        y_start = self.code_box_top + (box_h - total_h) * 0.5
        mono_font = self.fonts.get("mono_bold", font_px)

        for idx, (ch, col) in enumerate(zip(code, colors)):
            r = idx // cols
            c = idx % cols
            cx = self.margin_x + (c + 0.5) * cell_w
            cy = y_start + (r + 0.5) * cell_h
            if ch == " ":
                # Draw subtle pale space-byte dot so byte grid rhythm stays visually continuous
                rad = max(1.5, font_px * 0.08)
                draw.ellipse(
                    (cx - rad, cy - rad, cx + rad, cy + rad),
                    fill=COLOR_EMERALD_BD,
                )
            else:
                draw.text((cx, cy), ch, font=mono_font, fill=col, anchor="mm")

    def _build_prediction_layers(self, tl: SampleTimeline) -> tuple[Image.Image, Image.Image]:
        """Pre-render crisp RGBA giant cobalt predicted glyph & separate vector-checkmark pill."""
        _, _, pw, ph = self.pred_box
        glyph_layer = Image.new("RGBA", (pw, ph), (255, 255, 255, 0))
        g_draw = ImageDraw.Draw(glyph_layer)

        pred_label = self.bundle.class_names[tl.final_pred_id]
        is_cjk = _is_cjk_char(pred_label)
        glyph_size = self._p(158 if is_cjk else 184)
        glyph_font = self.fonts.get("cjk_bold" if is_cjk else "sans_bold", glyph_size)

        # Optical centering using exact rendered glyph bounding box
        bbox = g_draw.textbbox((0, 0), pred_label, font=glyph_font)
        gw = bbox[2] - bbox[0]
        gh = bbox[3] - bbox[1]
        gx = (pw - gw) * 0.5 - bbox[0]
        # Shift slightly above center to leave clean room for the crisp verification pill
        gy = (ph - self._p(34) - gh) * 0.5 - bbox[1] + self._p(2)
        g_draw.text((gx, gy), pred_label, font=glyph_font, fill=(*COLOR_BLUE, 255))

        # Separate confidence pill layer with 100% font-independent vector checkmark (zero tofu!)
        pill_layer = Image.new("RGBA", (pw, ph), (255, 255, 255, 0))
        p_draw = ImageDraw.Draw(pill_layer)
        lang_tag = "ZH" if tl.sample.language == "zh" else "EN"
        pill_txt = f"{lang_tag} · {tl.final_confidence * 100:.0f}%"
        p_font = self.fonts.get("sans_bold", self._p(17))
        tw = p_font.getlength(pill_txt)
        chk_w = self._p(14)
        chk_gap = self._p(7)
        pad_x = self._p(14)
        pill_w = pad_x * 2 + chk_w + chk_gap + tw
        pill_h = self._p(29)
        px0 = (pw - pill_w) * 0.5
        py0 = ph - pill_h - self._p(2)
        p_draw.rounded_rectangle(
            (px0, py0, px0 + pill_w, py0 + pill_h),
            radius=pill_h * 0.5,
            fill=(*COLOR_EMERALD_BG, 248),
            outline=(*COLOR_EMERALD_BD, 255),
            width=max(1, self._p(1.5)),
        )

        # Draw crisp vector checkmark inside pill (supersampled 2-segment polyline)
        cy_mid = py0 + pill_h * 0.5
        ck_x0 = px0 + pad_x
        ck_pts = [
            (ck_x0 + self._p(1.0), cy_mid + self._p(0.5)),
            (ck_x0 + self._p(5.0), cy_mid + self._p(4.5)),
            (ck_x0 + self._p(12.5), cy_mid - self._p(4.5)),
        ]
        p_draw.line(
            ck_pts,
            fill=(*COLOR_EMERALD, 255),
            width=max(2, self._p(2.4)),
            joint="curve",
        )
        p_draw.text(
            (ck_x0 + chk_w + chk_gap, cy_mid),
            pill_txt,
            font=p_font,
            fill=(*COLOR_EMERALD, 255),
            anchor="lm",
        )
        return glyph_layer, pill_layer

    def render_sample_frame(self, sample_idx: int, local_frame: int) -> np.ndarray:
        """Render a single `1080x1080x3` uint8 RGB frame for `(sample_idx, local_frame)`."""
        tl = self.timelines[sample_idx]
        frame = self.backdrop_rgb.copy()

        # Determine phase within the sample cycle
        if local_frame <= self.n_draw_frames:
            draw_idx = local_frame
            draw_prog = local_frame / max(self.n_draw_frames, 1)
            morph_prog = 0.0
        elif local_frame <= self.n_draw_frames + self.n_morph_frames:
            draw_idx = self.n_draw_frames
            draw_prog = 1.0
            morph_prog = (local_frame - self.n_draw_frames) / max(self.n_morph_frames, 1)
        else:
            draw_idx = self.n_draw_frames
            draw_prog = 1.0
            morph_prog = 1.0

        # 1. Paste 28x28 handwritten canvas (crisp nearest-neighbor dark ink on white!)
        bx, by, bw, bh = self.input_box
        pad = self._p(14)
        canvas_side = bw - 2 * pad
        partial_u8 = tl.partial_imgs[draw_idx]
        # Dark ink on pure white matching ke_vgeniy aesthetic
        ink_f = np.clip(partial_u8.astype(np.float32) / 255.0, 0.0, 1.0)
        gray_inv = np.clip(255.0 - np.power(ink_f, 0.90) * 242.0, 12.0, 255.0).astype(np.uint8)
        pil_28 = Image.fromarray(gray_inv, mode="L").resize(
            (canvas_side, canvas_side), Image.Resampling.NEAREST
        )
        canvas_rgb = np.asarray(pil_28.convert("RGB"), dtype=np.uint8)
        cx0, cy0 = bx + pad, by + pad
        frame[cy0 : cy0 + canvas_side, cx0 : cx0 + canvas_side] = canvas_rgb

        # 2. Vectorized fast feature heatmap directly into RGB buffer
        feats = tl.features[draw_idx]
        cell_colors = features_to_heatmap_colors(feats, tl.feature_scale)
        n_feats = cell_colors.shape[0]
        empty_color = np.array([244, 246, 250], dtype=np.uint8)
        for idx, (x0, y0, x1, y1) in enumerate(self._hm_cell_rects):
            frame[y0:y1, x0:x1] = cell_colors[idx] if idx < n_feats else empty_color

        # 3. Paste bottom miniature handwriting strip
        for i in range(len(self.timelines)):
            tx = self.thumb_xs[i]
            ty = self.thumb_y
            thumb = self.thumb_active[i] if i == sample_idx else self.thumb_idle[i]
            frame[ty : ty + self.thumb_size, tx : tx + self.thumb_size] = thumb

        # Switch to Pillow RGBA drawing only for antialiased vector overlays
        pil_frame = Image.fromarray(frame, mode="RGB")
        draw = ImageDraw.Draw(pil_frame, "RGBA")

        # 3b. Active cobalt underline smoothly tracking active sample in bottom strip
        ux0 = self.thumb_xs[sample_idx] + self._p(3)
        ux1 = self.thumb_xs[sample_idx] + self.thumb_size - self._p(3)
        uy = self.thumb_y + self.thumb_size + self._p(8)
        draw.rounded_rectangle(
            (ux0, uy, ux1, uy + self._p(5)),
            radius=self._p(2.5),
            fill=(*COLOR_BLUE, 255),
        )

        # 4. Glowing pen cursor dot + traveling arrow signal dots during stroke reveal
        pen_xy = tl.pen_positions[draw_idx]
        if pen_xy is not None and draw_prog < 1.0:
            # Fade cursor gently in last 10% of drawing
            cur_alpha = int(round(255 * min(1.0, (1.0 - draw_prog) / 0.10)))
            px_s = cx0 + (pen_xy[0] + 0.5) * (canvas_side / 28.0)
            py_s = cy0 + (pen_xy[1] + 0.5) * (canvas_side / 28.0)
            r_halo = self._p(14)
            r_ring = self._p(8.5)
            r_core = self._p(6.0)
            draw.ellipse(
                (px_s - r_halo, py_s - r_halo, px_s + r_halo, py_s + r_halo),
                fill=(*COLOR_BLUE, int(cur_alpha * 0.20)),
            )
            draw.ellipse(
                (px_s - r_ring, py_s - r_ring, px_s + r_ring, py_s + r_ring),
                fill=(255, 255, 255, cur_alpha),
            )
            draw.ellipse(
                (px_s - r_core, py_s - r_core, px_s + r_core, py_s + r_core),
                fill=(*COLOR_BLUE, cur_alpha),
            )

            # Traveling blue signal dots on both pipeline arrows
            pulse_t = (draw_prog * 2.2) % 1.0
            dot_r = self._p(5.5)
            for ax0, ax1 in ((self.arrow1_x0, self.arrow1_x1), (self.arrow2_x0, self.arrow2_x1)):
                dx = ax0 + (ax1 - ax0 - self._p(6)) * pulse_t
                dy = self.mid_center_y
                draw.ellipse(
                    (dx - dot_r, dy - dot_r, dx + dot_r, dy + dot_r),
                    fill=(*COLOR_BLUE, int(cur_alpha * 0.92)),
                )

        # 5. Column 3: Live Probability Bars -> Spring Cross-fade to Giant Cobalt Glyph + Staggered Pill
        px, py, pw, ph = self.pred_box
        bar_alpha = 1.0 - _ease_out_cubic(min(1.0, morph_prog / 0.65))
        if bar_alpha > 0.01:
            self._draw_probability_bars(
                draw,
                tl,
                draw_idx,
                opacity=bar_alpha,
            )

        if morph_prog > 0.01:
            glyph_layer = self.pred_glyph_layers[sample_idx]
            scale_pop = 0.86 + 0.14 * _ease_out_back(morph_prog)
            alpha_pop = _ease_out_cubic(morph_prog)
            if abs(scale_pop - 1.0) > 0.004:
                nw = max(1, int(round(pw * scale_pop)))
                nh = max(1, int(round(ph * scale_pop)))
                scaled = glyph_layer.resize((nw, nh), Image.Resampling.BICUBIC)
            else:
                scaled = glyph_layer
                nw, nh = pw, ph
            if alpha_pop < 0.995:
                arr_g = np.asarray(scaled, dtype=np.uint8).copy()
                arr_g[:, :, 3] = np.rint(arr_g[:, :, 3].astype(np.float32) * alpha_pop).astype(np.uint8)
                scaled = Image.fromarray(arr_g, mode="RGBA")
            ox = px + (pw - nw) // 2
            oy = py + (ph - nh) // 2
            pil_frame.paste(scaled, (ox, oy), scaled)

            # Fade in crisp emerald pill cleanly AFTER bars have vanished (zero overlap!)
            pill_prog = (morph_prog - 0.58) / 0.42
            if pill_prog > 0.01:
                pill_alpha = _ease_out_cubic(min(1.0, pill_prog))
                pill_layer = self.pred_pill_layers[sample_idx]
                if pill_alpha < 0.995:
                    arr_p = np.asarray(pill_layer, dtype=np.uint8).copy()
                    arr_p[:, :, 3] = np.rint(
                        arr_p[:, :, 3].astype(np.float32) * pill_alpha
                    ).astype(np.uint8)
                    pill_img = Image.fromarray(arr_p, mode="RGBA")
                else:
                    pill_img = pill_layer
                slide_dy = int(round((1.0 - pill_alpha) * self._p(6)))
                pil_frame.paste(pill_img, (px, py + slide_dy), pill_img)

        return np.asarray(pil_frame, dtype=np.uint8)

    def _draw_probability_bars(
        self,
        draw: ImageDraw.ImageDraw,
        tl: SampleTimeline,
        draw_idx: int,
        opacity: float,
    ) -> None:
        px, py, pw, ph = self.pred_box
        cids = tl.bar_class_ids
        n_bars = len(cids)
        probs = tl.probs_smooth[draw_idx]
        active_cid = int(np.argmax(probs))

        bar_vals = np.array([float(probs[c]) for c in cids], dtype=np.float64)
        max_v = max(float(np.max(bar_vals)), 0.14)

        label_h = self._p(34)
        top_pad = self._p(18)
        chart_h = ph - label_h - top_pad
        base_y = py + top_pad + chart_h

        gap = self._p(7)
        bar_w = (pw - gap * (n_bars - 1)) / max(n_bars, 1)
        alpha_u8 = int(round(255 * opacity))

        # Subtle baseline rule under bars
        draw.line(
            [(px, base_y), (px + pw, base_y)],
            fill=(*COLOR_RULE_LIGHT, alpha_u8),
            width=max(1, self._p(1.5)),
        )

        for i, cid in enumerate(cids):
            val = float(bar_vals[i])
            # Normalize height gracefully relative to live max so bars stay vivid even early on
            rel_h = math.pow(max(val / max_v, 0.02), 0.78)
            h_px = max(self._p(6), int(round(rel_h * chart_h * 0.94)))
            x0 = px + i * (bar_w + gap)
            x1 = x0 + bar_w
            y0 = base_y - h_px
            is_top = cid == active_cid
            color = COLOR_BLUE if is_top else COLOR_BAR_IDLE
            draw.rounded_rectangle(
                (x0, y0, x1, base_y),
                radius=max(2, self._p(4)),
                fill=(*color, alpha_u8),
            )

            lbl = self.bundle.class_names[cid]
            is_cjk = _is_cjk_char(lbl)
            lbl_size = self._p(17 if is_cjk else 18)
            lbl_font = self.fonts.get(
                ("cjk_bold" if is_top else "cjk_medium")
                if is_cjk
                else ("sans_bold" if is_top else "sans_medium"),
                lbl_size,
            )
            lbl_col = COLOR_BLUE if is_top else COLOR_MUTED
            draw.text(
                ((x0 + x1) * 0.5, base_y + self._p(16)),
                lbl,
                font=lbl_font,
                fill=(*lbl_col, alpha_u8),
                anchor="mm",
            )

    def total_frames(self) -> int:
        return len(self.timelines) * self.frames_per_sample

    def render_act_frame(self, act_frame_idx: int) -> np.ndarray:
        """Render frame `act_frame_idx` in `[0, total_frames())`."""
        s_idx = min(act_frame_idx // self.frames_per_sample, len(self.timelines) - 1)
        local_f = act_frame_idx - s_idx * self.frames_per_sample
        return self.render_sample_frame(s_idx, local_f)


# ---------------------------------------------------------------------------
# Video, GIF, and Poster encoding pipeline
# ---------------------------------------------------------------------------

def _resolve_ffmpeg() -> str:
    ff = shutil.which("ffmpeg")
    if not ff:
        raise FileNotFoundError("ffmpeg executable not found on PATH")
    return ff


def render_promo_video(
    acts: Sequence[ActSpec],
    output_mp4: Path | str,
    config: RenderConfig | None = None,
    repo_root: Path = REPO_ROOT,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    poster_path: Path | str | None = None,
) -> dict[str, Any]:
    """Render a multi-act 60 fps H.264 `.mp4` promotional video."""
    cfg = config or RenderConfig()
    if not acts:
        raise ValueError("At least one ActSpec is required")

    fonts = FontBank()
    bundles: list[ModelBundle] = []
    renderers: list[ActRenderer] = []
    for act in acts:
        b = load_model_bundle(
            task_id=act.task_id,
            tier=act.tier,
            repo_root=repo_root,
            cache_dir=cache_dir,
            sample_labels=act.sample_labels,
            num_samples=act.num_samples,
            headline_prefix=act.headline_prefix,
            subtitle=act.subtitle,
        )
        bundles.append(b)
        renderers.append(ActRenderer(b, fonts, cfg))

    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = _resolve_ffmpeg()

    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{cfg.size}x{cfg.size}",
        "-r",
        str(cfg.fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(cfg.crf),
        "-preset",
        cfg.preset,
        "-movflags",
        "+faststart",
        str(out_path),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    xfade_frames = max(0, int(round(cfg.crossfade_sec * cfg.fps))) if len(renderers) > 1 else 0
    total_written = 0
    poster_saved = False

    try:
        # Optional brief 0.35s crisp thumbnail opener on the first act's first held glyph
        # (ensures frame 0 / social thumbnail shows a bold finished prediction like tweet_video.mp4!)
        if cfg.start_on_held_first:
            opener_frames = max(1, int(round(0.35 * cfg.fps)))
            first_held = renderers[0].render_sample_frame(0, renderers[0].frames_per_sample - 1)
            if poster_path is not None and not poster_saved:
                p_out = Path(poster_path)
                p_out.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(first_held, mode="RGB").save(p_out, optimize=True)
                poster_saved = True
            buf0 = first_held.tobytes()
            for _ in range(opener_frames):
                proc.stdin.write(buf0)
                total_written += 1

        for act_i, rend in enumerate(renderers):
            n_frames = rend.total_frames()
            # Start from sample 1 on act 0 if we already showed sample 0 held? No — drawing sample 0
            # right after its opener or starting from sample 1 gives instant motion!
            # Even better: show sample 0's crisp hold as opener, then animate samples 1..N-1 + 0
            # so frame 0 and final frame loop seamlessly!
            sample_order = (
                list(range(1, len(rend.timelines))) + [0]
                if (act_i == 0 and cfg.start_on_held_first and len(rend.timelines) > 1)
                else list(range(len(rend.timelines)))
            )

            def _get_act_frame(r_obj: ActRenderer, s_order: list[int], idx: int) -> np.ndarray:
                slot = min(idx // r_obj.frames_per_sample, len(s_order) - 1)
                lf = idx - slot * r_obj.frames_per_sample
                return r_obj.render_sample_frame(s_order[slot], lf)

            # Skip leading crossfade frames already blended with previous act
            start_f = xfade_frames if act_i > 0 else 0
            # Reserve trailing frames for crossfade into next act
            end_f = n_frames - xfade_frames if act_i + 1 < len(renderers) else n_frames

            for f in range(start_f, end_f):
                frame = _get_act_frame(rend, sample_order, f)
                proc.stdin.write(frame.tobytes())
                total_written += 1

            # Smooth editorial cross-dissolve into the next act
            if act_i + 1 < len(renderers) and xfade_frames > 0:
                next_rend = renderers[act_i + 1]
                next_order = list(range(len(next_rend.timelines)))
                for k in range(xfade_frames):
                    alpha = _ease_in_out_cubic((k + 1) / (xfade_frames + 1))
                    f_a = _get_act_frame(rend, sample_order, end_f + k)
                    f_b = _get_act_frame(next_rend, next_order, k)
                    blended = np.rint(
                        f_a.astype(np.float32) * (1.0 - alpha) + f_b.astype(np.float32) * alpha
                    ).astype(np.uint8)
                    proc.stdin.write(blended.tobytes())
                    total_written += 1

        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with code {rc}: {stderr}")
    except Exception:
        proc.kill()
        proc.wait()
        raise

    return {
        "output_mp4": str(out_path),
        "file_bytes": out_path.stat().st_size,
        "width": cfg.size,
        "height": cfg.size,
        "fps": cfg.fps,
        "total_frames": total_written,
        "duration_sec": round(total_written / cfg.fps, 3),
        "acts": [
            {
                "task_id": b.task_id,
                "tier": b.tier,
                "model_name": b.model_name,
                "jelly_filename": b.jelly_filename,
                "total_bytes": b.total_bytes,
                "code_bytes": b.code_bytes,
                "weight_bytes": b.weight_bytes,
                "test_acc": round(b.test_acc, 6),
                "samples": [s.label for s in b.samples],
            }
            for b in bundles
        ],
    }


def export_preview_gif(
    source_mp4: Path | str,
    output_gif: Path | str,
    width: int = 500,
    fps: int = 12,
    max_colors: int = 128,
) -> dict[str, Any]:
    """Convert rendered `.mp4` into a crisp, lean (< 2.5 MB) animated README GIF."""
    ffmpeg_bin = _resolve_ffmpeg()
    src = Path(source_mp4)
    dst = Path(output_gif)
    dst.parent.mkdir(parents=True, exist_ok=True)

    vf = (
        f"fps={fps},scale={width}:-1:flags=lanczos,split[s0][s1];"
        f"[s0]palettegen=max_colors={max_colors}:stats_mode=diff[p];"
        f"[s1][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle"
    )
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-vf",
        vf,
        "-loop",
        "0",
        str(dst),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg gif export failed ({res.returncode}): {res.stderr}")
    return {
        "output_gif": str(dst),
        "file_bytes": dst.stat().st_size,
        "width": width,
        "fps": fps,
    }


def export_poster_frame(
    act: ActSpec,
    output_png: Path | str,
    sample_index: int = 0,
    size: int = 1080,
    repo_root: Path = REPO_ROOT,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> Path:
    """Export a single crisp held-prediction still frame as PNG."""
    cfg = RenderConfig(size=size, fps=30)
    fonts = FontBank()
    bundle = load_model_bundle(
        task_id=act.task_id,
        tier=act.tier,
        repo_root=repo_root,
        cache_dir=cache_dir,
        sample_labels=act.sample_labels,
        num_samples=act.num_samples,
        headline_prefix=act.headline_prefix,
        subtitle=act.subtitle,
    )
    rend = ActRenderer(bundle, fonts, cfg)
    idx = max(0, min(sample_index, len(rend.timelines) - 1))
    frame = rend.render_sample_frame(idx, rend.frames_per_sample - 1)
    out = Path(output_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame, mode="RGB").save(out, optimize=True)
    return out


def _parse_acts_arg(acts_arg: str, num_samples: int, repo_root: Path) -> list[ActSpec]:
    if acts_arg.strip().lower() == "auto":
        return build_default_acts(repo_root=repo_root)
    out: list[ActSpec] = []
    for token in acts_arg.split(","):
        tok = token.strip()
        if not tok:
            continue
        if ":" in tok:
            task_id, tier = tok.split(":", 1)
        else:
            task_id, tier = tok, "highacc"
        out.append(ActSpec(task_id=task_id.strip(), tier=tier.strip(), num_samples=num_samples))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render 60 fps H.264 promotional video for Jelly Bilingual Golf"
    )
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "assets" / "jelly_bilingual_promo.mp4"),
        help="Destination H.264 MP4 path",
    )
    parser.add_argument(
        "--acts",
        default="auto",
        help="Comma-separated `<task>:<tier>` list (e.g. `digits25:highacc,chars52:highacc`) or `auto`",
    )
    parser.add_argument("--size", type=int, default=1080, help="Square video resolution (default 1080)")
    parser.add_argument("--fps", type=int, default=60, help="Frames per second (default 60)")
    parser.add_argument(
        "--sample-sec",
        type=float,
        default=1.50,
        help="Duration per showcased handwritten sample in seconds (default 1.50)",
    )
    parser.add_argument(
        "--samples-per-act",
        type=int,
        default=6,
        help="Samples per act when explicit `--acts` are specified (default 6)",
    )
    parser.add_argument("--crf", type=int, default=17, help="H.264 CRF quality (default 17)")
    parser.add_argument("--gif", default=None, help="Optional README preview GIF output path")
    parser.add_argument("--gif-width", type=int, default=500, help="Preview GIF width (default 500)")
    parser.add_argument("--gif-fps", type=int, default=12, help="Preview GIF FPS (default 12)")
    parser.add_argument("--poster", default=None, help="Optional hero PNG poster frame output path")
    parser.add_argument(
        "--cache-dir",
        default=str(DEFAULT_CACHE_DIR),
        help="External bilingual dataset cache directory",
    )
    args = parser.parse_args(argv)

    acts = _parse_acts_arg(args.acts, num_samples=args.samples_per_act, repo_root=REPO_ROOT)
    cfg = RenderConfig(
        size=args.size,
        fps=args.fps,
        sample_duration_sec=args.sample_sec,
        crf=args.crf,
    )
    meta = render_promo_video(
        acts=acts,
        output_mp4=args.output,
        config=cfg,
        repo_root=REPO_ROOT,
        cache_dir=Path(args.cache_dir),
        poster_path=args.poster,
    )
    if args.gif:
        meta["gif"] = export_preview_gif(
            source_mp4=args.output,
            output_gif=args.gif,
            width=args.gif_width,
            fps=args.gif_fps,
        )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
