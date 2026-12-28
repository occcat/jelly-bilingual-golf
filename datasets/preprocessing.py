"""Shared MNIST-protocol image normalization, integrity, and visual preview utilities.

Pure NumPy + Pillow implementation so both local environments and Colab notebooks
can reproduce byte-identical 28x28 uint8 handwritten character images without
extra compiled dependencies.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def compute_sha256(path: str | Path) -> str:
    """Return hex SHA256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def image_hash_set(images: np.ndarray) -> set[bytes]:
    """Return set of SHA256 digests for every (H, W) uint8 image in an array."""
    arr = np.ascontiguousarray(images, dtype=np.uint8)
    return {hashlib.sha256(arr[i].tobytes()).digest() for i in range(len(arr))}


def shift_bilinear(img: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Shift a 2D float32 image by (dy, dx) pixels using bilinear interpolation (0-padded)."""
    h, w = img.shape
    ys = np.arange(h, dtype=np.float32) - dy
    xs = np.arange(w, dtype=np.float32) - dx

    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]

    def sample(yy: np.ndarray, xx: np.ndarray) -> np.ndarray:
        valid_y = (yy >= 0) & (yy < h)
        valid_x = (xx >= 0) & (xx < w)
        yc = np.clip(yy, 0, h - 1)
        xc = np.clip(xx, 0, w - 1)
        out = img[yc[:, None], xc[None, :]]
        mask = valid_y[:, None] & valid_x[None, :]
        return np.where(mask, out, 0.0)

    v00 = sample(y0, x0)
    v01 = sample(y0, x0 + 1)
    v10 = sample(y0 + 1, x0)
    v11 = sample(y0 + 1, x0 + 1)

    shifted = (
        (1.0 - wy) * (1.0 - wx) * v00
        + (1.0 - wy) * wx * v01
        + wy * (1.0 - wx) * v10
        + wy * wx * v11
    )
    return shifted.astype(np.float32)


def normalize_handwritten_image(
    img: Image.Image | np.ndarray,
    *,
    target_size: int = 28,
    inner_box: int = 20,
    invert: bool = False,
    invert_bg: float | None = None,
    denoise_floor: float = 10.0,
    com_target: float = 14.0,
    contrast_percentile: float = 99.0,
    gamma: float = 1.0,
    min_stroke_px: int = 2,
) -> np.ndarray:
    """Normalize a handwritten glyph to MNIST-protocol target_size x target_size uint8.

    Protocol:
    1. Convert to grayscale float32 and optionally invert dark-on-light scans to white-on-black.
    2. Subtract faint JPEG/scanner background floor.
    3. Crop tight foreground bounding box.
    4. Scale preserving aspect ratio so max(h, w) == inner_box (with safety floor min_stroke_px).
    5. Embed in target_size x target_size canvas and center center-of-mass to (com_target, com_target),
       clamped so no stroke clips the canvas boundary.
    6. Normalize foreground peak intensity cleanly into [0, 255] with exact 0 black background.
    """
    if isinstance(img, Image.Image):
        arr = np.asarray(img.convert("L"), dtype=np.float32)
    else:
        arr = np.asarray(img, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr.mean(axis=-1)

    if invert:
        if invert_bg is not None:
            bg = float(invert_bg)
        else:
            # Estimate paper background from border pixels (or 255 for clean GNT crops).
            border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
            bg = float(np.percentile(border, 85)) if border.size else 255.0
            bg = max(bg, 180.0)
        fg = np.clip(bg - arr, 0.0, 255.0)
    else:
        fg = np.clip(arr, 0.0, 255.0)

    peak = float(fg.max())
    if peak <= 1e-3:
        return np.zeros((target_size, target_size), dtype=np.uint8)

    # Remove faint JPEG ringing / scanner background noise.
    floor = min(float(denoise_floor), 0.12 * peak)
    fg = np.clip(fg - floor, 0.0, None)
    peak = float(fg.max())
    if peak <= 1e-3:
        return np.zeros((target_size, target_size), dtype=np.uint8)

    # Scale cropped foreground to full [0, 255] before PIL resizing so quantization loss is minimal.
    fg_scaled = np.clip((fg / peak) * 255.0, 0.0, 255.0)

    # Use a robust bounding-box threshold so isolated faint JPEG specks do not shrink the glyph.
    mask = fg_scaled > 28.0
    if not mask.any():
        mask = fg_scaled > 12.0
    if not mask.any():
        mask = fg_scaled > 0.0
    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    crop = fg_scaled[y0 : y1 + 1, x0 : x1 + 1]

    ch, cw = crop.shape
    scale = inner_box / float(max(ch, cw))
    new_h = max(min(min_stroke_px, inner_box), int(round(ch * scale)))
    new_w = max(min(min_stroke_px, inner_box), int(round(cw * scale)))
    new_h = min(new_h, inner_box)
    new_w = min(new_w, inner_box)

    resample = Image.Resampling.LANCZOS if scale < 1.0 else Image.Resampling.BICUBIC
    crop_pil = Image.fromarray(np.rint(crop).astype(np.uint8), mode="L")
    resized = np.asarray(crop_pil.resize((new_w, new_h), resample=resample), dtype=np.float32)

    # Place initially centered by bounding box.
    canvas = np.zeros((target_size, target_size), dtype=np.float32)
    top = (target_size - new_h) // 2
    left = (target_size - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized

    # Center of mass shift (matching MNIST's ~14.0 mean COM), clamped to keep 1px margin.
    total_mass = float(canvas.sum())
    if total_mass > 1e-3:
        grid_y, grid_x = np.mgrid[0:target_size, 0:target_size]
        cy = float((canvas * grid_y).sum() / total_mass)
        cx = float((canvas * grid_x).sum() / total_mass)
        dy = com_target - cy
        dx = com_target - cx

        # Clamp shift so the non-zero glyph never hits the border (preserve >= 1px margin).
        margin = 1.0
        min_dy = margin - top
        max_dy = (target_size - 1.0 - margin) - (top + new_h - 1)
        min_dx = margin - left
        max_dx = (target_size - 1.0 - margin) - (left + new_w - 1)
        if min_dy <= max_dy:
            dy = float(np.clip(dy, min_dy, max_dy))
        else:
            dy = 0.0
        if min_dx <= max_dx:
            dx = float(np.clip(dx, min_dx, max_dx))
        else:
            dx = 0.0

        canvas = shift_bilinear(canvas, dy, dx)

    # Final contrast stretch to match MNIST dynamic range [0, 255] with crisp white strokes.
    nz = canvas[canvas > 8.0]
    if nz.size == 0:
        nz = canvas[canvas > 0.0]
    if nz.size == 0:
        return np.zeros((target_size, target_size), dtype=np.uint8)

    ref = float(np.percentile(nz, contrast_percentile))
    ref = max(ref, float(canvas.max()) * 0.55, 1.0)
    norm = np.clip(canvas / ref, 0.0, 1.0)
    if gamma != 1.0:
        norm = np.power(norm, gamma)
    out = np.rint(norm * 255.0).astype(np.uint8)
    out[out < 8] = 0
    return out


def _load_cjk_font(size: int = 20) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def save_contact_sheet(
    images: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    out_path: str | Path,
    *,
    samples_per_class: int = 12,
    tile_scale: int = 2,
    seed: int = 42,
    title: str = "Dataset Preview",
    split_counts: dict[int, tuple[int, int, int]] | None = None,
) -> Path:
    """Render a clean labeled contact sheet PNG (one row per class, N handwritten tiles)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    num_classes = len(class_names)
    img_h, img_w = images.shape[1], images.shape[2]
    tile_h = img_h * tile_scale
    tile_w = img_w * tile_scale
    pad = 4
    label_col_w = 220
    header_h = 44

    width = label_col_w + samples_per_class * (tile_w + pad) + pad
    height = header_h + num_classes * (tile_h + pad) + pad

    sheet = Image.new("RGB", (width, height), color=(20, 22, 26))
    draw = ImageDraw.Draw(sheet)
    font_title = _load_cjk_font(size=19)
    font_label = _load_cjk_font(size=18)

    draw.text((12, 12), title, fill=(235, 240, 248), font=font_title)

    for c in range(num_classes):
        row_y = header_h + c * (tile_h + pad)
        idxs = np.where(labels == c)[0]
        if len(idxs) > samples_per_class:
            chosen = rng.choice(idxs, size=samples_per_class, replace=False)
        else:
            chosen = idxs

        cname = class_names[c]
        if split_counts and c in split_counts:
            ntr, nva, nte = split_counts[c]
            txt = f"{c:02d}: {cname}  ({ntr}/{nva}/{nte})"
        else:
            txt = f"{c:02d}: {cname}  (n={len(idxs)})"

        # Subtle alternating row tint behind label
        bg_row = (30, 34, 40) if c % 2 == 0 else (24, 27, 32)
        draw.rectangle([0, row_y, width, row_y + tile_h], fill=bg_row)
        draw.text((10, row_y + (tile_h - 20) // 2), txt, fill=(220, 230, 240), font=font_label)

        for j, idx in enumerate(chosen):
            x = label_col_w + pad + j * (tile_w + pad)
            tile_arr = images[idx]
            tile_im = Image.fromarray(tile_arr, mode="L").resize(
                (tile_w, tile_h), resample=Image.Resampling.NEAREST
            )
            sheet.paste(tile_im.convert("RGB"), (x, row_y))
            draw.rectangle([x, row_y, x + tile_w - 1, row_y + tile_h - 1], outline=(55, 62, 72))

    sheet.save(out_path, format="PNG", optimize=True)
    return out_path
