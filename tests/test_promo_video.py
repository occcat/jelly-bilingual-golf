"""Tests for the 60 fps bilingual Jelly promotional video renderer and release assets."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import jelly
import numpy as np
import pytest

from jelly_engine.compiler import evaluate_python
from promo_video.render_promo import (
    COLOR_CRIMSON,
    COLOR_EMERALD,
    ActSpec,
    FontBank,
    RenderConfig,
    build_default_acts,
    choose_heatmap_grid,
    classify_jelly_token_colors,
    compute_stroke_schedule,
    export_poster_frame,
    export_preview_gif,
    features_to_heatmap_colors,
    load_model_bundle,
    render_partial_image,
    render_promo_video,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_font_bank_full_jelly_and_cjk_glyph_coverage() -> None:
    """Verify zero missing/tofu glyphs across all 256 Jelly codepage chars and 41 CJK chars."""
    fb = FontBank()
    jelly_chars = [ch for ch in jelly.code_page if ch != "\n"]
    missing_jelly = [ch for ch in jelly_chars if not fb.has_glyph("mono_bold", ch)]
    assert missing_jelly == [], f"Missing Jelly glyphs in mono_bold: {missing_jelly}"

    cjk_chars = list(
        "零一二三四五六七八九十百千万亿"
        "中文人大天日月山水火木金土心手口目田力学生国家爱和平"
    )
    missing_cjk = [ch for ch in cjk_chars if not fb.has_glyph("cjk_bold", ch)]
    assert missing_cjk == [], f"Missing CJK glyphs in cjk_bold: {missing_cjk}"


def test_stroke_schedule_and_partial_image_invariants() -> None:
    """Stroke reveal starts blank, grows monotonically, and matches original exactly at p=1.0."""
    img = np.zeros((28, 28), dtype=np.uint8)
    # Draw two disconnected strokes (top horizontal + bottom diagonal)
    img[6:8, 6:22] = 220
    for k in range(12):
        img[12 + k, 18 - k // 2] = 240

    sched = compute_stroke_schedule(img)
    assert sched.reveal_time.shape == (28, 28)
    assert sched.waypoints.ndim == 2 and sched.waypoints.shape[1] == 2
    assert sched.waypoint_t.shape[0] == sched.waypoints.shape[0]

    p0, pen0 = render_partial_image(img, sched, 0.0)
    assert int(p0.sum()) == 0
    assert pen0 is not None

    sums = []
    for prog in (0.15, 0.4, 0.7, 0.95):
        p_mid, pen_mid = render_partial_image(img, sched, prog)
        assert p_mid.dtype == np.uint8 and p_mid.shape == (28, 28)
        assert pen_mid is not None
        assert 0.0 <= pen_mid[0] <= 28.0 and 0.0 <= pen_mid[1] <= 28.0
        sums.append(int(p_mid.sum()))
    assert sums == sorted(sums) and sums[-1] > 0

    p1, pen1 = render_partial_image(img, sched, 1.0)
    assert pen1 is None
    assert np.array_equal(p1, img)

    # Blank image edge case must not crash
    blank = np.zeros((28, 28), dtype=np.uint8)
    sched_blank = compute_stroke_schedule(blank)
    pb, _ = render_partial_image(blank, sched_blank, 0.5)
    assert int(pb.sum()) == 0


def test_heatmap_and_jelly_syntax_color_helpers() -> None:
    """Check heatmap grid aspect heuristics, RGB bounds, and syntax token spans."""
    for f_dim in (54, 100, 108, 196, 275):
        r, c = choose_heatmap_grid(f_dim)
        assert r >= 1 and c >= 1 and r * c >= f_dim

    feats = np.array([-10.0, -1.0, 0.0, 1.0, 10.0], dtype=np.float64)
    colors = features_to_heatmap_colors(feats, scale=3.0)
    assert colors.shape == (5, 3) and colors.dtype == np.uint8
    # Strong positive activation should be predominantly blue (B > R)
    assert int(colors[-1, 2]) > int(colors[-1, 0])

    sample_code = ",Zµ“abc‘*þ25ÆSḋFM’"
    tok_colors = classify_jelly_token_colors(sample_code)
    assert len(tok_colors) == len(sample_code)
    assert tok_colors[sample_code.index("“")] == COLOR_CRIMSON
    assert tok_colors[sample_code.index("‘")] == COLOR_CRIMSON
    for i in range(sample_code.index("“") + 1, sample_code.index("‘")):
        assert tok_colors[i] == COLOR_EMERALD


def test_load_model_bundles_and_authentic_predictions() -> None:
    """All merged benchmarks load cleanly with exact SBCS byte sizes and live jelly_engine parity."""
    acts = build_default_acts(repo_root=REPO_ROOT)
    assert [a.task_id for a in acts] == ["digits25", "chars52"]

    for task_id, tier, expected_bytes in (
        ("mnist96", "baseline", 96),
        ("digits25", "compact", 250),
        ("digits25", "highacc", 443),
        ("chars52", "highacc", 619),
    ):
        bundle = load_model_bundle(task_id=task_id, tier=tier, repo_root=REPO_ROOT, num_samples=4)
        assert bundle.total_bytes == expected_bytes
        assert len(bundle.utf8_code) == expected_bytes
        assert bundle.code_bytes + bundle.weight_bytes == expected_bytes
        assert len(bundle.samples) == 4
        for s in bundle.samples:
            preds, _ = evaluate_python(s.pixels, bundle.weights_idx, bundle.template_config)
            assert int(preds[0]) == s.class_id


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_mini_end_to_end_render_mp4_gif_poster(tmp_path: Path) -> None:
    """Fast low-res end-to-end smoke test rendering dual-act MP4, GIF, and PNG poster."""
    out_mp4 = tmp_path / "mini_promo.mp4"
    out_gif = tmp_path / "mini_promo.gif"
    out_png = tmp_path / "mini_poster.png"

    acts = [
        ActSpec(task_id="digits25", tier="highacc", sample_labels=["9", "万"], num_samples=2),
        ActSpec(task_id="chars52", tier="highacc", sample_labels=["中", "A"], num_samples=2),
    ]
    cfg = RenderConfig(size=360, fps=10, sample_duration_sec=0.4, crossfade_sec=0.2, crf=24)
    meta = render_promo_video(
        acts=acts,
        output_mp4=out_mp4,
        config=cfg,
        repo_root=REPO_ROOT,
        poster_path=out_png,
    )
    assert out_mp4.exists() and out_mp4.stat().st_size > 10_000
    assert out_png.exists() and out_png.stat().st_size > 5_000
    assert meta["width"] == 360 and meta["fps"] == 10
    assert len(meta["acts"]) == 2

    gif_meta = export_preview_gif(out_mp4, out_gif, width=240, fps=6, max_colors=64)
    assert out_gif.exists() and gif_meta["file_bytes"] > 5_000

    # Also test standalone poster exporter
    out_png2 = tmp_path / "standalone_poster.png"
    export_poster_frame(acts[1], out_png2, sample_index=0, size=360, repo_root=REPO_ROOT)
    assert out_png2.exists() and out_png2.stat().st_size > 5_000


def test_committed_release_assets_integrity() -> None:
    """Verify committed showcase MP4 and README GIF meet format, resolution, and size budgets."""
    mp4_path = REPO_ROOT / "assets" / "jelly_bilingual_promo.mp4"
    gif_path = REPO_ROOT / "assets" / "jelly_bilingual_showcase.gif"

    assert mp4_path.exists(), f"Missing release video: {mp4_path}"
    assert gif_path.exists(), f"Missing release preview GIF: {gif_path}"
    assert gif_path.stat().st_size < 2_500_000, (
        f"README preview GIF exceeds 2.5 MB budget: {gif_path.stat().st_size} bytes"
    )
    assert mp4_path.stat().st_size < 5_000_000, (
        f"Release MP4 unexpectedly large: {mp4_path.stat().st_size} bytes"
    )

    ffprobe = shutil.which("ffprobe")
    if ffprobe is not None:
        res = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,pix_fmt,width,height,r_frame_rate,duration",
                "-of",
                "json",
                str(mp4_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        stream = json.loads(res.stdout)["streams"][0]
        assert stream["codec_name"] == "h264"
        assert stream["pix_fmt"] == "yuv420p"
        assert int(stream["width"]) == 1080 and int(stream["height"]) == 1080
        assert stream["r_frame_rate"] == "60/1"
        assert 15.0 <= float(stream["duration"]) <= 22.0
