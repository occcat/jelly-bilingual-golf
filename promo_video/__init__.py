"""Promotional 60 fps video renderer for Jelly Bilingual Golf classifiers."""

from __future__ import annotations

from typing import Any

__all__ = [
    "ActSpec",
    "FontBank",
    "ModelBundle",
    "RenderConfig",
    "SampleSpec",
    "build_default_acts",
    "compute_stroke_schedule",
    "export_poster_frame",
    "export_preview_gif",
    "load_model_bundle",
    "render_partial_image",
    "render_promo_video",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from promo_video import render_promo

        return getattr(render_promo, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
