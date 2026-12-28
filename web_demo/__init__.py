"""Interactive Bilingual (EN + 中文) Jelly Classifier Web Showcase package."""

from __future__ import annotations

from typing import Any

__all__ = [
    "DEFAULT_CACHE_DIR",
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "ModelRegistry",
    "create_server",
    "logits_to_probabilities",
]


def __getattr__(name: str) -> Any:
    """Lazy-load server symbols so `python -m web_demo.server` emits zero runpy warnings."""
    if name in __all__:
        from web_demo import server

        return getattr(server, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

