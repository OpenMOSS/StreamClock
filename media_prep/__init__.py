"""Media preparation utilities for StreamClock (deterministic stimulus rendering & frame extraction)."""
from .stimulus_renderer import (
    BOX_FRAC,
    CORNERS,
    MARGIN_FRAC,
    PALETTE,
    PALETTE_BGR,
    QUARTER,
    corner_box,
    generate_passive_background,
    render_from_recipe_jsonl,
    render_multi,
    visible_frames,
)

__all__ = [
    "BOX_FRAC",
    "MARGIN_FRAC",
    "QUARTER",
    "CORNERS",
    "PALETTE",
    "PALETTE_BGR",
    "corner_box",
    "visible_frames",
    "generate_passive_background",
    "render_multi",
    "render_from_recipe_jsonl",
]
