"""Roqsim loading overlay drawn *inside* the MuJoCo viewer window (not a separate window).

The passive viewer exposes ``set_images``/``set_texts``/``clear_*`` on its handle; we centre the
splash art (logo + toolkit text) on a full-viewport image and lay a "Loading…" line under it, then
clear both once the scene's first frame is up. The runner opens the window on an empty placeholder
first, so this covers the whole world compile, not just the first-frame mesh/texture upload. While
the world loads, :class:`LoadingStatus` puts what the load is doing on that line.

Cosmetic and dependency-soft: it needs ``numpy`` (always present with MuJoCo) and ``Pillow`` for the
image. Missing Pillow, or with the asset absent, every function is a silent no-op -- a loading
overlay is not an artifact, so best-effort is the right altitude (same stance as
:mod:`roqsim.window_branding`).
"""

from __future__ import annotations

import functools
import logging
import os
import time
from importlib import resources

log = logging.getLogger(__name__)

#: Splash art with the logo + "robotics simulation toolkit" text baked in.
_SPLASH = ("assets", "splash.jpg")
#: Status line drawn under the baked subtitle. Passed through :func:`show_loading_overlay`, so a
#: caller can swap it for progress messages ("Compiling world…", etc.) without touching the art.
_LOADING_TEXT = "Loading…"
#: Vertical placement (fraction of viewport height) of the status line's top edge, and its colour.
_TEXT_Y_FRAC = 0.82
_TEXT_RGB = (159, 178, 194)  # muted slate, matches the baked subtitle


def _splash_path() -> str | None:
    res = resources.files(__package__).joinpath(*_SPLASH)
    try:
        path = os.fspath(res)
    except TypeError:
        return None  # zipped install: no real file to open
    return path if os.path.exists(path) else None


def _draw_status_text(image, text: str) -> None:
    """Draw ``text`` centred horizontally in the lower region (below the baked subtitle)."""
    if not text:
        return
    from PIL import ImageDraw, ImageFont

    width, height = image.size
    try:
        font = ImageFont.load_default(size=max(14, round(height * 0.033)))
    except TypeError:  # Pillow < 10.1: size-less bitmap default
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=font)
    draw.text(
        ((width - (x1 - x0)) // 2 - x0, round(height * _TEXT_Y_FRAC) - y0),
        text,
        fill=_TEXT_RGB,
        font=font,
    )


def _overlay_image(width: int, height: int, text: str = _LOADING_TEXT):
    """Full-viewport RGB array (H, W, 3) uint8 -- splash scaled to *cover* the viewport (no bars),
    with ``text`` drawn in the lower region -- or ``None`` if unavailable. The art's own navy fills
    any cropped edge, so it reads full-bleed."""
    if width <= 0 or height <= 0:
        return None
    path = _splash_path()
    if path is None:
        log.debug("loading overlay skipped: splash asset not found")
        return None
    try:
        import numpy as np
        from PIL import Image  # noqa: F401 -- no Pillow, no overlay
    except ImportError as err:
        log.debug("loading overlay skipped: %s", err)
        return None

    covered = _covered(path, width, height).copy()
    _draw_status_text(covered, text)
    return np.asarray(covered, dtype=np.uint8)


@functools.lru_cache(maxsize=2)
def _covered(path: str, width: int, height: int):
    """The splash scaled to cover a ``width x height`` viewport: kept, as every status line is drawn
    on it again."""
    from PIL import Image

    splash = Image.open(path).convert("RGB")
    # Cover (CSS background-size: cover): scale so the image fills both axes, centre-crop the excess.
    scale = max(width / splash.width, height / splash.height)
    scaled = splash.resize(
        (max(1, round(splash.width * scale)), max(1, round(splash.height * scale))), Image.LANCZOS
    )
    left = (scaled.width - width) // 2
    top = (scaled.height - height) // 2
    return scaled.crop((left, top, left + width, top + height))


def show_loading_overlay(viewer, text: str = _LOADING_TEXT) -> bool:
    """Draw the full-bleed splash with ``text`` in its lower region. Returns whether it was shown.

    ``text`` is easy to swap (e.g. a progress message); pass ``""`` for the splash alone.
    Best-effort: any failure (no Pillow, no asset, a zero-sized viewport, an overlay API the
    installed MuJoCo lacks) is swallowed and reported as ``False``.
    """
    try:
        import mujoco

        rect = viewer.viewport
        image = _overlay_image(rect.width, rect.height, text)
        if image is None:
            return False
        viewer.set_images((mujoco.MjrRect(0, 0, rect.width, rect.height), image))
        viewer.sync()
        return True
    except Exception as err:  # noqa: BLE001 — a cosmetic overlay never breaks the run
        log.debug("loading overlay skipped: %s", err)
        return False


def clear_loading_overlay(viewer) -> None:
    """Remove the splash overlay. Safe to call even if nothing was shown."""
    try:
        viewer.clear_images()
    except Exception as err:  # noqa: BLE001
        log.debug("clearing loading overlay failed: %s", err)


class LoadingStatus:
    """What a world's loading is doing, on the loading window's splash: a callable for
    :attr:`roqsim.context.SimContext.progress`. Each line replaces the one before. A line without a
    count is always drawn, so the splash names the step a long one is in; of a count's steps, the
    last is always drawn and the others at most every *interval* seconds, so a count of many quick
    steps is not slowed by its own status line."""

    def __init__(self, viewer, interval: float = 0.1) -> None:
        self.viewer = viewer
        self.interval = interval
        self._shown = -float("inf")

    def __call__(self, text: str, done: int | None = None, total: int | None = None) -> None:
        now = time.monotonic()
        if done is not None:
            if done != total and now - self._shown < self.interval:
                return
            text = f"{text} {done}/{total}"
        self._shown = now
        show_loading_overlay(self.viewer, f"{_LOADING_TEXT} {text}" if text else _LOADING_TEXT)
