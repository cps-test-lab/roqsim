"""A depth camera draws only the passes its subscribed streams need.

The colour pass is most of a software-rendered camera's cost (its shadow map), so a consumer of
depth alone must not pay for it; nor a consumer of colour alone for the depth pass. What is drawn
is the frame the camera would have drawn with every stream subscribed, byte for byte.
"""

from __future__ import annotations

import mujoco
import pytest

from roqsim.config import load_config_from_dict
from roqsim.context import SimContext
from roqsim.engine import Engine
from roqsim.plugin import Plugin

OAKD = "roqsim_sensors.plugins.oakd_camera:OakDCameraPlugin"
D435 = "roqsim_sensors.plugins.realsense_d435:RealsenseD435Plugin"


class _Scene(Plugin):
    """A lit box seen by a colour camera ``cam`` and, beside it, a depth camera ``cam_depth``."""

    def build(self, spec: mujoco.MjSpec, ctx: SimContext) -> None:
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1], rgba=[0.3, 0.3, 0.3, 1]
        )
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[2, 0, 0.5],
            size=[0.3, 0.3, 0.3],
            rgba=[0.8, 0.1, 0.1, 1],
        )
        body = spec.worldbody.add_body(name="head", pos=[0, 0, 0.5])
        for name, y in (("cam", 0.0), ("cam_depth", 0.015)):
            body.add_camera(
                name=name, pos=[0, y, 0], xyaxes=[0, 1, 0, 0, 0, 1], fovy=45, resolution=[64, 48]
            )


def _run(plugin: str, subscribed: set[str] | None, *, steps: int = 1, **config):
    """Step a world with one camera whose transport reports *subscribed* (``None``: no transport).

    Returns ``{endpoint name: payload bytes or None}`` after the last step, and the camera."""
    cfg = load_config_from_dict(
        {
            "sim": {},
            "components": [
                {f"{__name__}:_Scene": {}},
                {plugin: {"camera": "cam", "rate_hz": 10, **config}, "name": "camera"},
            ],
        }
    )
    engine = Engine(cfg)
    engine.ctx.seed = 1
    engine.setup()
    eps = {e.name: e for e in engine.ctx.interface.all() if e.producer == "camera"}
    if subscribed is not None:
        for name, ep in eps.items():
            ep.has_subscribers = lambda name=name: name in subscribed
    engine.reset()
    for _ in range(steps):
        engine.step()
    out = {}
    for name in ("image", "depth"):
        payload = eps[name].read()
        out[name] = None if payload is None else payload.data.tobytes()
    camera = next(p for p in engine.plugins if p.address == "camera")
    drawn = {k: {i for i in ("rgb", "depth") if f.drawn(i)} for k, f in camera._frames.items()}
    engine.shutdown()
    return out, drawn


@pytest.mark.parametrize("plugin", [OAKD])
def test_depth_through_the_colour_camera_alone_draws_no_colour(plugin):
    full, _ = _run(plugin, None, depth_camera="cam")
    alone, drawn = _run(plugin, {"depth"}, depth_camera="cam")
    assert drawn == {"color": {"depth"}}
    assert alone["image"] is None
    assert alone["depth"] == full["depth"] is not None


@pytest.mark.parametrize("plugin", [OAKD])
def test_colour_alone_draws_no_depth(plugin):
    full, _ = _run(plugin, None, depth_camera="cam")
    alone, drawn = _run(plugin, {"image"}, depth_camera="cam")
    assert drawn == {"color": {"rgb"}}
    assert alone["depth"] is None
    assert alone["image"] == full["image"] is not None


def test_every_stream_subscribed_draws_both():
    _, drawn = _run(OAKD, {"image", "depth"}, depth_camera="cam")
    assert drawn == {"color": {"rgb", "depth"}}


def test_a_depth_camera_of_its_own_keeps_colour_and_drops_only_depth():
    """The colour view's frame stamps the tick, so a device with its own depth camera keeps
    drawing colour; its depth view is what a colour-only consumer saves."""
    full, _ = _run(D435, None, depth_camera="cam_depth", depth=True)
    depth_alone, drawn = _run(D435, {"depth"}, depth_camera="cam_depth", depth=True)
    assert drawn == {"color": {"rgb"}, "depth": {"depth"}}
    assert depth_alone["depth"] == full["depth"] is not None
    colour_alone, drawn = _run(D435, {"image"}, depth_camera="cam_depth", depth=True)
    assert drawn == {"color": {"rgb"}}
    assert colour_alone["depth"] is None
    assert colour_alone["image"] == full["image"] is not None


def test_a_point_cloud_without_its_depth_drawn_is_nothing_not_a_crash():
    """Colour alone skips the depth view, so a cloud made of depth has nothing to reproject."""
    out, drawn = _run(D435, {"image"}, depth_camera="cam_depth", points=True)
    assert drawn == {"color": {"rgb"}}
    assert out["image"] is not None and out["depth"] is None
    _, drawn = _run(D435, {"points"}, depth_camera="cam_depth", points=True)
    assert drawn == {"color": {"rgb"}, "depth": {"depth"}}
