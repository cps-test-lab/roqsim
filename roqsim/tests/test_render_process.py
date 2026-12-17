# Copyright (C) 2026 Frederik Pasch
# SPDX-License-Identifier: Apache-2.0
"""Renderer instances in processes of their own (``sim.render.process``), and ``workers: auto``.

A frame drawn in a child process is the frame MuJoCo's renderer draws in roqsim's process from the
same state, pixel for pixel; a tick in ``sync`` mode waits for every instance; a child that dies
fails the next tick naming its renderer; and ``auto`` says how many instances it chose and why.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import signal

import mujoco
import numpy as np
import pytest

from roqsim import render_process
from roqsim.config import load_config_from_dict
from roqsim.engine import Engine
from roqsim.plugin import Plugin
from roqsim.render_api import RenderError
from roqsim.render_process import ProcessRenderer, auto_workers, state_layout
from roqsim.rendering import RUNTIME_MODEL_FIELDS

GL = pytest.mark.skipif(
    os.environ.get("MUJOCO_GL", "egl") not in ("egl", "osmesa"), reason="needs an offscreen GL"
)


class Scene(Plugin):
    """A lit floor, four boxes, one of them moving, and four cameras looking at them."""

    def build(self, spec, ctx):
        spec.visual.quality.offsamples = 0  # MSAA is not bit-reproducible on every GPU
        spec.worldbody.add_light(pos=[0, 0, 3], castshadow=True)
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1])
        for i in range(3):
            spec.worldbody.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.1] * 3,
                pos=[0.5 * i, 0, 0.1],
                rgba=[0.2 * i, 0.5, 0.8, 1],
            )
        body = spec.worldbody.add_body(name="mover", pos=[0, 0.6, 0.3])
        body.add_freejoint()
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.1], rgba=[1, 0, 0, 1])
        for i in range(4):
            spec.worldbody.add_camera(
                name=f"c{i}",
                pos=[2.0 * np.cos(i), 2.0 * np.sin(i), 1.0],
                mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
                targetbody="mover",
            )

    def configure(self, ctx):
        self.views = [
            ctx.render.view(
                f"cam{i}",
                camera=f"c{i}",
                width=64,
                height=48,
                images=("rgb", "depth"),
                wants=lambda: ("rgb", "depth"),
            )
            for i in range(4)
        ]


def _engine(**render) -> Engine:
    cfg = load_config_from_dict(
        {"sim": {"render": render}, "components": [{f"{__name__}:Scene": {}}]}
    )
    engine = Engine(cfg)
    engine.ctx.seed = 1
    engine.setup()
    engine.reset()
    return engine


def _frames(engine: Engine, steps: int = 30) -> dict:
    """Each camera's colour and depth after *steps* steps, with every tick's frames waited for."""
    try:
        for _ in range(steps):
            engine.step()
        plugin = next(p for p in engine.plugins if isinstance(p, Scene))
        return {
            v.id: (v.frame.sim_time, v.frame.rgb.copy(), v.frame.depth.copy()) for v in plugin.views
        }
    finally:
        engine.shutdown()


@GL
def test_a_frame_drawn_in_a_process_is_the_frame_drawn_here():
    here = _frames(_engine(mode="sync", workers=1, process=False))
    there = _frames(_engine(mode="sync", workers=2, process=True))
    assert here.keys() == there.keys()
    for key in here:
        assert here[key][0] == there[key][0], key  # sync: the same tick's frame
        np.testing.assert_array_equal(here[key][1], there[key][1], err_msg=key)
        np.testing.assert_array_equal(here[key][2], there[key][2], err_msg=key)


@GL
def test_sync_waits_for_every_instance_and_deals_the_cameras_to_them():
    engine = _engine(mode="sync", workers=2, process=True)
    try:
        engine.step()
        service = engine.ctx.render
        assert service.process and service.workers == 2
        assert {v.shard for v in service.views} == {0, 1}
        renderers = [w.renderer for w in service._workers.values()]
        assert len(renderers) == 2 and all(isinstance(r, ProcessRenderer) for r in renderers)
        plugin = next(p for p in engine.plugins if isinstance(p, Scene))
        # Drawn before the tick returned: the frame is of this very step.
        assert all(
            v.frame is not None and v.frame.sim_time == engine.ctx.sim_time for v in plugin.views
        )
    finally:
        engine.shutdown()


@GL
def test_a_child_that_dies_fails_the_next_tick_naming_its_renderer():
    engine = _engine(mode="sync", workers=2, process=True)
    try:
        engine.step()
        renderer = next(iter(engine.ctx.render._workers.values())).renderer
        os.kill(renderer._process.pid, signal.SIGKILL)
        renderer._process.join(10)
        with pytest.raises(RenderError, match="mujoco"):
            for _ in range(5):
                engine.step()
    finally:
        engine.shutdown()


def test_auto_is_one_instance_where_it_would_share_a_process(caplog):
    caplog.set_level(logging.INFO, logger="roqsim")
    engine = _engine(mode="sync")
    try:
        engine.ctx.render._settle()
        assert (engine.ctx.render.workers, engine.ctx.render.process) in ((1, False), (4, True))
    finally:
        engine.shutdown()
    assert "render service:" in caplog.text


def test_auto_takes_the_least_of_groups_cores_and_memory_and_says_so(monkeypatch):
    gb = 1 << 30
    assert auto_workers(6, gb, cores=20, memory=64 * gb, gpu_memory=6 * gb) == (
        3,
        "the least of camera groups 6, cores 18, host memory 32, GPU memory 3",
    )
    monkeypatch.setattr(render_process, "_available_memory", lambda: None)
    monkeypatch.setattr(render_process, "_free_gpu_memory", lambda: None)
    n, why = auto_workers(6, gb, cores=4)
    assert n == 2
    assert "not known, so not bounding" in why
    assert auto_workers(1, gb, cores=20, memory=64 * gb, gpu_memory=6 * gb)[0] == 1
    # Memory too small for even one more instance still draws with one.
    assert auto_workers(6, 64 * gb, cores=20, memory=gb, gpu_memory=gb)[0] == 1


def test_the_shared_state_holds_every_fixed_array_and_the_runtime_model_values():
    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><geom size='1'/></worldbody></mujoco>"
    )
    fields, size = state_layout(model, RUNTIME_MODEL_FIELDS)
    names = {f.name for f in fields}
    assert {"xpos", "xquat", "xmat", "geom_xpos", "geom_xmat"} <= names
    assert {f"model/{n}" for n in RUNTIME_MODEL_FIELDS if getattr(model, n).size} <= names
    assert not any(n.startswith("efc_") for n in names)
    assert all(f.offset % 64 == 0 for f in fields) and size >= max(
        f.offset + f.nbytes for f in fields
    )


def test_process_true_refuses_a_camera_with_decorations():
    engine = _engine(mode="sync", workers=2, process=True)
    try:
        view = engine.ctx.render.views[0]
        view.spec = dataclasses.replace(view.spec, decorated=True)
        with pytest.raises(RenderError, match="decorations"):
            engine.ctx.render._settle()
    finally:
        engine.shutdown()
