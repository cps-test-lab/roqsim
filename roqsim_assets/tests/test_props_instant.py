"""The door, the push button and the conveyor: their outputs describe the state the step started
from, and no post_step writes the state.

After ``mj_step``, ``data.qpos``/``qvel`` are the step's end; the poses, the contacts and every frame
are its start (architecture §2, "One instant per step"). A ``post_step`` reads data; a state change
belongs before the step that integrates it.
"""

from __future__ import annotations

import mujoco
import pytest

from roqsim.config import load_config_from_dict
from roqsim.engine import Engine


def _engine(components):
    engine = Engine(load_config_from_dict({"sim": {}, "components": components}))
    engine.ctx.seed = 1
    engine.setup()
    engine.reset()
    return engine


def _qadr(engine, joint):
    m = engine.ctx.model
    return int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, joint)])


def test_a_doors_openness_is_the_hinge_as_the_step_started():
    engine = _engine([{"door": {"max_angle": 90, "home": {"openness": 0.0}}, "name": "door"}])
    try:
        ctx = engine.ctx
        door = next(p for p in engine.plugins if p.name == "door")
        (state,) = [e for e in ctx.interface.all() if e.name == "openness_state"]
        hinge = _qadr(engine, "hinge")
        ctx.blackboard.require("machine:door").start("open")
        moved = False
        for _ in range(500):
            engine.step()
            assert state.read() == pytest.approx(ctx.step_start.qpos[hinge] / door._span, abs=0)
            moved |= bool(ctx.data.qpos[hinge] != ctx.step_start.qpos[hinge])
        assert moved, "the leaf swung, so the step's end differs from its start"
    finally:
        engine.shutdown()


def test_a_buttons_travel_is_the_one_the_step_started_from():
    engine = _engine(
        [{"push_button": {"pose": {"position": {"x": 0.0, "y": 0.0, "z": 1.0}}}, "name": "b"}]
    )
    try:
        ctx = engine.ctx
        button = next(p for p in engine.plugins if p.name == "b")
        travel = _qadr(engine, "b/stroke")
        body = ctx.model.body("b/button").id
        moved = False
        for _ in range(300):
            ctx.data.xfrc_applied[body] = [-20.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # into its face
            engine.step()
            assert button.travel_now == ctx.step_start.qpos[travel]
            moved |= bool(ctx.data.qpos[travel] != ctx.step_start.qpos[travel])
        assert moved, "the button travelled, so the step's end differs from its start"
    finally:
        engine.shutdown()


def test_the_conveyor_wraps_its_belt_before_the_step_and_writes_nothing_after_it():
    engine = _engine([{"conveyor": {}, "name": "conveyor"}])
    try:
        ctx = engine.ctx
        conveyor = next(p for p in engine.plugins if p.name == "conveyor")
        belt = conveyor._belt_qadr
        ctx.data.qpos[belt] = 2.0 * conveyor.belt_wrap  # past the wrap
        before = ctx.data.qpos.copy()
        conveyor.post_step(ctx)
        assert (ctx.data.qpos == before).all(), "a post_step only reads data"
        conveyor.pre_step(ctx)
        assert abs(ctx.data.qpos[belt]) <= conveyor.belt_wrap
    finally:
        engine.shutdown()
