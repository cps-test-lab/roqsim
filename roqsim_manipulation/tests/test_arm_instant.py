"""An arm's joint state, controller state and driver status describe the state the step started from.

After ``mj_step``, ``data.qpos``/``qvel`` are the step's end, while the tool's pose, the wrench and
every frame are its start (architecture §2, "One instant per step"). The arm's outputs read
``ctx.step_start``; a controller seeding a command from the state about to be stepped passes
``ctx.data`` to ``read_state``.
"""

from __future__ import annotations

import numpy as np

from roqsim.config import load_config
from roqsim.engine import Engine
from roqsim.world import resolve_world_yaml_ref

#: A shipped arm whose controller drives it to a ``test_target`` from the first step, with a FANUC
#: driver interface on it.
WORLD = "roqsim_manipulation_assets:m20id25_demo"


def _engine() -> Engine:
    engine = Engine(load_config(resolve_world_yaml_ref(WORLD)))
    engine.ctx.seed = 5
    return engine


def _endpoint(ctx, name: str):
    (ep,) = [e for e in ctx.interface.all() if e.direction == "out" and e.name == name]
    return ep


def test_joint_and_controller_state_are_the_joints_as_the_step_started():
    with _engine() as engine:
        engine.reset()
        ctx = engine.ctx
        m, d, start = ctx.model, ctx.data, ctx.step_start
        prefix = ctx.entities.get("m20id25").meta.get("prefix", "")
        joint_states = _endpoint(ctx, "joint_states")
        controller_state = _endpoint(ctx, "controller_state")
        moving = 0
        for _ in range(300):
            engine.step()
            js = joint_states.read()
            cs = controller_state.read()
            for name, pos, vel in zip(js.names, js.positions, js.velocities, strict=True):
                joint = m.joint(prefix + name)
                assert pos == start.qpos[joint.qposadr[0]]
                assert vel == start.qvel[joint.dofadr[0]]
            for name, pos, vel in zip(
                cs.joint_names, cs.feedback.positions, cs.feedback.velocities, strict=True
            ):
                joint = m.joint(prefix + name)
                assert pos == start.qpos[joint.qposadr[0]]
                assert vel == start.qvel[joint.dofadr[0]]
                moving += bool(d.qpos[joint.qposadr[0]] != start.qpos[joint.qposadr[0]])
        assert moving, "the arm moved, so the step's end differs from its start"


def test_the_fanuc_in_motion_flag_is_the_start_states():
    with _engine() as engine:
        engine.reset()
        ctx = engine.ctx
        status = _endpoint(ctx, "fanuc_gpio_controller.robot_status_ext")
        fanuc = next(p for p in engine.plugins if hasattr(p, "_robot_status_ext"))
        flips = 0
        was = None
        for _ in range(2000):
            engine.step()
            moving = bool(np.abs(ctx.step_start.qvel[fanuc._dofs]).max() > 1e-3)
            assert status.read()["in_motion"] is moving
            flips += was is not None and was != moving
            was = moving
        assert flips, "the arm came to rest within the run, so the flag changed"
