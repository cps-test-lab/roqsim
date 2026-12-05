"""A drive's odometry and joint states describe the state each step started from.

After ``mj_step``, ``data.qpos``/``qvel`` are the step's end while the body poses -- the ground truth,
the scan, a camera's frame -- are its start (architecture §2, "One instant per step"). The drives read
``ctx.step_start``, so their joint states are the start state and their odometry, the sum of each
step's start velocity times ``dt``, is the start pose: for a holonomic base, whose odometry
integrates the base's own twist, exactly the ground truth of the same stamp.
"""

from __future__ import annotations

# `roqsim` selects MuJoCo's GL backend on import, so it comes first (see test_wheels_roll.py).
import roqsim  # noqa: F401, I001

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from roqsim.config import load_config  # noqa: E402
from roqsim.engine import Engine  # noqa: E402
from roqsim.world import resolve_world_yaml_ref  # noqa: E402

#: A shipped world per drive, each with its own ``test_cmd`` driving the base.
WORLDS = {
    "diff_drive": "roqsim_mobile:turtlebot3_demo",
    "ackermann_drive": "roqsim_mobile:piracer_demo",
    "omni_drive": "roqsim_mobile:ridgeback_demo",
}


def _engine(ref: str) -> Engine:
    engine = Engine(load_config(resolve_world_yaml_ref(ref)))
    engine.ctx.seed = 3
    return engine


def _endpoint(ctx, name: str):
    (ep,) = [e for e in ctx.interface.all() if e.direction == "out" and e.name == name]
    return ep


@pytest.mark.parametrize("ref", WORLDS.values(), ids=list(WORLDS))
def test_joint_states_are_the_joints_as_the_step_started(ref):
    with _engine(ref) as engine:
        engine.reset()
        ctx = engine.ctx
        m = ctx.model
        prefix = ctx.entities.get("robot").meta.get("prefix", "")
        joint_states = _endpoint(ctx, "joint_states")
        moved = False
        for _ in range(200):
            engine.step()
            js = joint_states.read()
            for name, pos, vel in zip(js.names, js.positions, js.velocities, strict=True):
                joint = m.joint(prefix + name)
                start_q = ctx.step_start.qpos[joint.qposadr[0]]
                assert pos == start_q
                assert vel == ctx.step_start.qvel[joint.dofadr[0]]
                moved |= bool(ctx.data.qpos[joint.qposadr[0]] != start_q)
        assert moved, "the step's end differs from its start, so the test tells them apart"


def test_a_holonomic_bases_odometry_is_the_ground_truth_of_its_stamp():
    """omni_drive integrates the base's own twist: summed from each step's start velocity, it is
    the base's pose as the step started -- the pose the body has in data after mj_step -- and not
    the step's end, a step's travel away."""
    with _engine(WORLDS["omni_drive"]) as engine:
        engine.reset()
        ctx = engine.ctx
        m, d = ctx.model, ctx.data
        handle = ctx.blackboard.get("robot:robot")
        base = m.body(ctx.entities.get("robot").body).id
        qadr = m.jnt_qposadr[m.body_jntadr[base]]  # the base's free joint
        origin = d.xpos[base].copy()
        odom = _endpoint(ctx, "odom")
        handle.drive(0.3, 0.0, 0.0)  # straight ahead from a spawn yaw of 0: odom is world, shifted
        for _ in range(200):
            engine.step()
            o = np.asarray(odom.read().position[:2])
            to_start = np.linalg.norm(o - (d.xpos[base][:2] - origin[:2]))
            to_end = np.linalg.norm(o - (d.qpos[qadr : qadr + 2] - origin[:2]))
            # What is left of the start is the integration through the odometry's own yaw, a
            # small fraction of the step's travel that separates the start from the end.
            assert to_start < 0.1 * to_end
        assert np.linalg.norm(d.xpos[base][:2] - origin[:2]) > 0.05, "it drove"
