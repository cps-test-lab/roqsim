"""``spot_locomotion``'s odometry starts at the spawn pose, and a stale command stops the robot.

The promises every velocity-commanded plugin keeps (docs/plugins.rst, "A velocity command"), checked
on a Spot spawned away from the origin and turned, so a world-frame odometry cannot pass.
"""

from __future__ import annotations

# `roqsim` selects MuJoCo's GL backend on import, so it comes first.
import roqsim  # noqa: F401, I001
import math  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from roqsim.config import load_config_from_dict  # noqa: E402
from roqsim.engine import Engine  # noqa: E402
from roqsim_quadruped.policy import DEFAULT_POLICY  # noqa: E402

POLICY = os.environ.get("SPOT_POLICY_PATH") or str(DEFAULT_POLICY)
pytestmark = pytest.mark.skipif(
    not Path(POLICY).exists(),
    reason=f"no Spot policy at {POLICY}: python -m roqsim_quadruped.policy.fetch_policy",
)

X0, Y0, YAW0 = 1.5, -1.0, 2.0


def _engine(timestep=0.002, **loco):
    world = {
        "sim": {"timestep": timestep},
        "components": [
            {
                "spawn_robot": {
                    "model": "spot",
                    "prefix": "r_",
                    "pose": {"position": {"x": X0, "y": Y0}, "orientation": {"yaw": YAW0}},
                    "default_plugins": False,
                },
                "name": "r",
                "components": [{"spot_locomotion": loco}],
            }
        ],
    }
    engine = Engine(load_config_from_dict(world, base_dir=Path(".")))
    engine.ctx.seed = 1
    engine.setup()
    engine.reset()
    return engine


def _run(engine, seconds):
    for _ in range(int(seconds / engine.ctx.dt)):
        engine.step()


def _speed(handle):
    return math.hypot(*handle.read_odom()[3:5])


def test_odometry_starts_at_zero_at_the_spawn_pose_and_reads_forward_as_x():
    engine = _engine()
    try:
        handle = engine.ctx.blackboard.get("robot:r")
        assert handle.read_odom()[:3] == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)
        start = engine.ctx.data.body("r_base_link").xpos.copy()
        handle.drive(0.5, 0.0, 0.0)
        _run(engine, 3.0)
        x, y, yaw = handle.read_odom()[:3]
        moved = engine.ctx.data.body("r_base_link").xpos - start
        c, s = math.cos(YAW0), math.sin(YAW0)
        # The true displacement, turned into the spawn heading, is what odometry reports.
        assert (x, y) == pytest.approx((c * moved[0] + s * moved[1], -s * moved[0] + c * moved[1]))
        assert x > 0.5 and abs(y) < 0.5 * x, (x, y, yaw)
    finally:
        engine.shutdown()


@pytest.mark.parametrize(("timeout", "moving"), [(0.5, False), (0.0, True)])
def test_a_stale_command_stops_the_robot_only_with_the_timeout_on(timeout, moving):
    engine = _engine(cmd_vel_timeout=timeout)
    try:
        handle = engine.ctx.blackboard.get("robot:r")
        handle.drive(0.5, 0.0, 0.0)  # once, then silence
        _run(engine, 4.0)
        assert (_speed(handle) > 0.3) is moving, _speed(handle)
    finally:
        engine.shutdown()


def test_reset_clears_the_command_and_the_odometry():
    engine = _engine()
    try:
        handle = engine.ctx.blackboard.get("robot:r")
        handle.drive(0.5, 0.0, 0.0)
        _run(engine, 2.0)
        assert _speed(handle) > 0.3
        engine.reset()
        assert handle.read_odom()[:3] == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)
        _run(engine, 3.0)
        assert _speed(handle) < 0.15
        assert np.hypot(*handle.read_odom()[:2]) < 0.3
    finally:
        engine.shutdown()


def test_a_timestep_the_policy_was_not_trained_at_is_refused():
    # The decimation counts physics steps: at twice the step the policy would act at half its rate.
    with pytest.raises(RuntimeError, match="trained at"):
        _engine(timestep=0.004)


def _locomotion(engine):
    return next(p for p in engine.plugins if p.address.endswith("spot_locomotion"))


def _tilt(quat):
    """Roll and pitch of a (w, x, y, z) orientation, in radians."""
    w, x, y, z = (float(v) for v in quat)
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    return roll, pitch


@pytest.mark.parametrize("mode", ["planar", "full"])
def test_odom_states_the_body_tilt_only_with_odom_orientation_full(mode):
    engine = _engine(odom_orientation=mode)
    try:
        engine.ctx.blackboard.get("robot:r").drive(0.8, 0.0, 0.4)
        plugin = _locomotion(engine)
        base = engine.ctx.data.body("r_base_link")
        largest = 0.0
        for _ in range(20):
            _run(engine, 0.1)
            odom = plugin.odom()
            true_tilt = _tilt(base.xquat)
            largest = max(largest, *(abs(a) for a in true_tilt))
            if mode == "full":
                assert _tilt(odom.orientation) == pytest.approx(true_tilt, abs=1e-6)
                # The body-frame twist, turned into the world, is the free joint's velocity at the
                # instant of the step's poses (ctx.step_start), not data's after mj_step.
                dof = plugin._base_dadr
                v_world = base.xmat.reshape(3, 3) @ np.asarray(odom.linear)
                start = engine.ctx.step_start.qvel[dof : dof + 3]
                assert tuple(v_world) == pytest.approx(tuple(start))
            else:
                assert _tilt(odom.orientation) == pytest.approx((0.0, 0.0), abs=1e-9)
                assert odom.linear[2] == 0.0 and tuple(odom.angular[:2]) == (0.0, 0.0)
        # Walking tilts the body, so reading level is a real difference, not a coincidence.
        assert largest > math.radians(0.5), math.degrees(largest)
    finally:
        engine.shutdown()


def test_an_unknown_odom_orientation_is_refused():
    with pytest.raises(Exception, match="odom_orientation"):
        _engine(odom_orientation="tilted")
