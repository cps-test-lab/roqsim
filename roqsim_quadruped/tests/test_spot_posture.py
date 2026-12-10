"""``spot_locomotion``'s motor power and posture: a robot that boots sitting, stands, walks for a set
time, sits and powers off, each state read from the model rather than from the command."""

from __future__ import annotations

# `roqsim` selects MuJoCo's GL backend on import, so it comes first.
import roqsim  # noqa: F401, I001
import math  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

from roqsim.config import PluginError, load_config_from_dict  # noqa: E402
from roqsim.engine import Engine  # noqa: E402
from roqsim_quadruped.policy import DEFAULT_POLICY  # noqa: E402

POLICY = os.environ.get("SPOT_POLICY_PATH") or str(DEFAULT_POLICY)
needs_policy = pytest.mark.skipif(
    not Path(POLICY).exists(),
    reason=f"no Spot policy at {POLICY}: python -m roqsim_quadruped.policy.fetch_policy",
)


def _engine(**loco) -> Engine:
    world = {
        "sim": {"timestep": 0.002},
        "components": [
            {
                "spawn_robot": {"model": "spot", "prefix": "r_", "default_plugins": False},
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


def _run(engine: Engine, seconds: float) -> None:
    for _ in range(round(seconds / engine.ctx.dt)):
        engine.step()


def test_start_is_checked():
    with pytest.raises(PluginError, match="'start' is one of standing, powered_off"):
        _engine(start="lying")


@needs_policy
def test_a_powered_off_start_lies_on_the_floor_and_refuses_to_stand():
    engine = _engine(start="powered_off")
    try:
        assert engine.interpenetrations == []
        spot = engine.ctx.blackboard.get("spot:r")
        _run(engine, 1.0)
        posture = spot.posture()
        assert (posture.motors, posture.mode, posture.sitting) == (False, "limp", True)
        assert posture.height < 0.2
        with pytest.raises(RuntimeError, match="motors off"):
            spot.stand()
        with pytest.raises(RuntimeError, match="motors off"):
            spot.sit()
    finally:
        engine.shutdown()


@needs_policy
def test_power_on_stand_walk_for_a_set_time_sit_and_power_off():
    engine = _engine(start="powered_off")
    try:
        spot = engine.ctx.blackboard.get("spot:r")
        _run(engine, 0.5)
        assert spot.motor_power(True).mode == "hold"
        _run(engine, 0.5)
        assert spot.posture().height < 0.2  # holding where it lay

        spot.stand()
        assert spot.posture().mode == "standing"
        _run(engine, 2.5)
        posture = spot.posture()
        assert posture.standing and posture.mode == "walking", posture

        x0, y0 = spot.read_odom()[:2]
        spot.drive(0.5, 0.0, 0.0, until=engine.ctx.sim_time + 3.0)
        _run(engine, 4.5)  # the command ended 1.5 s ago
        x, y = spot.read_odom()[:2]
        assert math.hypot(x - x0, y - y0) == pytest.approx(1.5, rel=0.2)
        assert math.hypot(*spot.read_odom()[3:5]) < 0.15  # stopped at the end time

        spot.sit()
        _run(engine, 2.5)
        posture = spot.posture()
        assert posture.sitting and posture.mode == "sat", posture

        spot.motor_power(False)
        _run(engine, 1.0)
        posture = spot.posture()
        assert not posture.motors and posture.mode == "limp" and posture.sitting
    finally:
        engine.shutdown()


@needs_policy
def test_the_endpoints_drive_the_same_modes():
    engine = _engine(start="powered_off")
    try:
        eps = {e.name: e for e in engine.ctx.interface.all() if e.owner == "r"}
        refused = eps["stand"].write(None)
        engine.step()
        with pytest.raises(RuntimeError, match="motors off"):
            refused.result(1.0)
        on = eps["motor_power"].write(True)
        engine.step()
        assert on.result(1.0).motors
        eps["stand"].write(None)
        _run(engine, 2.5)
        assert eps["posture"].read().standing
    finally:
        engine.shutdown()


@needs_policy
def test_the_default_start_walks_from_the_reset_as_before():
    engine = _engine()
    try:
        spot = engine.ctx.blackboard.get("spot:r")
        posture = spot.posture()
        assert (posture.motors, posture.mode) == (True, "walking")
        _run(engine, 1.0)
        assert spot.posture().standing
    finally:
        engine.shutdown()


@needs_policy
def test_power_off_sitting_from_the_handle_is_the_powered_off_start():
    engine = _engine()
    try:
        spot = engine.ctx.blackboard.get("spot:r")
        spot.power_off_sitting()
        assert spot.read_odom()[:3] == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)
        _run(engine, 1.0)
        posture = spot.posture()
        assert (posture.motors, posture.mode, posture.sitting) == (False, "limp", True)
    finally:
        engine.shutdown()


@needs_policy
def test_the_sit_and_stand_ramps_keep_the_joint_velocity_limits():
    limit = 0.5  # rad/s, well below what an unlimited 1.5 s ramp asks of a joint
    names = ("fl_hx", "fl_hy", "fl_kn", "fr_hx", "fr_hy", "fr_kn")
    names += ("hl_hx", "hl_hy", "hl_kn", "hr_hx", "hr_hy", "hr_kn")
    engine = _engine(joint_velocity_limits=dict.fromkeys(names, limit))
    try:
        spot = engine.ctx.blackboard.get("spot:r")
        actuators = [j.actuator for j in spot.joints]
        largest = 0.0
        for command, done in ((spot.sit, "sat"), (spot.stand, "walking")):
            command()
            for _ in range(round(15.0 / engine.ctx.dt)):
                before = engine.ctx.data.ctrl[actuators].copy()
                engine.step()
                largest = max(largest, float(abs(engine.ctx.data.ctrl[actuators] - before).max()))
                if spot.posture().mode == done:
                    break
            assert spot.posture().mode == done
        assert largest <= limit * engine.ctx.dt + 1e-9
    finally:
        engine.shutdown()


#: Speeds and walking times at which folding mid-stride overturned the robot before a sit stopped it
#: first (seed 1): it ended on its back with ``sitting`` true.
OVERTURNED_MID_STRIDE = [(0.3, 2.5), (0.6, 1.0), (1.2, 1.73), (1.5, 1.37)]


@needs_policy
@pytest.mark.parametrize(("speed", "walked"), OVERTURNED_MID_STRIDE)
def test_a_sit_while_walking_comes_to_rest_first_and_ends_upright(speed, walked):
    engine = _engine()
    try:
        spot = engine.ctx.blackboard.get("spot:r")
        _run(engine, 0.5)
        spot.drive(speed, 0.0, 0.0)
        _run(engine, walked)
        assert spot.sit().mode == "stopping"
        _run(engine, 4.0)
        posture = spot.posture()
        assert posture.mode == "sat" and posture.sitting and posture.height > 0, posture
        assert engine.ctx.data.xmat[spot.base_body][8] > 0.9  # upright
    finally:
        engine.shutdown()


#: Speeds and walking times at which a power cut, a power-on and a stand overturned the robot
#: before a stand from where the legs fell folded them into the sit pose first (seed 1).
OVERTURNED_STANDING_FROM_A_FALL = [(1.0, 1.0), (1.2, 1.0), (1.5, 1.5), (1.5, 2.0)]


@needs_policy
@pytest.mark.parametrize(("speed", "walked"), OVERTURNED_STANDING_FROM_A_FALL)
def test_a_stand_after_a_power_cut_mid_stride_ends_upright(speed, walked):
    engine = _engine()
    try:
        spot = engine.ctx.blackboard.get("spot:r")
        _run(engine, 0.5)
        spot.drive(speed, 0.0, 0.0)
        _run(engine, walked)
        spot.motor_power(False)
        _run(engine, 2.0)
        spot.motor_power(True)
        assert spot.stand().mode == "standing"
        _run(engine, 4.0)
        posture = spot.posture()
        assert posture.mode == "walking" and posture.standing, posture
        assert engine.ctx.data.xmat[spot.base_body][8] > 0.9  # upright
    finally:
        engine.shutdown()


@needs_policy
def test_an_overturned_robot_is_neither_sitting_nor_standing():
    import mujoco

    engine = _engine(start="powered_off")
    try:
        spot = engine.ctx.blackboard.get("spot:r")
        d = engine.ctx.data
        d.qpos[spot.base_qpos + 2] += 0.4
        d.qpos[spot.base_qpos + 3 : spot.base_qpos + 7] = [0.0, 1.0, 0.0, 0.0]  # on its back
        mujoco.mj_forward(engine.ctx.model, d)
        _run(engine, 2.0)
        posture = spot.posture()
        assert d.xmat[spot.base_body][8] < -0.5
        assert not posture.sitting and not posture.standing, posture
    finally:
        engine.shutdown()


@needs_policy
def test_a_velocity_with_an_end_time_outlasts_the_command_watchdog():
    engine = _engine(cmd_vel_timeout=0.125)
    try:
        spot = engine.ctx.blackboard.get("spot:r")
        _run(engine, 0.5)
        x0, y0 = spot.read_odom()[:2]
        spot.drive(0.5, 0.0, 0.0, until=engine.ctx.sim_time + 3.0)
        _run(engine, 4.5)
        x, y = spot.read_odom()[:2]
        assert math.hypot(x - x0, y - y0) == pytest.approx(1.5, rel=0.2)
        spot.drive(0.5, 0.0, 0.0)  # without an end time the watchdog still stops it
        _run(engine, 2.0)
        assert math.hypot(*spot.read_odom()[3:5]) < 0.15
    finally:
        engine.shutdown()
