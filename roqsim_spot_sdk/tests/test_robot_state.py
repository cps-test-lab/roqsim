"""``GetRobotState`` reads the model: the joints, the body's pose in odom and vision, power, e-stop
and the feet, through Boston Dynamics' client and its frame helpers."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest
from harness import HAVE_POLICY, NO_POLICY, RunningWorld, Session, sdk_robot, world

pytest.importorskip("bosdyn.client")
pytestmark = pytest.mark.skipif(not HAVE_POLICY, reason=NO_POLICY)

API_NAMES = [f"{leg}.{j}" for j in ("hx", "hy", "kn") for leg in ("fl", "fr", "hl", "hr")]


@pytest.fixture(scope="module")
def running():
    """A Spot a client powered on and stood up, holding its lease and its e-stop."""
    w = RunningWorld(world())
    session = Session(w)
    session.stand()
    yield w
    session.close()
    w.close()


def _state(robot):
    from bosdyn.client.robot_state import RobotStateClient

    return robot.ensure_client(RobotStateClient.default_service_name).get_robot_state()


def test_joints_are_the_models_under_the_api_names(running):
    robot = sdk_robot(running)
    running.pause()
    try:
        # A paused run's first drain takes the instant again (roqsim.step_start); every read after
        # it, the state's and the model's below, then sees that one instant.
        running.on_physics(lambda _ctx: None)
        st = _state(robot)

        def model(ctx):
            # The joints at the instant of the poses the state sends (One instant per step).
            m, d = ctx.model, ctx.step_start
            return {
                n: float(d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n.replace(".", "_"))]])
                for n in API_NAMES
            }

        expected = running.on_physics(model)
    finally:
        running.resume()
    names = [j.name for j in st.kinematic_state.joint_states]
    assert sorted(names) == sorted(API_NAMES)
    for j in st.kinematic_state.joint_states:
        assert j.position.value == pytest.approx(expected[j.name], abs=1e-9)


def test_the_body_in_odom_and_vision_is_its_pose_since_the_reset(running):
    from bosdyn.client.frame_helpers import (
        get_odom_tform_body,
        get_vision_tform_body,
    )

    robot = sdk_robot(running)
    running.pause()
    try:
        st = _state(robot)
        start = running.server.robot.frames.origin

        def truth(ctx):
            b = running.spot.base_body
            return ctx.data.xpos[b].copy()

        world_pos = running.on_physics(truth)
    finally:
        running.resume()
    snap = st.kinematic_state.transforms_snapshot
    odom = get_odom_tform_body(snap)
    vision = get_vision_tform_body(snap)
    expected = start[1].T @ (world_pos - start[0])
    # A read between steps sees the body where the last step's pose computation left it, at most
    # one physics step (2 ms) behind its state: millimetres at walking pace.
    assert [odom.x, odom.y, odom.z] == pytest.approx(list(expected), abs=5e-3)
    assert [vision.x, vision.y, vision.z] == pytest.approx([odom.x, odom.y, odom.z], abs=1e-12)
    assert 0.3 < odom.z < 0.7  # standing, measured from the ground


def test_power_estop_battery_and_feet(running):
    import time

    robot = sdk_robot(running)
    time.sleep(1.0)  # the spawn drops the feet a few millimetres onto the floor
    st = _state(robot)
    from bosdyn.api import robot_state_pb2 as RS

    assert st.power_state.motor_power_state == RS.PowerState.MOTOR_POWER_STATE_ON
    soft = next(e for e in st.estop_states if e.type == RS.EStopState.TYPE_SOFTWARE)
    assert soft.state == RS.EStopState.STATE_NOT_ESTOPPED  # the session's endpoint released it
    assert st.battery_states[0].charge_percentage.value == 100.0
    assert len(st.foot_state) == 4
    assert sum(f.contact == RS.FootState.CONTACT_MADE for f in st.foot_state) >= 2
    assert not st.HasField("manipulator_state") and not robot.has_arm()


def test_a_powered_off_start_reports_motors_off_and_sitting_low():
    from bosdyn.api import robot_state_pb2 as RS
    from bosdyn.client.frame_helpers import get_odom_tform_body

    w = RunningWorld(world())
    try:
        st = _state(sdk_robot(w))
        assert st.power_state.motor_power_state == RS.PowerState.MOTOR_POWER_STATE_OFF
        soft = next(e for e in st.estop_states if e.type == RS.EStopState.TYPE_SOFTWARE)
        assert soft.state == RS.EStopState.STATE_ESTOPPED  # nobody configured an e-stop
        z = get_odom_tform_body(st.kinematic_state.transforms_snapshot).z
        assert z < 0.25
        assert math.isfinite(np.sum([j.load.value for j in st.kinematic_state.joint_states]))
    finally:
        w.close()
