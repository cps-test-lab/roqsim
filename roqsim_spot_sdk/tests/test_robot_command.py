"""Robot commands through Boston Dynamics' client: stand, walk for a set time, stop, sit and power
off safely -- and every refused request as the SDK raises it."""

from __future__ import annotations

import math
import time

import pytest
from harness import HAVE_POLICY, NO_POLICY, RunningWorld, Session, sdk_robot, world

pytest.importorskip("bosdyn.client")
pytestmark = pytest.mark.skipif(not HAVE_POLICY, reason=NO_POLICY)


@pytest.fixture(scope="module")
def session():
    running = RunningWorld(world())
    s = Session(running)
    yield s
    s.close()
    running.close()


def _end_in(session, seconds: float) -> float:
    """The local end time whose robot time is ``seconds`` from the robot's now.

    The test runs beside a full test suite, where the world may step slower than realtime and the
    client's skew estimate then lags the robot's clock; naming the end in robot time keeps what is
    tested -- the server holds a velocity for exactly its duration in simulated seconds -- apart
    from how well a loaded machine keeps pace.
    """
    skew = session.robot.time_sync.get_robot_clock_skew().ToNanoseconds()
    robot_now = session.running.server.robot.clock.now_ns()
    return (robot_now + seconds * 1e9 - skew) / 1e9


def _wait_sim(session, seconds: float) -> None:
    """Wait until the robot's clock has advanced by ``seconds`` (simulated)."""
    clock = session.running.server.robot.clock
    end = clock.seconds() + seconds
    deadline = time.monotonic() + 20 * seconds + 5
    while clock.seconds() < end and time.monotonic() < deadline:
        time.sleep(0.02)


def _odom(session):
    from bosdyn.client.frame_helpers import get_odom_tform_body
    from bosdyn.client.robot_state import RobotStateClient

    state = session.robot.ensure_client(RobotStateClient.default_service_name).get_robot_state()
    return get_odom_tform_body(state.kinematic_state.transforms_snapshot)


def test_stand_walk_for_a_set_time_stop_and_sit(session):
    from bosdyn.client.robot_command import RobotCommandBuilder, blocking_sit, blocking_stand

    blocking_stand(session.command, timeout_sec=10)
    assert _odom(session).z > 0.4
    start = _odom(session)
    vx, seconds = 0.5, 3.0
    session.command.robot_command(
        RobotCommandBuilder.synchro_velocity_command(v_x=vx, v_y=0.0, v_rot=0.0),
        end_time_secs=_end_in(session, seconds),
    )
    _wait_sim(session, seconds + 1.5)
    end = _odom(session)
    walked = math.hypot(end.x - start.x, end.y - start.y)
    assert walked == pytest.approx(vx * seconds, rel=0.2), walked
    blocking_sit(session.command, timeout_sec=10)
    assert _odom(session).z < 0.25
    blocking_stand(session.command, timeout_sec=10)


def test_a_velocity_feedback_times_out_at_its_end(session):
    from bosdyn.api import basic_command_pb2
    from bosdyn.client.robot_command import RobotCommandBuilder, blocking_stand

    blocking_stand(session.command, timeout_sec=10)
    cid = session.command.robot_command(
        RobotCommandBuilder.synchro_velocity_command(0.2, 0.0, 0.0),
        end_time_secs=_end_in(session, 0.5),
    )
    fb = session.command.robot_command_feedback(cid)
    status = fb.feedback.synchronized_feedback.mobility_command_feedback.status
    assert status == basic_command_pb2.RobotCommandFeedbackStatus.STATUS_PROCESSING
    _wait_sim(session, 1.0)
    fb = session.command.robot_command_feedback(cid)
    status = fb.feedback.synchronized_feedback.mobility_command_feedback.status
    assert status == basic_command_pb2.RobotCommandFeedbackStatus.STATUS_COMMAND_TIMED_OUT
    newer = session.command.robot_command(RobotCommandBuilder.stop_command())
    assert newer > cid


def _params(**kw):
    from bosdyn.client.robot_command import RobotCommandBuilder

    return RobotCommandBuilder.mobility_params(**kw)


def _refusals():
    from bosdyn.api import arm_command_pb2, robot_command_pb2, synchronized_command_pb2
    from bosdyn.api.spot import robot_command_pb2 as spot_command_pb2
    from bosdyn import geometry
    from bosdyn.client.robot_command import (
        RobotCommandBuilder as B,
        UnknownFrameError,
        UnsupportedError,
    )

    arm = robot_command_pb2.RobotCommand(
        synchronized_command=synchronized_command_pb2.SynchronizedCommand.Request(
            arm_command=arm_command_pb2.ArmCommand.Request(
                arm_stop_command=arm_command_pb2.ArmStopCommand.Request()
            )
        )
    )
    return [
        ("arm", arm, UnsupportedError, None),
        ("trajectory", B.synchro_se2_trajectory_point_command(1.0, 0.0, 0.0, "odom"), UnsupportedError, 5.0),
        ("selfright", B.selfright_command(), UnsupportedError, None),
        ("freeze", B.freeze_command(), UnsupportedError, None),
        ("body height", B.synchro_stand_command(body_height=0.1), UnsupportedError, None),
        (
            "body pitch",
            B.synchro_stand_command(footprint_R_body=geometry.EulerZXY(pitch=0.2)),
            UnsupportedError,
            None,
        ),
        (
            "crawl",
            B.synchro_velocity_command(0.1, 0, 0, locomotion_hint=spot_command_pb2.HINT_CRAWL),
            UnsupportedError,
            1.0,
        ),
        (
            "stairs",
            B.synchro_velocity_command(0.1, 0, 0, params=_params(stairs_mode=spot_command_pb2.MobilityParams.STAIRS_MODE_ON)),
            UnsupportedError,
            1.0,
        ),
        ("frame", B.synchro_velocity_command(0.1, 0, 0, frame_name="hand"), UnknownFrameError, 1.0),
    ]


@pytest.mark.parametrize("case", range(9))
def test_what_the_simulation_cannot_do_is_refused_as_unsupported(session, case):
    label, command, error, seconds = _refusals()[case]
    with pytest.raises(error):
        session.command.robot_command(
            command, end_time_secs=None if seconds is None else time.time() + seconds
        )


def test_a_velocity_needs_an_end_time_and_one_not_yet_past(session):
    from bosdyn.client.exceptions import InvalidRequestError
    from bosdyn.client.robot_command import ExpiredError, RobotCommandBuilder

    cmd = RobotCommandBuilder.synchro_velocity_command(0.1, 0.0, 0.0)
    with pytest.raises(InvalidRequestError):
        session.command.robot_command(cmd)
    with pytest.raises(ExpiredError):
        session.command.robot_command(cmd, end_time_secs=_end_in(session, -1.0))


def test_an_end_time_in_an_unknown_clock_is_refused():
    from bosdyn.api import robot_command_pb2
    from bosdyn.client.robot_command import NoTimeSyncError, RobotCommandBuilder

    running = RunningWorld(world())
    try:
        s = Session(running)
        try:
            cmd = RobotCommandBuilder.synchro_velocity_command(0.1, 0.0, 0.0)
            cmd.synchronized_command.mobility_command.se2_velocity_request.end_time.FromSeconds(
                int(time.time()) + 10
            )
            stub = s.command._stub
            request = robot_command_pb2.RobotCommandRequest(
                command=cmd, clock_identifier="never-synced", lease=s.robot.lease_wallet.get_lease().lease_proto
            )
            from bosdyn.client.robot_command import _robot_command_error

            response = stub.RobotCommand(request)
            assert isinstance(_robot_command_error(response), NoTimeSyncError)
        finally:
            s.close()
    finally:
        running.close()


def test_commands_with_the_motors_off_are_refused_and_safe_power_off_sits_first(session):
    from bosdyn.client.robot_command import (
        NotPoweredOnError,
        RobotCommandBuilder,
        blocking_stand,
    )

    blocking_stand(session.command, timeout_sec=10)
    session.robot.power_off(cut_immediately=False, timeout_sec=15)
    assert not session.robot.is_powered_on()
    assert _odom(session).z < 0.25  # it sat before the motors went off
    with pytest.raises(NotPoweredOnError):
        session.command.robot_command(RobotCommandBuilder.synchro_stand_command())
    session.robot.power_on(timeout_sec=10)


def test_a_command_during_a_safe_power_off_is_refused_and_a_power_on_ends_it():
    from bosdyn.client.robot_command import NotPoweredOnError, RobotCommandBuilder

    running = RunningWorld(world())
    s = Session(running)
    try:
        s.stand()
        s.command.robot_command(RobotCommandBuilder.safe_power_off_command())
        with pytest.raises(NotPoweredOnError):  # the robot sits, then the motors are cut
            s.command.robot_command(RobotCommandBuilder.synchro_stand_command())
        s.robot.power_on(timeout_sec=10)  # a new power-on ends the sit before the cut
        _wait_sim(s, 7.0)  # past the longest a sit before a cut may take
        assert running.on_physics(lambda _c: running.spot.posture()).motors
        s.command.robot_command(RobotCommandBuilder.synchro_stand_command())
    finally:
        s.close()
        running.close()


def test_a_velocity_in_odom_ends_with_a_power_cut():
    from bosdyn.api.basic_command_pb2 import RobotCommandFeedbackStatus
    from bosdyn.client.robot_command import RobotCommandBuilder

    running = RunningWorld(world())
    s = Session(running)
    try:
        s.stand()
        cid = s.command.robot_command(
            RobotCommandBuilder.synchro_velocity_command(0.5, 0.0, 0.0, frame_name="odom"),
            end_time_secs=_end_in(s, 10.0),
        )
        _wait_sim(s, 1.0)
        s.robot.power_off(cut_immediately=True, timeout_sec=10)
        s.robot.power_on(timeout_sec=10)
        running.on_physics(lambda _c: running.spot.stand())  # through another interface
        _wait_sim(s, 2.5)
        x0 = _odom(s).x
        _wait_sim(s, 3.0)
        assert _odom(s).x - x0 < 0.3  # not steered again: 0.5 m/s would walk 1.5 m
        feedback = s.command.robot_command_feedback(cid).feedback
        mobility = feedback.synchronized_feedback.mobility_command_feedback
        assert mobility.status == RobotCommandFeedbackStatus.STATUS_COMMAND_OVERRIDDEN
    finally:
        s.close()
        running.close()


def test_a_command_a_power_cut_ended_stays_overridden_after_a_power_on():
    from bosdyn.api.basic_command_pb2 import RobotCommandFeedbackStatus
    from bosdyn.client.robot_command import RobotCommandBuilder

    running = RunningWorld(world())
    s = Session(running)
    try:
        s.stand()
        cid = s.command.robot_command(
            RobotCommandBuilder.synchro_velocity_command(0.5, 0.0, 0.0),  # in the body frame
            end_time_secs=_end_in(s, 10.0),
        )
        _wait_sim(s, 1.0)
        s.robot.power_off(cut_immediately=True, timeout_sec=10)
        s.robot.power_on(timeout_sec=10)
        _wait_sim(s, 0.5)
        mobility = s.command.robot_command_feedback(cid).feedback.synchronized_feedback
        status = mobility.mobility_command_feedback.status
        assert status == RobotCommandFeedbackStatus.STATUS_COMMAND_OVERRIDDEN
    finally:
        s.close()
        running.close()


def test_a_cut_and_a_power_on_while_paused_still_end_the_command():
    from bosdyn.api.basic_command_pb2 import RobotCommandFeedbackStatus
    from bosdyn.client.robot_command import RobotCommandBuilder

    running = RunningWorld(world())
    s = Session(running)
    try:
        s.stand()
        cid = s.command.robot_command(
            RobotCommandBuilder.synchro_velocity_command(0.5, 0.0, 0.0, frame_name="odom"),
            end_time_secs=_end_in(s, 30.0),
        )
        _wait_sim(s, 0.5)
        running.pause()
        s.robot.power_off(cut_immediately=True, timeout_sec=10)
        s.robot.power_on(timeout_sec=10)
        running.resume()
        _wait_sim(s, 0.5)
        mobility = s.command.robot_command_feedback(cid).feedback.synchronized_feedback
        status = mobility.mobility_command_feedback.status
        assert status == RobotCommandFeedbackStatus.STATUS_COMMAND_OVERRIDDEN
    finally:
        s.close()
        running.close()


def test_a_safe_power_off_a_power_on_ended_is_overridden():
    from bosdyn.api.basic_command_pb2 import RobotCommandFeedbackStatus
    from bosdyn.client.robot_command import RobotCommandBuilder

    running = RunningWorld(world())
    s = Session(running)
    try:
        s.stand()
        cid = s.command.robot_command(RobotCommandBuilder.safe_power_off_command())
        s.robot.power_on(timeout_sec=10)  # while it sits before the cut
        _wait_sim(s, 0.5)
        full = s.command.robot_command_feedback(cid).feedback.full_body_feedback
        assert full.status == RobotCommandFeedbackStatus.STATUS_COMMAND_OVERRIDDEN
    finally:
        s.close()
        running.close()


def test_a_velocity_that_is_not_finite_is_refused(session):
    from bosdyn.client.robot_command import InvalidRequestError, RobotCommandBuilder

    with pytest.raises(InvalidRequestError):
        session.command.robot_command(
            RobotCommandBuilder.synchro_velocity_command(float("nan"), 0.0, 0.0),
            end_time_secs=_end_in(session, 2.0),
        )


def test_a_settle_then_cut_refuses_commands_and_sits_before_the_cut():
    from bosdyn.client.robot_command import NotPoweredOnError, RobotCommandBuilder

    running = RunningWorld(world())
    s = Session(running)
    try:
        s.stand()
        s.command.robot_command(
            RobotCommandBuilder.synchro_velocity_command(1.0, 0.0, 0.0),
            end_time_secs=_end_in(s, 5.0),
        )
        _wait_sim(s, 1.5)  # walking
        s.estop.shutdown()
        s.endpoint.settle_then_cut()
        with pytest.raises(NotPoweredOnError):
            s.command.robot_command(RobotCommandBuilder.synchro_stand_command())
        _wait_sim(s, 6.0)
        posture = running.on_physics(lambda _c: running.spot.posture())
        assert not posture.motors and posture.sitting, posture  # sat down upright, then cut
    finally:
        s.lease.shutdown()
        running.close()


def test_a_safe_power_off_while_walking_sits_upright():
    from bosdyn.client.robot_command import RobotCommandBuilder

    running = RunningWorld(world())
    s = Session(running)
    try:
        s.stand()
        s.command.robot_command(
            RobotCommandBuilder.synchro_velocity_command(1.2, 0.0, 0.0),
            end_time_secs=_end_in(s, 5.0),
        )
        _wait_sim(s, 1.7)
        s.robot.power_off(cut_immediately=False, timeout_sec=20)
        posture = running.on_physics(lambda _c: running.spot.posture())
        assert not posture.motors and posture.sitting, posture
    finally:
        s.close()
        running.close()


def test_a_velocity_is_whole_where_the_world_lapses_cmd_vel():
    from bosdyn.client.robot_command import RobotCommandBuilder

    running = RunningWorld(world(cmd_vel_timeout=0.125))
    s = Session(running)
    try:
        s.stand()
        start = _odom(s)
        s.command.robot_command(
            RobotCommandBuilder.synchro_velocity_command(0.5, 0.0, 0.0),
            end_time_secs=_end_in(s, 3.0),
        )
        _wait_sim(s, 4.5)
        end = _odom(s)
        assert math.hypot(end.x - start.x, end.y - start.y) == pytest.approx(1.5, rel=0.2)
    finally:
        s.close()
        running.close()
