"""Lease, e-stop and power through Boston Dynamics' client, against a running Spot that boots
sitting with its motors off."""

from __future__ import annotations

import time

import pytest
from harness import HAVE_POLICY, NO_POLICY, RunningWorld, sdk_robot, world

pytest.importorskip("bosdyn.client")
pytestmark = pytest.mark.skipif(not HAVE_POLICY, reason=NO_POLICY)


@pytest.fixture
def running():
    w = RunningWorld(world())
    yield w
    w.close()


def _clients(robot):
    from bosdyn.client.estop import EstopClient
    from bosdyn.client.lease import LeaseClient
    from bosdyn.client.power import PowerClient

    return (
        robot.ensure_client(LeaseClient.default_service_name),
        robot.ensure_client(EstopClient.default_service_name),
        robot.ensure_client(PowerClient.default_service_name),
    )


def _motors(running) -> bool:
    """Whether the leg motors are on, read from the model (robot-state says it too: its own test)."""
    return running.on_physics(lambda _ctx: running.spot.posture().motors)


def _wait(predicate, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_the_robot_boots_estopped_with_its_motors_off(running):
    robot = sdk_robot(running)
    assert robot.is_estopped()
    assert not _motors(running)


def test_power_on_is_refused_while_estopped(running):
    from bosdyn.client.lease import LeaseKeepAlive
    from bosdyn.client.power import EstoppedError

    robot = sdk_robot(running)
    lease_client, _, _ = _clients(robot)
    with LeaseKeepAlive(lease_client, must_acquire=True, return_at_exit=True):
        with pytest.raises(EstoppedError):
            robot.power_on(timeout_sec=5)


def test_lease_estop_and_power_on_and_off(running):
    from bosdyn.client.estop import EstopEndpoint, EstopKeepAlive
    from bosdyn.client.lease import LeaseKeepAlive

    robot = sdk_robot(running)
    lease_client, estop_client, _ = _clients(robot)
    endpoint = EstopEndpoint(estop_client, "roqsim-test", estop_timeout=9.0)
    endpoint.force_simple_setup()
    with EstopKeepAlive(endpoint), LeaseKeepAlive(lease_client, must_acquire=True, return_at_exit=True):
        assert _wait(lambda: not robot.is_estopped())
        robot.power_on(timeout_sec=10)
        assert _motors(running)
        robot.power_off(cut_immediately=True, timeout_sec=10)
        assert not _motors(running)


def test_a_command_with_a_lease_taken_since_is_refused(running):
    from bosdyn.client.lease import LeaseClient, LeaseWallet
    from bosdyn.client.exceptions import LeaseUseError

    robot = sdk_robot(running, name="first")
    lease_client, _, power_client = _clients(robot)
    lease_client.acquire()
    other = sdk_robot(running, name="second")
    other.ensure_client(LeaseClient.default_service_name).take()
    from bosdyn.client.power import power_on_motors

    with pytest.raises(LeaseUseError):
        power_on_motors(power_client, timeout_sec=2)
    assert isinstance(robot.lease_wallet, LeaseWallet)


def test_a_missed_estop_check_in_cuts_the_motors(running):
    from bosdyn.client.estop import EstopEndpoint, EstopKeepAlive
    from bosdyn.client.lease import LeaseKeepAlive

    robot = sdk_robot(running)
    lease_client, estop_client, _ = _clients(robot)
    endpoint = EstopEndpoint(estop_client, "roqsim-test", estop_timeout=1.5)
    endpoint.force_simple_setup()
    keepalive = EstopKeepAlive(endpoint)
    with LeaseKeepAlive(lease_client, must_acquire=True, return_at_exit=True):
        assert _wait(lambda: not robot.is_estopped())
        robot.power_on(timeout_sec=5)
        assert _motors(running)
        keepalive.shutdown()  # the client stops checking in: its 1.5 s timeout runs out
        assert _wait(lambda: not _motors(running), seconds=5.0)
        assert robot.is_estopped()


def _powered(running, timeout: float = 30.0):
    """A client holding the lease and a released e-stop endpoint kept alive, the motors on."""
    from bosdyn.client.estop import EstopEndpoint, EstopKeepAlive
    from bosdyn.client.lease import LeaseKeepAlive

    robot = sdk_robot(running)
    lease_client, estop_client, _ = _clients(robot)
    endpoint = EstopEndpoint(estop_client, "roqsim-test", estop_timeout=timeout)
    endpoint.force_simple_setup()
    keepalive = EstopKeepAlive(endpoint)
    assert _wait(lambda: not robot.is_estopped())
    lease = LeaseKeepAlive(lease_client, must_acquire=True, return_at_exit=True)
    robot.power_on(timeout_sec=5)
    assert _motors(running)
    keepalive.shutdown()  # the test checks in by hand from here
    endpoint.allow()
    return robot, endpoint, lease


def test_a_stop_released_while_paused_still_cuts_the_motors(running):
    """Stop and release before the simulation steps again: the stop latches."""
    robot, endpoint, lease = _powered(running)
    try:
        running.pause()
        endpoint.stop()
        endpoint.allow()  # released before any step
        assert not robot.is_estopped()
        # acted on at the paused run's next drain, not at the next step
        assert _wait(lambda: not _motors(running), seconds=3.0)
        assert not robot.is_powered_on()  # robot-state reads the model while paused
        running.resume()
        time.sleep(0.5)
        assert not _motors(running)  # off until a new power-on
        robot.power_on(timeout_sec=5)
        assert _motors(running)
    finally:
        lease.shutdown()


def test_a_timeout_then_a_check_in_still_cuts_the_motors(running):
    """The endpoint misses its timeout while paused, then checks in again: the lapse latches."""
    robot, endpoint, lease = _powered(running, timeout=1.0)
    try:
        running.pause()
        time.sleep(1.5)  # no check-in: the 1 s timeout runs out
        endpoint.allow()  # a late but valid check-in releases the e-stop again
        assert not robot.is_estopped()
        assert _wait(lambda: not _motors(running), seconds=3.0)
        running.resume()
        time.sleep(0.3)
        assert not _motors(running)
    finally:
        lease.shutdown()


def test_a_power_on_the_simulation_never_ran_in_time_is_not_carried_out_later(running):
    from bosdyn.client.estop import EstopEndpoint, EstopKeepAlive
    from bosdyn.client.lease import LeaseKeepAlive
    from bosdyn.client.robot_command import RobotCommandBuilder, RobotCommandClient

    robot = sdk_robot(running)
    lease_client, estop_client, _ = _clients(robot)
    endpoint = EstopEndpoint(estop_client, "roqsim-test", estop_timeout=30.0)
    endpoint.force_simple_setup()
    with EstopKeepAlive(endpoint), LeaseKeepAlive(lease_client, must_acquire=True):
        assert _wait(lambda: not robot.is_estopped())
        robot.power_on(timeout_sec=5)
        command = robot.ensure_client(RobotCommandClient.default_service_name)
        running.freeze()  # the simulator stalls: nothing steps, nothing drains
        try:
            with pytest.raises(Exception):  # the server's internal error after its 5 s wait
                command.robot_command(RobotCommandBuilder.synchro_stand_command(), timeout=15)
        finally:
            running.thaw()
        time.sleep(3.0)  # long enough to have stood up, had the stand run late
        assert running.on_physics(lambda _c: running.spot.posture().mode) == "hold"


def test_a_power_command_the_simulation_never_ran_in_time_is_dropped(running):
    from bosdyn.api import power_pb2
    from bosdyn.client.estop import EstopEndpoint, EstopKeepAlive
    from bosdyn.client.lease import LeaseKeepAlive
    from bosdyn.client.power import PowerClient

    robot = sdk_robot(running)
    lease_client, estop_client, _ = _clients(robot)
    power = robot.ensure_client(PowerClient.default_service_name)
    endpoint = EstopEndpoint(estop_client, "roqsim-test", estop_timeout=30.0)
    endpoint.force_simple_setup()
    with EstopKeepAlive(endpoint), LeaseKeepAlive(lease_client, must_acquire=True):
        assert _wait(lambda: not robot.is_estopped())
        if _motors(running):
            robot.power_off(cut_immediately=True, timeout_sec=10)
        running.freeze()  # the simulator stalls: nothing steps, nothing drains
        try:
            request = power_pb2.PowerCommandRequest.REQUEST_ON_MOTORS
            command_id = power.power_command(request).power_command_id
            time.sleep(6.0)  # past the server's 5 s, as a client's power_on gives up
        finally:
            running.thaw()
        in_progress = power_pb2.STATUS_IN_PROGRESS
        assert _wait(lambda: power.power_command_feedback(command_id) != in_progress)
        assert power.power_command_feedback(command_id) == power_pb2.STATUS_INTERNAL_ERROR
        time.sleep(0.5)
        assert not _motors(running)


def test_an_endpoint_registered_anew_at_cut_cuts_the_motors(running):
    """Registering puts the endpoint back at CUT until it checks in: the motors go off."""
    robot, endpoint, lease = _powered(running)
    try:
        _, estop_client, _ = _clients(robot)
        estop_client.register(endpoint._config_id, endpoint)  # no check-in
        assert robot.is_estopped()
        assert _wait(lambda: not _motors(running), seconds=3.0)
    finally:
        lease.shutdown()


def test_an_endpoint_registered_anew_and_released_at_once_still_cuts_the_motors(running):
    """Registering is a stop: a check-in at NONE right after it, before any step, releases the
    e-stop but not the motors."""
    from roqsim_spot_sdk.state import response_for

    robot, endpoint, lease = _powered(running)
    try:
        running.pause()
        estop = running.server.robot.estop
        config_id, slots = estop.config()
        _, slot = estop.register(config_id, slots[0].role, slots[0].unique_id, {"timeout": 9.0})
        estop.check_in(
            slot.unique_id, slot.challenge, response_for(slot.challenge), "ESTOP_LEVEL_NONE", time.monotonic()
        )
        assert not robot.is_estopped()
        assert _wait(lambda: not _motors(running), seconds=3.0)
        running.resume()
        time.sleep(0.3)
        assert not _motors(running)  # off until a new power-on
    finally:
        lease.shutdown()


def test_a_configuration_set_beside_a_power_on_cuts_the_motors(running):
    """The worker judged "motors off" from a posture one step old, and replaced the configuration
    while a power-on ran: the e-stop is at CUT with the motors on, which never lasts."""
    robot, endpoint, lease = _powered(running)
    try:
        estop = running.server.robot.estop
        config_id, _ = estop.config()
        assert estop.set_config(config_id, [], motors_on=False) == "STATUS_SUCCESS"  # the race
        assert _wait(lambda: not _motors(running), seconds=3.0)
    finally:
        lease.shutdown()


def test_motors_powered_while_e_stopped_through_another_interface_are_cut(running):
    """spot_locomotion's own motor_power (the control socket's) does not get round the e-stop."""
    assert running.server.robot.estop.level(time.monotonic()) != "ESTOP_LEVEL_NONE"
    running.on_physics(lambda _ctx: running.spot.motor_power(True))
    assert _wait(lambda: not _motors(running), seconds=3.0)
