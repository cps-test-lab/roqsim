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
