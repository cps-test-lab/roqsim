"""The lease and the e-stop as the robot keeps them, transition by transition, without gRPC."""

from __future__ import annotations

import pytest

from roqsim_spot_sdk import state
from roqsim_spot_sdk.state import Auth, Estop, Leases, LeaseValue, response_for


def test_auth_accepts_any_login_unless_pinned():
    assert Auth().login("anyone", "anything")
    pinned = Auth({"username": "a", "password": "b"})
    assert pinned.login("a", "c") is None and pinned.login("x", "b") is None
    token = pinned.login("a", "b")
    assert pinned.valid(token) and pinned.user_of(token) == "a"
    assert pinned.valid(pinned.refresh(token)) and pinned.refresh("nope") is None


def test_acquire_take_return_and_use():
    leases = Leases(epoch="e")
    status, first, owner = leases.acquire("body", "c1", "u1", now=0.0)
    assert status == state.OK and first.sequence == (1,) and owner == ("c1", "u1")
    # someone fresh holds it: another client cannot acquire, but can take
    assert leases.acquire("body", "c2", "u2", now=1.0)[0] == state.RESOURCE_ALREADY_CLAIMED
    status, second, _ = leases.take("body", "c2", "u2", now=1.0)
    assert status == state.OK and second.sequence == (2,)
    # the first holder's lease is older now
    assert leases.use(first, now=1.0)[0] == state.OLDER
    assert leases.use(second, now=1.0)[0] == state.OK
    sub = LeaseValue("body", "e", (2, 7))
    assert leases.use(sub, now=1.0)[0] == state.OK
    assert leases.use(LeaseValue("body", "other", (2,)), now=1.0)[0] == state.WRONG_EPOCH
    assert leases.use(LeaseValue("arm", "e", (2,)), now=1.0)[0] == state.UNMANAGED
    assert leases.use(None, now=1.0)[0] == state.INVALID_LEASE
    assert leases.give_back(first) == state.NOT_ACTIVE_LEASE
    assert leases.give_back(second) == state.OK
    assert leases.use(second, now=1.0)[0] == state.REVOKED
    assert leases.acquire("mobility", "c1", "u1", now=1.0)[0] == state.INVALID_RESOURCE


def test_a_stale_holder_loses_to_an_acquire():
    leases = Leases()
    leases.acquire("body", "c1", "u", now=0.0)
    assert leases.state(now=state.LEASE_STALE_SECONDS + 0.1).stale
    assert leases.acquire("body", "c2", "u", now=state.LEASE_STALE_SECONDS + 0.1)[0] == state.OK


def _registered(timeout=2.0):
    estop = Estop()
    config_id, _ = estop.config()
    assert estop.set_config(config_id, [{"role": "PDB_rooted", "timeout": timeout}], False) == state.SUCCESS
    config_id, (slot,) = estop.config()
    status, endpoint = estop.register(config_id, "PDB_rooted", "", {"name": "e", "timeout": timeout})
    assert status == state.SUCCESS
    return estop, endpoint


def test_no_endpoint_is_a_cut():
    assert Estop().level(now=0.0) == state.CUT


def test_check_in_releases_and_a_missed_timeout_cuts():
    estop, endpoint = _registered(timeout=2.0)
    assert estop.level(now=0.0) == state.CUT  # registered, never checked in
    # the first check-in answers a challenge the client does not know yet
    status, challenge = estop.check_in(endpoint.unique_id, 0, 0, state.NONE, now=0.0)
    assert status == state.INCORRECT_CHALLENGE_RESPONSE
    status, challenge = estop.check_in(
        endpoint.unique_id, challenge, response_for(challenge), state.NONE, now=0.0
    )
    assert status == state.OK
    assert estop.level(now=1.0) == state.NONE
    assert estop.level(now=2.5) == state.CUT  # missed its timeout
    status, _ = estop.check_in(endpoint.unique_id, challenge, response_for(challenge), state.NONE, 3.0)
    assert status == state.OK and estop.level(now=3.0) == state.NONE
    assert estop.check_in("unknown", 1, 2, state.NONE, 3.0)[0] == state.ENDPOINT_UNKNOWN


def test_the_config_is_guarded():
    estop, endpoint = _registered()
    config_id, _ = estop.config()
    assert estop.set_config("stale-id", [], False) == state.INVALID_ID
    assert estop.set_config(config_id, [], True) == state.MOTORS_ON
    assert estop.register("stale-id", "PDB_rooted", "", {"timeout": 1})[0] == state.CONFIG_MISMATCH
    assert estop.register(config_id, "nope", "", {"timeout": 1})[0] == state.ENDPOINT_MISMATCH
    assert estop.register(config_id, "PDB_rooted", "", {"timeout": 0})[0] == state.INVALID_ENDPOINT
    assert estop.deregister(config_id, endpoint.unique_id, True) == state.MOTORS_ON
    assert estop.deregister(config_id, endpoint.unique_id, False) == state.SUCCESS


@pytest.mark.parametrize("level", [state.CUT, state.SETTLE_THEN_CUT])
def test_an_endpoint_asking_for_a_stop_stops_the_system(level):
    estop, endpoint = _registered()
    _, challenge = estop.check_in(endpoint.unique_id, 0, 0, state.NONE, 0.0)
    estop.check_in(endpoint.unique_id, challenge, response_for(challenge), level, 0.0)
    assert estop.level(now=0.5) == level


def test_a_lapse_between_a_power_on_and_its_step_leaves_the_motors_off(monkeypatch):
    """The worker admits a power-on at NONE; the e-stop lapses before the physics thread runs it,
    or in the step that runs it. Either way the motors end off and the command reports the stop."""
    from collections import deque

    pytest.importorskip("bosdyn.api")
    from bosdyn.api import power_pb2

    import roqsim_spot_sdk.services.power as power
    from roqsim_quadruped.handle import Posture
    from roqsim_spot_sdk.clock import RobotClock
    from roqsim_spot_sdk.server import Robot

    class Future:
        def __init__(self):
            self.value, self.error, self.ready = None, None, False

        def done(self):
            return self.ready

        def result(self, timeout=None):
            if self.error:
                raise self.error
            return self.value

    class Ctx:
        def __init__(self):
            self.queue = deque()

        def submit(self, fn):
            future = Future()
            self.queue.append((fn, future))
            return future

        def drain(self):
            while self.queue:
                fn, future = self.queue.popleft()
                try:
                    future.value = fn(self)
                except Exception as e:  # noqa: BLE001 - as the engine hands it to the future
                    future.error = e
                future.ready = True

    class Spot:
        motors = False

        def motor_power(self, on):
            self.motors = on
            return self.posture()

        def posture(self):
            mode = "hold" if self.motors else "limp"
            return Posture(self.motors, mode, False, not self.motors, 0.2)

        def sit(self):
            return self.posture()

    def run(lapse_before_drain: bool):
        now = [0.0]
        monkeypatch.setattr(power, "monotonic", lambda: now[0])
        ctx, spot = Ctx(), Spot()
        robot = Robot(ctx=ctx, entity="robot", handle=spot, auth=state.Auth(), clock=RobotClock())
        control = power.PowerControl(robot)
        robot.power = control
        config_id, _ = robot.estop.config()
        robot.estop.set_config(config_id, [{"role": "PDB_rooted", "timeout": 1.0}], False)
        config_id, endpoints = robot.estop.config()
        _, endpoint = robot.estop.register(
            config_id, "PDB_rooted", endpoints[0].unique_id, {"timeout": 1.0}
        )
        challenge = endpoint.challenge
        robot.estop.check_in(
            endpoint.unique_id, challenge, response_for(challenge), state.NONE, now[0]
        )
        control._after_reset(ctx)

        def step():
            ctx.drain()
            for hook in robot.pre_step_hooks:
                hook(ctx)
            for hook in robot.post_step_hooks:
                hook(ctx)

        step()
        assert robot.estop.level(now[0]) == state.NONE
        command_id = control.command(True)  # admitted by the worker at NONE
        if lapse_before_drain:
            now[0] = 2.0
        step()
        now[0] = 2.0
        for _ in range(3):
            step()
        assert robot.estop.level(now[0]) == state.CUT
        assert not spot.motors and not control.motors_on()
        return control.status(command_id)

    assert run(lapse_before_drain=True) == power_pb2.STATUS_ESTOPPED
    assert run(lapse_before_drain=False) == power_pb2.STATUS_SUCCESS
