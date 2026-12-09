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
