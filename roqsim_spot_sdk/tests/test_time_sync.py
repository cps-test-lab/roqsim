"""The robot's clock is simulation time, anchored to the wall clock at the server's start, and a
client's time sync estimates its skew against it."""

from __future__ import annotations

import time

import pytest
from harness import RunningWorld, sdk_robot, world

from roqsim_spot_sdk.clock import NS, RobotClock, TimeSync

pytest.importorskip("bosdyn.client")


def test_the_clock_advances_with_sim_time_and_keeps_counting_over_a_reset():
    clock = RobotClock(anchor_ns=1_000 * NS)
    clock.advance(2.5)
    assert clock.now_ns() == 1_002_500_000_000
    clock.new_run()
    assert clock.now_ns() == 1_002_500_000_000  # the reset does not move it back
    clock.advance(0.5)
    assert clock.now_ns() == 1_003_000_000_000
    assert clock.sim_time_of(clock.robot_ns_of(0.25)) == pytest.approx(0.25)


def test_the_estimate_needs_three_samples_and_takes_the_fastest_round_trip():
    sync = TimeSync()
    ident = sync.identifier("")
    assert sync.identifier(ident) == ident and sync.identifier("unknown") != ident
    # client clock 100 s behind the robot; round trips of 4 ms and 2 ms
    for rtt in (4_000_000, 2_000_000):
        sync.add(ident, NS, 101 * NS + rtt // 2, 101 * NS + rtt // 2, NS + rtt, 0)
    assert sync.estimate(ident) is None
    sync.add(ident, NS, 101 * NS + 3_000_000, 101 * NS + 3_000_000, NS + 6_000_000, 0)
    rtt, skew, _ = sync.estimate(ident)
    assert rtt == 2_000_000 and skew == 100 * NS


def test_a_client_syncs_and_its_skew_is_the_anchor_offset():
    w = RunningWorld(world())
    try:
        robot = sdk_robot(w)
        robot.time_sync.wait_for_sync(timeout_sec=10)
        assert robot.time_sync.has_established_time_sync
        skew = robot.time_sync.get_robot_clock_skew().ToNanoseconds() / NS
        # The robot's clock is the wall clock at the start plus the sim time run since; paced in
        # realtime they differ by what the run fell behind, a fraction of a second here.
        assert abs(skew) < 0.5
        local = time.time()
        robot_now = robot.time_sync.robot_timestamp_from_local_secs(local).ToNanoseconds() / NS
        assert robot_now == pytest.approx(w.server.robot.clock.now_ns() / NS, abs=0.2)
    finally:
        w.close()


def test_the_robot_clock_stands_still_while_paused_and_continues_over_a_reset():
    w = RunningWorld(world())
    try:
        clock = w.server.robot.clock
        time.sleep(0.3)
        w.pause()
        time.sleep(0.05)
        held = clock.now_ns()
        time.sleep(0.3)
        assert clock.now_ns() == held
        w.reset()
        assert clock.now_ns() >= held
        w.resume()
        time.sleep(0.2)
        assert clock.now_ns() > held
    finally:
        w.close()
