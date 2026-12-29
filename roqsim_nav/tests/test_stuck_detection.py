"""Stuck detection: the window has to span the time the check asks for.

``observe`` keeps a sliding window of recent positions and ``is_stuck`` asks whether it spans at
least ``stuck_time``. Those two have to agree about the window, and a trim that drops *every* sample
older than the cutoff leaves one that always spans slightly less -- so with samples arriving at a
fixed rate the check can never pass and recovery is unreachable however wedged the mover is.

That is a silent failure: nothing errors, a stuck mover simply sits there for ever.
"""

from __future__ import annotations

import numpy as np
import pytest

from roqsim_nav.behavior import NavCore, NavParams, build_tree
from roqsim_nav.state import NavState

_PERIOD = 0.05  # a navigator's default 20 Hz tick


def _core(**params):
    st = NavState(name="mover", waypoints=[(0.0, 0.0), (5.0, 0.0)], speed=0.5)

    # `uniform` is required and only feeds a waypoint dwell, which this suite never configures --
    # so it is wired to raise rather than to a value that would hide an unexpected draw.
    def _no_draw(lo, hi):
        raise AssertionError(f"stuck detection drew a dwell ({lo}, {hi}); it should not")

    return NavCore(
        st,
        None,
        NavParams(**{"stuck_time": 1.5, "stuck_eps": 0.10, **params}),
        uniform=_no_draw,
    )


def _hold(core, seconds, at=(1.0, 1.0)):
    """Report the same position every tick, as a mover held against an obstacle does."""
    t = 0.0
    while t < seconds:
        t += _PERIOD
        core.observe(t, at, None)
    return t


def test_a_mover_that_does_not_move_becomes_stuck():
    core = _core()
    _hold(core, 5.0)
    assert core.is_stuck(), (
        "a stationary mover never declaring itself stuck makes recovery dead code"
    )


def test_it_is_not_stuck_before_stuck_time_has_passed():
    core = _core()
    _hold(core, 1.0)
    assert not core.is_stuck()


def test_a_moving_mover_is_never_stuck():
    core = _core()
    t = 0.0
    for i in range(200):
        t += _PERIOD
        core.observe(t, (i * 0.05, 0.0), None)
    assert not core.is_stuck()


def test_forgetting_progress_re_arms_the_window():
    """Yielding to traffic must not accumulate toward a recovery -- and must not disable it either."""
    core = _core()
    _hold(core, 5.0)
    assert core.is_stuck()
    core.forget_progress()
    assert not core.is_stuck(), "the window should start again from the rebase"
    _hold(core, 5.0)
    assert core.is_stuck(), "and fill again if the mover still does not move"


def test_a_route_sent_exact_never_recovers_however_long_it_is_held():
    """A recovery backs off and re-plans: on a route sent ``exact`` it would leave the route that was
    checked, so a mover held there waits instead."""
    core = _core()
    core.exact = True
    _hold(core, 5.0)
    assert core.is_stuck()  # it is held, as anything is
    assert not core.needs_recovery()


# -- a mover slower than `stuck_eps` a `stuck_time` --------------------------------------------
def _walking(speed, seconds, held_from=None):
    """A mover on its route at ``speed``, ticked as the navigator's tree ticks it: recovery first,
    else the route, moved each tick by the velocity it asks for; held where it is from
    ``held_from`` on. Its x at the end, and how many recoveries it started."""
    st = NavState(name="mover", waypoints=[(0.0, 0.0), (50.0, 0.0)], speed=speed)

    def _no_draw(lo, hi):
        raise AssertionError("this route has no dwell to draw")

    core = NavCore(st, None, NavParams(stuck_time=1.5, stuck_eps=0.10), uniform=_no_draw)
    pos, t, recoveries = np.zeros(2), 0.0, 0
    while t < seconds:
        t += _PERIOD
        st.pos = pos
        core.observe(t, pos, None)
        if core.needs_recovery():
            if not core.recovery_active():
                core.start_recovery()
                recoveries += 1
            core.recovery_vel()
        else:
            core.ensure_path()
            core.follow_path()
        if held_from is None or t < held_from:
            pos = pos + core.pref_vel * _PERIOD
    return float(pos[0]), recoveries


@pytest.mark.parametrize("speed", [0.02, 0.044, 0.055])
def test_a_mover_slower_than_stuck_eps_a_window_walks_its_route(speed):
    """At its own speed it covers less than ``stuck_eps`` in ``stuck_time``: that is its pace, not
    a wedge. Read as one, every recovery backs it off its route, and it walks away from its goal."""
    x, recoveries = _walking(speed, 30.0)
    assert recoveries == 0, f"at {speed} m/s a free mover recovered {recoveries} times"
    assert x == pytest.approx(speed * 30.0, rel=0.02)


@pytest.mark.parametrize("speed", [0.02, 0.044])
def test_a_slow_mover_held_still_is_still_stuck(speed):
    """The threshold follows the mover's speed down; a slow mover that stops moving is wedged."""
    _, recoveries = _walking(speed, 6.0, held_from=1.0)
    assert recoveries >= 1


def test_a_mover_of_speed_zero_is_never_stuck_and_stands():
    """It is asked to make no progress, so making none is not being stuck: it never backs up."""
    x, recoveries = _walking(0.0, 30.0)
    assert (x, recoveries) == (0.0, 0)


@pytest.mark.parametrize("travelled, stuck", [(0.08, True), (0.13, False)])
def test_at_usual_speeds_stuck_eps_is_the_threshold(travelled, stuck):
    """A mover at a walking pace (0.5 m/s) is judged as before: stuck below ``stuck_eps`` (0.10 m)
    over the window, whatever its speed would have covered."""
    core = _core()
    t = 0.0
    while t < 1.6:
        t += _PERIOD
        core.observe(t, (t / 1.6 * travelled, 0.0), None)
    assert core.is_stuck() is stuck


# -- a dwell at a goal -------------------------------------------------------------------------
# Standing through a dwell is no wedge: when it ends the mover goes on along its route. The
# recovery branch is ticked before the follower, so it is the first to see the dwell over.


def _drive(core, tree, seconds, start=(0.0, 0.0)):
    """Tick the tree at 20 Hz, moving the mover by its preferred velocity; its x every tick."""
    pos, xs, t = np.asarray(start, dtype=float), [], 0.0
    while t < seconds:
        t += _PERIOD
        core.st.pos = pos
        core.observe(t, pos, None)
        tree.tick()
        pos = pos + np.asarray(core.pref_vel, dtype=float) * _PERIOD
        xs.append(float(pos[0]))
    return xs


def _dwelling_core(dwell, lookahead, speed=1.0):
    route = [(0.0, 0.0), (2.0, 0.0), (4.0, 0.0)]
    st = NavState(
        name="mover", waypoints=route, speed=speed, dwell=[(0.0, 0.0), (dwell, dwell), (0.0, 0.0)]
    )
    core = NavCore(
        st, None, NavParams(stuck_time=1.5, stuck_eps=0.10), uniform=lambda lo, hi: lo
    )
    return core, build_tree(core, lookahead=lookahead)


@pytest.mark.parametrize("lookahead", [None, 0.6], ids=["waypoint", "pure_pursuit"])
@pytest.mark.parametrize(
    "dwell, speed",
    [(1.0, 1.0), (1.5, 1.0), (3.0, 1.0), (1.4, 0.5)],
    ids=["1 s", "1.5 s", "3 s", "1.4 s, slow"],
)
def test_a_mover_leaving_a_dwell_goes_on_and_never_backs_off(dwell, speed, lookahead):
    """Also after one shorter than ``stuck_time``: with a slow approach, what the window holds from
    before the dwell is less travel than ``stuck_eps``."""
    core, tree = _dwelling_core(dwell, lookahead, speed)
    xs = _drive(core, tree, dwell + 6.0 / speed)
    arrived = next(i for i, x in enumerate(xs) if x >= 2.0 - 0.3)
    furthest, backed = xs[arrived], 0.0
    for x in xs[arrived:]:
        furthest = max(furthest, x)
        backed = max(backed, furthest - x)
    assert backed < 0.01, f"backed off {backed:.2f} m after a {dwell} s dwell"
    assert xs[-1] == pytest.approx(4.0, abs=0.3), "it did not go on to its last goal"


def test_a_mover_still_held_after_its_dwell_becomes_stuck():
    """The dwell is not counted as being stuck, and nor does it hide a wedge after it: a mover that
    stands on for ``stuck_time`` once its dwell is over is stuck."""
    core, tree = _dwelling_core(3.0, None)
    _drive(core, tree, 2.5)  # at its goal before 2.5 s, dwelling 3 s from there
    end = core._dwell_until
    assert end > 2.5, "the mover is not dwelling"
    t, at = 2.5, tuple(core.st.pos)
    while t < end + 1.5 + 2 * _PERIOD:
        t += _PERIOD
        core.observe(t, at, None)
        assert not (t < end + 1.5 - _PERIOD and core.is_stuck()), f"stuck {t - end:.2f} s after it"
    assert core.is_stuck(), "standing on for stuck_time after its dwell is a wedge"
