"""`dwell`: standing still on arrival before moving on.

The route's one stochastic element, and the reason a repeated trial is a sample rather than a
duplicate. A world sets it on the navigator, which fills `NavState`'s `dwell` field, and
`behavior.py` reads it through the seeded `uniform`.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

from roqsim.config import load_config_from_dict
from roqsim.engine import Engine
from roqsim.plugin import PluginError
from roqsim_nav.plugins.navigator import _dwell_list, _dwell_pair

DATA = Path(__file__).parent / "data"
ROOM = DATA / "divided_room.xml"
CRATE = """<mujoco model="crate">
  <worldbody><body name="crate"><geom name="g" type="box" size=".25 .25 .25"/></body></worldbody>
</mujoco>"""

START, GOAL = (-2.5, 2.8), (2.5, 2.8)  # clear of the divider, so the route is a straight shuttle


def _engine(tmp_path, seed=None, **nav):
    crate = tmp_path / "crate.xml"
    crate.write_text(CRATE)
    navigator = {"speed": 1.0, "goals": [list(GOAL)], "loop": True, "route_mode": "exact"}
    navigator.update(nav)
    engine = Engine(
        load_config_from_dict(
            {
                "sim": {"pacing": "asap", "world": str(ROOM)},
                "components": [
                    {
                        "spawn_model": {
                            "model": str(crate),
                            "pose": {"position": {"x": START[0], "y": START[1], "z": 0.25}},
                            "motion": "driven",
                        },
                        "name": "cart",
                        "components": [{"navigator": navigator}],
                    }
                ],
            },
            base_dir=tmp_path,
        )
    )
    # Before setup: the navigator draws its generator in `configure`, so a seed set afterwards
    # would never reach it.
    if seed is not None:
        engine.ctx.seed = seed
    return engine


def _core(engine):
    nav = next(p for p in engine.plugins if type(p).__name__ == "NavigatorPlugin")
    return nav._core


def _run(engine, seconds=30.0):
    """Run, returning (fraction of steps with the dwell timer armed, final x)."""
    core = _core(engine)
    model, ctx = engine.ctx.model, engine.ctx
    mid = int(
        model.body_mocapid[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ctx.entities.get("cart").body)
        ]
    )
    armed = total = 0
    for _ in range(int(seconds / ctx.dt)):
        engine.step()
        total += 1
        armed += core._dwell_until > 0.0
    return armed / total, float(ctx.data.mocap_pos[mid][0])


# -- the coercion ---------------------------------------------------------------------------------
def test_a_number_is_a_fixed_pause_and_a_pair_is_a_random_one():
    assert _dwell_pair(2.0) == (2.0, 2.0)
    assert _dwell_pair([1.0, 4.0]) == (1.0, 4.0)


def test_one_value_applies_to_every_route_point():
    assert _dwell_list(1.5, 3) == [(1.5, 1.5)] * 3
    assert _dwell_list([0.0, 3.0], 2) == [(0.0, 3.0)] * 2


def test_a_per_point_list_may_mix_scalars_and_pairs():
    """What a patrol with a pause at only SOME of its waypoints looks like, and the shape the
    shipped `walker_patrol` world writes. Requiring every entry to be nested would reject exactly
    this, and stop those worlds loading."""
    assert _dwell_list([0.0, [2.0, 4.0], 0.0, [1.0, 3.0]], 4) == [
        (0.0, 0.0),
        (2.0, 4.0),
        (0.0, 0.0),
        (1.0, 3.0),
    ]


def test_bare_numbers_are_per_point_when_the_count_is_unambiguous():
    """Three numbers on a three-point route cannot be a `[lo, hi]` pause, so they are per-point."""
    assert _dwell_list([1.0, 2.0, 3.0], 3) == [(1.0, 1.0), (2.0, 2.0), (3.0, 3.0)]


def test_nested_entries_are_per_point():
    """A bare `[lo, hi]` is ambiguous against a two-point route's per-point list, and reads as the
    random pause; nesting is how a world says the other thing."""
    assert _dwell_list([[0.0, 3.0], [1.0, 2.0]], 2) == [(0.0, 3.0), (1.0, 2.0)]


@pytest.mark.parametrize(
    "bad, message",
    [
        ([[0.0, 1.0]], "one dwell per route point"),
        ([1.0, 2.0, 3.0], "one dwell per route point"),
        (-1.0, "cannot be negative"),
        ([3.0, 1.0], "must be ordered"),
    ],
)
def test_a_malformed_dwell_is_refused(bad, message):
    with pytest.raises((ValueError, TypeError), match=message):
        _dwell_list(bad, 2)


def test_the_plugin_reports_a_malformed_dwell_before_the_run(tmp_path):
    """Refused while the config is validated -- i.e. during `Engine(...)`, before a step is taken
    and before any compute is spent on a world that would have dwelt for a nonsense time."""
    with pytest.raises(PluginError, match="dwell"):
        _engine(tmp_path, dwell=[3.0, 1.0])


# -- the behaviour --------------------------------------------------------------------------------
def test_without_a_dwell_the_mover_never_stops(tmp_path):
    engine = _engine(tmp_path)
    engine.setup()
    engine.reset()
    assert _core(engine).st.dwell == [(0.0, 0.0), (0.0, 0.0)]
    armed, _ = _run(engine)
    assert armed == 0.0


def test_a_dwell_makes_the_mover_stand_at_each_goal(tmp_path):
    """The load-bearing check. `dwell` reaching `NavState` is not the same as a pause happening --
    a field can be present and never read."""
    engine = _engine(tmp_path, seed=5, dwell=[0.0, 3.0])
    engine.setup()
    engine.reset()
    assert _core(engine).st.dwell == [(0.0, 3.0), (0.0, 3.0)]
    armed, _ = _run(engine)
    assert armed > 0.10, f"the dwell timer was armed for only {armed:.1%} of the run"


def test_the_pause_is_a_function_of_the_seed(tmp_path):
    """Which is the point of a random dwell: repetitions of one trial differ, and any one of them
    can be replayed. A pause drawn from process entropy would give neither."""

    def where(seed):
        engine = _engine(tmp_path, seed=seed, dwell=[0.0, 3.0])
        engine.setup()
        engine.reset()
        return _run(engine, seconds=20.0)[1]

    assert where(5) == pytest.approx(where(5)), "the same seed must replay the same pauses"
    assert where(5) != pytest.approx(where(9)), "a different seed must give different pauses"


def test_a_fixed_dwell_needs_no_seed(tmp_path):
    """`dwell: 2.0` is a stated pause, not a draw, so it must not depend on the seed at all."""

    def where(seed):
        engine = _engine(tmp_path, seed=seed, dwell=2.0)
        engine.setup()
        engine.reset()
        return _run(engine, seconds=20.0)[1]

    assert where(5) == pytest.approx(where(9))
    assert not np.isnan(where(5))


# -- the start's entry ----------------------------------------------------------------------------
# The route is the mover's start followed by its goals, and `dwell` has one entry per route point
# with the start's first. That entry is a wait at the start before the mover sets off, once per
# run; on a looping route it is also the dwell on coming back to the start.

AWAY = 0.05  # m from its start: the mover has set off


def _times(engine, seconds):
    """``(set-off time, times the cart crosses x = 0, lengths of its stands near its start)``.

    Set-off is the first instant the cart is ``AWAY`` from where it stood. A stand is a stretch of
    steps in which it does not move, within its arrival radius and a margin of its start, after it
    set off: on a loop, its dwell on coming back.
    """
    core = _core(engine)
    ctx = engine.ctx
    start = np.asarray(core.st.waypoints[0], dtype=float)
    set_off, crossings, stands = None, [], []
    still_since, prev = None, None
    for _ in range(int(seconds / ctx.dt)):
        engine.step()
        pos = np.asarray(core.st.pos, dtype=float)
        if set_off is None and float(np.linalg.norm(pos - start)) > AWAY:
            set_off = ctx.sim_time
        if prev is not None:
            if (prev[0] < 0.0) != (pos[0] < 0.0):
                crossings.append(ctx.sim_time)
            near = float(np.linalg.norm(pos - start)) < core.st.arrival_radius + 0.1
            still = float(np.linalg.norm(pos - prev)) < 1e-9
            if set_off is not None and near and still:
                still_since = ctx.sim_time if still_since is None else still_since
            elif still_since is not None:
                stands.append(ctx.sim_time - still_since)
                still_since = None
        prev = pos
    return set_off, crossings, stands


def _started(tmp_path, seed=0, **nav):
    engine = _engine(tmp_path, seed=seed, **nav)
    engine.setup()
    engine.reset()
    return engine


TICK = 0.06  # s: a navigator ticks at 20 Hz, so a set-off is known to within a tick or so


@pytest.mark.parametrize(
    "route_mode, tracker",
    [("exact", "waypoint"), ("plan", "waypoint"), ("plan", "pure_pursuit")],
    ids=["exact", "plan", "plan, pure pursuit"],
)
def test_a_dwell_at_the_start_delays_the_set_off_by_it(tmp_path, route_mode, tracker):
    """A per-point dwell whose start's entry is 3 s: the mover stands at its start for 3 s, then
    walks its route as one with none does, each moment 3 s later."""

    def times(start_dwell):
        engine = _started(
            tmp_path,
            loop=False,
            route_mode=route_mode,
            tracker=tracker,
            dwell=[[start_dwell] * 2, [0.0, 0.0]],
        )
        try:
            return _times(engine, 12.0)
        finally:
            engine.shutdown()

    (now, now_x, _), (late, late_x, _) = times(0.0), times(3.0)
    assert now is not None and late is not None, "the mover never set off"
    assert now < 0.2, f"with no start dwell it sets off at once, not at {now:.2f} s"
    assert late - now == pytest.approx(3.0, abs=TICK), (
        f"a 3 s dwell at the start set it off {late - now:.2f} s later"
    )
    assert len(now_x) == len(late_x) == 1
    assert late_x[0] - now_x[0] == pytest.approx(3.0, abs=TICK)


def test_a_per_point_list_with_the_start_first_shifts_the_whole_run_by_the_start_dwell(tmp_path):
    """`[dwell, 0, 0]`, one entry per route point with the start's first, on a route out and back:
    every moment of the run is the dwell later, and nothing else of it changes."""
    route = {"goals": [list(GOAL), [-1.0, GOAL[1]]], "loop": False}

    def times(start_dwell):
        engine = _started(tmp_path, dwell=[start_dwell, 0.0, 0.0], **route)
        try:
            return _times(engine, 16.0)
        finally:
            engine.shutdown()

    (now, now_x, _), (late, late_x, _) = times(0.0), times(2.5)
    assert late - now == pytest.approx(2.5, abs=TICK)
    assert len(now_x) == len(late_x) == 2, (now_x, late_x)
    for a, b in zip(now_x, late_x, strict=True):
        assert b - a == pytest.approx(2.5, abs=TICK), (now_x, late_x)


def test_a_looping_routes_dwell_on_coming_back_to_its_start_is_kept(tmp_path):
    """On a loop the start's entry is also the dwell on coming back to the start: the mover stands
    there that long before it leaves again, whether or not it waited there at the run's start."""
    engine = _started(tmp_path, loop=True, dwell=[[2.0, 2.0], [0.0, 0.0]])
    try:
        _, crossings, stands = _times(engine, 22.0)
    finally:
        engine.shutdown()
    assert len(crossings) >= 2 and stands, "the loop never came back to its start"
    assert max(stands) == pytest.approx(2.0, abs=TICK), max(stands)


def test_a_random_dwell_at_the_start_is_drawn_from_the_seed(tmp_path):
    """`[lo, hi]` at the start is drawn as every other dwell is: in its bounds, the same for the
    same seed, and another for another seed."""

    def set_off(seed):
        engine = _started(tmp_path, seed=seed, loop=False, dwell=[[1.0, 4.0], [0.0, 0.0]])
        try:
            return _times(engine, 6.0)[0]
        finally:
            engine.shutdown()

    a, b = set_off(5), set_off(9)
    assert a == set_off(5), "the same seed must draw the same wait"
    assert a != b, "another seed must draw another wait"
    for t in (a, b):
        assert 1.0 - TICK <= t <= 4.0 + TICK, t


@pytest.mark.parametrize("start_dwell", [0.0, 3.0])
def test_a_held_route_waits_its_start_dwell_from_start_route(tmp_path, start_dwell):
    """With ``autostart: false`` the wait at the start is counted from ``start_route``: the mover
    stands through the hold and the wait, then sets off along its route, never backing off first
    as if the hold had left it stuck."""
    engine = _started(
        tmp_path, loop=False, autostart=False, dwell=[[start_dwell] * 2, [0.0, 0.0]]
    )
    nav = next(p for p in engine.plugins if type(p).__name__ == "NavigatorPlugin")
    core = _core(engine)
    start = np.asarray(core.st.waypoints[0], dtype=float)
    try:
        for _ in range(int(2.0 / engine.ctx.dt)):
            engine.step()
        assert float(np.linalg.norm(np.asarray(core.st.pos) - start)) < 1e-9, "moved while held"
        released = engine.ctx.sim_time
        nav.start_route()
        set_off, behind = None, 0.0
        for _ in range(int((start_dwell + 2.0) / engine.ctx.dt)):
            engine.step()
            pos = np.asarray(core.st.pos, dtype=float)
            behind = max(behind, float(start[0] - pos[0]))  # the goal lies in +x
            if set_off is None and float(np.linalg.norm(pos - start)) > AWAY:
                set_off = engine.ctx.sim_time
    finally:
        engine.shutdown()
    assert behind < 0.01, f"backed off {behind:.2f} m on release"
    assert set_off is not None, "the mover never set off"
    assert set_off - released == pytest.approx(start_dwell + 0.1, abs=TICK + 0.05)


def test_the_wait_at_the_start_ends_on_the_tick_it_is_due(tmp_path):
    """A wait of a whole number of ticks ends on the tick it is due, not a tick later: sim time
    summed step by step lands a hair short of that instant, which must not hold the mover for
    another tick."""

    def set_off(start_dwell):
        engine = _started(tmp_path, loop=False, dwell=[[start_dwell] * 2, [0.0, 0.0]])
        try:
            return _times(engine, start_dwell + 1.0)[0]
        finally:
            engine.shutdown()

    assert set_off(3.0) - set_off(0.0) == pytest.approx(3.0, abs=0.025)


def test_a_route_with_no_goals_dwells_at_its_start_once(tmp_path):
    """With no goals the start is the route's only goal, dwelt at on arrival: the mover is held one
    dwell, not one at its start and one on arrival."""
    engine = _started(tmp_path, goals=[], loop=False, dwell=2.0)
    core = _core(engine)
    held = 0.0
    try:
        for _ in range(int(6.0 / engine.ctx.dt)):
            engine.step()
            dwelling = engine.ctx.sim_time < core._dwell_until or core._leave_at > 0.0
            held += engine.ctx.dt * dwelling
    finally:
        engine.shutdown()
    assert held == pytest.approx(2.0, abs=TICK), f"held {held:.2f} s for a dwell of 2 s"
