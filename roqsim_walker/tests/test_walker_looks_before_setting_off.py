"""A walker orca pushed off its route while it gave way to a robot looks before it sets off back.

The encounter: a walker comes through a doorway at 1.03 m/s on a planned route that turns at a
crossing point 2 m below the doorway. A robot standing beside the crossing point holds the walker
up, and orca backs it away from the robot, off its route, turned away from the robot. The robot
then creeps towards the doorway at 0.24 m/s, slower than the walker, across the walker's way back
to its route. Turned away for longer than it keeps a thing in mind, the walker has forgotten the
robot by the time orca lets it go: it must not set off back into it, and it must still arrive.
"""

from __future__ import annotations

import math
import types

import mujoco
import numpy as np
import pytest

from roqsim.config import load_config_from_dict
from roqsim.engine import Engine
from roqsim.presence import entity_geoms

#: A TurtleBot 4 as a walker meets one: the base its feet can touch and above it, visual only, the
#: shell, the lidar, the camera bracket, the four tower standoffs and the sensor plate.
ROBOT = """<mujoco model="robot">
  <default><default class="visual"><geom contype="0" conaffinity="0" group="2"/></default></default>
  <worldbody><body name="base">
    <geom name="base" type="cylinder" size=".164 .03" pos="0 0 .049"/>
    <geom class="visual" type="cylinder" size=".164 .05" pos="0 0 .05"/>
    <geom class="visual" type="cylinder" size=".150 .014" pos="0 0 .115"/>
    <geom class="visual" type="cylinder" size=".036 .025" pos="0 0 .16"/>
    <geom class="visual" type="box" size=".012 .04 .03" pos="-.118 0 .165"/>
    <geom class="visual" type="cylinder" size=".008 .09" pos=".031 .114 .252"/>
    <geom class="visual" type="cylinder" size=".008 .09" pos=".031 -.114 .252"/>
    <geom class="visual" type="cylinder" size=".008 .09" pos="-.076 .091 .252"/>
    <geom class="visual" type="cylinder" size=".008 .09" pos="-.076 -.091 .252"/>
    <geom class="visual" type="cylinder" size=".15 .004" pos="0 0 .346"/>
  </body></worldbody>
</mujoco>"""

#: A pose-written mover a person's size, which cannot turn on the spot while it holds.
MOVER = """<mujoco model="mover">
  <worldbody><body name="body">
    <geom name="body" type="cylinder" size=".23 .85" pos="0 0 .85"/>
  </body></worldbody>
</mujoco>"""

#: What a walker perceives, given to a mover that is no walker.
PERCEPTION = {"eye_height": 1.64, "fov": 75.0, "memory": 4.0, "reaction": 0.4}

#: The walker's route: through a doorway at (0.5, 2), to its crossing point and on.
CROSSING = (-0.2, 0.0)
GOAL = (-0.2, -4.0)


def _engine(
    tmp_path, mocap=False, creep=0.24, dwell=6.2, steer="orca", robot_at=None, goals=None
):
    """The encounter; with ``mocap``, the walker is a pose-written mover that perceives as it. The
    robot stands ``dwell`` s, then creeps at ``creep`` m/s."""
    (tmp_path / "robot.xml").write_text(ROBOT)
    (tmp_path / "mover.xml").write_text(MOVER)
    wall = {"size": [0.2, 0.2, 1.0], "motion": "static"}
    walker = {
        "walker": {
            "walker": "MaleVisitorWalk",
            "skin": False,
            "pose": {"position": {"x": 0.5, "y": 4.0}, "orientation": {"yaw": -math.pi / 2}},
        },
        "name": "pedestrian",
        "components": [
            {
                "navigator": {
                    "output": "walker",
                    "speed": 1.03,
                    "goals": goals or [[0.5, 2.0], list(CROSSING), list(GOAL)],
                    "route_mode": "plan",
                    "tracker": "pure_pursuit",
                    "arrival_radius": 0.25,
                    "goal_endpoint": False,
                    "avoidance": {"steer": steer, "stop": True},
                }
            }
        ],
    }
    if mocap:
        nav = {**walker["components"][0]["navigator"], "output": "mocap", "perception": PERCEPTION}
        walker = {
            "spawn_model": {
                "model": "mover.xml",
                "prefix": "m_",
                "motion": "driven",
                "pose": walker["walker"]["pose"],
            },
            "name": "pedestrian",
            "components": [{"navigator": nav}],
        }
    # It stands beside the crossing point while the walker comes and is pushed aside, then creeps
    # on across the walker's way back, towards the doorway.
    stand, near, end = [0.1, -0.3], [0.233, -0.31], [0.233, 3.69]
    if robot_at is not None:  # standing away from the walker's way, for good
        stand = list(robot_at)
        near, end = [stand[0], stand[1] + 0.01], [stand[0], stand[1] + 0.02]
    robot = {
        "spawn_model": {
            "model": "robot.xml",
            "prefix": "r_",
            "motion": "driven",
            "pose": {"position": {"x": stand[0], "y": stand[1]}},
        },
        "name": "robot",
        "components": [
            {
                "navigator": {
                    "output": "mocap",
                    "speed": creep,
                    "yaw_rate": 10.0,
                    "route_mode": "exact",
                    "arrival_radius": 0.01,
                    "avoidance": {"stop": False},
                    "recovery": {"enabled": False},
                    "goals": [stand, near, end],
                    "dwell": [0.0, dwell, 0.0, 0.0],
                }
            }
        ],
    }
    # A dividing wall at y = 2 with a 1.2 m doorway centred at x = 0.5.
    divider = {
        "boxes": {
            "instances": [
                {**wall, "pose": {"position": {"x": -2.55, "y": 2.0}}, "size": [4.9, 0.2, 1.0]},
                {**wall, "pose": {"position": {"x": 3.05, "y": 2.0}}, "size": [3.9, 0.2, 1.0]},
            ]
        },
        "name": "divider",
    }
    engine = Engine(
        load_config_from_dict(
            {
                "sim": {"world": "empty_room", "pacing": "asap", "timestep": 0.01},
                "components": [divider, walker, robot],
            },
            base_dir=tmp_path,
        )
    )
    engine.ctx.seed = 1
    engine.setup()
    engine.reset()
    return engine


def _run(engine, seconds):
    """``(gap, off, held, at, blind)``: the least gap between the walker's body and the robot's,
    how far the walker came off its route below the doorway, whether orca held it, where it ended,
    and the first time it walked towards the robot within 1.5 m without perceiving it (``None``
    for never)."""
    model, data = engine.ctx.model, engine.ctx.data
    solid = lambda g: model.geom_contype[g] or model.geom_conaffinity[g]  # noqa: E731
    entities = engine.ctx.entities
    mine = [g for g in entity_geoms(model, entities.get("pedestrian"), strict=False) if solid(g)]
    its = [g for g in entity_geoms(model, entities.get("robot"), strict=False) if solid(g)]
    body = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, engine.ctx.entities.get("pedestrian").body
    )
    nav = engine.ctx.blackboard.get("nav:pedestrian")
    gap, off, held, blind = np.inf, 0.0, False, None
    robot = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, entities.get("robot").body)
    last = data.xpos[body][:2].copy()
    for k in range(int(seconds / engine.ctx.dt)):
        engine.step()
        if k % 5:
            continue
        here, there = data.xpos[body][:2].copy(), data.xpos[robot][:2]
        v = (here - last) / (5 * engine.ctx.dt)
        last = here
        towards = there - here
        dist = float(np.linalg.norm(towards))
        names = nav._caution.owner_names
        seen = any(names.get(o) == "robot" for o in (nav._caution.perceived or ()))
        if held and blind is None and dist < 1.5 and not seen and v @ towards / dist > 0.02:
            blind = float(engine.ctx.sim_time)
        near = min(mujoco.mj_geomDistance(model, data, a, b, 1.0, None) for a in mine for b in its)
        gap = min(gap, near)
        x, y = data.xpos[body][:2]
        if y < 1.0:
            off = max(off, abs(float(x) - CROSSING[0]))
        held = held or bool(nav._avoid.holds(nav._agent))
    return gap, off, held, data.xpos[body][:2].copy(), blind


@pytest.fixture
def engine(tmp_path):
    engine = _engine(tmp_path)
    yield engine
    engine.shutdown()


def test_a_walker_pushed_off_its_route_does_not_set_off_back_into_a_slower_robot(engine):
    gap, off, held, at, blind = _run(engine, 25.0)
    # The encounter happened as it is meant to: orca held the walker and pushed it off its route.
    assert held, "orca never held the walker for the robot"
    assert off > 0.7, f"the walker came only {off:.2f} m off its route"
    assert gap > 0.0, f"the walker walked into the robot ({-gap * 1000:.0f} mm into it)"
    # Nor did it set off towards the robot before it had perceived it again.
    assert blind is None, f"at {blind:.2f} s it walked towards the robot it did not perceive"
    assert np.linalg.norm(at - np.array(GOAL)) < 0.5, f"the walker ended at {at.round(2)}"


def test_a_mover_that_cannot_turn_on_the_spot_is_not_held_to_look(tmp_path):
    """The same encounter for a pose-written mover that perceives as a walker does: its output
    stands still in a hold, so it would never come to face the way it leaves by. It is not held
    to look, and does not stand there for good with no failure."""
    engine = _engine(tmp_path, mocap=True)
    try:
        model, data = engine.ctx.model, engine.ctx.data
        nav = engine.ctx.blackboard.get("nav:pedestrian")
        body = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, engine.ctx.entities.get("pedestrian").body
        )
        seconds, last, moved = 30.0, None, 0.0
        for k in range(int(seconds / engine.ctx.dt)):
            engine.step()
            if k % 10:
                continue
            at = data.xpos[body][:2].copy()
            if last is None or np.linalg.norm(at - last) > 1e-4:
                moved = float(engine.ctx.sim_time)
            last = at
        ended = nav._state.done or bool(nav._core.failure)
        assert ended or moved > seconds - 5.0, (
            f"it stood from {moved:.1f} s to the end of the run, neither arrived nor failed"
        )
    finally:
        engine.shutdown()


def test_a_look_as_long_as_a_person_looks_becomes_a_hold_it_reports(engine):
    """A way that stays out of view -- as a model swinging it about would keep it -- never lets the
    walker walk off unseen: past its memory, as long as a person would look, the look is a hold,
    said once as the event ``look_held``, and a wait the waiting rule bounds."""
    nav = engine.ctx.blackboard.get("nav:pedestrian")
    for _ in range(int(1.0 / engine.ctx.dt)):
        engine.step()
    events = []
    said = types.SimpleNamespace(emit=lambda who, what, **kw: events.append((who, what, kw)))
    nav._end_look()
    nav._setting_off = True  # as its model lets it go
    memory, start = nav._sight.memory, float(engine.ctx.sim_time)
    looked = []
    for k in range(int((memory + 1.0) / 0.05)):
        yaw = float(nav._state.yaw)
        behind = np.array([math.cos(yaw + math.pi), math.sin(yaw + math.pi)])  # always behind it
        nav._core.pref_vel = behind
        at = types.SimpleNamespace(sim_time=start + 0.05 * k, events=said)
        looked.append(nav._looks_first(at, behind, False))
    assert all(looked), "it walked off along a way it had not seen"
    held = [e for e in events if e[1] == "look_held"]
    assert len(held) == 1 and held[0][0] == "pedestrian", f"it said {held}"
    assert held[0][2]["seconds"] == pytest.approx(memory, abs=0.06)


def test_a_look_counts_as_waiting_under_the_waiting_rule(engine, monkeypatch):
    """Every tick it turns to look is a tick it waits, as the waiting rule counts waiting: its
    progress clock is rebased then, never left to run into a recovery."""
    nav = engine.ctx.blackboard.get("nav:pedestrian")
    looks, waits = [], []
    looks_first, wait = nav._looks_first, nav._wait

    def record_look(*a, **k):
        looks.append(looks_first(*a, **k))
        return looks[-1]

    def record_wait(ctx, waiting):
        waits.append((looks[-1] if len(looks) == len(waits) + 1 else None, waiting))
        return wait(ctx, waiting)

    monkeypatch.setattr(nav, "_looks_first", record_look)
    monkeypatch.setattr(nav, "_wait", record_wait)
    _run(engine, 14.0)
    looked = [waiting for look, waiting in waits if look]
    assert looked, "it never turned to look"
    assert all(looked), f"{looked.count(False)} of {len(looked)} ticks of its look were no wait"


def _contact(engine, seconds):
    """The first contact between the walker's body and the robot's as ``(t, walker, robot)``, the
    speed (m/s) at which each closes on the other then, or ``None`` for none."""
    model, data = engine.ctx.model, engine.ctx.data
    solid = lambda g: model.geom_contype[g] or model.geom_conaffinity[g]  # noqa: E731
    entities = engine.ctx.entities
    mine = [g for g in entity_geoms(model, entities.get("pedestrian"), strict=False) if solid(g)]
    its = [g for g in entity_geoms(model, entities.get("robot"), strict=False) if solid(g)]
    wb, rb = (
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, entities.get(n).body)
        for n in ("pedestrian", "robot")
    )
    lw, lr = data.xpos[wb][:2].copy(), data.xpos[rb][:2].copy()
    for k in range(int(seconds / engine.ctx.dt)):
        engine.step()
        if k % 5:
            continue
        w, r = data.xpos[wb][:2].copy(), data.xpos[rb][:2].copy()
        vw, vr = (w - lw) / (5 * engine.ctx.dt), (r - lr) / (5 * engine.ctx.dt)
        lw, lr = w, r
        if min(mujoco.mj_geomDistance(model, data, a, b, 1.0, None) for a in mine for b in its) > 0:
            continue
        u = (r - w) / max(float(np.linalg.norm(r - w)), 1e-6)
        return float(engine.ctx.sim_time), float(vw @ u), float(-vr @ u)
    return None


#: The grid of the encounter: how fast the robot creeps (m/s) and how long it stands first (s).
CREEPS = (0.18, 0.30, 0.36)
DWELLS = (5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0)
#: The cells where a walker that does not look before it sets off touches the robot not at all:
#: every one of the slowest robot, and two more. In every other cell such a walker walks into it.
CLEAR_BEFORE = {(0.18, d) for d in DWELLS} | {(0.30, 6.5), (0.36, 5.0)}


@pytest.mark.parametrize("creep,dwell", [(c, d) for c in CREEPS for d in DWELLS])
def test_over_the_grid_no_contact_is_the_walkers_and_none_is_new(tmp_path, creep, dwell):
    """Over robots creeping at 0.18 to 0.36 m/s after standing 5 to 8 s: the walker never walks
    into the robot (a contact is the walker's where it closes on the robot at 0.05 m/s or more),
    and where a walker that does not look touches the robot not at all, nothing touches.

    Two cells keep a contact, the robot's: at 0.30 m/s after 5.0 s and 0.36 m/s after 7.5 s, orca
    backs the walker against the dividing wall beside the doorway, facing away; once orca lets it
    go it turns to look while the robot, which never gives way, creeps on, and the robot reaches
    it within the reaction time after it came into view, as the walker steps away (6 and 16 mm)."""
    engine = _engine(tmp_path, creep=creep, dwell=dwell)
    try:
        contact = _contact(engine, 25.0)
    finally:
        engine.shutdown()
    if contact is None:
        return
    t, walker, robot = contact
    assert walker < 0.05, f"at {t:.2f} s the walker walked into the robot at {walker:.2f} m/s"
    assert (creep, dwell) not in CLEAR_BEFORE, (
        f"at {t:.2f} s the robot drove into the walker ({robot:.2f} m/s), where none touched before"
    )


def test_it_never_stands_to_look_while_what_it_perceives_comes_at_it(tmp_path):
    """The fastest robot of the grid comes at the walker while it looks: orca's step away from
    what it perceives coming at it wins over standing to look."""
    engine = _engine(tmp_path, creep=0.36, dwell=6.0)
    try:
        nav = engine.ctx.blackboard.get("nav:pedestrian")
        looks_first, both = nav._looks_first, []

        def record(ctx, wanted, model_holds):
            away = nav._approached()
            looked = looks_first(ctx, wanted, model_holds)
            if away:
                both.append(looked)
            return looked

        nav._looks_first = record
        _run(engine, 16.0)
        assert both, "it never perceived the robot coming at it"
        assert not any(both), f"it stood to look on {sum(both)} ticks the robot came at it"
    finally:
        engine.shutdown()


def _never_looks(engine, seconds):
    """Every tick ``seconds`` long: whether the walker stood to look."""
    nav = engine.ctx.blackboard.get("nav:pedestrian")
    looks_first, looked = nav._looks_first, []

    def record(*args):
        looked.append(looks_first(*args))
        return looked[-1]

    nav._looks_first = record
    _run(engine, seconds)
    return sum(looked)


def test_a_walker_with_nobody_near_never_looks_at_its_corners(tmp_path):
    """Through the doorway and round a right-angled corner, the robot standing far away: its model
    holds and pushes it for nobody, so it never stands to look at the corner."""
    goals = [[0.5, 2.0], [0.5, 0.0], [-3.5, 0.0]]
    engine = _engine(tmp_path, robot_at=(4.0, -4.0), goals=goals)
    try:
        assert _never_looks(engine, 12.0) == 0, "it stood to look with nobody near"
    finally:
        engine.shutdown()


def test_a_walker_steered_by_give_way_never_looks(tmp_path):
    """give_way holds a held walker still, so it cannot have drifted to face away: the encounter
    under give_way has the walker never stand to look."""
    engine = _engine(tmp_path, steer="give_way")
    try:
        assert _never_looks(engine, 16.0) == 0, "a give_way walker stood to look"
    finally:
        engine.shutdown()


def test_a_field_of_view_narrower_than_the_way_it_looks_along_is_refused_at_load(tmp_path):
    """A field of view no wider than the half width of the path its body sweeps, where it stands
    short of a thing (37 degrees for a walker), would never show it its way: the world is refused."""
    import roqsim_walker.output as walker_output

    narrow = {**walker_output.WALKER_PERCEPTION, "fov": 30.0}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(walker_output.WalkerOutput, "perception", narrow)
        with pytest.raises(Exception) as err:
            _engine(tmp_path)
    assert "perception.fov" in str(err.value)


def test_a_give_way_walker_with_that_field_of_view_still_loads(tmp_path):
    """give_way never has a walker look, so a field of view that narrow refuses no such world."""
    import roqsim_walker.output as walker_output

    narrow = {**walker_output.WALKER_PERCEPTION, "fov": 30.0}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(walker_output.WalkerOutput, "perception", narrow)
        _engine(tmp_path, steer="give_way").shutdown()
