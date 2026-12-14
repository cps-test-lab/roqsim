"""Walkers crossing a room of two halves, split by a dividing wall with a doorway.

Each walker starts in one half, walks to the doorway's point, then on to a point in the other half
and to the far end:

* on its route (``steer: none``), a robot creeping across its way slower than it: it holds for the
  robot as for one standing in its way, and walks on once it has passed, rather than walking on at
  full speed and stopping dead once the robot touches it; and it does so for a robot that slowed
  to that creep behind a wall, out of its sight, which it never saw giving way;
* a model steering a mover on a route walked as given (``route_mode: exact``) is refused at load:
  the model pushes it off the given legs, past a wall or round a body, and no planner brings it
  back;
* a route point inside the body of someone standing is reported, and not counted as reached for
  that;
* steered on a planned route passed on crossing each point (``route_mode: plan``, ``tracker:
  pure_pursuit``), the way the refusal names, a walker gets past someone standing on its route
  point and arrives, and walkers pushed aside at the doorway both cross it.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from roqsim.config import load_config_from_dict
from roqsim.engine import Engine
from roqsim.plugin import PluginError
from roqsim.presence import entity_geoms

#: A TurtleBot's shape: a low base that collides, a slim tower that does not.
ROBOT = """<mujoco model="robot">
  <worldbody><body name="base">
    <geom name="base" type="cylinder" size=".164 .03" pos="0 0 .049"/>
    <geom name="tower" type="cylinder" size=".03 .15" pos="0 0 .25" contype="0" conaffinity="0"/>
  </body></worldbody>
</mujoco>"""

#: The dividing wall along y = 2, 1.0 m high and 0.2 m thick, with a 1.2 m doorway at x = 0.5.
WALL_Y, DOOR_X, DOOR_W = 2.0, 0.5, 1.2
START = (0.5, 4.0)


def _divider():
    half = DOOR_W / 2.0
    return [
        {
            "box": {
                "prefix": f"divider{i}_",
                "pose": {"position": {"x": (lo + hi) / 2.0, "y": WALL_Y}},
                "size": [hi - lo, 0.2, 1.0],
                "motion": "static",
            },
            "name": f"divider{i}",
        }
        for i, (lo, hi) in enumerate(((-5.0, DOOR_X - half), (DOOR_X + half, 5.0)))
    ]


def _walker(name, cross_x, speed, avoidance, walker="MaleVisitorWalk"):
    """A walker from the start through the doorway's point to ``(cross_x, 0)`` and on to
    ``(cross_x, -4)``."""
    return {
        "walker": {
            "walker": walker,
            "pose": {
                "position": {"x": START[0], "y": START[1]},
                "orientation": {"yaw": -math.pi / 2},
            },
        },
        "name": name,
        "components": [
            {
                "navigator": {
                    "output": "walker",
                    "speed": speed,
                    "goals": [[DOOR_X, WALL_Y], [cross_x, 0.0], [cross_x, -4.0]],
                    "route_mode": "exact",
                    "arrival_radius": 0.25,
                    "avoidance": avoidance,
                    "goal_endpoint": False,
                }
            }
        ],
    }


def _robot(goals, speed):
    """A robot driven along ``goals`` from the first, at ``speed``, through whatever is there."""
    return {
        "spawn_model": {
            "model": "robot.xml",
            "prefix": "r_",
            "motion": "driven",
            "pose": {"position": {"x": goals[0][0], "y": goals[0][1]}},
        },
        "name": "robot",
        "components": [
            {
                "navigator": {
                    "output": "mocap",
                    "speed": speed,
                    "route_mode": "exact",
                    "arrival_radius": 0.01,
                    "avoidance": {"stop": False},
                    "recovery": {"enabled": False},
                    "goals": goals,
                }
            }
        ],
    }


def _engine(tmp_path, components):
    (tmp_path / "robot.xml").write_text(ROBOT)
    engine = Engine(
        load_config_from_dict(
            {"sim": {"pacing": "asap", "timestep": 0.01}, "components": [*_divider(), *components]},
            base_dir=tmp_path,
        )
    )
    engine.ctx.seed = 1
    engine.setup()
    engine.reset()
    return engine


def _body(engine, name):
    model = engine.ctx.model
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, engine.ctx.entities.get(name).body)


def _solid(engine, name):
    model = engine.ctx.model
    return [
        g
        for g in entity_geoms(model, engine.ctx.entities.get(name), strict=False)
        if model.geom_contype[g] or model.geom_conaffinity[g]
    ]


def _arrived(engine, name, end, radius=0.3):
    xy = engine.ctx.data.xpos[_body(engine, name)][:2]
    return float(np.linalg.norm(xy - np.asarray(end))) < radius


def test_a_walker_on_its_route_holds_for_a_slower_robot_crossing_its_way(tmp_path):
    """The robot creeps east across the walker's way at 0.16 m/s, in its sight from the start; the
    walker comes through the doorway at 1.14 m/s."""
    walker = _walker("w", -0.36, 1.14, {"steer": "none", "stop": True, "sidestep": False})
    engine = _engine(tmp_path, [walker, _robot([[-1.0, 0.7], [3.0, 0.7]], 0.16)])
    model, data = engine.ctx.model, engine.ctx.data
    mine, its = _solid(engine, "w"), _solid(engine, "robot")
    gap, arrived = np.inf, None
    for k in range(int(16.0 / engine.ctx.dt)):
        engine.step()
        if k % 5 == 0:
            gap = min(
                gap,
                *(mujoco.mj_geomDistance(model, data, a, b, 2.0, None) for a in mine for b in its),
            )
        if arrived is None and _arrived(engine, "w", (-0.36, -4.0)):
            arrived = float(engine.ctx.sim_time)
    assert gap > 0.0, f"the walker and the robot touched ({gap:.3f} m)"
    assert arrived is not None, "the walker never arrived once the robot had passed"


#: A mocap body moved through keyframes ``[t, x, y]``, written beside the world by the test: a
#: robot whose speed changes, which a navigator at one speed cannot give.
MOVER = """import mujoco
import numpy as np
from roqsim.plugin import Plugin


class Keyframed(Plugin):
    def validate_config(self, config):
        return []

    def configure(self, ctx):
        body = mujoco.mj_name2id(ctx.model, mujoco.mjtObj.mjOBJ_BODY, self.config["body"])
        self._mocap = int(ctx.model.body_mocapid[body])
        self._keys = np.array(self.config["keys"], dtype=float)

    def pre_step(self, ctx):
        t, k = float(ctx.sim_time) + ctx.dt, self._keys
        ctx.data.mocap_pos[self._mocap][:2] = (np.interp(t, k[:, 0], k[:, 1]),
                                               np.interp(t, k[:, 0], k[:, 2]))
"""


def test_a_walker_holds_for_a_robot_that_slowed_to_a_creep_out_of_its_sight(tmp_path):
    """The robot drives at 0.8 m/s behind a tall wall, slows to 0.19 m/s while still hidden, and
    comes out creeping across the walker's way. The walker never saw it slow, so it has not seen it
    give way: it holds for it as for any slow crosser, rather than going first into it."""
    (tmp_path / "mover.py").write_text(MOVER)
    wait, slowed, x_slow, fast, creep, y = 3.0, 4.3, -1.0, 0.8, 0.19, 0.7
    keys = [
        [0.0, x_slow - fast * slowed, y],
        [slowed, x_slow, y],
        [slowed + 40.0, x_slow + creep * 40.0, y],
    ]
    walker = _walker("w", -0.36, 1.14, {"steer": "none", "stop": True, "sidestep": False})
    nav = walker["components"][0]["navigator"]
    nav["goals"] = [list(START), *nav["goals"]]  # it stands `wait` s at its start first
    nav["dwell"] = [0.0, wait, 0.0, 0.0, 0.0]
    hide = {  # 2.2 m high, from x = -3.1 to -0.55 just above the robot's way
        "box": {
            "prefix": "hide_",
            "pose": {"position": {"x": -1.825, "y": 0.95}},
            "size": [2.55, 0.1, 2.2],
            "motion": "static",
        },
        "name": "hide",
    }
    robot = {
        "spawn_model": {
            "model": "robot.xml",
            "prefix": "r_",
            "motion": "driven",
            "pose": {"position": {"x": keys[0][1], "y": y}},
        },
        "name": "robot",
    }
    engine = _engine(
        tmp_path, [walker, robot, hide, {"mover.py:Keyframed": {"body": "r_base", "keys": keys}}]
    )
    model, data = engine.ctx.model, engine.ctx.data
    mine, its = _solid(engine, "w"), _solid(engine, "robot")
    gap, arrived = np.inf, None
    for k in range(int(19.0 / engine.ctx.dt)):
        engine.step()
        if k % 5 == 0:
            gap = min(
                gap,
                *(mujoco.mj_geomDistance(model, data, a, b, 2.0, None) for a in mine for b in its),
            )
        if arrived is None and _arrived(engine, "w", (-0.36, -4.0)):
            arrived = float(engine.ctx.sim_time)
    assert gap > 0.0, f"the walker and the robot touched ({gap:.3f} m)"
    assert arrived is not None, "the walker never arrived once the robot had passed"


def test_a_walker_does_not_read_a_slowing_it_did_not_see_as_giving_way(tmp_path):
    """A robot drives north at 0.8 m/s behind a tall wall, slows to 0.19 m/s while hidden, and
    comes out creeping towards the walker's way, the walker walking east and getting there first.
    It never saw the robot slow, so the robot is not slowing for it as far as it can tell: soon
    after the robot is perceived it slows for it, rather than speeding up as if the robot were
    giving way."""
    (tmp_path / "mover.py").write_text(MOVER)
    slowed, y_slow, fast, creep = 3.0, -0.75, 0.8, 0.19
    keys = [
        [0.0, 0.0, y_slow - fast * slowed],
        [slowed, 0.0, y_slow],
        [slowed + 40.0, 0.0, y_slow + creep * 40.0],
    ]
    walker = {
        "walker": {"walker": "MaleVisitorWalk", "pose": {"position": {"x": -4.5, "y": 0.0}}},
        "name": "w",
        "components": [
            {
                "navigator": {
                    "output": "walker",
                    "speed": 1.14,
                    "route_mode": "exact",
                    "goals": [[4.0, 0.0]],
                    "avoidance": {"steer": "none", "stop": True, "sidestep": False},
                }
            }
        ],
    }
    hide = {  # 2.2 m high, from x = -2.05 to -0.35 beside the walker's way
        "box": {
            "prefix": "hide_",
            "pose": {"position": {"x": -1.2, "y": -0.6}},
            "size": [1.7, 0.1, 2.2],
            "motion": "static",
        },
        "name": "hide",
    }
    robot = {
        "spawn_model": {
            "model": "robot.xml",
            "prefix": "r_",
            "motion": "driven",
            "pose": {"position": {"x": 0.0, "y": keys[0][2]}},
        },
        "name": "robot",
    }
    engine = _engine(
        tmp_path, [walker, robot, hide, {"mover.py:Keyframed": {"body": "r_base", "keys": keys}}]
    )
    body = _body(engine, "w")
    xs = {}
    for k in range(int(4.5 / engine.ctx.dt)):
        engine.step()
        if k % 5 == 0:
            xs[round(float(engine.ctx.sim_time), 2)] = float(engine.ctx.data.xpos[body][0])
    times = sorted(xs)

    def speed(t):  # over 0.1 s ending at t
        a = min(times, key=lambda u: abs(u - t + 0.1))
        b = min(times, key=lambda u: abs(u - t))
        return (xs[b] - xs[a]) / (b - a)

    # By 3.35 s the robot has been in sight long enough to be perceived. 0.6 s on, the walker is
    # slowing for it; one that read the robot's unseen slowing as giving way speeds up instead.
    at, later = speed(3.35), speed(3.95)
    assert later < at - 0.1, (
        f"the walker went from {at:.2f} to {later:.2f} m/s for a robot it never saw slow down"
    )


def test_a_walker_holds_for_a_robot_it_sees_slow_to_a_creep_across_its_way(tmp_path):
    """A robot drives north at 0.8 m/s in the walker's sight, slows to 0.19 m/s before the walker's
    way and creeps on across it, the walker walking east and getting there first. Slowing down is
    not a robot giving way -- only a walker that looks out for crossers itself gives way -- so the
    walker holds for it as for any slower crosser, rather than going first into it."""
    (tmp_path / "mover.py").write_text(MOVER)
    slowed, y_slow, fast, creep = 2.6, -0.75, 0.8, 0.19
    keys = [
        [0.0, 0.0, y_slow - fast * slowed],
        [slowed, 0.0, y_slow],
        [slowed + 40.0, 0.0, y_slow + creep * 40.0],
    ]
    walker = {
        "walker": {"walker": "MaleVisitorWalk", "pose": {"position": {"x": -4.5, "y": 0.0}}},
        "name": "w",
        "components": [
            {
                "navigator": {
                    "output": "walker",
                    "speed": 1.14,
                    "route_mode": "exact",
                    "goals": [[4.0, 0.0]],
                    "avoidance": {"steer": "none", "stop": True, "sidestep": False},
                }
            }
        ],
    }
    robot = {
        "spawn_model": {
            "model": "robot.xml",
            "prefix": "r_",
            "motion": "driven",
            "pose": {"position": {"x": 0.0, "y": keys[0][2]}},
        },
        "name": "robot",
    }
    engine = _engine(
        tmp_path, [walker, robot, {"mover.py:Keyframed": {"body": "r_base", "keys": keys}}]
    )
    model, data = engine.ctx.model, engine.ctx.data
    mine, its = _solid(engine, "w"), _solid(engine, "robot")
    gap, arrived = np.inf, None
    for k in range(int(22.0 / engine.ctx.dt)):
        engine.step()
        if k % 5 == 0:
            gap = min(
                gap,
                *(mujoco.mj_geomDistance(model, data, a, b, 2.0, None) for a in mine for b in its),
            )
        if arrived is None and _arrived(engine, "w", (4.0, 0.0)):
            arrived = float(engine.ctx.sim_time)
    assert gap > 0.0, f"the walker and the robot touched ({gap:.3f} m)"
    assert arrived is not None, "the walker never arrived once the robot had passed"


def _person(name, x, y):
    """Someone standing: a walker whose navigator never moves it."""
    return {
        "walker": {
            "walker": "MaleVisitorWalk",
            "pose": {"position": {"x": x, "y": y}, "orientation": {"yaw": math.pi}},
        },
        "name": name,
        "components": [{"navigator": {"output": "walker", "speed": 0.0, "goal_endpoint": False}}],
    }


def test_a_model_steering_a_mover_on_an_exact_route_is_refused(tmp_path):
    """orca pushes a walker off its legs, and an exact route has no planner to take it round the
    wall or the body it was pushed past: the world is refused, naming the way that works."""
    walker = _walker("w", -1.5, 0.85, {"steer": "orca", "stop": True})
    with pytest.raises(PluginError, match=r"route_mode: plan"):
        _engine(tmp_path, [walker])


def test_a_route_point_inside_someone_standing_is_reported_and_not_reached(tmp_path):
    """Someone stands 0.15 m from a walker's crossing point, so the point is inside their body: the
    walker says so, once, and the point is not counted as reached while it cannot get to it."""
    walker = _walker("w", 0.06, 0.5, {"steer": "orca", "stop": True})
    walker["components"][0]["navigator"]["route_mode"] = "plan"
    engine = _engine(tmp_path, [walker, _person("person", -0.07, 0.07)])
    for _ in range(int(25.0 / engine.ctx.dt)):
        engine.step()
    said = [e for e in engine.ctx.events.all() if e["event"] == "goal_covered"]
    assert len(said) == 1 and said[0]["by"] == ["person"], said
    assert said[0]["goal"] == [0.06, 0.0]
    _, finished, goals_left, _, _ = engine.ctx.blackboard.get("nav:w").status()
    assert not finished and goals_left == 2, f"the covered point counted as reached ({goals_left})"


def _planned(walker):
    """``walker`` on the way the refusal names: its route planned, each point passed on crossing."""
    nav = walker["components"][0]["navigator"]
    nav["route_mode"], nav["tracker"] = "plan", "pure_pursuit"
    return walker


def _alone(goals, speed):
    """How long walking the route from the start takes at ``speed``, alone and straight."""
    pts = np.array([START, *goals], dtype=float)
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) / speed


def test_a_planned_orca_walker_gets_past_someone_standing_on_its_route_point(tmp_path):
    """The same person and point as above, the walker steered by orca on a planned route: it passes
    the point beside the person and arrives, within 8 s of walking alone."""
    walker = _planned(_walker("w", 0.06, 0.5, {"steer": "orca", "stop": True}))
    engine = _engine(tmp_path, [walker, _person("person", -0.07, 0.07)])
    bound = _alone([[DOOR_X, WALL_Y], [0.06, 0.0], [0.06, -4.0]], 0.5) + 8.0
    arrived = None
    for _ in range(int(bound / engine.ctx.dt)):
        engine.step()
        if _arrived(engine, "w", (0.06, -4.0)):
            arrived = float(engine.ctx.sim_time)
            break
    assert arrived is not None, f"the walker did not get past the person within {bound:.1f} s"


def test_planned_orca_walkers_pushed_aside_at_the_doorway_both_cross_it(tmp_path):
    """Two walkers set off together from one start at 0.85 m/s and part at the doorway, a robot
    driving across below it: each crosses the dividing wall within 4 s of walking alone to it."""
    a = _planned(_walker("a", -1.5, 0.85, {"steer": "orca", "stop": True}))
    b = _planned(_walker("b", 0.5, 0.85, {"steer": "orca", "stop": True}, "FemaleVisitorWalk"))
    engine = _engine(tmp_path, [a, b, _robot([[-3.0, 0.0], [3.0, 0.0]], 0.26)])
    below = WALL_Y - 0.3
    bound = (START[1] - below) / 0.85 + 4.0
    crossed = {}
    for _ in range(int(bound / engine.ctx.dt)):
        engine.step()
        for name in ("a", "b"):
            if name not in crossed and engine.ctx.data.xpos[_body(engine, name)][1] < below:
                crossed[name] = float(engine.ctx.sim_time)
        if len(crossed) == 2:
            break
    assert set(crossed) == {"a", "b"}, f"within {bound:.1f} s only {sorted(crossed)} crossed"
    ends = {"a": (-1.5, -4.0), "b": (0.5, -4.0)}
    late = _alone([[DOOR_X, WALL_Y], [-1.5, 0.0], [-1.5, -4.0]], 0.85) + 8.0
    while engine.ctx.sim_time < late and not all(_arrived(engine, n, e) for n, e in ends.items()):
        engine.step()
    assert all(_arrived(engine, n, e) for n, e in ends.items()), (
        f"not both arrived past the wall within {late:.1f} s"
    )


def test_a_route_sent_exact_to_a_steered_walker_is_named_once(tmp_path, caplog):
    """A route sent exact is walked as given, so the model steering the walker does not steer it
    there: the navigator says so, once however many such routes it is sent."""
    walker = _planned(_walker("w", 0.5, 0.5, {"steer": "orca", "stop": True}))
    engine = _engine(tmp_path, [walker])
    handle = engine.ctx.blackboard.get("nav:w:handle")
    with caplog.at_level("WARNING", logger="roqsim_nav.plugins.navigator"):
        for goal in ((0.5, 3.0), (0.5, 2.5)):
            handle.send_goals([goal], exact=True)
            for _ in range(5):
                engine.step()
    said = [r for r in caplog.records if "sent exact" in r.getMessage()]
    assert len(said) == 1, [r.getMessage() for r in said]
