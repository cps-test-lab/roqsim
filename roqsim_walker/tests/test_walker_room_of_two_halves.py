"""Walkers crossing a room of two halves, split by a dividing wall with a doorway.

Each walker starts in one half, walks to the doorway's point, then on to a point in the other half
and to the far end, on a route walked as given (``route_mode: exact``):

* on its route (``steer: none``), a robot creeping across its way slower than it: it holds for the
  robot as for one standing in its way, and walks on once it has passed, rather than walking on at
  full speed and stopping dead once the robot touches it;
* steered by ``orca``, a point of its route that a standing person covers: it passes the person
  and walks on, rather than standing before them for good;
* steered by ``orca``, two walkers setting off together and pushing each other aside at the
  doorway: each goes through the doorway, rather than standing against the wall beside it.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from roqsim.config import load_config_from_dict
from roqsim.engine import Engine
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


def test_an_orca_walker_passes_a_standing_person_on_its_route(tmp_path):
    """A person stands 0.15 m from the walker's crossing point, so no place the walker may stand is
    within its arrival radius of it."""
    walker = _walker("w", 0.06, 0.5, {"steer": "orca", "stop": True})
    person = {
        "walker": {
            "walker": "MaleVisitorWalk",
            "pose": {"position": {"x": -0.07, "y": 0.07}, "orientation": {"yaw": math.pi}},
        },
        "name": "person",
        "components": [{"navigator": {"output": "walker", "speed": 0.0, "goal_endpoint": False}}],
    }
    engine = _engine(tmp_path, [walker, person])
    arrived = None
    for _ in range(int(40.0 / engine.ctx.dt)):
        engine.step()
        if _arrived(engine, "w", (0.06, -4.0)):
            arrived = float(engine.ctx.sim_time)
            break
    # Walking alone: 2 + 2.0 + 4 m at 0.5 m/s, 16 s; round the person, a few seconds more.
    assert arrived is not None and arrived < 25.0, (
        f"the walker did not get past the person to its far end (at {arrived})"
    )


def test_orca_walkers_pushed_aside_at_a_doorway_go_through_it(tmp_path):
    """Two walkers set off together from one start, a robot driving across the room beyond the
    wall; the one crossing to the left is pushed aside as they part at the doorway."""
    orca = {"steer": "orca", "stop": True}
    engine = _engine(
        tmp_path,
        [
            _walker("a", -1.5, 0.85, orca),
            _walker("b", 0.5, 0.85, orca, walker="FemaleVisitorWalk"),
            _robot([[-3.0, 0.0], [3.0, 0.0]], 0.26),
        ],
    )
    crossed = {}
    for _ in range(int(20.0 / engine.ctx.dt)):
        engine.step()
        for name in ("a", "b"):
            if name not in crossed and engine.ctx.data.xpos[_body(engine, name)][1] < WALL_Y - 0.5:
                crossed[name] = float(engine.ctx.sim_time)
        if len(crossed) == 2:
            break
    # Walking alone, either is through the doorway in under 3 s; a person parting from another
    # there takes a few seconds more, not ten.
    assert set(crossed) == {"a", "b"} and max(crossed.values()) < 10.0, (
        f"not every walker went through the doorway within 10 s: {crossed}"
    )
