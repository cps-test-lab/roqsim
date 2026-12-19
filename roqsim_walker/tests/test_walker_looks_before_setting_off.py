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


def _engine(tmp_path, mocap=False):
    """The encounter; with ``mocap``, the walker is a pose-written mover that perceives as it."""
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
                    "goals": [[0.5, 2.0], list(CROSSING), list(GOAL)],
                    "route_mode": "plan",
                    "tracker": "pure_pursuit",
                    "arrival_radius": 0.25,
                    "goal_endpoint": False,
                    "avoidance": {"steer": "orca", "stop": True},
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
    stand, near = [0.1, -0.3], [0.233, -0.31]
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
                    "speed": 0.24,
                    "yaw_rate": 10.0,
                    "route_mode": "exact",
                    "arrival_radius": 0.01,
                    "avoidance": {"stop": False},
                    "recovery": {"enabled": False},
                    "goals": [stand, near, [0.233, 3.69]],
                    "dwell": [0.0, 6.2, 0.0, 0.0],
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
    """``(gap, off, held, at)``: the least gap between the walker's body and the robot's, how far
    the walker came off its route below the doorway, whether orca held it, and where it ended."""
    model, data = engine.ctx.model, engine.ctx.data
    solid = lambda g: model.geom_contype[g] or model.geom_conaffinity[g]  # noqa: E731
    entities = engine.ctx.entities
    mine = [g for g in entity_geoms(model, entities.get("pedestrian"), strict=False) if solid(g)]
    its = [g for g in entity_geoms(model, entities.get("robot"), strict=False) if solid(g)]
    body = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, engine.ctx.entities.get("pedestrian").body
    )
    nav = engine.ctx.blackboard.get("nav:pedestrian")
    gap, off, held = np.inf, 0.0, False
    for k in range(int(seconds / engine.ctx.dt)):
        engine.step()
        if k % 5:
            continue
        near = min(mujoco.mj_geomDistance(model, data, a, b, 1.0, None) for a in mine for b in its)
        gap = min(gap, near)
        x, y = data.xpos[body][:2]
        if y < 1.0:
            off = max(off, abs(float(x) - CROSSING[0]))
        held = held or bool(nav._avoid.holds(nav._agent))
    return gap, off, held, data.xpos[body][:2].copy()


@pytest.fixture
def engine(tmp_path):
    engine = _engine(tmp_path)
    yield engine
    engine.shutdown()


def test_a_walker_pushed_off_its_route_does_not_set_off_back_into_a_slower_robot(engine):
    gap, off, held, at = _run(engine, 25.0)
    # The encounter happened as it is meant to: orca held the walker and pushed it off its route.
    assert held, "orca never held the walker for the robot"
    assert off > 0.7, f"the walker came only {off:.2f} m off its route"
    assert gap > 0.0, f"the walker walked into the robot ({-gap * 1000:.0f} mm into it)"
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
