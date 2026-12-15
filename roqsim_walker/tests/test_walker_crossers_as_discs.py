"""A walker on its route judges a robot crossing its way as a disc of the robot's own radius.

The model (``roqsim_nav.caution``, ``CautionProbe.clearance``): the walker and the crosser as discs,
the least gap edge to edge between them predicted within the horizon from the crosser's perceived
velocity, held constant; the walker takes the highest speed that keeps ``margin`` of it. So a wider
robot is given as much room at the edge as a narrow one, which judging centre to centre does not.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from roqsim.config import load_config_from_dict
from roqsim.engine import Engine
from roqsim.presence import entity_geoms


def _robot(radius):
    return f"""<mujoco model="robot">
  <worldbody><body name="base">
    <geom name="base" type="cylinder" size="{radius} .03" pos="0 0 .049"/>
    <geom name="tower" type="cylinder" size=".03 .15" pos="0 0 .25" contype="0" conaffinity="0"/>
  </body></worldbody>
</mujoco>"""


def _run(tmp_path, radius, robot_speed, walker_speed=1.14):
    """A walker walking east from (-4, 0) and a robot of ``radius`` crossing its way north at
    x = 0, timed to reach the walker's line as the walker would reach the robot's; ``(least gap
    between their bodies, when the walker arrived)``."""
    (tmp_path / "robot.xml").write_text(_robot(radius))
    reach = 4.0 / walker_speed
    start = min(2.0, 0.8 * robot_speed * reach)
    walker = {
        "walker": {"walker": "MaleVisitorWalk", "pose": {"position": {"x": -4.0, "y": 0.0}}},
        "name": "w",
        "components": [
            {
                "navigator": {
                    "output": "walker",
                    "speed": walker_speed,
                    "goals": [[4.0, 0.0]],
                    "route_mode": "exact",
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
            "pose": {"position": {"x": 0.0, "y": -start}, "orientation": {"yaw": np.pi / 2}},
        },
        "name": "robot",
        "components": [
            {
                "navigator": {
                    "output": "mocap",
                    "speed": robot_speed,
                    "route_mode": "exact",
                    "arrival_radius": 0.01,
                    "avoidance": {"stop": False},
                    "recovery": {"enabled": False},
                    "goals": [[0.0, -start], [0.0, 3.0]],
                    "dwell": [0.0, reach - start / robot_speed, 0.0],
                }
            }
        ],
    }
    engine = Engine(
        load_config_from_dict(
            {"sim": {"pacing": "asap", "timestep": 0.01}, "components": [walker, robot]},
            base_dir=tmp_path,
        )
    )
    engine.ctx.seed = 1
    engine.setup()
    engine.reset()
    model, data = engine.ctx.model, engine.ctx.data

    def solid(name):
        ent = engine.ctx.entities.get(name)
        return [
            g
            for g in entity_geoms(model, ent, strict=False)
            if model.geom_contype[g] or model.geom_conaffinity[g]
        ]

    mine, its = solid("w"), solid("robot")
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, engine.ctx.entities.get("w").body)
    gap, arrived = np.inf, None
    for k in range(int((reach + 14.0) / engine.ctx.dt)):
        engine.step()
        if k % 5 == 0:
            gap = min(
                gap,
                *(mujoco.mj_geomDistance(model, data, a, b, 2.0, None) for a in mine for b in its),
            )
        if arrived is None and abs(float(data.xpos[body][0]) - 4.0) < 0.3:
            arrived = float(engine.ctx.sim_time)
    return gap, arrived


@pytest.mark.parametrize(
    ("radius", "robot_speed"),
    [(0.164, 0.16), (0.3, 0.16), (0.45, 0.16), (0.3, 0.3)],
)
def test_a_walker_keeps_its_margin_from_the_edge_of_a_robot_of_any_radius(
    tmp_path, radius, robot_speed
):
    """Robots of a TurtleBot's radius and wider, creeping or slow, crossing ahead of a walker at
    1.14 m/s: the walker's body stays at least 0.35 m from the robot's whatever its radius, and the
    walker arrives once it has passed."""
    gap, arrived = _run(tmp_path, radius, robot_speed)
    assert gap >= 0.35, f"the walker passed {gap:.3f} m from a robot {radius} m in radius"
    assert arrived is not None, "the walker never arrived once the robot had passed"
