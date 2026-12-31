"""Spot's legs on TF, as spot_ros2 publishes them: spot_description's links, each in its parent.

The expected origins are spot_description's joint origins (rai-opensource/spot_description @
156d1802bfb117f219dbfce7597d283d5fabc968, spot_description/urdf/spot_macro.xacro): a link sits at
its joint's origin in its parent, turned by the joint's angle. The robot is posed without stepping,
so no walking policy is needed (``spot_locomotion`` is switched off).
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

from roqsim.config import load_config_from_dict
from roqsim.engine import Engine

#: spot_macro.xacro joint origins: the child link's origin in its parent link.
ORIGINS = {
    ("body", "front_left_hip"): (0.29785, 0.055, 0.0),
    ("body", "front_right_hip"): (0.29785, -0.055, 0.0),
    ("body", "rear_left_hip"): (-0.29785, 0.055, 0.0),
    ("body", "rear_right_hip"): (-0.29785, -0.055, 0.0),
    ("front_left_hip", "front_left_upper_leg"): (0.0, 0.110945, 0.0),
    ("front_right_hip", "front_right_upper_leg"): (0.0, -0.110945, 0.0),
    ("rear_left_hip", "rear_left_upper_leg"): (0.0, 0.110945, 0.0),
    ("rear_right_hip", "rear_right_upper_leg"): (0.0, -0.110945, 0.0),
    ("front_left_upper_leg", "front_left_lower_leg"): (0.025, 0.0, -0.3205),
    ("front_right_upper_leg", "front_right_lower_leg"): (0.025, 0.0, -0.3205),
    ("rear_left_upper_leg", "rear_left_lower_leg"): (0.025, 0.0, -0.3205),
    ("rear_right_upper_leg", "rear_right_lower_leg"): (0.025, 0.0, -0.3205),
}


@pytest.fixture(scope="module")
def spot():
    world = {
        "sim": {"timestep": 0.002},
        "components": [
            {
                "spawn_robot": {"model": "spot", "namespace": "spot"},
                "name": "robot",
                "components": [{"spot_locomotion": {}, "enabled": False}],
            }
        ],
    }
    engine = Engine(load_config_from_dict(world, base_dir=Path(".")))
    engine.setup()
    engine.reset()
    m, d = engine.ctx.model, engine.ctx.data
    d.qpos[m.jnt_qposadr[m.joint("fl_kn").id]] = -1.5  # bend one knee
    mujoco.mj_forward(m, d)
    yield engine
    engine.shutdown()


def _links(engine) -> dict:
    ep = next(e for e in engine.ctx.interface.all() if e.name == "links")
    return {(t.parent, t.child): t for t in ep.read().transforms}


def test_every_leg_link_is_published_under_spot_description_names(spot):
    assert set(_links(spot)) == set(ORIGINS)


def test_each_link_sits_at_its_joint_origin(spot):
    for pair, t in _links(spot).items():
        np.testing.assert_allclose(t.translation, ORIGINS[pair], atol=1e-6, err_msg=str(pair))


def test_a_bent_knee_turns_the_lower_leg_about_y(spot):
    t = _links(spot)[("front_left_upper_leg", "front_left_lower_leg")]
    w, x, y, z = t.rotation
    assert abs(x) < 1e-9 and abs(z) < 1e-9
    assert 2 * np.arctan2(y, w) == pytest.approx(-1.5, abs=1e-6)


def test_every_frame_of_the_robot_has_one_parent(spot):
    parents: dict[str, str] = {}
    for ep in spot.ctx.interface.all():
        hints = ep.backend.get("ros2")
        if not isinstance(hints, dict) or not (hints.get("static") or hints.get("tf")):
            continue
        for t in ep.read().transforms:
            assert t.child not in parents, f"{t.child} has two parents"
            parents[t.child] = t.parent
    assert parents["front_left_hip"] == "body" and parents["body"] == "base_link"
