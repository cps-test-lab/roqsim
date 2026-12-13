"""``spot_locomotion``'s endpoints: declared on its methods, typed, and wired to the policy."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from roqsim_quadruped.policy import DEFAULT_POLICY

from roqsim.config import load_config_from_dict
from roqsim.engine import Engine
from roqsim.introspection import get_plugin_details
from roqsim.types import JointState, Odometry

POLICY = os.environ.get("SPOT_POLICY_PATH") or str(DEFAULT_POLICY)


def test_the_endpoints_are_neutral_types():
    rows = {row["name"]: row for row in get_plugin_details("spot_locomotion")["endpoints"]}
    assert set(rows) == {"cmd_vel", "odom", "joint_states", "stand", "sit", "motor_power", "posture"}
    assert rows["cmd_vel"]["payload"] == "Twist"
    assert [(p["name"], p["unit"]) for p in rows["cmd_vel"]["params"]] == [
        ("vx", "m/s"),
        ("vy", "m/s"),
        ("wz", "rad/s"),
    ]
    assert rows["odom"]["payload"] == "Odometry"
    assert rows["joint_states"]["payload"] == "JointState"
    assert [(p["name"], p["type"]) for p in rows["motor_power"]["params"]] == [("on", "bool")]
    assert rows["posture"]["payload"] == "Posture"


@pytest.mark.skipif(
    not Path(POLICY).exists(),
    reason=f"no Spot policy at {POLICY}: python -m roqsim_quadruped.policy.fetch_policy",
)
def test_cmd_vel_reaches_the_policy_and_odom_reads_the_base():
    world = {
        "sim": {"timestep": 0.002},
        "components": [
            {
                "spawn_robot": {"model": "spot", "prefix": "r_", "default_plugins": False},
                "name": "r",
                "components": [{"spot_locomotion": {}}],
            }
        ],
    }
    engine = Engine(load_config_from_dict(world, base_dir=Path(".")))
    engine.setup()
    engine.reset()
    try:
        eps = {e.name: e for e in engine.ctx.interface.all() if e.owner == "r"}
        loco = next(p for p in engine.plugins if p.entity == "r")
        eps["cmd_vel"].write({"vx": 0.3, "vy": 0.1})
        engine.step()
        assert loco._cmd.tolist() == pytest.approx([0.3, 0.1, 0.0])
        odom = eps["odom"].read()
        assert isinstance(odom, Odometry) and odom.position[2] > 0.3
        joints = eps["joint_states"].read()
        assert isinstance(joints, JointState) and len(joints.names) == 12
    finally:
        engine.shutdown()


@pytest.mark.skipif(
    not Path(POLICY).exists(),
    reason=f"no Spot policy at {POLICY}: python -m roqsim_quadruped.policy.fetch_policy",
)
def test_the_drivers_odometry_frames_root_the_frame_tree_at_body():
    # spot_ros2 with tf_root and preferred_odom_frame `vision`: vision -> body -> {base_link, head}.
    ids = {"odom": {"frame_id": "vision", "child_frame_id": "body"}}
    world = {
        "sim": {"timestep": 0.002},
        "components": [
            {
                "spawn_robot": {"model": "spot", "namespace": "spot"},
                "name": "robot",
                "components": [{"spot_locomotion": {"frame_ids": ids}}],
            }
        ],
    }
    engine = Engine(load_config_from_dict(world, base_dir=Path(".")))
    engine.setup()
    try:
        eps = engine.ctx.interface.all()
        odom = next(e for e in eps if e.name == "odom" and e.producer.endswith("spot_locomotion"))
        assert odom.backend["ros2"]["frame_id"] == "vision"
        assert odom.backend["ros2"]["child_frame_id"] == "body"
        parents = {"body": "vision"}
        links = {}
        for ep in eps:
            hints = ep.backend.get("ros2")
            if not (isinstance(hints, dict) and hints.get("static")):
                continue
            for t in ep.read().transforms:
                assert t.child not in parents, f"{t.child} has two parents"
                parents[t.child] = t.parent
                links[(t.parent, t.child)] = t
        assert parents["base_link"] == "body" and parents["head"] == "body"
        assert parents["frontleft"] == "head" and parents["left"] == "body"
        # The turned link is the same identity it was.
        link = links[("body", "base_link")]
        assert tuple(link.translation) == pytest.approx((0.0, 0.0, 0.0), abs=1e-9)
        assert abs(float(link.rotation[0])) == pytest.approx(1.0, abs=1e-9)
    finally:
        engine.shutdown()


@pytest.mark.skipif(
    not Path(POLICY).exists(),
    reason=f"no Spot policy at {POLICY}: python -m roqsim_quadruped.policy.fetch_policy",
)
def test_an_odometry_child_away_from_the_root_keeps_every_frame_where_it_is():
    # `head` sits ahead of and above `base_link`: the odometry states head's pose, and walking the
    # turned chain back down from it lands on the base the planar handle reports.
    ids = {"odom": {"child_frame_id": "head"}}
    world = {
        "sim": {"timestep": 0.002},
        "components": [
            {
                "spawn_robot": {"model": "spot", "namespace": "spot"},
                "name": "robot",
                "components": [{"spot_locomotion": {"frame_ids": ids}}],
            }
        ],
    }
    engine = Engine(load_config_from_dict(world, base_dir=Path(".")))
    engine.setup()
    engine.reset()
    try:
        handle = engine.ctx.blackboard.get("robot:robot")
        handle.drive(0.5, 0.0, 0.3)
        for _ in range(500):
            engine.step()
        eps = engine.ctx.interface.all()
        odom = next(e for e in eps if e.name == "odom" and e.producer.endswith("spot_locomotion"))
        links = {
            (t.parent, t.child): t
            for e in eps
            if isinstance(e.backend.get("ros2"), dict) and e.backend["ros2"].get("static")
            for t in e.read().transforms
        }
        head = odom.read()
        pos, rot = np.asarray(head.position, dtype=float), _matrix(head.orientation)
        for parent, child in (("head", "body"), ("body", "base_link")):
            t = links[(parent, child)]
            pos, rot = pos + rot @ np.asarray(t.translation), rot @ _matrix(t.rotation)
        x, y, _yaw, _vx, _vy, _w, z = handle.read_odom()
        np.testing.assert_allclose(pos, (x, y, z), atol=1e-9)
    finally:
        engine.shutdown()


def _matrix(quat) -> np.ndarray:
    w, x, y, z = (float(v) for v in quat)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
