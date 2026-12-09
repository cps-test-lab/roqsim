"""An odometry whose child frame sits inside a robot's static frame chain roots the chain there."""

from __future__ import annotations

import math

import numpy as np
import pytest

from roqsim.context import Endpoint
from roqsim.frames import reroot_at_odometry_children
from roqsim.pose import rpy_to_quat
from roqsim.types import Transform, Transforms


def _static(name, namespace, *transforms):
    value = Transforms(list(transforms))
    return Endpoint(
        name=name,
        direction="out",
        namespace=namespace,
        read=lambda: value,
        backend={"ros2": {"static": True}},
    )


def _odom(namespace, child):
    hints = {"emit_tf": True, "frame_id": "vision"}
    if child is not None:
        hints["child_frame_id"] = child
    return Endpoint(name="odom", direction="out", namespace=namespace, backend={"ros2": hints})


def _chain(namespace="spot"):
    # base_link -> body (offset and turned), body -> head; a device's own endpoint: head -> cam.
    robot = _static(
        "frames",
        namespace,
        Transform("base_link", "body", np.array([0.1, 0.0, 0.2]), np.array(rpy_to_quat(0, 0, 0.5))),
        Transform("body", "head", np.array([0.4, 0.0, 0.0])),
    )
    device = _static("frames", namespace, Transform("head", "cam", np.array([0.0, 0.03, 0.0])))
    return robot, device


def _parents(*endpoints) -> dict[str, str]:
    out: dict[str, str] = {}
    for ep in endpoints:
        for t in ep.read().transforms:
            assert t.child not in out, f"{t.child} has two parents"
            out[t.child] = t.parent
    return out


def _pose_in(ep, parent, child):
    t = next(t for t in ep.read().transforms if (t.parent, t.child) == (parent, child))
    w, x, y, z = t.rotation
    return np.asarray(t.translation), 2 * math.atan2(z, w)


def test_the_path_from_the_child_up_to_the_root_is_reversed():
    robot, device = _chain()
    notes = reroot_at_odometry_children([robot, device, _odom("spot", "body")])
    assert _parents(robot, device) == {"base_link": "body", "head": "body", "cam": "head"}
    assert notes and "body -> base_link" in notes[0]


def test_a_reversed_link_is_the_same_rigid_link():
    robot, device = _chain()
    reroot_at_odometry_children([robot, device, _odom("spot", "body")])
    pos, yaw = _pose_in(robot, "body", "base_link")
    assert yaw == pytest.approx(-0.5)
    # base_link's origin, seen from body: body sits at (0.1, 0, 0.2) turned by 0.5 rad.
    c, s = math.cos(0.5), math.sin(0.5)
    want = -np.array([c * 0.1 + s * 0.0, -s * 0.1 + c * 0.0, 0.2])
    np.testing.assert_allclose(pos, want, atol=1e-12)


def test_a_child_two_links_down_reverses_both():
    robot, device = _chain()
    reroot_at_odometry_children([robot, device, _odom("spot", "head")])
    assert _parents(robot, device) == {"body": "head", "base_link": "body", "cam": "head"}


@pytest.mark.parametrize("child", ["base_link", "elsewhere", None])
def test_the_root_an_unplaced_frame_or_no_child_change_nothing(child):
    robot, device = _chain()
    assert reroot_at_odometry_children([robot, device, _odom("spot", child)]) == []
    assert _parents(robot, device) == {"body": "base_link", "head": "body", "cam": "head"}


def test_another_namespaces_chain_is_left_alone():
    robot, device = _chain("other")
    assert reroot_at_odometry_children([robot, device, _odom("spot", "body")]) == []
    assert _parents(robot, device)["body"] == "base_link"
