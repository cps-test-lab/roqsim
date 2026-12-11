"""An odometry whose child frame sits inside a robot's static frame chain roots the chain there."""

from __future__ import annotations

import math

import numpy as np
import pytest

from roqsim.context import Endpoint
from roqsim.endpoint import value_type
from roqsim.frames import reroot_at_odometry_children
from roqsim.plugin import PluginError
from roqsim.pose import rpy_to_quat
from roqsim.types import Odometry, Transform, Transforms

#: The root's odometry the tests read: 1 m ahead, turned 0.3 rad, moving 0.5 m/s, turning 0.2 rad/s.
ROOT_ODOM = Odometry(
    np.array([1.0, 0.0, 0.5]),
    np.array(rpy_to_quat(0.0, 0.0, 0.3)),
    np.array([0.5, 0.0, 0.0]),
    np.array([0.0, 0.0, 0.2]),
)


def _static(name, namespace, *transforms):
    value = Transforms(list(transforms))
    return Endpoint(
        name=name,
        direction="out",
        namespace=namespace,
        read=lambda: value,
        backend={"ros2": {"static": True}},
    )


def _odom(namespace, child, typed=True):
    hints = {"emit_tf": True, "frame_id": "vision"}
    if child is not None:
        hints["child_frame_id"] = child
    return Endpoint(
        name="odom",
        direction="out",
        namespace=namespace,
        read=lambda: ROOT_ODOM,
        backend={"ros2": hints},
        payload_type=value_type(Odometry) if typed else None,
    )


def _chain(namespace="spot", body_at=(0.0, 0.0, 0.0)):
    # base_link -> body, body -> head (0.4 m ahead); a device's own endpoint: head -> cam.
    robot = _static(
        "frames",
        namespace,
        Transform("base_link", "body", np.array(body_at)),
        Transform("body", "head", np.array([0.4, 0.0, 0.0]), np.array(rpy_to_quat(0, 0, 0.5))),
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


def _link(ep, parent, child):
    return next(t for t in ep.read().transforms if (t.parent, t.child) == (parent, child))


def _yaw(quat):
    w, x, y, z = (float(v) for v in quat)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def test_the_path_from_the_child_up_to_the_root_is_reversed():
    robot, device = _chain()
    notes = reroot_at_odometry_children([robot, device, _odom("spot", "body")])
    assert _parents(robot, device) == {"base_link": "body", "head": "body", "cam": "head"}
    assert notes and "body -> base_link" in notes[0]


def test_a_reversed_link_is_the_same_rigid_link():
    robot, device = _chain()
    reroot_at_odometry_children([robot, device, _odom("spot", "head")])
    link = _link(robot, "head", "body")
    assert _yaw(link.rotation) == pytest.approx(-0.5)
    # body's origin seen from head: head sits 0.4 m ahead of body, turned by 0.5 rad.
    c, s = math.cos(0.5), math.sin(0.5)
    np.testing.assert_allclose(link.translation, [-0.4 * c, 0.4 * s, 0.0], atol=1e-12)


def test_a_child_two_links_down_reverses_both():
    robot, device = _chain()
    reroot_at_odometry_children([robot, device, _odom("spot", "head")])
    assert _parents(robot, device) == {"body": "head", "base_link": "body", "cam": "head"}


def test_an_identity_child_keeps_the_odometry_as_it_is():
    robot, device = _chain()
    odom = _odom("spot", "body")
    reroot_at_odometry_children([robot, device, odom])
    assert odom.read() is ROOT_ODOM


def test_an_offset_child_gets_its_own_pose_and_twist_so_the_root_stays_where_it_is():
    robot, device = _chain()
    odom = _odom("spot", "head")
    reroot_at_odometry_children([robot, device, odom])
    head = odom.read()
    c0, s0 = math.cos(0.3), math.sin(0.3)
    # head is 0.4 m ahead of the root along the root's heading, turned a further 0.5 rad.
    np.testing.assert_allclose(head.position, [1.0 + 0.4 * c0, 0.4 * s0, 0.5], atol=1e-12)
    assert _yaw(head.orientation) == pytest.approx(0.8)
    # Walking down head -> body -> base_link from there lands on the root's own pose.
    t1, t2 = _link(robot, "head", "body"), _link(robot, "body", "base_link")
    pos = np.asarray(head.position) + _rot(head.orientation) @ (
        np.asarray(t1.translation) + _rot(t1.rotation) @ np.asarray(t2.translation)
    )
    np.testing.assert_allclose(pos, ROOT_ODOM.position, atol=1e-12)
    # A point 0.4 m ahead of a base turning at 0.2 rad/s moves sideways at 0.08 m/s.
    v_root = _rot(head.orientation) @ np.asarray(head.linear)
    np.testing.assert_allclose(v_root, _rot(ROOT_ODOM.orientation) @ [0.5, 0.08, 0.0], atol=1e-12)
    np.testing.assert_allclose(head.angular, [0.0, 0.0, 0.2], atol=1e-12)


def _rot(quat) -> np.ndarray:
    w, x, y, z = (float(v) for v in quat)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def test_the_turned_chain_reads_its_endpoint_each_time():
    calls = []
    robot, device = _chain()
    original = robot.read
    robot.read = lambda: calls.append(1) or original()
    reroot_at_odometry_children([robot, device, _odom("spot", "body")])
    before = len(calls)
    robot.read()
    assert len(calls) == before + 1


def test_an_offset_child_of_an_untyped_odometry_is_refused():
    robot, device = _chain()
    with pytest.raises(PluginError, match="is no Odometry"):
        reroot_at_odometry_children([robot, device, _odom("spot", "head", typed=False)])


def test_a_child_a_sensor_mount_places_is_refused():
    robot, device = _chain()
    lidar = Endpoint(
        name="scan",
        direction="out",
        namespace="spot",
        backend={"ros2": {"frame_id": "lidar", "static_tf": {"parent": "base_link"}}},
    )
    with pytest.raises(PluginError, match="sensor mount"):
        reroot_at_odometry_children([robot, device, lidar, _odom("spot", "lidar")])


def test_a_mount_on_a_frame_that_gets_a_new_parent_is_refused():
    robot, device = _chain()
    mount = Endpoint(
        name="imu",
        direction="out",
        namespace="spot",
        backend={"ros2": {"static_tf": [{"parent": "world", "child": "base_link"}]}},
    )
    with pytest.raises(PluginError, match="base_link a new parent"):
        reroot_at_odometry_children([robot, device, mount, _odom("spot", "body")])


@pytest.mark.parametrize("child", ["base_link", "elsewhere", None])
def test_the_root_an_unplaced_frame_or_no_child_change_nothing(child):
    robot, device = _chain()
    assert reroot_at_odometry_children([robot, device, _odom("spot", child)]) == []
    assert _parents(robot, device) == {"body": "base_link", "head": "body", "cam": "head"}


def test_another_namespaces_chain_is_left_alone():
    robot, device = _chain("other")
    assert reroot_at_odometry_children([robot, device, _odom("spot", "body")]) == []
    assert _parents(robot, device)["body"] == "base_link"


def test_an_odometry_without_a_transform_still_states_its_childs_pose():
    robot, device = _chain()
    odom = _odom("spot", "head")
    del odom.backend["ros2"]["emit_tf"]
    notes = reroot_at_odometry_children([robot, device, odom])
    assert _parents(robot, device) == {"body": "base_link", "head": "body", "cam": "head"}
    c0, s0 = math.cos(0.3), math.sin(0.3)
    np.testing.assert_allclose(odom.read().position, [1.0 + 0.4 * c0, 0.4 * s0, 0.5], atol=1e-12)
    assert notes and "stated for that frame" in notes[0]


def test_an_odometry_naming_no_child_roots_the_chain_at_base_link():
    # base_link placed under another root by the robot's static frames: the transform the bridge
    # sends to base_link would give it a second parent.
    robot = _static("frames", "spot", Transform("chassis", "base_link", np.array([0.0, 0.0, 0.1])))
    reroot_at_odometry_children([robot, _odom("spot", None)])
    assert _parents(robot) == {"chassis": "base_link"}


def test_a_turned_chain_and_a_carried_odometry_name_whose_read_they_wrap():
    robot, device = _chain()
    original_robot, odom = robot.read, _odom("spot", "head")
    original_odom = odom.read
    reroot_at_odometry_children([robot, device, odom])
    assert robot.read.__wrapped__ is original_robot
    assert odom.read.__wrapped__ is original_odom


def test_a_recording_attributes_a_wrapped_read_to_its_plugin():
    from roqsim.recording import _reads_from

    class Producer:
        def frames(self):
            return Transforms([Transform("base_link", "body")])

    producer = Producer()
    robot = Endpoint(
        name="frames",
        direction="out",
        namespace="spot",
        read=producer.frames,
        backend={"ros2": {"static": True}},
    )
    reroot_at_odometry_children([robot, _odom("spot", "body")])
    assert robot.read is not producer.frames and _reads_from(robot.read, producer)
