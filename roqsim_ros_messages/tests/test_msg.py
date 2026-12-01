"""ROS 2 messages without ROS: their definitions, their defaults, and their CDR bytes (msg)."""

from __future__ import annotations

import array

import numpy as np
import pytest

from roqsim import types as T
from roqsim_ros_messages import fills, typemap
from roqsim_ros_messages import msg as M
from roqsim_ros_messages.definitions import DEFINITIONS


def _typestore():
    rosbags = pytest.importorskip("rosbags.typesys")
    return rosbags.get_typestore(rosbags.Stores.ROS2_JAZZY)


def test_the_definitions_are_ros_2_jazzys():
    ts = _typestore()
    for name, text in DEFINITIONS.items():
        assert ts.generate_msgdef(name, ros_version=2)[0] == text, name


def test_a_new_message_has_every_field_at_its_default_and_refuses_another():
    odom = M.new("nav_msgs.msg.Odometry")
    assert odom.header.frame_id == "" and odom.pose.pose.orientation.w == 0.0
    assert odom.pose.covariance == [0.0] * 36
    with pytest.raises(AttributeError, match="no field 'heading'"):
        odom.heading = 1.0
    assert M.message_class("diagnostic_msgs/msg/DiagnosticStatus").OK == 0
    with pytest.raises(M.UnknownType, match="no ROS-free definition"):
        M.new("vision_msgs.msg.Detection2DArray")


def _filled(rostype_cls, payload, msg_name, hints=None):
    message = M.new(msg_name)
    wire = typemap.lookup(rostype_cls).wire(msg_name)
    wire.fill(message, payload, fills.to_time(12.345), hints or {})
    return message


CASES = [
    (T.Odometry, T.Odometry.planar(-8.0, 0.5, 0.3, 0.26, 0.0, 0.1), "nav_msgs.msg.Odometry"),
    (T.Imu, T.Imu(linear_acceleration=np.array([0, 0, 9.81])), "sensor_msgs.msg.Imu"),
    (T.JointState, T.JointState(["l", "r"], np.array([0.1, 0.2]), np.array([1.0, 2.0])), "sensor_msgs.msg.JointState"),
    (T.LaserScan, T.LaserScan(np.array([1.0, np.inf], np.float32), -1, 1, 2, 0.1, 12), "sensor_msgs.msg.LaserScan"),
    (T.CameraInfo, T.CameraInfo(64, 48, 50.0, 50.0, 32.0, 24.0), "sensor_msgs.msg.CameraInfo"),
    (T.Image, T.Image(np.arange(24, dtype=np.uint8).reshape(2, 4, 3)), "sensor_msgs.msg.Image"),
    (T.PointCloud, T.PointCloud(np.ones((3, 3), np.float32)), "sensor_msgs.msg.PointCloud2"),
    (T.Transforms, T.Transforms([T.Transform("odom", "base_link", np.array([1.0, 2, 0]))]), "tf2_msgs.msg.TFMessage"),
    (T.Twist, T.Twist(0.2, 0, 0, 0, 0, 0.5), "geometry_msgs.msg.Twist"),
    (T.Wrench, T.Wrench(np.array([1.0, 0, 0]), np.array([0, 0, 2.0])), "geometry_msgs.msg.WrenchStamped"),
    (T.JointPositions, T.JointPositions(["a"], np.array([0.5])), "trajectory_msgs.msg.JointTrajectory"),
    (bool, True, "std_msgs.msg.Bool"),
    (float, 1.25, "std_msgs.msg.Float64"),
]


@pytest.mark.parametrize("cls,payload,name", CASES, ids=[c[2] for c in CASES])
def test_the_bytes_are_what_an_independent_cdr_reader_reads(cls, payload, name):
    """Filled by the bridge's own converter, serialised here, read back by rosbags: every field."""
    ts = _typestore()
    message = _filled(cls, payload, name, {"frame_id": "base", "frame_prefix": "r1"})
    raw = M.serialize(message)
    back = ts.deserialize_cdr(raw, M.canonical(name))
    again = ts.serialize_cdr(back, M.canonical(name))
    assert len(raw) % 4 == 0  # padded to whole words, as the middleware sends a message
    assert bytes(again) + b"\x00" * (len(raw) - len(again)) == raw
    if hasattr(back, "header"):
        assert (back.header.stamp.sec, back.header.stamp.nanosec) == (12, 345000000)


def test_sequences_take_arrays_lists_and_bytes_alike():
    scan = M.new("sensor_msgs.msg.LaserScan")
    scan.ranges = array.array("f", [1.0, 2.0])
    as_array = M.serialize(scan)
    scan.ranges = [1.0, 2.0]
    assert M.serialize(scan) == as_array
    scan.ranges = np.array([1.0, 2.0], np.float32)
    assert M.serialize(scan) == as_array


def test_the_sensor_encoding_agrees_with_the_generic_one():
    from roqsim_ros_messages import ros_messages as rm

    scan = T.LaserScan(np.array([1.0, 2.0], np.float32), -1, 1, 2, 0.1, 12)
    assert rm.encode(rm.LASER_SCAN, scan, 12.345, {}) == M.serialize(
        _filled(T.LaserScan, scan, "sensor_msgs.msg.LaserScan")
    )
