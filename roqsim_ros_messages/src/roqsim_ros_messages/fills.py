"""The converters that fill a ROS 2 message from a neutral payload, whichever kind of message it is.

Each fills a message in place by its attributes: an ``rclpy`` message in the bridge, a ROS-free one
(:mod:`roqsim_ros_messages.msg`) in an export. A nested message it builds -- a ``TransformStamped``,
a ``Quaternion``, a ``PointField`` -- is made with :func:`roqsim_ros_messages.msg.new` of the same kind
as the message, or as the stamp, it was handed, so the two never mix. The bridge's registry
(``roqsim_ros_bridge.registry``) registers them for the hand-built endpoints it serves, and the type
table (:mod:`roqsim_ros_messages.typemap`) for the declared ones.
"""

from __future__ import annotations

import array
import dataclasses
import math

import numpy as np

from roqsim import types as T

from . import ros_messages as rm
from .msg import new
from .ros_messages import namespaced

#: Keys of the 6-DOF odometry payload (see :func:`make_tf`).
ODOM6_KEYS = ("x", "y", "z", "qx", "qy", "qz", "qw", "vx", "vy", "vz", "wx", "wy", "wz")


def odometry_pose(payload) -> tuple[np.ndarray, np.ndarray] | None:
    """``(position, (w, x, y, z))`` of an :class:`~roqsim.types.Odometry`, else ``None``."""
    if isinstance(payload, T.Odometry):
        return np.asarray(payload.position), np.asarray(payload.orientation)
    return None


def frame(hints: dict, key: str, default: str) -> str:
    """Frame id from a hint, prefixed by the namespace unless global (:func:`namespaced`)."""
    return namespaced(hints.get("frame_prefix", ""), hints.get(key, default))


def to_time(t: float, like=None):
    """Sim seconds as a ``builtin_interfaces/Time``, of the kind of *like*."""
    sec, nanosec = rm.stamp(t)
    return new("builtin_interfaces.msg.Time", like, sec=sec, nanosec=nanosec)


def yaw_to_quat(yaw: float, like=None):
    return new("geometry_msgs.msg.Quaternion", like, z=math.sin(yaw * 0.5), w=math.cos(yaw * 0.5))


def is_odom6(payload) -> bool:
    """Is this the 6-DOF odometry payload rather than the planar tuple?"""
    return hasattr(payload, "keys") and "qw" in payload


def as_f32(values) -> array.array:
    """A ``float32[]`` field's value: ``array.array`` from the numpy buffer, accepted on every distro."""
    return array.array("f", np.ascontiguousarray(values, dtype=np.float32).tobytes())


def as_f64(values) -> array.array:
    return array.array("d", np.ascontiguousarray(values, dtype=np.float64).tobytes())


def fill_scan(msg, payload, stamp, hints: dict) -> None:
    msg.header.stamp = stamp
    # Generic fallback only: every lidar producer sets frame_id (defaulting to its site). A
    # robot-specific name here would stamp one robot's scan in another's frame.
    msg.header.frame_id = frame(hints, "frame_id", rm.DEFAULT_FRAME[rm.LASER_SCAN])
    fields = rm.scan_fields(payload)
    for key in ("angle_min", "angle_max", "angle_increment", "range_min", "range_max"):
        setattr(msg, key, fields[key])
    # float32[] slot from the numpy buffer -- one C-level copy, no per-ray Python float boxing.
    # inf == "no return", which LaserScan permits.
    msg.ranges = as_f32(fields["ranges"])


def fill_pointcloud(msg, payload, stamp, hints: dict) -> None:
    # payload: anything with .points, an (N, 3) float32 array of XYZ in the sensor frame; the layout
    # is roqsim_ros_messages.ros_messages.pointcloud_fields'.
    fields = rm.pointcloud_fields(payload.points)
    msg.header.stamp = stamp
    msg.header.frame_id = frame(hints, "frame_id", rm.DEFAULT_FRAME[rm.POINT_CLOUD2])
    msg.height = fields["height"]
    msg.width = fields["width"]
    msg.fields = [
        new(
            "sensor_msgs.msg.PointField",
            msg,
            name=name,
            offset=offset,
            datatype=datatype,
            count=count,
        )
        for name, offset, datatype, count in fields["fields"]
    ]
    msg.is_bigendian = fields["is_bigendian"]
    msg.point_step = fields["point_step"]
    msg.row_step = fields["row_step"]
    msg.data = fields["data"]
    msg.is_dense = fields["is_dense"]


def fill_battery_state(msg, payload, stamp, hints: dict) -> None:
    """A robot's energy state (``roqsim.plugins.energy_monitor.EnergyReport``).

    The message a real platform publishes, so a stack that already watches a battery needs no change.
    Two of its conventions are load-bearing and easy to get wrong: an unknown value is ``NaN``, not
    zero (a zero voltage reads as a dead pack), and ``percentage`` is a FRACTION in [0, 1] rather
    than a percent. A producer with no configured capacity reports the charge fields as unknown
    instead of inventing a full battery.

    ``current`` is negative while discharging -- the sign REP 145's battery message uses for current
    leaving the pack -- so a consumer plotting it sees a drain rather than a charge.
    """
    kind = type(msg)
    unknown = float("nan")
    known_charge = payload.charge_fraction >= 0.0
    msg.header.stamp = stamp
    msg.header.frame_id = frame(hints, "frame_id", "base_link")
    msg.voltage = float(payload.voltage) if payload.voltage > 0.0 else unknown
    msg.current = -float(payload.current_a) if payload.voltage > 0.0 else unknown
    msg.charge = (
        float(payload.capacity_wh * payload.charge_fraction / payload.voltage)
        if known_charge and payload.voltage > 0.0
        else unknown
    )
    msg.capacity = (
        float(payload.capacity_wh / payload.voltage)
        if payload.capacity_wh > 0.0 and payload.voltage > 0.0
        else unknown
    )
    msg.design_capacity = msg.capacity
    msg.percentage = float(payload.charge_fraction) if known_charge else unknown
    msg.power_supply_status = (
        kind.POWER_SUPPLY_STATUS_NOT_CHARGING
        if payload.depleted
        else kind.POWER_SUPPLY_STATUS_DISCHARGING
    )
    msg.power_supply_health = (
        kind.POWER_SUPPLY_HEALTH_DEAD if payload.depleted else kind.POWER_SUPPLY_HEALTH_GOOD
    )
    msg.power_supply_technology = kind.POWER_SUPPLY_TECHNOLOGY_UNKNOWN
    msg.present = True
    # The integral itself -- the number a paper actually quotes -- has no field here and is not
    # smuggled into one that means something else. A consumer that needs joules reads the endpoint's
    # payload in process, or the plugin's blackboard reader.


def _status_value(value) -> str:
    """One reading as the string a ``diagnostic_msgs/KeyValue`` carries.

    ``repr`` for a float rather than a rounded format: the value is read back out of a recording and
    compared with a threshold, so it round-trips exactly, and a non-finite reading stays ``inf`` or
    ``nan``. Booleans are the lowercase spelling every parser already takes, instead of Python's
    ``True``.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def fill_diagnostic_status(msg, payload, stamp, hints: dict) -> None:
    """A whole structured report, as the named readings a recording can hold side by side.

    Each field of the payload dataclass becomes one ``KeyValue`` keyed by the field's own name, in
    declaration order, so a string field and a flag reach a recorded table, which no primitive topic
    can carry and no reduction over a published series can reconstruct. The converter knows no
    producer's field names; a report maps here through its row in :mod:`roqsim_ros_messages.typemap`.

    ``level`` is always ``OK``: these are readings, and a level above it would be a verdict about
    them, which is a threshold the experiment states rather than the substrate. ``name``,
    ``hardware_id`` and ``message`` come from hints, so a consumer can tell two monitors of one world
    apart.
    """
    if not dataclasses.is_dataclass(payload) or isinstance(payload, type):
        raise TypeError(
            "diagnostic_msgs.msg.DiagnosticStatus publishes the fields of a dataclass report, got "
            f"{type(payload).__name__}"
        )
    msg.level = type(msg).OK
    msg.name = str(hints.get("name", ""))
    msg.message = str(hints.get("message", ""))
    msg.hardware_id = str(hints.get("hardware_id", ""))
    msg.values = [
        new(
            "diagnostic_msgs.msg.KeyValue",
            msg,
            key=f.name,
            value=_status_value(getattr(payload, f.name)),
        )
        for f in dataclasses.fields(payload)
    ]


def fill_point_stamped(msg, payload, stamp, hints: dict) -> None:
    """A point, from either an ``(x, y, z)`` sequence or any payload carrying ``.x``/``.y``/``.z``.

    Both shapes because a producer of a point usually has more to say than the point -- a contact
    report carries what kind of contact it was and how spread out -- and the message can only carry
    the centre. Reading the attributes off the richer payload keeps the producer's own type intact.
    """
    if hasattr(payload, "x"):
        x, y, z = payload.x, payload.y, payload.z
    else:
        x, y, z = payload
    msg.header.stamp = stamp
    msg.header.frame_id = frame(hints, "frame_id", "world")
    msg.point.x, msg.point.y, msg.point.z = float(x), float(y), float(z)


# One converter serves colour and depth alike (and any future mono/IR stream) via the `encoding`
# hint -- no per-stream message-filling code needed in a robot package. The fields, their checks and
# the codecs are roqsim_ros_messages.ros_messages'.
def fill_image(msg, payload, stamp, hints: dict) -> None:
    # payload: a raw (H, W[, C]) numpy array (uint8 rgb8, or float32 32FC1 depth, ...).
    fields = rm.image_fields(payload, hints.get("encoding", "rgb8"))
    msg.header.stamp = stamp
    msg.header.frame_id = frame(hints, "frame_id", rm.DEFAULT_FRAME[rm.IMAGE])
    for key, value in fields.items():
        setattr(msg, key, value)


def fill_compressed_image(msg, payload, stamp, hints: dict) -> None:
    # payload: the SAME array `fill_image` publishes for this stream. One neutral payload, two wire
    # formats -- a producer offers both by declaring a second endpoint and nothing else, and needs no
    # codec of its own.
    msg.header.stamp = stamp
    msg.header.frame_id = frame(hints, "frame_id", rm.DEFAULT_FRAME[rm.COMPRESSED_IMAGE])
    fields = rm.compressed_image_fields(payload, hints.get("encoding", "rgb8"), hints)
    msg.format = fields["format"]
    msg.data = fields["data"]


def fill_camera_info(msg, payload, stamp, hints: dict) -> None:
    # payload: a CameraInfo, or anything with its fields (width, height, fx, fy, cx, cy, d).
    msg.header.stamp = stamp
    msg.header.frame_id = frame(hints, "frame_id", rm.DEFAULT_FRAME[rm.CAMERA_INFO])
    for key, value in rm.camera_info_fields(payload).items():
        setattr(msg, key, value)


def make_tf(payload, stamp, frame_id: str, child_frame_id: str):
    """The transform an odometry payload implies, ``frame_id -> child_frame_id``, as a
    ``TransformStamped`` of the stamp's kind.

    The payload is an Odometry (roqsim.types), or either untyped odom shape: planar ``(x, y, yaw, v,
    vy, w[, z])``, the optional trailing z being the base height so a legged robot's base_link renders
    at its true elevation; or the 6-DOF :data:`ODOM6_KEYS` mapping, whose full rotation is carried
    through rather than flattened to yaw, or TF would stand a banking drone upright.
    """
    tf = new("geometry_msgs.msg.TransformStamped", stamp)
    tf.header.stamp = stamp
    tf.header.frame_id = frame_id
    tf.child_frame_id = child_frame_id
    pose = odometry_pose(payload)
    if pose is not None:
        position, (w, x, y, z) = pose
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = (
            float(v) for v in position
        )
        tf.transform.rotation = new(
            "geometry_msgs.msg.Quaternion", stamp, x=float(x), y=float(y), z=float(z), w=float(w)
        )
        return tf
    if is_odom6(payload):
        tf.transform.translation.x = float(payload["x"])
        tf.transform.translation.y = float(payload["y"])
        tf.transform.translation.z = float(payload["z"])
        tf.transform.rotation = new(
            "geometry_msgs.msg.Quaternion",
            stamp,
            x=float(payload["qx"]),
            y=float(payload["qy"]),
            z=float(payload["qz"]),
            w=float(payload["qw"]),
        )
        return tf
    x, y, yaw, *rest = payload
    z = float(rest[3]) if len(rest) >= 4 else 0.0
    tf.transform.translation.x = float(x)
    tf.transform.translation.y = float(y)
    tf.transform.translation.z = z
    tf.transform.rotation = yaw_to_quat(float(yaw), stamp)
    return tf


def make_static_tf(stamp, parent_frame: str, child_frame: str, translation, rotation):
    """A fixed sensor-mount transform (parent -> child), from numbers a producer put on its endpoint.

    ``rotation`` is (w, x, y, z), matching the ``mujoco`` site quaternion the lidar plugin emits.
    Published once on the latched ``/tf_static``, so the stamp is not looked up.
    """
    tf = new("geometry_msgs.msg.TransformStamped", stamp)
    tf.header.stamp = stamp
    tf.header.frame_id = parent_frame
    tf.child_frame_id = child_frame
    tf.transform.translation.x = float(translation[0])
    tf.transform.translation.y = float(translation[1])
    tf.transform.translation.z = float(translation[2])
    tf.transform.rotation.w = float(rotation[0])
    tf.transform.rotation.x = float(rotation[1])
    tf.transform.rotation.y = float(rotation[2])
    tf.transform.rotation.z = float(rotation[3])
    return tf
