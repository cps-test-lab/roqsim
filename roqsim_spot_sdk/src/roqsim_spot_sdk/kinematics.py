"""The robot's frames as the SDK names them, computed from the model (physics thread only).

``body`` is Spot's base (this model's ``base_link``, the same point). ``odom`` and ``vision`` are
the same frame here: both are ground truth, gravity-aligned, with their origin on the ground under
the body and their x axis along its heading at the last reset -- the simulation models no odometry
drift, so the two frames a real robot keeps apart coincide. ``flat_body`` is ``body`` with its roll
and pitch removed, and ``gpe`` the ground plane, the ``odom`` plane at height zero.

A snapshot is a tree rooted at ``body``: every other frame names ``body`` (or a frame under it) as its
parent, as a robot's snapshots do.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

BODY, ODOM, VISION, FLAT_BODY, GPE = "body", "odom", "vision", "flat_body", "gpe"


def quat_mat(q) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, dtype=float))
    return m.reshape(3, 3)


def mat_quat(m) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(m, dtype=float).reshape(9))
    return q


def yaw_mat(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def heading(rot: np.ndarray) -> float:
    return math.atan2(rot[1, 0], rot[0, 0])


def fill_pose(proto, position, rotation) -> None:
    """``bosdyn.api.SE3Pose`` from a position and a rotation matrix."""
    proto.position.x, proto.position.y, proto.position.z = (float(v) for v in position)
    w, x, y, z = mat_quat(rotation)
    proto.rotation.w, proto.rotation.x, proto.rotation.y, proto.rotation.z = (
        float(w),
        float(x),
        float(y),
        float(z),
    )


def add_edge(snapshot, child: str, parent: str, position=(0, 0, 0), rotation=None) -> None:
    edge = snapshot.child_to_parent_edge_map[child]
    edge.parent_frame_name = parent
    fill_pose(edge.parent_tform_child, position, np.eye(3) if rotation is None else rotation)


class Frames:
    """Where ``odom`` lies in the world, and the body's pose and velocity in it."""

    def __init__(self, spot):
        self.spot = spot
        self.origin = None  # (position (3,), rotation (3,3)) of odom in the world

    def capture(self, data) -> None:
        """``odom`` (and ``vision``) at the current pose: call after a reset placed the robot."""
        b = self.spot.base_body
        rot = quat_mat(data.xquat[b])
        ground = (
            float(np.min(data.geom_xpos[self.spot.feet, 2])) - 0.036
        )  # the foot spheres' radius
        pos = np.array([data.xpos[b][0], data.xpos[b][1], ground])
        self.origin = (pos, yaw_mat(heading(rot)))

    def body_in_odom(self, data) -> tuple[np.ndarray, np.ndarray]:
        if self.origin is None:
            self.capture(data)
        b = self.spot.base_body
        opos, orot = self.origin
        return orot.T @ (data.xpos[b] - opos), orot.T @ quat_mat(data.xquat[b])

    def velocity_in_odom(self, data, start) -> tuple[np.ndarray, np.ndarray]:
        """The body's linear and angular velocity, expressed in ``odom``: the pose from ``data``,
        the velocity from ``start`` (``ctx.step_start``), the same instant."""
        if self.origin is None:
            self.capture(data)
        dof = self.spot.base_dof
        rot = quat_mat(data.xquat[self.spot.base_body])
        orot = self.origin[1]
        linear = orot.T @ np.asarray(start.qvel[dof : dof + 3])  # a free joint's: world frame
        angular = orot.T @ (rot @ np.asarray(start.qvel[dof + 3 : dof + 6]))  # body frame
        return linear, angular

    def fill_snapshot(self, snapshot, data) -> None:
        """``body`` (root), ``odom``, ``vision``, ``flat_body`` and ``gpe``."""
        pos, rot = self.body_in_odom(data)
        inv_rot = rot.T
        add_edge(snapshot, BODY, "")
        add_edge(snapshot, ODOM, BODY, -inv_rot @ pos, inv_rot)
        add_edge(snapshot, VISION, BODY, -inv_rot @ pos, inv_rot)
        add_edge(snapshot, FLAT_BODY, BODY, (0, 0, 0), inv_rot @ yaw_mat(heading(rot)))
        add_edge(snapshot, GPE, ODOM)


def fill_velocity(proto, linear, angular) -> None:
    proto.linear.x, proto.linear.y, proto.linear.z = (float(v) for v in linear)
    proto.angular.x, proto.angular.y, proto.angular.z = (float(v) for v in angular)
