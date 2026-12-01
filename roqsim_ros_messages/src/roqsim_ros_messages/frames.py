"""Which frame ids a ROS 2 message namespaces: a robot's own frames carry its namespace, the frames
every robot shares do not. One rule for the bridge and an export (:mod:`roqsim_ros_messages.ros_messages`)."""

from __future__ import annotations

from .ros_messages import GLOBAL_FRAMES, frame, namespaced

__all__ = ["GLOBAL_FRAMES", "frame", "namespaced"]
