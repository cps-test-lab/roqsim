# SPDX-License-Identifier: Apache-2.0
"""The bridge's record says what it published without ROS: each output's topic, type, the hints
its converter read, whether it emitted TF, and the streams of its own (/clock, TF, merged joint
states) -- what an export from a recording needs to give the run's topics and not the defaults."""

from __future__ import annotations

import os

import pytest

pytest.importorskip("roqsim")  # selects the GL backend before mujoco is imported
pytest.importorskip("rclpy")

import mujoco  # noqa: E402

from roqsim import endpoint  # noqa: E402
from roqsim.context import SimContext  # noqa: E402
from roqsim.plugin import Plugin  # noqa: E402
from roqsim.types import Odometry  # noqa: E402
from roqsim_ros_bridge.ros2_bridge import Ros2Bridge  # noqa: E402

SCENE = "<mujoco><worldbody><geom type='plane' size='1 1 .1'/></worldbody></mujoco>"


class Base(Plugin):
    @endpoint.out(rate=50.0, ros2={"emit_tf": True, "child_frame_id": "base_footprint"})
    def odom(self) -> Odometry:
        """Wheel odometry."""
        return Odometry.planar(0.0, 0.0, 0.0, 0.0)


def test_the_record_carries_names_hints_and_the_bridges_own_streams():
    ctx = SimContext(config={})
    ctx.model = mujoco.MjModel.from_xml_string(SCENE)
    ctx.model.opt.timestep = 0.01
    ctx.data = mujoco.MjData(ctx.model)
    base = Base({}, name="base")
    base.configure(ctx)
    ctx.interface.producer = base.address
    base.register_endpoints(ctx)
    domain = 100 + os.getpid() % 100
    bridge = Ros2Bridge({"namespace": "sim1", "domain_id": domain, "frame_prefix": "sim"})
    bridge.configure(ctx)
    try:
        record = bridge.record()
        odom = record["bindings"]["base/odom"]
        assert odom["topic"] == "/sim1/odom"
        assert odom["type"] == "nav_msgs.msg.Odometry"
        assert odom["every_steps"] == 2
        assert odom["emit_tf"] is True and odom["static"] is False
        assert odom["hints"]["frame_prefix"] == "sim"
        assert odom["hints"]["child_frame_id"] == "base_footprint"
        assert record["config"]["namespace"] == "sim1"
        assert record["ros2"]["clock"] == {"topic": "/clock", "every_steps": 1}
        assert record["ros2"]["tf_topic"] == "/tf"
        assert record["ros2"]["node_namespace"] == "/sim1"
    finally:
        bridge.shutdown(ctx)
