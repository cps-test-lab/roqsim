"""The ``tf`` hint: a robot's moving frames on the bridge's TF topic, namespaced at both ends.

ROS-free: the binding the type table makes and the message it fills, read back field by field.
"""

from __future__ import annotations

import numpy as np
import pytest

from roqsim import endpoint
from roqsim import types as T
from roqsim.context import SimContext
from roqsim.endpoint import build
from roqsim.plugin import Plugin
from roqsim_ros_messages import fills, typemap
from roqsim_ros_messages import msg as M

LEG = T.Transforms([T.Transform("body", "front_left_hip", np.array([0.3, 0.05, 0.0]))])


class Robot(Plugin):
    @endpoint.out(ros2={"tf": True})
    def links(self) -> T.Transforms:
        return LEG

    @endpoint.out(ros2={"topic": "/tf"})
    def scene(self) -> T.Transforms:
        return LEG

    @endpoint.out(ros2={"tf": True, "topic": "legs"})
    def renamed(self) -> T.Transforms:
        return LEG

    @endpoint.out(ros2={"tf": True})
    def not_transforms(self) -> T.Pose:
        return T.Pose()


@pytest.fixture(scope="module")
def eps():
    return {e.name: e for e in build(Robot({}, label="r"), SimContext(config={}))}


def _pairs(binding, prefix):
    msg = M.new("tf2_msgs.msg.TFMessage")
    binding.fill(msg, LEG, fills.to_time(1.0), {**binding.hints, "frame_prefix": prefix})
    return [(t.header.frame_id, t.child_frame_id) for t in msg.transforms]


def test_a_robots_frames_go_on_tf_namespaced_at_both_ends(eps):
    binding = typemap.resolve(eps["links"])
    assert binding.hints["topic"] == "/tf"
    assert _pairs(binding, "spot") == [("spot/body", "spot/front_left_hip")]


def test_a_scene_node_on_tf_keeps_its_childs_name(eps):
    assert _pairs(typemap.resolve(eps["scene"]), "spot") == [("spot/body", "front_left_hip")]


def test_a_tf_endpoint_takes_no_topic_of_its_own(eps):
    with pytest.raises(ValueError, match="no topic of its own"):
        typemap.resolve(eps["renamed"])


def test_only_transforms_go_on_tf(eps):
    with pytest.raises(ValueError, match="Transform or Transforms"):
        typemap.resolve(eps["not_transforms"])
