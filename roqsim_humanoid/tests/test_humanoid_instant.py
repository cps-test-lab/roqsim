"""A humanoid's joint states and odometry describe the state the step started from.

After ``mj_step``, ``data.qpos``/``qvel`` are the step's end; the poses, the scan and every frame
of the step are its start (architecture §2, "One instant per step"). The readers take joint state
from ``ctx.step_start``: checked on the readers alone, so no policy is loaded.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from roqsim.odometry import SpawnFrame
from roqsim_humanoid.plugins.agibot_g2_controller import AgibotG2ControllerPlugin
from roqsim_humanoid.plugins.g1_locomotion import LEG_JOINTS, G1LocomotionPlugin
from roqsim_humanoid.plugins.oli_locomotion import JOINTS, OliLocomotionPlugin


def _ctx():
    # The step's end is NaN: a reader that took anything from it would show it.
    data = SimpleNamespace(
        qpos=np.full(9, np.nan),
        qvel=np.full(8, np.nan),
        xpos=np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 0.7]]),
        xquat=np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
    )
    start = SimpleNamespace(qpos=np.arange(9.0), qvel=np.arange(8.0) / 10.0)
    return SimpleNamespace(data=data, step_start=start)


def _frame():
    frame = SpawnFrame()
    frame.capture((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    return frame


@pytest.mark.parametrize("cls", [G1LocomotionPlugin, OliLocomotionPlugin])
def test_odometry_twist_is_the_start_state(cls):
    reader = SimpleNamespace(_ctx=_ctx(), _odom_frame=_frame(), _base_bid=1, _base_dadr=0)
    x, y, yaw, vx, vy, w, z = cls.read_odom(reader)
    assert (x, y, z) == (1.0, 2.0, 0.7)
    assert (vx, vy, w) == (0.0, 0.1, 0.5)


def test_g1_joint_states_are_the_start_state():
    reader = SimpleNamespace(_ctx=_ctx(), _leg_qadr=np.array([7, 8]), _leg_dadr=np.array([6, 7]))
    names, positions, velocities = G1LocomotionPlugin.read_joint_states(reader)
    assert names == LEG_JOINTS
    assert list(positions) == [7.0, 8.0] and list(velocities) == [0.6, 0.7]


def test_oli_joint_states_are_the_start_state():
    reader = SimpleNamespace(_ctx=_ctx(), _qadr=np.array([7, 8]), _dadr=np.array([6, 7]))
    names, positions, velocities = OliLocomotionPlugin.read_joint_states(reader)
    assert names == JOINTS
    assert list(positions) == [7.0, 8.0] and list(velocities) == [0.6, 0.7]


def test_agibot_joint_states_are_the_start_state():
    ctx = _ctx()
    ctx.model = SimpleNamespace(jnt_qposadr=np.array([7, 8]), jnt_dofadr=np.array([6, 7]))
    reader = SimpleNamespace(_ctx=ctx, _jids=[0, 1], _jnames=["a", "b"])
    names, positions, velocities = AgibotG2ControllerPlugin.read_joint_states(reader)
    assert names == ["a", "b"]
    assert list(positions) == [7.0, 8.0] and list(velocities) == [0.6, 0.7]
