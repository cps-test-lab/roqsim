"""``spot_locomotion``'s joint states and odometry describe the state the step started from.

After ``mj_step``, ``data.qpos``/``qvel`` are the step's end; the poses, the scan and every frame
of the step are its start (architecture §2, "One instant per step"). The readers take joint state
from ``ctx.step_start``: checked on the readers alone, so no policy is loaded.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from roqsim.odometry import SpawnFrame
from roqsim_quadruped.plugins.spot_locomotion import SpotLocomotionPlugin


def _reader():
    # The step's end is NaN: a reader that took anything from it would show it.
    data = SimpleNamespace(
        qpos=np.full(9, np.nan),
        qvel=np.full(8, np.nan),
        xpos=np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 0.5]]),
        xquat=np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
    )
    start = SimpleNamespace(qpos=np.arange(9.0), qvel=np.arange(8.0) / 10.0)
    frame = SpawnFrame()
    frame.capture((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    return SimpleNamespace(
        _ctx=SimpleNamespace(data=data, step_start=start),
        _published_names=["hip", "knee"],
        _leg_qadr=np.array([7, 8]),
        _leg_dadr=np.array([6, 7]),
        _odom_frame=frame,
        _base_bid=1,
        _base_dadr=0,
    )


def test_joint_states_are_the_start_state():
    names, positions, velocities = SpotLocomotionPlugin.read_joint_states(_reader())
    assert names == ["hip", "knee"]
    assert list(positions) == [7.0, 8.0]
    assert list(velocities) == [0.6, 0.7]


def test_odometry_twist_is_the_start_state():
    x, y, yaw, vx, vy, w, z = SpotLocomotionPlugin.read_odom(_reader())
    assert (x, y, z) == (1.0, 2.0, 0.5)
    assert (vx, vy, w) == (0.0, 0.1, 0.5)
