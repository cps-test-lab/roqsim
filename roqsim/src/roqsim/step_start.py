"""The state the last step started from: the instant every output of a step describes.

After ``mj_step``, ``data`` holds two instants. ``qpos``, ``qvel``, ``act`` and ``time`` are the
step's end; everything ``mj_forward`` computed inside the step -- body, site, geom and camera poses,
``cvel``, ``sensordata``, contacts, the generalised forces -- is the state the step started from. A
step's outputs describe that start state (architecture §2, "One instant per step"), so a plugin that
publishes joint state reads it here, where the engine keeps a copy of it, and never from
``data.qpos``, ``data.qvel`` or ``data.act`` in ``post_step`` or an endpoint's reader.

The engine fills it (:meth:`StepStart.take`) between the last ``pre_step`` and ``mj_step`` -- the
state ``mj_step`` receives, commands and controller writes included -- and wherever it leaves
``data`` consistent at one moment: after ``setup()``'s and ``reset()``'s closing ``mj_forward`` and
after an ``idle()`` that ran a command. Inside ``pre_step`` it still holds the previous step's start:
a controller reads ``data.qpos``, the state it is about to step.

Its arrays are read-only views of buffers the engine owns, refilled in place: a reader that keeps
one across steps keeps a view that changes, and copies what it means to hold.
"""

from __future__ import annotations

import numpy as np


class StepStart:
    """Joint positions, velocities, actuator activations and time of the last step's start."""

    def __init__(self) -> None:
        self._bind(0, 0, 0)

    def _bind(self, nq: int, nv: int, na: int) -> None:
        self._qpos = np.zeros(nq)
        self._qvel = np.zeros(nv)
        self._act = np.zeros(na)
        #: ``data.qpos`` as the step started (read-only).
        self.qpos = _read_only(self._qpos)
        #: ``data.qvel`` as the step started (read-only).
        self.qvel = _read_only(self._qvel)
        #: ``data.act`` as the step started (read-only).
        self.act = _read_only(self._act)
        #: ``data.time`` as the step started: the instant the outputs describe, one physics step
        #: before their stamp (``ctx.sim_time``).
        self.time = 0.0

    def bind(self, model) -> None:
        """Size the buffers for *model*; called once the model is compiled."""
        self._bind(int(model.nq), int(model.nv), int(model.na))

    def take(self, data) -> None:
        """Copy the state *data* holds now."""
        np.copyto(self._qpos, data.qpos)
        np.copyto(self._qvel, data.qvel)
        np.copyto(self._act, data.act)
        self.time = float(data.time)


def _read_only(array: np.ndarray) -> np.ndarray:
    view = array.view()
    view.flags.writeable = False
    return view
