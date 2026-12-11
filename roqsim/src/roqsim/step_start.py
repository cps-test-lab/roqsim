"""The joint state of the instant every output of a step describes: the instant of the poses.

After ``mj_step``, ``data.qpos``, ``qvel``, ``act`` and ``time`` are the step's end, and the poses
MuJoCo leaves -- body, site, geom and camera poses, ``cvel``, contacts -- depend on the integrator:

* under every integrator but ``rk4`` they, ``sensordata`` and the generalised forces
  are what ``mj_forward`` computed inside the step, the state the step started from;
* under ``rk4`` they are the step's end, as RK4's last stage computes them (a small fraction of the
  step's travel from the end where contacts act), while ``sensordata`` is still the step's start.

A step's outputs describe the instant of the poses (architecture §2, "One instant per step"), so a
plugin that publishes joint state reads it here, where the engine keeps it, and never from
``data.qpos``, ``data.qvel`` or ``data.act`` in ``post_step`` or an endpoint's reader: the rule
holds under every integrator.

The engine fills it (:meth:`StepStart.take`) between the last ``pre_step`` and ``mj_step`` -- the
state ``mj_step`` receives, commands and controller writes included -- or, under ``rk4``
(:attr:`StepStart.after_step`), right after ``mj_step``; and wherever it leaves ``data`` consistent
at one moment: after ``setup()``'s and ``reset()``'s closing ``mj_forward`` and after an ``idle()``
that ran a command. Inside ``pre_step`` it holds the previous step's instant: a controller reads
``data.qpos``, the state it is about to step.

Its arrays are read-only views of buffers the engine owns, refilled in place: a reader that keeps
one across steps keeps a view that changes, and copies what it means to hold.
"""

from __future__ import annotations

import mujoco
import numpy as np


class StepStart:
    """Joint positions, velocities, actuator activations and time of the instant the poses
    describe: the start of the last step, or its end under ``rk4``."""

    def __init__(self) -> None:
        #: Whether it is filled after ``mj_step`` (``rk4``, which leaves the poses at the step's
        #: end) rather than before it.
        self.after_step = False
        self._bind(0, 0, 0)

    def _bind(self, nq: int, nv: int, na: int) -> None:
        self._qpos = np.zeros(nq)
        self._qvel = np.zeros(nv)
        self._act = np.zeros(na)
        #: ``data.qpos`` at the instant (read-only).
        self.qpos = _read_only(self._qpos)
        #: ``data.qvel`` at the instant (read-only).
        self.qvel = _read_only(self._qvel)
        #: ``data.act`` at the instant (read-only).
        self.act = _read_only(self._act)
        #: ``data.time`` at the instant: one physics step before the outputs' stamp
        #: (``ctx.sim_time``), or the stamp itself under ``rk4``.
        self.time = 0.0

    def bind(self, model) -> None:
        """Size the buffers for *model*, and take its integrator; called once the model compiles."""
        self._bind(int(model.nq), int(model.nv), int(model.na))
        self.after_step = int(model.opt.integrator) == int(mujoco.mjtIntegrator.mjINT_RK4)

    def take(self, data) -> None:
        """Copy the state *data* holds now."""
        np.copyto(self._qpos, data.qpos)
        np.copyto(self._qvel, data.qvel)
        np.copyto(self._act, data.act)
        self.time = float(data.time)

    def buffers(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The writable ``qpos``, ``qvel`` and ``act`` behind the read-only views, for a check that
        perturbs the instant (:mod:`roqsim.instants`); a plugin reads the views."""
        return self._qpos, self._qvel, self._act


def _read_only(array: np.ndarray) -> np.ndarray:
    view = array.view()
    view.flags.writeable = False
    return view
