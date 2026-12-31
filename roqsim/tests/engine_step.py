"""Step a test's world the way the engine does, for a test that drives a recorder without one.

:meth:`roqsim.engine.Engine.step` takes the instant the step's outputs describe into
``ctx.step_start`` -- before ``mj_step``, or right after it under ``rk4`` -- and runs
``ctx.before_physics`` between the controllers and ``mj_step``. A recorder reads a sample's joints
from ``ctx.step_start`` and takes extra state samples in ``before_physics``, so a test stepping
with a bare ``mj_step`` would leave both behind, and a recorder it drives refuses the sample.
"""

from __future__ import annotations

import mujoco

from roqsim.step_start import StepStart


def engine_step(ctx) -> None:
    """One step of ``ctx``'s model and data as the engine takes it: ``ctx.step_start`` taken (and
    bound to the model, when ``ctx`` has none of its size), the ``before_physics`` hooks, then
    ``mj_step``."""
    start = getattr(ctx, "step_start", None)
    if start is None or start.qpos.shape[0] != ctx.model.nq:
        start = StepStart()
        start.bind(ctx.model)
        ctx.step_start = start
    if not start.after_step:
        start.take(ctx.data)
    for observe in list(ctx.before_physics):
        observe(ctx)
    mujoco.mj_step(ctx.model, ctx.data)
    if start.after_step:
        start.take(ctx.data)
