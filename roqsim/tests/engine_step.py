"""Step a test's world the way the engine does, for a test that drives a recorder without one.

:meth:`roqsim.engine.Engine.step` runs ``ctx.before_physics`` between the controllers and
``mj_step``, and a recorder takes what a sample's step started from there. A test stepping with a
bare ``mj_step`` would skip that, so a recorder it drives refuses the sample.
"""

from __future__ import annotations

import mujoco


def engine_step(ctx) -> None:
    """The ``before_physics`` hooks of ``ctx``, then one ``mj_step`` of its model and data."""
    for observe in list(ctx.before_physics):
        observe(ctx)
    mujoco.mj_step(ctx.model, ctx.data)
