"""``ctx.step_start``: the state the last step started from, the instant a step's outputs describe."""

from __future__ import annotations

import numpy as np
import pytest

from roqsim.config import load_config_from_dict
from roqsim.engine import Engine


def _engine(**sim):
    engine = Engine(load_config_from_dict({"sim": sim, "components": [{"dummy": {}, "name": "d"}]}))
    engine.ctx.seed = 1
    return engine


def _push(ctx):
    # Something that moves: the box slides, so the step's end differs from its start.
    ctx.data.qvel[0] = 1.0
    ctx.data.qvel[1] = 0.5


def test_it_is_the_state_mj_step_received_and_matches_the_poses_of_the_step():
    with _engine() as engine:
        engine.reset()
        ctx = engine.ctx
        seen = []
        ctx.before_physics.append(lambda c: seen.append((c.data.qpos.copy(), c.data.qvel.copy())))
        ctx.post(_push)  # drained at the start of the step: part of the state mj_step receives
        for _ in range(5):
            engine.step()
            qpos, qvel = seen[-1]
            np.testing.assert_array_equal(ctx.step_start.qpos, qpos)
            np.testing.assert_array_equal(ctx.step_start.qvel, qvel)
            assert ctx.step_start.time == pytest.approx(ctx.sim_time - ctx.dt)
            # data.qpos is the step's end; the body's pose (xpos) is its start, as step_start is.
            assert not np.array_equal(ctx.data.qpos, ctx.step_start.qpos)
            body = ctx.model.body("d_box").id
            np.testing.assert_allclose(ctx.data.xpos[body], ctx.step_start.qpos[:3], atol=1e-12)


def test_it_describes_the_state_reset_and_idle_leave():
    with _engine() as engine:
        ctx = engine.ctx
        np.testing.assert_array_equal(ctx.step_start.qpos, ctx.data.qpos)  # after setup
        engine.reset()
        for _ in range(3):
            engine.step()
        engine.reset()
        np.testing.assert_array_equal(ctx.step_start.qpos, ctx.data.qpos)
        assert ctx.step_start.time == 0.0

        def teleport(c):
            c.data.qpos[0] = 0.25

        ctx.post(teleport)
        assert engine.idle() == 1
        assert ctx.step_start.qpos[0] == 0.25


def test_its_arrays_are_read_only():
    with _engine() as engine:
        engine.reset()
        engine.step()
        for array in (engine.ctx.step_start.qpos, engine.ctx.step_start.qvel):
            with pytest.raises(ValueError):
                array[0] = 1.0


def test_under_rk4_it_is_the_steps_end_the_instant_rk4_leaves_the_poses_at():
    """RK4's mj_step leaves the poses at the step's end -- as its last stage computed them, within
    a fraction of the step's travel -- so the outputs describe the end, and the engine takes
    ctx.step_start right after mj_step."""
    with _engine(integrator="rk4") as engine:
        engine.reset()
        ctx = engine.ctx
        assert ctx.step_start.after_step
        seen = []
        ctx.before_physics.append(lambda c: seen.append(c.data.qpos.copy()))
        ctx.post(_push)
        for _ in range(5):
            engine.step()
            np.testing.assert_array_equal(ctx.step_start.qpos, ctx.data.qpos)
            assert not np.array_equal(ctx.step_start.qpos, seen[-1]), "the step moved the box"
            assert ctx.step_start.time == ctx.sim_time
            body = ctx.model.body("d_box").id
            to_end = np.abs(ctx.data.xpos[body] - ctx.step_start.qpos[:3]).max()
            to_start = np.abs(ctx.data.xpos[body] - seen[-1][:3]).max()
            assert to_end < 0.05 * to_start
