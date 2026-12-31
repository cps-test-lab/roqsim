"""The bundled G1 walk policy, as ONNX, acts as the TorchScript checkpoint it was converted from.

The fixture holds fixed observations and the TorchScript module's actions on them, in order and from
an empty memory, taken from the checkpoint before the conversion
(``external/convert/convert_g1_policy.py --fixture``). The policy is an LSTM, so the comparison runs
over the whole sequence: a memory that is not carried, or carried wrongly, fails it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from roqsim_humanoid.onnx_policy import OnnxPolicy
from roqsim_humanoid.policy import DEFAULT_POLICY

from roqsim.config import load_config_from_dict
from roqsim.engine import Engine

FIXTURE = Path(__file__).parent / "fixtures" / "g1_motion_torchscript.npz"
#: Largest difference allowed between an ONNX and a TorchScript action: float32 round-off in the LSTM.
TOL = 1e-5


@pytest.fixture(scope="module")
def reference():
    with np.load(FIXTURE) as data:
        return data["observations"], data["actions"]


def test_the_onnx_policy_matches_the_torchscript_one_over_a_sequence(reference):
    observations, actions = reference
    assert observations.shape == (60, 47) and actions.shape == (60, 12)
    policy = OnnxPolicy(DEFAULT_POLICY)
    assert policy.recurrent
    got = np.stack([policy(o) for o in observations])
    np.testing.assert_allclose(got, actions, rtol=0, atol=TOL)


def test_the_sequence_tells_a_carried_memory_from_a_dropped_one(reference):
    """Guards the test above: a policy that forgets between steps must fail it."""
    observations, actions = reference
    policy = OnnxPolicy(DEFAULT_POLICY)
    forgetful = []
    for o in observations:
        policy.reset()
        forgetful.append(policy(o))
    assert np.abs(np.stack(forgetful) - actions).max() > 100 * TOL


def test_a_reset_starts_the_policy_from_an_empty_memory(reference):
    observations, actions = reference
    policy = OnnxPolicy(DEFAULT_POLICY)
    for o in observations[:20]:
        policy(o)
    policy.reset()
    np.testing.assert_allclose(policy(observations[0]), actions[0], rtol=0, atol=TOL)


def _walk(engine, steps):
    handle = engine.ctx.blackboard.get("robot:r")
    handle.drive(0.4, 0.0, 0.0)
    for _ in range(steps):
        engine.step()
    return engine.ctx.data.body("r_base_link").xpos.copy()


def test_a_world_reset_clears_the_memory_so_two_runs_walk_alike():
    """The plugin resets the memory where the TorchScript module's was reset: on a reset."""
    world = {
        "sim": {"timestep": 0.002},
        "components": [
            {
                "spawn_robot": {"model": "unitree_g1", "prefix": "r_", "default_plugins": False},
                "name": "r",
                "components": [{"g1_locomotion": {}}],
            }
        ],
    }
    engine = Engine(load_config_from_dict(world, base_dir=Path(".")))
    engine.ctx.seed = 1
    engine.setup()
    try:
        engine.reset()
        first = _walk(engine, 500)
        engine.reset()
        second = _walk(engine, 500)
    finally:
        engine.shutdown()
    np.testing.assert_allclose(second, first, atol=1e-9)
    assert first[0] > 0.1, first  # it walked, so the memory had something in it to clear
