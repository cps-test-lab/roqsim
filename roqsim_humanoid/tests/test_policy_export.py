"""The exporter's numerical check actually catches a bad export.

The check is the whole reason the exporter exists as a script rather than three lines inline: a subtly
wrong weight copy produces a policy that looks badly trained, and days get spent tuning rewards to fix a
transposed matrix. So the guard itself is tested -- including that it FAILS when it should.

Lives here rather than under external/train/ because that directory is not a package and has no venv in
CI. The reference network is plain numpy and the export runs on onnxruntime, as the plugin runs it; no
torch is involved.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from roqsim_humanoid.onnx_policy import OnnxPolicy

TRAIN = Path(__file__).resolve().parents[2] / "external" / "train"
sys.path.insert(0, str(TRAIN))
from export_policy import ACTIVATIONS, build_onnx_mlp, export, verify_export  # noqa: E402

NUM_OBS, NUM_ACT = 73, 12

_NUMPY_ACTIVATIONS = {
    "relu": lambda x: np.maximum(x, 0.0),
    "tanh": np.tanh,
    "elu": lambda x: np.where(x > 0, x, np.expm1(x)),
    "silu": lambda x: x / (1.0 + np.exp(-x)),
}


def _layers(rng, num_obs=NUM_OBS):
    """(out, in) weight matrices."""
    return [
        (rng.normal(size=(64, num_obs)) * 0.1, rng.normal(size=64) * 0.1),
        (rng.normal(size=(64, 64)) * 0.1, rng.normal(size=64) * 0.1),
        (rng.normal(size=(NUM_ACT, 64)) * 0.1, rng.normal(size=NUM_ACT) * 0.1),
    ]


def _numpy_mlp(layers, activation="relu"):
    """The trained network as a reference: what the JAX policy computes."""
    act = _NUMPY_ACTIVATIONS[activation]

    def forward(obs):
        x = np.asarray(obs, dtype=np.float64)
        for i, (w, b) in enumerate(layers):
            x = x @ np.asarray(w).T + b
            if i < len(layers) - 1:
                x = act(x)
        return x

    return forward


def test_faithful_export_passes_and_round_trips(tmp_path):
    rng = np.random.default_rng(0)
    layers = _layers(rng)

    out = tmp_path / "stand.onnx"
    worst = export(layers, out, NUM_OBS, reference=_numpy_mlp(layers))
    assert worst < 1e-5
    assert out.exists()

    # And the saved file is loadable exactly as the plugin loads it.
    policy = OnnxPolicy(out)
    obs = rng.normal(size=NUM_OBS).astype(np.float32)
    np.testing.assert_allclose(policy(obs), _numpy_mlp(layers)(obs[None])[0], atol=1e-5)
    assert policy(obs).shape == (NUM_ACT,)


@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_every_activation_exports_as_the_network_computes_it(activation):
    layers = _layers(np.random.default_rng(3))
    model = build_onnx_mlp(layers, activation).SerializeToString()
    assert verify_export(_numpy_mlp(layers, activation), model, NUM_OBS) < 1e-5


def test_transposed_weights_are_caught():
    """The mistake this guard exists for: a JAX kernel is (in, out), the Gemm wants (out, in)."""
    rng = np.random.default_rng(1)
    square = [
        (rng.normal(size=(64, 64)) * 0.1, rng.normal(size=64) * 0.1),
        (rng.normal(size=(64, 64)) * 0.1, rng.normal(size=64) * 0.1),
    ]
    # Same shapes, transposed contents -- so it builds and runs, and is silently wrong.
    wrong = build_onnx_mlp([(w.T, b) for w, b in square]).SerializeToString()

    with pytest.raises(RuntimeError, match="export mismatch"):
        verify_export(_numpy_mlp(square), wrong, num_obs=64)


def test_export_refuses_to_write_when_verification_fails(tmp_path):
    """A checkpoint that does not reproduce the trained policy must not reach the package."""
    rng = np.random.default_rng(2)
    layers = _layers(rng)
    out = tmp_path / "bad.onnx"
    with pytest.raises(RuntimeError, match="export mismatch"):
        export(layers, out, NUM_OBS, reference=lambda obs: np.zeros((1, NUM_ACT), dtype=np.float32))
    assert not out.exists()


def test_a_nan_in_the_export_is_refused(tmp_path):
    """A NaN compares false with any tolerance, so the check must not read it as agreement."""
    layers = _layers(np.random.default_rng(4))
    broken = [(w.copy(), b) for w, b in layers]
    broken[0][0][0, 0] = np.nan
    out = tmp_path / "nan.onnx"
    with pytest.raises(RuntimeError, match="export mismatch"):
        export(broken, out, NUM_OBS, reference=_numpy_mlp(layers, "tanh"), activation="tanh")
    assert not out.exists()


def test_the_verification_imports_neither_torch_nor_onnx():
    """verify_export runs in the sim venv on what roqsim_humanoid requires: onnxruntime and numpy."""
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(TRAIN)!r})\n"
        "from export_policy import verify_export\n"
        "print(sorted(m for m in ('torch', 'onnx') if m in sys.modules))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]", out.stdout


def test_exported_width_matches_the_shipped_stand_spec():
    """The exporter and the spec must agree on 73, or the runtime feeds the wrong-sized vector."""
    from roqsim_humanoid.policy import find_spec

    from roqsim.policy import PolicySpec

    assert PolicySpec.from_yaml(find_spec("g1_stand")).num_obs == NUM_OBS
