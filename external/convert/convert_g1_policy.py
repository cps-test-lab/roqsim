#!/usr/bin/env python3
"""Convert the G1 walk policy from unitree_rl_gym's TorchScript checkpoint to ``policy/motion.onnx``.

Upstream ships ``deploy/pre_train/g1/motion.pt``: an LSTM (47 -> 64) and an MLP head (64 -> 32 -> 12,
ELU), whose TorchScript module keeps the LSTM's hidden and cell state in buffers and overwrites them
on every call. ONNX has no mutable state, so the exported model takes the state as inputs and returns
the next one: ``obs [1, 47], h [1, 1, 64], c [1, 1, 64] -> act [1, 12], h_out, c_out``. The plugin
carries it (``roqsim_humanoid.onnx_policy``).

The weights are copied into an equivalent eager module and exported with ``torch.onnx.export(...,
dynamo=False)``. Before anything is written, a sequence of observations runs through the TorchScript
module and the ONNX model side by side, each keeping its own state, and the script refuses to write a
model whose actions disagree by more than ``--tol``.

``--fixture`` writes what the package's test compares the ONNX model against: fixed observations and
the TorchScript module's actions on them, taken from the checkpoint alone.

Needs torch below 2.16 (the last with ``torch.jit.load``), onnx and onnxruntime, in a venv of its
own, never the sim venv. Run from the roqsim directory::

    python external/convert/convert_g1_policy.py --checkpoint motion.pt \\
        --out roqsim_humanoid/src/roqsim_humanoid/policy/motion.onnx \\
        --fixture roqsim_humanoid/tests/fixtures/g1_motion_torchscript.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

NUM_OBS, HIDDEN, NUM_ACT = 47, 64, 12


class _Recurrent(nn.Module):
    """The TorchScript module's forward, with its state as inputs and outputs."""

    def __init__(self):
        super().__init__()
        self.memory = nn.LSTM(NUM_OBS, HIDDEN)
        self.actor = nn.Sequential(nn.Linear(HIDDEN, 32), nn.ELU(), nn.Linear(32, NUM_ACT))

    def forward(self, obs, h, c):
        out, (h_out, c_out) = self.memory(obs.unsqueeze(0), (h, c))
        return self.actor(out.squeeze(0)), h_out, c_out


def fixture_observations(steps: int = 60, seed: int = 0) -> np.ndarray:
    """A deterministic sequence of observations at the scale the policy sees walking."""
    return (np.random.default_rng(seed).normal(size=(steps, NUM_OBS)) * 0.5).astype(np.float32)


def torchscript_actions(scripted, observations: np.ndarray) -> np.ndarray:
    """The TorchScript module's actions on *observations*, in order, from an empty memory."""
    scripted.reset_memory()
    with torch.no_grad():
        return np.stack(
            [scripted(torch.from_numpy(o)[None]).numpy().reshape(-1) for o in observations]
        )


def onnx_actions(path: Path, observations: np.ndarray) -> np.ndarray:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    h = np.zeros((1, 1, HIDDEN), dtype=np.float32)
    c = np.zeros_like(h)
    acts = []
    for o in observations:
        act, h, c = session.run(None, {"obs": o[None], "h": h, "c": c})
        acts.append(act.reshape(-1))
    return np.stack(acts)


def convert(checkpoint: Path, out: Path, tol: float) -> float:
    scripted = torch.jit.load(str(checkpoint))
    scripted.eval()
    module = _Recurrent()
    module.load_state_dict({k: v for k, v in scripted.state_dict().items() if "_state" not in k})
    module.eval()

    tmp = out.with_suffix(".onnx.tmp")
    h = torch.zeros(1, 1, HIDDEN)
    torch.onnx.export(
        module,
        (torch.zeros(1, NUM_OBS), h, h.clone()),
        str(tmp),
        input_names=["obs", "h", "c"],
        output_names=["act", "h_out", "c_out"],
        opset_version=17,
        dynamo=False,
    )
    # Long enough that a state which is not carried, or carried wrongly, shows in the actions.
    observations = fixture_observations(steps=500, seed=1)
    worst = float(
        np.abs(torchscript_actions(scripted, observations) - onnx_actions(tmp, observations)).max()
    )
    if not worst <= tol:  # a NaN is refused too
        tmp.unlink()
        raise SystemExit(
            f"refusing to write {out}: max |torchscript - onnx| = {worst:g}, allowed {tol:g}"
        )
    tmp.replace(out)
    return worst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, required=True, help="upstream motion.pt")
    ap.add_argument("--out", type=Path, required=True, help="where to write motion.onnx")
    ap.add_argument("--fixture", type=Path, help="also write the test fixture here")
    ap.add_argument("--tol", type=float, default=1e-5)
    args = ap.parse_args()

    if args.fixture:
        scripted = torch.jit.load(str(args.checkpoint))
        scripted.eval()
        observations = fixture_observations()
        args.fixture.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.fixture,
            observations=observations,
            actions=torchscript_actions(scripted, observations),
        )
        print(f"wrote {args.fixture} ({len(observations)} steps)")
    worst = convert(args.checkpoint, args.out, args.tol)
    print(f"wrote {args.out}: max |torchscript - onnx| over 500 steps = {worst:g}")


if __name__ == "__main__":
    main()
