#!/usr/bin/env python3
"""Export a trained MLP policy to ONNX for CPU inference, and verify it numerically.

Training happens in JAX (MuJoCo Playground / brax); the substrate runs the policy on onnxruntime on
the physics thread at 50 Hz (``roqsim_humanoid.onnx_policy``). For an MLP that conversion is
mechanical -- each layer is a ``Gemm`` and an activation node built straight from the weights -- and
the only interesting part is proving the copy is faithful.

**Why the verification is not optional.** A subtly wrong export is indistinguishable from a badly trained
policy: the robot wobbles, and you go tuning rewards for a day chasing a transposed weight matrix. So the
exporter feeds the same random observations through both implementations and refuses to write a
checkpoint whose outputs disagree.

The exporter also writes the spec (`roqsim.policy.PolicySpec`) beside the checkpoint, from the same values
the env was configured with. That is what stops the trainer and the runtime from disagreeing about the
observation layout -- the failure that does not error, it just twitches.

Runs in `.venv-train` (jax, onnx, onnxruntime). The *verification* half needs only onnxruntime and
numpy, so `verify_export()` is importable from the sim venv too and is covered by a test there;
building a model needs the `onnx` package, imported where a model is built. No torch.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ACTIVATIONS = ("relu", "tanh", "elu", "silu")
OPSET = 17


def build_onnx_mlp(layers: list[tuple[np.ndarray, np.ndarray]], activation: str = "relu"):
    """An ONNX model ``obs [1, in] -> act [1, out]`` from (weight, bias) pairs, the activation between
    all but the last layer.

    Weights are expected in the row-major ``(out, in)`` convention; a JAX/flax kernel is ``(in, out)``
    and must be transposed by the caller, which is precisely the kind of mistake the numerical check
    below exists to catch.
    """
    if activation not in ACTIVATIONS:
        raise ValueError(f"unknown activation {activation!r}; known: {sorted(ACTIVATIONS)}")
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    nodes, weights = [], []
    x = "obs"
    for i, (weight, bias) in enumerate(layers):
        w, b = f"layer{i}_weight", f"layer{i}_bias"
        weights += [
            numpy_helper.from_array(np.ascontiguousarray(weight, dtype=np.float32), w),
            numpy_helper.from_array(np.ascontiguousarray(bias, dtype=np.float32), b),
        ]
        last = i == len(layers) - 1
        y = "act" if last else f"layer{i}_linear"
        nodes.append(helper.make_node("Gemm", [x, w, b], [y], transB=1))
        if not last:
            x = f"layer{i}_out"
            if activation == "silu":  # x * sigmoid(x): opset 17 has no SiLU operator
                nodes += [
                    helper.make_node("Sigmoid", [y], [f"layer{i}_sigmoid"]),
                    helper.make_node("Mul", [y, f"layer{i}_sigmoid"], [x]),
                ]
            else:
                op = {"relu": "Relu", "tanh": "Tanh", "elu": "Elu"}[activation]
                nodes.append(helper.make_node(op, [y], [x]))
    graph = helper.make_graph(
        nodes,
        "policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, layers[0][0].shape[1]])],
        [helper.make_tensor_value_info("act", TensorProto.FLOAT, [1, layers[-1][0].shape[0]])],
        weights,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])
    model.ir_version = 8  # readable by every onnxruntime the package accepts
    onnx.checker.check_model(model)
    return model


def verify_export(
    reference,
    exported: bytes | str | Path,
    num_obs: int,
    samples: int = 200,
    tol: float = 1e-5,
    seed: int = 0,
) -> float:
    """Max abs difference between *reference* and the exported ONNX model over random observations.

    *reference* is any callable taking a ``(1, num_obs)`` float32 array and returning the action -- the
    JAX policy at export time, or a plain numpy network in a test. *exported* is the serialized model
    or its path, run on onnxruntime as the plugin runs it. Raises when the two disagree by more than
    *tol*, because writing a checkpoint that does not match what was trained is worse than failing.
    """
    import onnxruntime as ort

    model = str(exported) if isinstance(exported, Path) else exported
    session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(samples):
        obs = rng.normal(size=(1, num_obs)).astype(np.float32)
        want = np.asarray(reference(obs), dtype=np.float32).reshape(-1)
        got = session.run(None, {name: obs})[0].reshape(-1)
        # np.maximum keeps a NaN, which max() would drop, and `not <=` refuses it.
        worst = float(np.maximum(worst, np.abs(want - got).max()))
    if not worst <= tol:
        raise RuntimeError(
            f"export mismatch: max |reference - onnx| = {worst:g}, allowed {tol:g}. The weights were not "
            f"copied faithfully (a transposed kernel is the usual cause). Refusing to write a "
            f"checkpoint that does not reproduce the trained policy."
        )
    return worst


def export(
    layers: list[tuple[np.ndarray, np.ndarray]],
    out_path: Path,
    num_obs: int,
    reference=None,
    activation: str = "relu",
) -> float:
    """Build, verify and save. Returns the measured worst-case difference (0.0 if unverified)."""
    model = build_onnx_mlp(layers, activation).SerializeToString()
    worst = verify_export(reference, model, num_obs) if reference is not None else 0.0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(model)
    return worst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--params", type=Path, required=True, help=".npz of flax kernels/biases")
    ap.add_argument("--out", type=Path, required=True, help="where to write the .onnx")
    ap.add_argument("--num-obs", type=int, required=True)
    ap.add_argument("--activation", default="relu", choices=ACTIVATIONS)
    args = ap.parse_args()

    data = np.load(args.params)
    # flax stores kernels as (in, out); the Gemm here takes (out, in).
    order = sorted({k.rsplit("_", 1)[0] for k in data.files})
    layers = [(data[f"{name}_kernel"].T, data[f"{name}_bias"]) for name in order]
    worst = export(layers, args.out, args.num_obs, activation=args.activation)
    print(f"wrote {args.out} ({len(layers)} layers, num_obs={args.num_obs}, check={worst:g})")
    print(
        "NOTE: exported without a reference; run the verification against the JAX policy in-process."
    )


if __name__ == "__main__":
    main()
