"""Load an ONNX locomotion policy on onnxruntime, as one numpy-in, numpy-out callable.

Every humanoid policy loads through :class:`OnnxPolicy`, so the thread limit, the loud failures and the
handling of a recurrent model's memory are written once.

**One thread, intra- and inter-op.** A policy is a small network run at 50--100 Hz on the physics
thread; fanning out across every core oversubscribes the host against MuJoCo and any co-running
policies or nav stacks.

**Recurrent memory is an input and an output.** ONNX has no mutable state, so a recurrent policy takes
its memory as inputs after the observation and returns the next memory as outputs after the action,
pairwise in the same order: ``obs, h, c -> act, h_out, c_out``. The loader keeps that memory between
calls, starts it at zero and zeroes it on :meth:`OnnxPolicy.reset`; a plugin resets it where a run
starts. A feed-forward policy has one input and one output, and :meth:`~OnnxPolicy.reset` does nothing.

``onnxruntime`` is imported when a policy is loaded, not with this module, so listing or describing
the registered plugins does not load it.

Here rather than in ``roqsim.policy``: that module describes checkpoints and never loads them, so the
core carries no inference runtime (its docstring says why).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class OnnxPolicy:
    """An ONNX policy: ``policy(obs)`` returns the action for one observation, as a 1-D array.

    Raises :class:`FileNotFoundError` when *path* is no file, :class:`RuntimeError` when onnxruntime is
    not installed, and :class:`ValueError` when the model's memory inputs and outputs do not pair up.
    """

    def __init__(self, path: str | Path):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"no ONNX policy at {path}")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                f"loading the policy {path} needs onnxruntime, a dependency of roqsim_humanoid: "
                "pip install onnxruntime"
            ) from exc

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.path = path
        self._session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        inputs, outputs = self._session.get_inputs(), self._session.get_outputs()
        self._obs_name = inputs[0].name
        memory_in, memory_out = inputs[1:], outputs[1:]
        if len(memory_in) != len(memory_out):
            raise ValueError(
                f"{path}: {len(memory_in)} memory inputs but {len(memory_out)} memory outputs; a "
                "recurrent policy returns the next value of each memory input after its action, in "
                "the same order"
            )
        self._memory_shapes: dict[str, tuple[int, ...]] = {}
        for i, o in zip(memory_in, memory_out, strict=True):
            if not all(isinstance(d, int) for d in i.shape) or list(i.shape) != list(o.shape):
                raise ValueError(
                    f"{path}: memory input {i.name} {i.shape} and output {o.name} {o.shape} must have "
                    "one fixed shape"
                )
            self._memory_shapes[i.name] = tuple(i.shape)
        self._memory: dict[str, np.ndarray] = {}
        self.reset()

    @property
    def recurrent(self) -> bool:
        """Whether the policy carries memory from one call to the next."""
        return bool(self._memory_shapes)

    def reset(self) -> None:
        """Zero the memory, as at the start of a run."""
        self._memory = {n: np.zeros(s, dtype=np.float32) for n, s in self._memory_shapes.items()}

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        feed = {self._obs_name: np.asarray(obs, dtype=np.float32)[None], **self._memory}
        action, *memory = self._session.run(None, feed)
        self._memory = dict(zip(self._memory_shapes, memory, strict=True))
        return action.reshape(-1)
