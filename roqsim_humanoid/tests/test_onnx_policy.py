"""``OnnxPolicy``: the one loader the humanoid policies run through.

The models here are built in the test, a few nodes each, so every property is checked against a
model whose answer is known: one thread, memory carried from call to call and zeroed on reset, and a
loud failure for a missing file, a missing onnxruntime and memory that does not pair up.
"""

from __future__ import annotations

import sys

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from roqsim_humanoid.onnx_policy import OnnxPolicy


def _save(tmp_path, graph, name="policy.onnx"):
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    path = tmp_path / name
    onnx.save(model, str(path))
    return path


def _feed_forward(tmp_path, weight):
    """act = obs @ weight.T"""
    graph = helper.make_graph(
        [helper.make_node("Gemm", ["obs", "w"], ["act"], transB=1)],
        "ff",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, weight.shape[1]])],
        [helper.make_tensor_value_info("act", TensorProto.FLOAT, [1, weight.shape[0]])],
        [numpy_helper.from_array(weight.astype(np.float32), "w")],
    )
    return _save(tmp_path, graph)


def _accumulator(tmp_path, n=3, outputs=("act", "h_out")):
    """h_out = h + obs, act = 2 * h_out: the action is a function of every observation so far."""
    nodes = [
        helper.make_node("Add", ["h", "obs"], ["h_out"]),
        helper.make_node("Mul", ["h_out", "two"], ["act"]),
    ]
    graph = helper.make_graph(
        nodes,
        "acc",
        [
            helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, n]),
            helper.make_tensor_value_info("h", TensorProto.FLOAT, [1, n]),
        ],
        [helper.make_tensor_value_info(o, TensorProto.FLOAT, [1, n]) for o in outputs],
        [numpy_helper.from_array(np.full((1, n), 2.0, dtype=np.float32), "two")],
    )
    return _save(tmp_path, graph)


def test_a_feed_forward_policy_maps_one_observation_to_a_flat_action(tmp_path):
    weight = np.arange(12, dtype=np.float32).reshape(4, 3)
    policy = OnnxPolicy(_feed_forward(tmp_path, weight))
    obs = np.array([1.0, -2.0, 0.5])
    np.testing.assert_allclose(policy(obs), weight @ obs, rtol=1e-6)
    assert policy(obs).shape == (4,)
    assert not policy.recurrent
    policy.reset()  # nothing to clear, and no error for it


def test_a_recurrent_policy_carries_its_memory_and_a_reset_clears_it(tmp_path):
    policy = OnnxPolicy(_accumulator(tmp_path))
    assert policy.recurrent
    one = np.ones(3, dtype=np.float32)
    np.testing.assert_allclose(policy(one), 2 * one)
    np.testing.assert_allclose(policy(one), 4 * one)  # the memory came back in
    np.testing.assert_allclose(policy(one), 6 * one)
    policy.reset()
    np.testing.assert_allclose(policy(one), 2 * one)


def test_the_session_runs_on_one_thread(tmp_path):
    policy = OnnxPolicy(_feed_forward(tmp_path, np.eye(3)))
    options = policy._session.get_session_options()
    assert (options.intra_op_num_threads, options.inter_op_num_threads) == (1, 1)


def test_a_missing_model_file_fails_naming_it(tmp_path):
    missing = tmp_path / "nowhere.onnx"
    with pytest.raises(FileNotFoundError, match="nowhere.onnx"):
        OnnxPolicy(missing)


def test_a_missing_onnxruntime_fails_naming_it(tmp_path, monkeypatch):
    path = _feed_forward(tmp_path, np.eye(3))
    monkeypatch.setitem(sys.modules, "onnxruntime", None)  # `import onnxruntime` raises ImportError
    with pytest.raises(RuntimeError, match="needs onnxruntime"):
        OnnxPolicy(path)


def test_memory_inputs_without_their_outputs_are_refused(tmp_path):
    """A recurrent model exported without its next memory would silently run memoryless."""
    path = _accumulator(tmp_path, outputs=("act",))
    with pytest.raises(ValueError, match="1 memory inputs but 0 memory outputs"):
        OnnxPolicy(path)
