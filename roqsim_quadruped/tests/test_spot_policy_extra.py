"""``roqsim_quadruped`` needs no torch; only the Spot policy does, and its absence fails naming the extra.

The Spot policy is TorchScript, which its licence forbids converting (THIRD_PARTY.md), so torch is the
optional ``spot`` extra rather than a dependency of the package.
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

import pytest

from roqsim.config import load_config_from_dict
from roqsim.engine import Engine

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_torch_is_the_spot_extra_and_no_dependency():
    project = tomllib.loads(PYPROJECT.read_text())["project"]
    assert not [r for r in project["dependencies"] if r.startswith("torch")]
    assert project["optional-dependencies"]["spot"] == ["torch>=2.0,<2.16"]


def test_spot_without_torch_fails_naming_the_extra(tmp_path, monkeypatch):
    policy = tmp_path / "spot_policy.pt"
    policy.write_bytes(b"")  # a file is there; torch to load it is not
    monkeypatch.setitem(sys.modules, "torch", None)  # `import torch` raises ImportError
    world = {
        "sim": {"timestep": 0.002},
        "components": [
            {
                "spawn_robot": {"model": "spot", "prefix": "r_", "default_plugins": False},
                "name": "r",
                "components": [{"spot_locomotion": {"policy_path": str(policy)}}],
            }
        ],
    }
    engine = Engine(load_config_from_dict(world, base_dir=Path(".")))
    try:
        with pytest.raises(RuntimeError, match=r"roqsim_quadruped\[spot\]"):
            engine.setup()
    finally:
        engine.shutdown()
