"""Importing a locomotion plugin loads no inference runtime.

``roqsim plugins list`` and ``describe`` import every registered plugin class, so a runtime imported
with the module would be loaded by every tool that only lists what is installed.
"""

from __future__ import annotations

import subprocess
import sys


def test_importing_the_locomotion_plugins_loads_neither_torch_nor_onnxruntime():
    code = (
        "import sys, roqsim\n"
        "import roqsim_humanoid.plugins.g1_locomotion, roqsim_humanoid.plugins.oli_locomotion\n"
        "print(sorted(m for m in ('torch', 'onnxruntime') if m in sys.modules))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]", out.stdout


def test_the_package_runs_its_policies_on_onnxruntime_and_declares_no_torch():
    import tomllib
    from pathlib import Path

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    deps = tomllib.loads(pyproject.read_text())["project"]["dependencies"]
    names = {d.split(">")[0].split("<")[0].split("=")[0].strip() for d in deps}
    assert "onnxruntime" in names and "torch" not in names, deps
