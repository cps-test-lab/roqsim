# SPDX-License-Identifier: Apache-2.0
"""llvmpipe gets as many rasteriser threads as the process has CPUs, chosen at ``import roqsim``.

Unset, Mesa starts one thread per CPU the process can see, so a camera drawn in software in a
container limited to a few of a many-core node's CPUs spends about half its CPU on threads waiting
for one another. The tests that import roqsim run in a subprocess: the choice is made once, at
import, as the backend's is (``test_gl_boot.py``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from roqsim import gl


def _run(code: str, **env) -> str:
    child = os.environ.copy()
    for key in ("LP_NUM_THREADS", "ROQSIM_NO_GL_SELECT", "PYOPENGL_PLATFORM", "MUJOCO_GL"):
        child.pop(key, None)
    for key, value in env.items():
        child[key] = value
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], capture_output=True, text=True, env=child, timeout=120
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


@pytest.fixture
def cgroup(tmp_path, monkeypatch):
    """Point the cgroup files at *tmp_path*; returns a writer for them."""
    v2, quota, period = tmp_path / "cpu.max", tmp_path / "quota", tmp_path / "period"
    monkeypatch.setattr(gl, "_CGROUP_V2_CPU_MAX", str(v2))
    monkeypatch.setattr(gl, "_CGROUP_V1_QUOTA", str(quota))
    monkeypatch.setattr(gl, "_CGROUP_V1_PERIOD", str(period))
    monkeypatch.setattr(gl.os, "sched_getaffinity", lambda _pid: set(range(88)))

    def write(*, v2_text=None, v1=None):
        if v2_text is not None:
            v2.write_text(v2_text + "\n")
        if v1 is not None:
            quota.write_text(f"{v1[0]}\n")
            period.write_text(f"{v1[1]}\n")

    return write


def test_a_cgroup_v2_limit_is_the_budget(cgroup):
    cgroup(v2_text="400000 100000")
    assert gl.cgroup_cpu_limit() == 4.0
    assert gl.cpu_budget() == 4


def test_a_fractional_limit_rounds_up_and_never_below_one(cgroup):
    cgroup(v2_text="150000 100000")
    assert gl.cpu_budget() == 2
    cgroup(v2_text="10000 100000")
    assert gl.cpu_budget() == 1


def test_no_limit_leaves_the_cpus_it_may_run_on(cgroup):
    cgroup(v2_text="max 100000")
    assert gl.cgroup_cpu_limit() is None
    assert gl.cpu_budget() == 88


def test_a_cgroup_v1_limit_is_read_where_there_is_no_v2(cgroup):
    cgroup(v1=(200000, 100000))
    assert gl.cpu_budget() == 2
    cgroup(v1=(-1, 100000))
    assert gl.cpu_budget() == 88


def test_the_affinity_bounds_a_larger_limit(cgroup, monkeypatch):
    cgroup(v2_text="800000 100000")
    monkeypatch.setattr(gl.os, "sched_getaffinity", lambda _pid: {0, 1, 2})
    assert gl.cpu_budget() == 3


def test_no_readable_limit_is_no_limit(cgroup):
    assert gl.cgroup_cpu_limit() is None
    assert gl.cpu_budget() == 88


def test_import_roqsim_sets_the_thread_count_to_the_budget():
    budget = gl.cpu_budget()
    assert _run("import roqsim, os; print(os.environ['LP_NUM_THREADS'])") == str(budget)


def test_an_explicit_thread_count_is_never_overridden():
    assert _run("import roqsim, os; print(os.environ['LP_NUM_THREADS'])", LP_NUM_THREADS="0") == "0"
    assert _run("import roqsim, os; print(os.environ['LP_NUM_THREADS'])", LP_NUM_THREADS="3") == "3"


def test_the_opt_out_leaves_it_to_mesa():
    probe = "import roqsim, os; print(os.environ.get('LP_NUM_THREADS'))"
    assert _run(probe, ROQSIM_NO_GL_SELECT="1") == "None"


_RECORD = """
import json, mujoco, roqsim
from roqsim.rendering import FrameRenderer, bound_gl_record
model = mujoco.MjModel.from_xml_string(
    '<mujoco><worldbody><geom type="box" size=".3 .3 .3"/></worldbody></mujoco>'
)
FrameRenderer(model, 64, 48).render(mujoco.MjData(model))
print(json.dumps(bound_gl_record()))
"""


def test_a_software_context_records_its_thread_count():
    import ctypes.util

    if not ctypes.util.find_library("OSMesa"):
        pytest.skip("no libOSMesa: no software context to bind here")
    (row,) = json.loads(_run(_RECORD, MUJOCO_GL="osmesa", LP_NUM_THREADS="2"))
    assert row["software"] is True and row["threads"] == 2
