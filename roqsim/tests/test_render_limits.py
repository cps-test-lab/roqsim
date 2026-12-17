# Copyright (C) 2026 Frederik Pasch
#
# SPDX-License-Identifier: Apache-2.0

"""A model with more materials or textures than MuJoCo's renderer holds is refused before a GL context
opens, by name, and ``roqsim check`` reports it: MuJoCo itself fails inside ``MjrContext``, which reads
as a GL failure."""

from __future__ import annotations

import textwrap
from types import SimpleNamespace

import mujoco
import pytest

from roqsim.check import check_world
from roqsim.rendering import (
    MAX_MATERIALS,
    MAX_TEXTURES,
    FrameRenderer,
    RenderLimitError,
    render_limit_problems,
)


def _crowded_xml(n: int) -> str:
    """A floor and *n* boxes, each with a material of its own colour (distinct, so nothing merges)."""
    mats = "".join(
        f'<material name="m{i}" rgba="{(i % 97) / 97:.4f} {(i // 97 % 97) / 97:.4f} 0.5 1"/>'
        for i in range(n)
    )
    boxes = "".join(
        f'<geom type="box" size="0.01 0.01 0.01" pos="{i * 0.03:.2f} 0 0.01" material="m{i}"/>'
        for i in range(n)
    )
    return (
        f"<mujoco><asset>{mats}</asset><worldbody>"
        f'<geom type="plane" size="5 5 0.1"/>{boxes}</worldbody></mujoco>'
    )


def test_a_model_within_the_limits_has_no_problem():
    assert render_limit_problems(SimpleNamespace(nmat=MAX_MATERIALS, ntex=MAX_TEXTURES)) == []


def test_each_limit_exceeded_is_named():
    problems = render_limit_problems(
        SimpleNamespace(nmat=MAX_MATERIALS + 260, ntex=MAX_TEXTURES + 1)
    )
    assert len(problems) == 2
    assert f"{MAX_MATERIALS + 260} materials" in problems[0] and str(MAX_MATERIALS) in problems[0]
    assert "textures" in problems[1]


def test_a_renderer_refuses_a_model_it_cannot_hold_before_opening_gl():
    model = mujoco.MjModel.from_xml_string(_crowded_xml(MAX_MATERIALS + 1))
    with pytest.raises(RenderLimitError, match=f"{MAX_MATERIALS + 1} materials"):
        FrameRenderer(model, 32, 32)


def test_check_reports_a_world_its_renderer_cannot_hold(tmp_path):
    (tmp_path / "crowded.xml").write_text(_crowded_xml(MAX_MATERIALS + 1))
    world = tmp_path / "crowded.yaml"
    world.write_text(textwrap.dedent("sim: {world: crowded.xml}\n"))
    report = check_world(str(world), instants=False)
    assert report["ok"] is False
    (problem,) = report["problems"]
    assert problem["stage"] == "configure"
    assert f"{MAX_MATERIALS + 1} materials" in problem["message"]
