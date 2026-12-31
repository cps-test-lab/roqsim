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


def _texture_xml(n: int) -> str:
    textures = "".join(
        f'<texture name="t{i}" type="2d" builtin="flat" rgb1="{(i % 97) / 97:.4f} 0.5 0.5" '
        'width="2" height="2"/>'
        for i in range(n)
    )
    return f"<mujoco><asset>{textures}</asset><worldbody><geom size='1'/></worldbody></mujoco>"


@pytest.mark.parametrize(
    ("xml", "limit"),
    [(_crowded_xml, MAX_MATERIALS), (_texture_xml, MAX_TEXTURES)],
    ids=["materials", "textures"],
)
def test_the_limits_are_where_mujoco_refuses(xml, limit):
    """MuJoCo's renderer opens at each limit and refuses one past it: the constants are MuJoCo's,
    not the names of its macros."""
    within = mujoco.MjModel.from_xml_string(xml(limit))
    past = mujoco.MjModel.from_xml_string(xml(limit + 1))
    try:
        renderer = mujoco.Renderer(within, 8, 8)
    except Exception as err:  # noqa: BLE001 -- no offscreen GL here: nothing to measure against
        if "Maximum number" in str(err):
            raise
        pytest.skip(f"no offscreen GL: {err}")
    renderer.close()
    with pytest.raises(Exception, match="Maximum number"):
        mujoco.Renderer(past, 8, 8)


def test_a_loading_window_refuses_a_world_it_cannot_hold_before_loading_it():
    from roqsim.runner import adopt_world

    loaded = []
    window = SimpleNamespace(_get_sim=lambda: SimpleNamespace(load=lambda *a: loaded.append(a)))
    model = mujoco.MjModel.from_xml_string(_crowded_xml(MAX_MATERIALS + 1))
    engine = SimpleNamespace(ctx=SimpleNamespace(model=model, data=mujoco.MjData(model)))
    with pytest.raises(RenderLimitError, match=f"{MAX_MATERIALS + 1} materials"):
        adopt_world(window, engine)
    assert loaded == []


def test_a_scenario_window_says_the_limit_not_how_to_install_gl():
    from roqsim import viewer

    model = mujoco.MjModel.from_xml_string(_crowded_xml(MAX_MATERIALS + 1))
    ctx = SimpleNamespace(model=model, data=mujoco.MjData(model))
    with pytest.raises(RenderLimitError, match=f"{MAX_MATERIALS + 1} materials"):
        viewer.PassiveViewer(ctx)
