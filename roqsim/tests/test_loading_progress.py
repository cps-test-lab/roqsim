# Copyright (C) 2026 Frederik Pasch
#
# SPDX-License-Identifier: Apache-2.0

"""A world's loading says what it is doing: the engine reports each phase and each plugin's loading
hook, a bake each entity it composes, and the loading window's splash shows the latest line without
redrawing for every one."""

from __future__ import annotations

import textwrap

from roqsim import splash
from roqsim.config import load_config
from roqsim.engine import Engine


def _world(tmp_path):
    (tmp_path / "crate.xml").write_text(
        '<mujoco><worldbody><body name="crate"><geom type="box" size="0.1 0.1 0.1"/></body>'
        "</worldbody></mujoco>"
    )
    path = tmp_path / "world.yaml"
    path.write_text(
        textwrap.dedent(
            """
            sim: {}
            components:
              - name: crate
                spawn_model: {model: crate.xml, motion: static}
            """
        ).lstrip()
    )
    return path


def test_the_engine_reports_each_phase_of_a_load_in_order(tmp_path):
    lines = []
    engine = Engine(load_config(str(_world(tmp_path))), preview=True)
    engine.ctx.progress = lines.append
    with engine:
        pass
    assert lines[0] == "Loading the world"
    assert "Building crate" in lines
    assert lines.index("Building crate") < lines.index("Compiling the model")
    assert all(
        not line.startswith("Configuring") for line in lines[: lines.index("Compiling the model")]
    )


def test_a_load_without_a_progress_reader_reports_nothing(tmp_path):
    engine = Engine(load_config(str(_world(tmp_path))), preview=True)
    assert engine.ctx.progress is None
    with engine:
        engine.ctx.report_progress("unread")  # nothing to show it: no effect


def test_the_splash_shows_the_latest_line_at_most_every_interval(monkeypatch):
    shown = []
    monkeypatch.setattr(splash, "show_loading_overlay", lambda viewer, text: shown.append(text))
    now = [100.0]
    monkeypatch.setattr(splash.time, "monotonic", lambda: now[0])
    status = splash.LoadingStatus(viewer=object(), interval=0.1)
    status("Building a")
    status("Building b")  # within the interval: not drawn
    now[0] += 0.2
    status("Compiling the model")
    assert shown == ["Loading… Building a", "Loading… Compiling the model"]


def test_a_bake_reports_each_entity_it_composes(tmp_path):
    from test_bake_compose import synthetic_bake, write_world

    from roqsim.bake.store import read_meta

    world = write_world(tmp_path)
    synthetic_bake(world)
    total = len(read_meta(tmp_path / "room.bake")["entities"])
    lines = []
    engine = Engine(load_config(str(world)), preview=True)
    engine.ctx.progress = lines.append
    with engine:
        pass
    composing = [line for line in lines if line.startswith("Composing the baked light")]
    assert composing == [f"Composing the baked light {i}/{total}" for i in range(1, total + 1)]
    assert "Matching the world to its baked light" in lines
