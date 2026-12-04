"""The sketch window carries each wall's thickness and the columns: seeded, edited and sent back.

A floorplan converted from a building's meshes states a thickness per wall and its columns; a person
reviewing it in the window must get both back as they left them, and be able to change them.
"""

from __future__ import annotations

import json
import types

import pytest
from roqsim_scene_builder.floorplan_window import (
    SketchModel,
    column_dims_error,
    load_sketch,
    thickness_error,
    write_result,
)

from roqsim.floorplan_geometry import SKETCH_VERSION, check_sketch

SEED = {
    "version": 2,
    "lines": [
        {"id": 1, "x0_m": 0, "y0_m": 0, "x1_m": 6, "y1_m": 0, "thickness_m": 0.38},
        {"id": 2, "x0_m": 6, "y0_m": 0, "x1_m": 6, "y1_m": 4},
    ],
    "columns": [
        {"id": 1, "x_m": 2.0, "y_m": 2.0, "width_m": 0.3, "depth_m": 0.4, "yaw_deg": 12.5},
        {"id": 2, "x_m": 4.0, "y_m": 2.0, "diameter_m": 0.35},
    ],
}


def test_a_seeded_thickness_and_columns_come_back_as_they_went_in():
    model, _ = load_sketch(SEED)
    out = write_result(None, "", model)
    assert out["version"] == 2  # what version 2 added, and nothing newer
    assert [ln.get("thickness_m") for ln in out["lines"]] == [0.38, None]
    assert out["columns"] == SEED["columns"]
    check_sketch(out, "returned sketch")


def test_a_sketch_without_columns_says_none():
    model, _ = load_sketch({"lines": SEED["lines"]})
    assert "columns" not in write_result(None, "", model)


def test_a_split_wall_keeps_its_thickness_on_both_halves():
    model, _ = load_sketch(SEED)
    model._split_line_at_point(model.line_by_id(1), 3.0, 0.0)
    assert sorted(ln.thickness_m or 0 for ln in model.lines) == [0, 0.38, 0.38]


def test_new_walls_take_the_thickness_set_for_them():
    model = SketchModel()
    model.add_wall(0, 0, 4, 0, tol_m=0.1)
    model.wall_thickness_m = 0.25
    model.add_wall(4, 0, 4, 3, tol_m=0.1)
    assert [ln.thickness_m for ln in model.lines] == [None, 0.25]


def test_a_wall_s_thickness_is_set_or_cleared_and_a_bad_one_refused():
    model, _ = load_sketch(SEED)
    assert model.set_line_thickness(2, "0.2") is None
    assert model.line_by_id(2).thickness_m == 0.2
    assert model.set_line_thickness(1, "") is None
    assert model.line_by_id(1).thickness_m is None
    assert "thicker than 0" in model.set_line_thickness(1, "0")
    assert "not a thickness" in model.set_line_thickness(1, "abc")
    assert model.line_by_id(1).thickness_m is None
    assert thickness_error("-1")


def test_columns_are_placed_found_and_deleted_by_id():
    model = SketchModel()
    a = model.add_column(1.0, 1.0)
    b = model.add_column(3.0, 1.0, diameter_m=0.4)
    assert (a.id, b.id, a.width_m, a.depth_m) == (1, 2, 0.3, 0.3)
    assert model.column_at(3.1, 1.0, tol_m=0.05) is b
    assert model.column_at(2.0, 1.0, tol_m=0.05) is None
    model.delete_column(1)
    assert [c.id for c in model.columns] == [2]
    assert model.add_column(0, 0).id == 3  # ids are not reused


@pytest.mark.parametrize(
    ("dims", "ok"),
    [
        (("0.3", "0.4", "", ""), True),
        (("0.3", "0.4", "15", ""), True),
        (("", "", "", "0.35"), True),
        (("0.3", "", "", ""), False),
        (("0", "0.4", "", ""), False),
        (("", "", "", "0"), False),
        (("a", "0.4", "", ""), False),
    ],
)
def test_column_dimensions_are_checked_as_typed(dims, ok):
    assert (column_dims_error(*dims) is None) is ok


# --- the window itself, on a throwaway display ------------------------------------------------


@pytest.fixture
def app(virtual_display, tmp_path):
    import tkinter as tk

    from roqsim_scene_builder.floorplan_window import _SketchApp

    model, comment = load_sketch(SEED)
    out = tmp_path / "sketch.json"
    window = _SketchApp(tk, "", "", model, comment, str(out), (900, 600))
    window.root.update()
    yield window, out
    try:
        window.root.destroy()
    except tk.TclError:
        pass


def _click(window, x_m, y_m):
    px, py = window._to_px(x_m, y_m)
    event = types.SimpleNamespace(x=px, y=py)
    window._on_press(event)
    window._on_release(event)


def test_the_window_places_a_column_and_sends_edits_back(app):
    window, out = app
    window.mode_var.set("column")
    window._on_mode_change()
    _click(window, 3.0, 3.0)
    assert [c.id for c in window.model.columns] == [1, 2, 3]
    # a wall's thickness typed in its row, and a column made round in its row
    line, entry = next((ln, e) for ln, e in window._line_fields if ln.id == 2)
    entry.delete(0, "end")
    entry.insert(0, "0.155")
    col, fields = window._column_fields[0]
    fields["ø"].insert(0, "0.5")
    window._submit()
    sent = json.loads(out.read_text())
    assert [ln.get("thickness_m") for ln in sent["lines"]] == [0.38, 0.155]
    assert sent["columns"][0] == {"id": 1, "x_m": 2.0, "y_m": 2.0, "diameter_m": 0.5}
    assert sent["columns"][2]["width_m"] == 0.3
    assert window.exit_code == 0


def test_the_window_deletes_and_moves_a_column(app):
    window, _ = app
    window.mode_var.set("delete")
    _click(window, 4.0, 2.0)
    assert [c.id for c in window.model.columns] == [1]
    window.mode_var.set("move")
    px, py = window._to_px(2.0, 2.0)
    window._on_press(types.SimpleNamespace(x=px, y=py))
    qx, qy = window._to_px(2.5, 1.0)
    window._on_motion(types.SimpleNamespace(x=qx, y=qy))
    window._on_release(types.SimpleNamespace(x=qx, y=qy))
    col = window.model.columns[0]
    assert (col.x_m, col.y_m) == (pytest.approx(2.5, abs=0.02), pytest.approx(1.0, abs=0.02))
    window._undo_edit()
    assert (window.model.columns[0].x_m, window.model.columns[0].y_m) == (2.0, 2.0)


def test_a_bad_thickness_keeps_the_window_open(app):
    window, out = app
    _, entry = window._line_fields[0]
    entry.delete(0, "end")
    entry.insert(0, "-1")
    window._submit()
    assert window.exit_code == 3 and not out.exists()
    assert "thicker than 0" in window.status.cget("text")


def test_a_refused_column_size_shows_the_kept_values_again(app):
    window, _ = app
    col, fields = window._column_fields[0]
    fields["width"].delete(0, "end")
    fields["width"].insert(0, "-1")
    assert window._apply_column_dims(col, fields) is False
    assert "C1" in window.status.cget("text")
    assert fields["width"].get() == "0.3" and col.width_m == 0.3


def test_a_seeded_floor_comes_back_untouched():
    model, _ = load_sketch({**SEED, "floor": "rect"})
    out = write_result(None, "", model)
    assert out["floor"] == "rect" and out["version"] == 3
    model, _ = load_sketch(SEED)
    assert "floor" not in write_result(None, "", model)
