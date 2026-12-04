"""--floor outline: the floor, and a ceiling, cover what the walls enclose and end just past them,
following the building's outline instead of filling its bounding rectangle."""

from __future__ import annotations

import contextlib
import io
import json

import numpy as np
import pytest

from roqsim_scenes.cli import floorplan_to_world as fw


def _line(i, a, b, **extra):
    return {"id": i, "x0_m": a[0], "y0_m": a[1], "x1_m": b[0], "y1_m": b[1], **extra}


# an L: a 10 x 4 m wing and a 4 x 6 m wing, so the bounding rectangle's north-east is outside
L_ROOM = [
    _line(1, (0, 0), (10, 0), thickness_m=0.3),
    _line(2, (10, 0), (10, 4), thickness_m=0.3),
    _line(3, (10, 4), (4, 4), thickness_m=0.2),
    _line(4, (4, 4), (4, 10), thickness_m=0.2),
    _line(5, (4, 10), (0, 10), thickness_m=0.3),
    _line(6, (0, 10), (0, 0), thickness_m=0.3),
]


def _generate(tmp_path, plan, **kw):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return fw.generate(
            plan, tmp_path / "scene", "s", tmp_path / "w" / "s.yaml", {}, 2.5, 0.1, 2.0, **kw
        )


def _covers(path, x, y):
    """Whether the mesh's top faces cover the point (x, y)."""
    text = path.read_text().splitlines()
    v = np.array([[float(c) for c in ln.split()[1:4]] for ln in text if ln.startswith("v ")])
    # each slab is a box_uv: 24 corners; its footprint is its vertices' extent
    for k in range(0, len(v), 24):
        box = v[k : k + 24]
        lo, hi = box.min(axis=0), box.max(axis=0)
        if lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]:
            return True
    return False


def test_the_floor_follows_the_outline(tmp_path):
    _generate(tmp_path, {"lines": L_ROOM}, floor="outline")
    floor = tmp_path / "scene" / "meshes" / "Floor.obj"
    assert _covers(floor, 2, 2) and _covers(floor, 8, 2) and _covers(floor, 2, 8)
    assert not _covers(floor, 8, 8)  # outside the L, inside its bounding rectangle
    assert _covers(floor, -0.15, 2)  # under the west wall, its outer face at -0.15
    assert not _covers(floor, -0.4, 2)  # and not much further
    assert not _covers(floor, 4.4, 8)  # east of the 0.2 m wall at x = 4


def test_a_door_to_the_outside_lets_no_floor_out(tmp_path):
    plan = {"lines": L_ROOM, "doors": [{"id": 1, "line_id": 1, "t": 0.5, "width_m": 1.0}]}
    _generate(tmp_path, plan, floor="outline")
    floor = tmp_path / "scene" / "meshes" / "Floor.obj"
    assert not _covers(floor, 5, -1.0) and not _covers(floor, 8, 8)


def test_the_ceiling_follows_the_floor(tmp_path):
    _generate(tmp_path, {"lines": L_ROOM}, floor="outline", ceiling=True)
    ceiling = tmp_path / "scene" / "meshes" / "Ceiling.obj"
    assert _covers(ceiling, 2, 8) and not _covers(ceiling, 8, 8)


def test_the_rectangle_stays_the_default(tmp_path):
    _generate(tmp_path, {"lines": L_ROOM})
    assert _covers(tmp_path / "scene" / "meshes" / "Floor.obj", 8, 8)


def test_walls_that_enclose_nothing_are_refused(tmp_path):
    with pytest.raises(ValueError, match="enclose no floor"):
        _generate(tmp_path, {"lines": L_ROOM[:3]}, floor="outline")


def test_the_option_is_on_the_command_line(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"lines": L_ROOM}))
    args = ["--floorplan", str(plan), "--out-dir", str(tmp_path / "s"), "--scene-name", "s"]
    args += ["--world-out", str(tmp_path / "w.yaml"), "--floor", "outline"]
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        assert fw.main(args) == 0
    assert not _covers(tmp_path / "s" / "meshes" / "Floor.obj", 8, 8)


def test_the_floor_ends_a_cell_past_the_outer_faces(tmp_path):
    # a 6 m square of 0.2 m walls: their outer faces at -0.1 and 6.1
    square = [(0, 0), (6, 0), (6, 6), (0, 6)]
    walls = [_line(k + 1, square[k], square[(k + 1) % 4], thickness_m=0.2) for k in range(4)]
    _generate(tmp_path, {"lines": walls}, floor="outline")
    floor = tmp_path / "scene" / "meshes" / "Floor.obj"
    assert _covers(floor, -0.12, 3) and _covers(floor, 6.12, 3)
    assert not _covers(floor, -0.18, 3) and not _covers(floor, 6.18, 3)
