"""--floor outline: the floor, and a ceiling, cover what the walls enclose and end just past them,
following the building's outline instead of filling its bounding rectangle."""

from __future__ import annotations

import contextlib
import io
import json
import math
import re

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


def _top_uv_offsets(path):
    """``uv - (x, y)`` at each corner of the mesh's faces lying in its top plane."""
    offsets = []
    rows = [ln.split() for ln in path.read_text().splitlines() if ln.strip()]
    v = np.array([[float(c) for c in r[1:4]] for r in rows if r[0] == "v"])
    vt = np.array([[float(c) for c in r[1:3]] for r in rows if r[0] == "vt"])
    top = v[:, 2].max()
    for r in rows:
        if r[0] != "f":
            continue
        corners = [[int(i) - 1 for i in c.split("/")[:2]] for c in r[1:]]
        if all(abs(v[a][2] - top) < 1e-9 for a, _ in corners):
            offsets += [vt[t] - v[a][:2] for a, t in corners]
    return np.array(offsets)


@pytest.mark.parametrize("what", ["Floor", "Ceiling"])
def test_the_texture_runs_on_across_the_slabs(tmp_path, what):
    _generate(tmp_path, {"lines": L_ROOM}, floor="outline", ceiling=True)
    offsets = _top_uv_offsets(tmp_path / "scene" / "meshes" / f"{what}.obj")
    assert len(offsets) > 4  # more than one slab
    # one mapping over all of them: the UVs are the position, less one shift common to every slab
    assert np.ptp(offsets, axis=0).max() < 1e-9


def test_the_rectangle_is_the_default(tmp_path):
    _generate(tmp_path, {"lines": L_ROOM})
    assert _covers(tmp_path / "scene" / "meshes" / "Floor.obj", 8, 8)
    manifest = json.loads((tmp_path / "scene" / "scene.json").read_text())
    assert "floor" not in manifest


def test_an_outline_asked_of_walls_that_enclose_nothing_is_refused(tmp_path):
    with pytest.raises(ValueError, match="enclose no room"):
        _generate(tmp_path, {"lines": L_ROOM[:3]}, floor="outline")


def test_an_outline_left_open_is_refused_naming_where(tmp_path):
    # the west wall stops 0.8 m short of the south-west corner
    lines = [*L_ROOM[:5], _line(6, (0, 10), (0, 0.8), thickness_m=0.3)]
    with pytest.raises(ValueError, match="outline is open") as refused:
        _generate(tmp_path, {"lines": lines}, floor="outline")
    # the gap runs from the south wall's inner face, y = 0.15, to y = 0.8, across x = 0
    width, x, y = map(
        float, re.search(r"gap of about (\S+) m at \((\S+), (\S+)\)", str(refused.value)).groups()
    )
    assert width == pytest.approx(0.65, abs=0.1)
    assert (x, y) == pytest.approx((0, 0.475), abs=0.15)


def test_a_doorway_without_a_lintel_keeps_the_outline_closed(tmp_path):
    plan = {
        "lines": L_ROOM,
        "doors": [{"id": 1, "line_id": 1, "t": 0.5, "width_m": 1.2, "height_m": 2.5}],
    }
    _generate(tmp_path, plan, floor="outline")
    floor = tmp_path / "scene" / "meshes" / "Floor.obj"
    assert _covers(floor, 2, 2) and not _covers(floor, 5, -1.0) and not _covers(floor, 8, 8)


def test_walls_thinner_than_a_cell_close_the_trace(tmp_path):
    thin = [dict(line, thickness_m=0.02) for line in L_ROOM]
    _generate(tmp_path, {"lines": thin}, floor="outline")
    floor = tmp_path / "scene" / "meshes" / "Floor.obj"
    assert _covers(floor, 2, 2) and not _covers(floor, 8, 8)


def test_a_stated_floor_is_kept_in_the_floorplan_for_a_rebuild(tmp_path):
    _generate(tmp_path, {"lines": L_ROOM}, floor="rect")
    kept = json.loads((tmp_path / "scene" / "floorplan.json").read_text())
    assert kept["floor"] == "rect"
    again = tmp_path / "again"
    again.mkdir()
    _generate(again, kept)
    assert _covers(again / "scene" / "meshes" / "Floor.obj", 8, 8)


@pytest.mark.parametrize(("floor", "drawn"), [("outline", False), ("rect", True)])
def test_the_baked_world_draws_no_ground_round_an_outline(tmp_path, floor, drawn):
    import mujoco

    _generate(tmp_path, {"lines": L_ROOM}, floor=floor)
    model = mujoco.MjModel.from_xml_path(str(tmp_path / "w" / "s" / "s.xml"))
    names = {model.geom(g).name for g in range(model.ngeom)}
    assert ("floor_visual" in names) is drawn
    assert "floor" in names  # the ground plane still collides either way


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


@pytest.mark.parametrize("degrees", [10, 25, 45])
@pytest.mark.parametrize("thickness", [0.1, 0.38])
def test_the_floor_reaches_every_outer_face_and_at_most_8_cm_past_it_at_any_angle(
    tmp_path, degrees, thickness
):
    # a 6 m square turned off the trace's grid and set off it by part of a cell
    a = math.radians(degrees)
    corners = [
        (0.013 + x * math.cos(a) - y * math.sin(a), 0.031 + x * math.sin(a) + y * math.cos(a))
        for x, y in [(0, 0), (6, 0), (6, 6), (0, 6)]
    ]
    walls = [
        _line(k + 1, corners[k], corners[(k + 1) % 4], thickness_m=thickness) for k in range(4)
    ]
    _generate(tmp_path, {"lines": walls}, floor="outline")
    floor = tmp_path / "scene" / "meshes" / "Floor.obj"
    centre = np.mean(corners, axis=0)
    for k in range(4):
        p, q = np.array(corners[k]), np.array(corners[(k + 1) % 4])
        n = np.array([q[1] - p[1], p[0] - q[0]]) / np.linalg.norm(q - p)
        n = n if n @ (p - centre) > 0 else -n
        for f in np.linspace(0.2, 0.8, 13):
            face = p + f * (q - p) + n * thickness / 2
            assert _covers(floor, *face)
            assert not _covers(floor, *(face + n * 0.081))


def test_an_open_hall_beside_a_closed_room_is_refused_naming_its_walls(tmp_path):
    room = [
        _line(1, (0, 0), (4, 0), thickness_m=0.2),
        _line(2, (4, 0), (4, 4), thickness_m=0.2),
        _line(3, (4, 4), (0, 4), thickness_m=0.2),
        _line(4, (0, 4), (0, 0), thickness_m=0.2),
    ]
    hall = [
        _line(5, (4, 0), (10, 0), thickness_m=0.2),  # open to the east: no wall at x = 10
        _line(6, (4, 4), (10, 4), thickness_m=0.2),
    ]
    with pytest.raises(
        ValueError,
        match=r"lines 5, 6 reach \S+ m and \S+ m from every room the walls enclose, past the 2.6 m",
    ):
        _generate(tmp_path, {"lines": room + hall}, floor="outline")
    # stated as the rectangle, it builds
    _generate(tmp_path / "r", {"lines": room + hall}, floor="rect")


def test_the_gap_refused_is_up_to_about_a_metre(tmp_path):
    def west_wall_from(y):
        return [*L_ROOM[:5], _line(6, (0, 10), (0, y), thickness_m=0.3)]

    # the south wall's inner face is at y = 0.15: gaps of 0.95 m and of 1.25 m
    with pytest.raises(ValueError, match="outline is open: a gap of about"):
        _generate(tmp_path / "a", {"lines": west_wall_from(1.1)}, floor="outline")
    with pytest.raises(ValueError, match="enclose no room"):
        _generate(tmp_path / "b", {"lines": west_wall_from(1.4)}, floor="outline")


def _poly(points, thickness=0.2):
    n = len(points)
    return [_line(i + 1, points[i], points[(i + 1) % n], thickness_m=thickness) for i in range(n)]


SHARP = {
    "triangle": _poly([(0, 0), (8, 0), (1, 5)]),
    "corners_of_45_degrees": _poly([(0, 0), (8, 0), (4, 4)]),
    "trapezoid": _poly([(0, 0), (10, 0), (7, 4), (3, 4)]),
    "diagonal_partition": [
        *_poly([(0, 0), (8, 0), (8, 6), (0, 6)]),
        _line(5, (0, 0), (8, 6), thickness_m=0.12),
    ],
}


@pytest.mark.parametrize("name", SHARP)
def test_rooms_with_sharp_corners_build_with_their_outline(tmp_path, name):
    _generate(tmp_path, {"lines": SHARP[name]}, floor="outline")
    manifest = json.loads((tmp_path / "scene" / "scene.json").read_text())
    assert manifest.get("floor") == "outline"
    lines = SHARP[name]
    xs = [p for ln in lines for p in (ln["x0_m"], ln["x1_m"])]
    ys = [p for ln in lines for p in (ln["y0_m"], ln["y1_m"])]
    floor = tmp_path / "scene" / "meshes" / "Floor.obj"
    assert not _covers(floor, max(xs) - 0.3, max(ys) - 0.3) or name == "diagonal_partition"


def _rotated(lines, degrees, about=(0.0, 0.0)):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))

    def rot(x, y):
        x, y = x - about[0], y - about[1]
        return round(c * x - s * y, 6), round(s * x + c * y, 6)

    out = []
    for ln in lines:
        x0, y0 = rot(ln["x0_m"], ln["y0_m"])
        x1, y1 = rot(ln["x1_m"], ln["y1_m"])
        out.append({**ln, "x0_m": x0, "y0_m": y0, "x1_m": x1, "y1_m": y1})
    return out


@pytest.mark.parametrize("degrees", [0, 30])
def test_the_gap_refused_is_the_same_at_any_angle(tmp_path, degrees):
    def west_wall_from(y):
        return _rotated([*L_ROOM[:5], _line(6, (0, 10), (0, y), thickness_m=0.3)], degrees)

    with pytest.raises(ValueError, match="outline is open: a gap of about"):
        _generate(tmp_path / "a", {"lines": west_wall_from(1.1)}, floor="outline")  # 0.95 m
    with pytest.raises(ValueError, match="enclose no room"):  # 1.25 m: an open plan
        _generate(tmp_path / "b", {"lines": west_wall_from(1.4)}, floor="outline")


BOX = _poly([(0, 0), (6, 0), (6, 6), (0, 6)])


def test_a_wall_line_shorter_than_a_piece_keeps_the_trace_in_step(tmp_path):
    plan = {"lines": [*BOX, _line(5, (3, 3), (3.02, 3), thickness_m=0.2)]}
    _generate(tmp_path, plan, floor="outline")
    assert _covers(tmp_path / "scene" / "meshes" / "Floor.obj", 1, 1)


def test_a_wall_stepping_down_unjoined_at_a_corner_is_floored_under_it(tmp_path):
    # a 0.97 m wall continuing the south wall past the corner, its midline 9 cm off the other's
    lines = [*_poly([(0, 0), (6, 0), (6, 6), (0, 6)], thickness=0.38)]
    lines.append(_line(5, (6.0, -0.09), (6.97, -0.09), thickness_m=0.2))
    _generate(tmp_path, {"lines": lines}, floor="outline")
    floor = tmp_path / "scene" / "meshes" / "Floor.obj"
    assert _covers(floor, 6.9, -0.09) and not _covers(floor, 7.2, -0.09)


@pytest.mark.parametrize("past", [0.3, 0.9, 1.2])
def test_a_wall_run_on_past_a_corner_is_floored_under_it(tmp_path, past):
    lines = [*BOX[:3], _line(4, (0, 6), (0, -past), thickness_m=0.2)]
    _generate(tmp_path, {"lines": lines}, floor="outline")
    floor = tmp_path / "scene" / "meshes" / "Floor.obj"
    assert _covers(floor, 0, -past + 0.05)  # under the run-on, to its end
    assert not _covers(floor, 0.5, -past / 2 - 0.3) and not _covers(floor, 0, -past - 0.2)


def test_a_column_outside_every_room_is_refused_one_inside_is_floored(tmp_path):
    inside = {"id": 1, "x_m": 3, "y_m": 3, "width_m": 0.3, "depth_m": 0.3}
    _generate(tmp_path / "in", {"lines": BOX, "columns": [inside]}, floor="outline")
    outside = {"id": 2, "x_m": 9, "y_m": 3, "width_m": 0.3, "depth_m": 0.3}
    with pytest.raises(ValueError, match="column 2 touches no room the walls enclose"):
        _generate(tmp_path / "out", {"lines": BOX, "columns": [inside, outside]}, floor="outline")


@pytest.mark.parametrize("off", [0.013, 0.029, 0.041])
def test_a_column_just_off_an_outer_wall_is_refused_not_floored_apart(tmp_path, off):
    # 0.15 m clear of the east wall's outer face (x = 6.1): its floor would be a patch of its own
    near = {"id": 3, "x_m": 6.4 + off, "y_m": 3 + off, "width_m": 0.3, "depth_m": 0.3}
    with pytest.raises(ValueError, match="column 3 touches no room the walls enclose"):
        _generate(tmp_path, {"lines": BOX, "columns": [near]}, floor="outline")


def test_separate_buildings_close_together_leave_no_open_room(tmp_path):
    # 4 x 4 closed 4 m rooms, 1.1 m apart: every crossing of the streets is a small pocket
    lines = []
    for i in range(4):
        for j in range(4):
            x, y = i * 5.1, j * 5.1
            sq = [(x, y), (x + 4, y), (x + 4, y + 4), (x, y + 4)]
            n = len(lines)
            lines += [_line(n + k + 1, sq[k], sq[(k + 1) % 4], thickness_m=0.2) for k in range(4)]
    _generate(tmp_path, {"lines": lines}, floor="outline")
    floor = tmp_path / "scene" / "meshes" / "Floor.obj"
    assert _covers(floor, 2, 2) and not _covers(floor, 4.55, 4.55)
