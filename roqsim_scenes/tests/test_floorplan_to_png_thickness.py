"""The plan view draws each wall as thick as its line says, each column, and a scene's section under
the plan when asked."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("matplotlib")
from PIL import Image  # noqa: E402

from roqsim_scenes import floorplan_to_png as f2p  # noqa: E402
from roqsim_scenes import scene_mesh_io as mio  # noqa: E402

WALL_INK = (0x33, 0x38, 0x3D)
UNDERLAY_INK = tuple(int(f2p._INK["underlay"][i : i + 2], 16) for i in (1, 3, 5))


def _line(i, a, b, **extra):
    return {"id": i, "x0_m": a[0], "y0_m": a[1], "x1_m": b[0], "y1_m": b[1], **extra}


def _room(**south):
    return [
        _line(1, (0, 0), (10, 0), **south),
        _line(2, (10, 0), (10, 10)),
        _line(3, (10, 10), (0, 10)),
        _line(4, (0, 10), (0, 0)),
    ]


def _ink(tmp_path, floorplan, colour=WALL_INK, **kw):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"rooms": [], **floorplan}), encoding="utf-8")
    out = tmp_path / "plan.png"
    f2p.render(
        f2p.load_source(str(path)),
        out,
        scale_bar="none",
        legend="none",
        title="",
        rooms=False,
        width_px=800,
        **kw,
    )
    px = np.asarray(Image.open(out).convert("RGB")).astype(int)
    return int((np.abs(px - np.array(colour)).sum(axis=2) < 12).sum())


def test_a_thick_line_is_drawn_thicker(tmp_path):
    thin = _ink(tmp_path, {"lines": _room()})
    thick = _ink(tmp_path, {"lines": _room(thickness_m=0.6)})
    # one wall of four at six times the thickness: well over a third more ink
    assert thick > 1.6 * thin


def test_a_line_without_a_thickness_is_drawn_at_the_given_default(tmp_path):
    assert _ink(tmp_path, {"lines": _room()}, wall_thickness=0.3) > 2 * _ink(
        tmp_path, {"lines": _room()}, wall_thickness=0.1
    )


def test_columns_are_drawn(tmp_path):
    bare = _ink(tmp_path, {"lines": _room()})
    cols = [
        {"id": 1, "x_m": 3, "y_m": 3, "width_m": 0.6, "depth_m": 0.6},
        {"id": 2, "x_m": 7, "y_m": 7, "diameter_m": 0.6},
    ]
    assert _ink(tmp_path, {"lines": _room(), "columns": cols}) > bare + 300


def _box_scene(tmp_path):
    """A scene of one box, 12 x 0.4 x 3 m, south of the plan."""
    scene = tmp_path / "scene"
    v, f = mio.box("12 0.4 3")
    v = v + np.array([5.0, -1.0, 1.5])
    mio.write_obj(scene / "meshes" / "Box.obj", v, f)
    (scene / "scene.json").write_text(
        json.dumps({"name": "s", "objects": [{"name": "Box", "mesh": "meshes/Box.obj"}]}),
        encoding="utf-8",
    )
    return scene


def test_an_underlay_draws_the_scene_s_section_under_the_plan(tmp_path):
    plan = {"lines": _room()}
    assert _ink(tmp_path, plan, UNDERLAY_INK) == 0
    assert _ink(tmp_path, plan, UNDERLAY_INK, underlay=_box_scene(tmp_path)) > 300


def test_an_underlay_cut_above_the_scene_draws_nothing(tmp_path):
    under = _box_scene(tmp_path)
    assert _ink(tmp_path, {"lines": _room()}, UNDERLAY_INK, underlay=under, underlay_z=5.0) == 0


def test_an_underlay_that_is_not_a_scene_is_refused(tmp_path):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"rooms": [], "lines": _room()}), encoding="utf-8")
    code = f2p.main(
        [str(path), "-o", str(tmp_path / "p.png"), "--underlay", str(tmp_path / "nope")]
    )
    assert code == 2


def _covers(quads, point):
    from roqsim_scenes.floorplan_geometry import point_in_polygon

    return any(point_in_polygon(q, *point) for q in quads)


def test_a_plan_closes_its_corners_as_the_world_builds_them():
    from roqsim_scenes.floorplan_geometry import plan_walls

    lines = [
        _line(1, (0, 0), (5, 0), thickness_m=0.6),
        _line(2, (0, 0), (0, 4), thickness_m=0.3),
    ]
    quads = [q for wall in plan_walls(lines, [], thickness=0.1) for q in f2p.solid_quads(wall)]
    # the outside of the corner, a thickness out from either line, is wall in the plan too
    assert _covers(quads, (-0.14, -0.29))
    assert not _covers(quads, (-0.16, -0.31))  # and nothing beyond the walls' outer faces


def _render(tmp_path, floorplan, name, **kw):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"rooms": [], **floorplan}), encoding="utf-8")
    out = tmp_path / f"{name}.png"
    f2p.render(
        f2p.load_source(str(path)),
        out,
        scale_bar="none",
        legend="none",
        title="",
        width_px=800,
        **kw,
    )
    return np.asarray(Image.open(out).convert("RGB")).astype(int)


def test_an_underlay_shows_where_the_plan_lies_right_over_it(tmp_path):
    # the plan's wall is exactly the scene's box: a converted plan that is right hides nothing
    scene = tmp_path / "scene"
    v, f = mio.box("10 0.4 3")
    mio.write_obj(scene / "meshes" / "Wall.obj", v + np.array([5.0, 0.0, 1.5]), f)
    (scene / "scene.json").write_text(
        json.dumps({"name": "s", "objects": [{"name": "Wall", "mesh": "meshes/Wall.obj"}]}),
        encoding="utf-8",
    )
    plan = {"lines": [_line(1, (0, 0), (10, 0), thickness_m=0.4)]}
    bare = _render(tmp_path, plan, "bare")
    over = _render(tmp_path, plan, "over", underlay=scene)
    assert bare.shape == over.shape
    # the section's outline shows through the wall it lies under, along the wall's length
    assert int((np.abs(bare - over).sum(axis=2) > 30).sum()) > 400


def test_a_double_door_is_drawn_as_two_leaves_opening_to_one_side():
    from roqsim_scenes.floorplan_geometry import plan_walls

    lines = [_line(1, (0, 0), (6, 0))]
    doors = [{"id": 1, "line_id": 1, "t": 0.5, "width_m": 1.8}]
    (wall,) = plan_walls(lines, doors, thickness=0.1)
    (op,) = wall.openings
    leaves = f2p.leaf_geometries(wall, op, {"leaves": 2}, 90.0)
    assert len(leaves) == 2
    hinges = sorted(h[0] for h, _, _ in leaves)
    assert hinges == [pytest.approx(2.1), pytest.approx(3.9)]  # one on each jamb
    assert all(tip[1] == pytest.approx(0.9) for _, tip, _ in leaves)  # both to +y, half as wide
    assert len(f2p.leaf_geometries(wall, op, {}, 90.0)) == 1
