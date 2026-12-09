"""The generator builds each wall at its line's thickness and each column, and hangs a door so its
leaf swings clear of a wall of any thickness."""

from __future__ import annotations

import contextlib
import io
import json

import numpy as np
import pytest
import yaml

from roqsim.config import load_config
from roqsim.engine import Engine
from roqsim_assets.shared_faces import shared_faces
from roqsim_scenes.cli import floorplan_to_world as fw


def _line(i, a, b, **extra):
    return {"id": i, "x0_m": a[0], "y0_m": a[1], "x1_m": b[0], "y1_m": b[1], **extra}


def _room(t_outer=0.38, t_inner=None):
    extra = {} if t_inner is None else {"thickness_m": t_inner}
    return [
        _line(1, (0, 0), (5, 0), thickness_m=t_outer),
        _line(2, (5, 0), (5, 4), thickness_m=t_outer),
        _line(3, (5, 4), (0, 4), **extra),
        _line(4, (0, 4), (0, 0), thickness_m=0.25),
    ]


def _generate(tmp_path, floorplan, **kw):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return fw.generate(
            floorplan,
            tmp_path / "scene",
            "plan",
            tmp_path / "worlds" / "plan.yaml",
            {},
            ceiling_h=kw.pop("ceiling_h", 2.5),
            wall_thickness=kw.pop("wall_thickness", 0.1),
            opening_h=2.0,
            **kw,
        )


def _obj_verts(path):
    return np.array(
        [
            [float(v) for v in ln.split()[1:4]]
            for ln in path.read_text().splitlines()
            if ln[:2] == "v "
        ]
    )


def test_each_wall_is_built_at_its_line_s_thickness(tmp_path):
    _generate(tmp_path, {"lines": [_line(1, (0, 0), (5, 0), thickness_m=0.38)]})
    v = _obj_verts(tmp_path / "scene" / "meshes" / "Wall_01.obj")
    assert v[:, 1].max() - v[:, 1].min() == pytest.approx(0.38)


def test_a_line_without_a_thickness_takes_the_default(tmp_path):
    _generate(tmp_path, {"lines": [_line(1, (0, 0), (5, 0))]}, wall_thickness=0.2)
    v = _obj_verts(tmp_path / "scene" / "meshes" / "Wall_01.obj")
    assert v[:, 1].max() - v[:, 1].min() == pytest.approx(0.2)


def test_columns_are_built_as_colliding_prisms_named_for_the_bake(tmp_path):
    plan = {
        "lines": _room(),
        "columns": [
            {"id": 1, "x_m": 2, "y_m": 2, "width_m": 0.3, "depth_m": 0.4, "yaw_deg": 30},
            {"id": 2, "x_m": 3.5, "y_m": 2, "diameter_m": 0.35},
        ],
    }
    _generate(tmp_path, plan, ceiling_h=3.5)
    manifest = json.loads((tmp_path / "scene" / "scene.json").read_text())
    columns = [o for o in manifest["objects"] if o["name"].startswith("Column_")]
    assert [(o["name"], o["collide"]) for o in columns] == [
        ("Column_01", True),
        ("Column_02", True),
    ]
    rect = _obj_verts(tmp_path / "scene" / "meshes" / "Column_01.obj")
    assert (rect[:, 2].min(), rect[:, 2].max()) == (0.0, 3.5)
    round_ = _obj_verts(tmp_path / "scene" / "meshes" / "Column_02.obj")
    r = np.hypot(round_[:, 0] - 3.5, round_[:, 1] - 2)
    assert r.max() == pytest.approx(0.175, abs=1e-5)


def test_columns_collide_in_the_world(tmp_path):
    plan = {"lines": _room(), "columns": [{"id": 1, "x_m": 2, "y_m": 2, "diameter_m": 0.4}]}
    engine = Engine(load_config(_generate(tmp_path, plan)))
    engine.setup()
    try:
        model = engine.ctx.model
        names = [model.geom(g).name for g in range(model.ngeom)]
        (g,) = [i for i, n in enumerate(names) if "Column_01" in n]
        assert model.geom_contype[g] != 0
    finally:
        engine.shutdown()


def test_a_window_is_as_deep_as_its_own_wall(tmp_path):
    plan = {
        "lines": [_line(1, (0, 0), (5, 0), thickness_m=0.38)],
        "doors": [
            {"id": 1, "line_id": 1, "t": 0.5, "width_m": 1.0, "sill_m": 0.9, "height_m": 2.1}
            | {"kind": "window"}
        ],
    }
    world = yaml.safe_load(_generate(tmp_path, plan).read_text())
    (window,) = [c["window"] for c in world["components"] if "window" in c]
    assert window["depth"] == pytest.approx(0.38 - 0.002)


def _leaf_in_wall(tmp_path, thickness):
    """How deep the leaf of a door opened all the way stands in its wall, in metres (0 if clear)."""
    plan = {
        "lines": [_line(1, (0, 0), (5, 0), thickness_m=thickness)],
        "doors": [{"id": 1, "line_id": 1, "t": 0.5, "width_m": 0.9}],
    }
    world = _generate(tmp_path / str(thickness), plan, doors_map={"1": {"home": {"openness": 1.0}}})
    engine = Engine(load_config(world))
    engine.setup()
    try:
        engine.reset()
        return max(
            (f.depth for f in engine.interpenetrations if f.second.entity == "door_1"), default=0
        )
    finally:
        engine.shutdown()


@pytest.mark.parametrize("thickness", [0.2, 0.38])
def test_a_door_leaf_swings_as_clear_of_a_thick_wall_as_of_the_default_one(tmp_path, thickness):
    # The leaf hangs on the wall's face, wherever that face is: open all the way, it meets a thick
    # wall exactly as it meets the default one, not that much deeper as the wall is thicker.
    assert _leaf_in_wall(tmp_path, thickness) == pytest.approx(
        _leaf_in_wall(tmp_path, 0.1), abs=1e-3
    )


def test_a_door_in_the_default_wall_keeps_the_plugin_s_own_hanging(tmp_path):
    plan = {"lines": [_line(1, (0, 0), (5, 0))], "doors": [{"id": 1, "line_id": 1, "t": 0.5}]}
    world = yaml.safe_load(_generate(tmp_path, plan).read_text())
    (door,) = [c["door"] for c in world["components"] if "door" in c]
    assert "mount_offset" not in door


def test_a_door_in_a_thick_wall_hangs_on_its_face(tmp_path):
    plan = {
        "lines": [_line(1, (0, 0), (5, 0), thickness_m=0.3)],
        "doors": [{"id": 1, "line_id": 1, "t": 0.5}],
    }
    world = yaml.safe_load(_generate(tmp_path, plan).read_text())
    (door,) = [c["door"] for c in world["components"] if "door" in c]
    assert door["mount_offset"] == pytest.approx(0.16)


def test_the_floor_reaches_past_a_thick_outer_wall(tmp_path):
    _generate(tmp_path, {"lines": [_line(1, (0, 0), (5, 0), thickness_m=0.6)]})
    v = _obj_verts(tmp_path / "scene" / "meshes" / "Floor.obj")
    assert v[:, 1].min() < -0.3 and v[:, 1].max() > 0.3


def _faces(tmp_path, plan, **kw):
    engine = Engine(load_config(_generate(tmp_path, plan, **kw)))
    engine.setup()
    try:
        return [f.describe() for f in shared_faces(engine.ctx.model, engine.ctx.data)]
    finally:
        engine.shutdown()


@pytest.mark.parametrize(
    "plan",
    [
        {"lines": _room()},
        {"lines": _room(t_inner=0.125)},
        {
            "lines": _room(),
            "columns": [{"id": 1, "x_m": 2.5, "y_m": 0, "width_m": 0.5, "depth_m": 0.5}],
        },
        {
            "lines": _room(),
            "columns": [{"id": 1, "x_m": 2.5, "y_m": 0.34, "width_m": 0.3, "depth_m": 0.3}],
        },
        {"lines": _room(), "columns": [{"id": 1, "x_m": 2.5, "y_m": 2, "diameter_m": 0.3}]},
    ],
    ids=["thick_corners", "mixed_thicknesses", "column_in_a_wall", "column_by_a_wall", "round"],
)
def test_walls_and_columns_of_any_thickness_show_no_face_in_one_place(tmp_path, plan):
    assert _faces(tmp_path, plan, ceiling=True) == []


def test_the_floor_reaches_past_a_wall_run_on_into_another_nearly_in_line(tmp_path):
    lines = [
        _line(1, (0, 0), (4, 0), thickness_m=0.1),
        _line(2, (4, 0), (6, 0.0105), thickness_m=0.3),
    ]
    _generate(tmp_path, {"lines": lines})
    floor = _obj_verts(tmp_path / "scene" / "meshes" / "Floor.obj")
    for i in (1, 2):
        wall = _obj_verts(tmp_path / "scene" / "meshes" / f"Wall_{i:02d}.obj")
        assert floor[:, 0].min() < wall[:, 0].min() and floor[:, 0].max() > wall[:, 0].max()
        assert floor[:, 1].min() < wall[:, 1].min() and floor[:, 1].max() > wall[:, 1].max()
        assert wall[:, 0].max() < 6.3  # and no wall runs on for metres


def test_a_double_door_is_hung_from_the_doors_map(tmp_path):
    plan = {
        "lines": [_line(1, (0, 0), (5, 0), thickness_m=0.2)],
        "doors": [{"id": 1, "line_id": 1, "t": 0.5, "width_m": 1.8}],
    }
    world = _generate(tmp_path, plan, doors_map={"1": {"leaves": 2}})
    (door,) = [c["door"] for c in yaml.safe_load(world.read_text())["components"] if "door" in c]
    assert door["leaves"] == 2 and door["width"] == 1.8
    engine = Engine(load_config(world))
    engine.setup()
    try:
        names = [engine.ctx.model.joint(j).name for j in range(engine.ctx.model.njnt)]
        assert any(n.endswith("hinge_2") for n in names)
    finally:
        engine.shutdown()
