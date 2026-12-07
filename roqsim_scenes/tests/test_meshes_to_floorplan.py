"""A building given as meshes is read back as a floorplan: walls, openings, columns, and a report.

Every scene here is synthetic and neutral. The walls are built by ``floorplan-to-world`` from a known
floorplan (so the answer is known) and the fills a 3D source carries -- door leaves, glass, frame
members, a shell of thin walls, something that is no part of a building -- are added as meshes.
"""

from __future__ import annotations

import contextlib
import io
import json
import math

import numpy as np
import pytest

from roqsim_scenes import scene_mesh_io as mio
from roqsim_scenes.cli import floorplan_to_world as fw
from roqsim_scenes.cli import meshes_to_floorplan as cli
from roqsim_scenes.mesh_section import read_scene
from roqsim_scenes.meshes_to_floorplan import convert


def _line(i, a, b, **extra):
    return {"id": i, "x0_m": a[0], "y0_m": a[1], "x1_m": b[0], "y1_m": b[1], **extra}


def _scene(tmp_path, floorplan, extra=(), ceiling_h=2.5):
    """The scene ``floorplan-to-world`` builds of ``floorplan``, plus ``extra`` meshes:
    ``(name, verts, faces)``. Returns the scene dir."""
    scene = tmp_path / "scene"
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        fw.generate(floorplan, scene, "s", tmp_path / "w" / "s.yaml", {}, ceiling_h, 0.1, 2.0)
    manifest = json.loads((scene / "scene.json").read_text())
    manifest.pop("floorplan", None)  # a scene from elsewhere: no floorplan behind it
    for name, verts, faces in extra:
        mio.write_obj(scene / "meshes" / f"{name}.obj", verts, faces)
        manifest["objects"].append({"name": name, "mesh": f"meshes/{name}.obj", "collide": True})
    (scene / "scene.json").write_text(json.dumps(manifest))
    return scene


def _box(name, size, centre, yaw_deg=0.0):
    v, f = mio.box(" ".join(str(s) for s in size))
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    v = v @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + np.array(centre)
    return name, v, f


def _convert(scene, roles=None):
    manifest, objects = read_scene(scene)
    return convert(manifest, objects, roles or {})


def _segments(fp):
    return [((ln["x0_m"], ln["y0_m"]), (ln["x1_m"], ln["y1_m"])) for ln in fp["lines"]]


def _role(result, name):
    return next(o["role"] for o in result.report["objects"] if o["name"] == name)


def test_a_rotated_room_of_two_thicknesses_comes_back(tmp_path):
    ang = math.radians(30)
    c, s = math.cos(ang), math.sin(ang)

    def rot(x, y):
        return (round(3 + c * x - s * y, 6), round(1 + s * x + c * y, 6))

    corners = [rot(0, 0), rot(6, 0), rot(6, 4), rot(0, 4)]
    lines = [
        _line(i + 1, corners[i], corners[(i + 1) % 4], thickness_m=0.3 if i % 2 == 0 else 0.15)
        for i in range(4)
    ]
    result = _convert(_scene(tmp_path, {"lines": lines}))
    fp = result.floorplan
    assert sorted(ln["thickness_m"] for ln in fp["lines"]) == [0.15, 0.15, 0.3, 0.3]
    ends = [p for seg in _segments(fp) for p in seg]
    for corner in corners:  # every corner is one shared point, where it was drawn
        near = [p for p in ends if math.dist(p, corner) < 0.01]
        assert len(near) == 2 and math.dist(near[0], near[1]) < 1e-6
    assert result.report["not_mapped"] == []
    assert _role(result, "Floor") == "floor"


def test_a_faceted_curve_is_one_line_per_facet_and_a_straight_run_one_line(tmp_path):
    # a 40 deg arc of 12 facets, radius 10 m, continued by a straight wall drawn as two lines
    pts = [
        (round(10 * math.cos(math.radians(a)), 6), round(10 * math.sin(math.radians(a)), 6))
        for a in np.linspace(0, 40, 13)
    ]
    lines = [_line(i + 1, pts[i], pts[i + 1], thickness_m=0.2) for i in range(12)]
    lines += [
        _line(13, (10, 0), (10, -2), thickness_m=0.2),
        _line(14, (10, -2), (10, -5), thickness_m=0.2),
    ]
    fp = _convert(_scene(tmp_path, {"lines": lines})).floorplan
    assert len(fp["lines"]) == 13
    segs = _segments(fp)
    straight = [s for s in segs if abs(s[0][0] - 10) < 0.01 and abs(s[1][0] - 10) < 0.01]
    assert len(straight) == 1 and math.dist(*straight[0]) == pytest.approx(5.0, abs=0.01)
    for p in pts[1:-1]:  # every facet joint is one shared point on the arc
        near = [q for seg in segs for q in seg if math.dist(q, p) < 0.01]
        assert len(near) == 2 and math.dist(near[0], near[1]) < 1e-6


ROOM = [
    _line(1, (0, 0), (8, 0), thickness_m=0.25),
    _line(2, (8, 0), (8, 5), thickness_m=0.25),
    _line(3, (8, 5), (0, 5), thickness_m=0.25),
    _line(4, (0, 5), (0, 0), thickness_m=0.25),
]


def _hole(line_id, t, width, head, sill=0.0, kind="window", did=1):
    d = {"id": did, "line_id": line_id, "t": t, "width_m": width, "height_m": head}
    return d | ({"sill_m": sill} if sill else {}) | ({"kind": kind} if kind == "window" else {})


def _doors(result):
    return result.floorplan["doors"]


def test_a_window_with_a_sill_is_read_from_its_hole_and_its_glass(tmp_path):
    plan = {"lines": ROOM, "doors": [_hole(1, 0.5, 1.2, 2.1, sill=0.9)]}
    pane = _box("Pane", (1.2, 0.01, 1.1), (4.0, 0.0, 1.5))  # glass 0.95..2.05
    result = _convert(_scene(tmp_path, plan, [pane]))
    (w,) = _doors(result)
    assert w["kind"] == "window"
    assert (w["sill_m"], w["height_m"], w["width_m"]) == (0.9, 2.1, pytest.approx(1.2, abs=0.02))
    assert w["t"] == pytest.approx(0.5, abs=0.003)
    assert _role(result, "Pane") == "window"


def test_one_pane_across_two_holes_is_two_windows(tmp_path):
    plan = {
        "lines": ROOM,
        "doors": [
            _hole(1, 0.3, 1.0, 2.1, sill=0.9, did=1),
            _hole(1, 0.6, 1.0, 2.1, sill=0.9, did=2),
        ],
    }
    pane = _box("Pane", (4.0, 0.01, 1.2), (3.6, 0.0, 1.5))
    windows = _doors(_convert(_scene(tmp_path, plan, [pane])))
    assert [w["kind"] for w in windows] == ["window", "window"]
    assert [w["t"] for w in windows] == [
        pytest.approx(0.3, abs=0.003),
        pytest.approx(0.6, abs=0.003),
    ]


def test_a_glazed_hole_splits_into_bays_at_the_frame_s_mullions(tmp_path):
    plan = {"lines": ROOM, "doors": [_hole(1, 0.5, 3.0, 2.4, sill=0.0)]}
    pane = _box("Pane", (3.0, 0.01, 2.0), (4.0, 0.0, 1.3))  # 0.3..2.3: a floor-to-head glazing
    mullions = [
        _box(f"Mullion_{k}", (0.06, 0.08, 2.4), (x, 0, 1.2)) for k, x in ((1, 3.5), (2, 4.5))
    ]
    result = _convert(_scene(tmp_path, plan, [pane, *mullions]))
    windows = _doors(result)
    assert len(windows) == 3
    # the glass's bottom less the window plugin's frame border, under a header of wall
    assert {w["sill_m"] for w in windows} == {0.25}
    assert sum(w["width_m"] for w in windows) == pytest.approx(3.0, abs=0.03)
    assert {_role(result, "Mullion_1"), _role(result, "Mullion_2")} == {"frame"}
    rebuilt = {r["object"] for r in result.report["rebuilt"]}
    assert {"Mullion_1", "Mullion_2"} <= rebuilt


def test_a_door_leaf_makes_a_door_and_the_strip_beside_it_is_told(tmp_path):
    plan = {"lines": ROOM, "doors": [_hole(2, 0.5, 1.1, 2.1, kind="door")]}
    leaf = _box("Leaf", (0.04, 0.9, 2.0), (8.0, 2.5, 1.0))
    pane = _box("Panel", (0.01, 0.3, 0.6), (8.0, 2.5, 1.3))  # a vision panel in the leaf
    result = _convert(_scene(tmp_path, plan, [leaf, pane]))
    (d,) = _doors(result)
    assert "kind" not in d and d["line_id"] == 2
    assert (d["width_m"], d["height_m"]) == (pytest.approx(0.9, abs=0.01), 2.0)
    (rec,) = result.report["openings"]
    assert rec["from"] == ["Leaf", "Panel"] and "Panel is glass in its leaf" in rec["notes"][0]
    assert any("beside its fills" in r["what"] for r in result.report["residuals"])


def test_two_leaves_in_one_hole_are_one_opening(tmp_path):
    plan = {"lines": ROOM, "doors": [_hole(3, 0.5, 1.9, 2.1, kind="door")]}
    leaves = [_box(f"Leaf_{k}", (0.9, 0.04, 2.0), (x, 5, 1.0)) for k, x in ((1, 3.55), (2, 4.45))]
    result = _convert(_scene(tmp_path, plan, leaves))
    (d,) = _doors(result)
    assert d["width_m"] == pytest.approx(1.8, abs=0.01)
    assert result.report["openings"][0]["leaves"] == 2
    assert any("2 leaves" in r["what"] for r in result.report["residuals"])


def test_glass_at_door_height_with_no_leaf_is_ambiguous_until_the_caller_says(tmp_path):
    plan = {"lines": ROOM, "doors": [_hole(4, 0.5, 1.0, 2.1)]}
    pane = _box("Glass", (0.01, 0.9, 1.95), (0, 2.5, 1.06))  # 0.085..2.035
    scene = _scene(tmp_path, plan, [pane])
    plain = _convert(scene)
    assert _doors(plain)[0]["kind"] == "window"
    assert plain.report["ambiguous"][0]["opening"] == ["Glass"]
    said = _convert(scene, {"Gl*": "door"})
    (d,) = _doors(said)
    assert "kind" not in d and said.doors_map == {"1": {"model": "door_glass"}}
    assert said.report["ambiguous"] == []
    assert _role(said, "Glass") == "door"


def test_columns_come_back_rectangular_turned_or_round(tmp_path):
    plan = {
        "lines": ROOM,
        "columns": [
            {"id": 1, "x_m": 2, "y_m": 2.5, "width_m": 0.4, "depth_m": 0.3, "yaw_deg": 20},
            {"id": 2, "x_m": 5, "y_m": 2.5, "diameter_m": 0.4},
            {"id": 3, "x_m": 6.5, "y_m": 0.275, "width_m": 0.3, "depth_m": 0.3},  # by the wall
        ],
    }
    result = _convert(_scene(tmp_path, plan))
    cols = sorted(result.floorplan["columns"], key=lambda c: c["x_m"])
    a, b, c = cols
    assert (a["x_m"], a["y_m"]) == (pytest.approx(2, abs=1e-3), pytest.approx(2.5, abs=1e-3))
    assert (a["width_m"], a["depth_m"], a["yaw_deg"]) == (
        pytest.approx(0.4, abs=1e-3),
        pytest.approx(0.3, abs=1e-3),
        pytest.approx(20, abs=0.1),
    )
    assert b["diameter_m"] == pytest.approx(0.4, abs=0.01) and "width_m" not in b
    assert (c["width_m"], c["depth_m"]) == (
        pytest.approx(0.3, abs=1e-3),
        pytest.approx(0.3, abs=1e-3),
    )
    assert "yaw_deg" not in c
    assert result.report["not_mapped"] == []


def test_a_shell_of_thin_walls_without_a_roof_is_its_walls(tmp_path):
    # one mesh, three walls of 0.12 m standing against a room's wall: a small room inside a room
    parts = [
        _box("w", (0.12, 3.0, 2.5), (2.06, 1.5 + 0.125, 1.25)),
        _box("e", (0.12, 3.0, 2.5), (4.94, 1.5 + 0.125, 1.25)),
        _box("n", (3.0, 0.12, 2.5), (3.5, 3.065, 1.25)),
    ]
    verts, faces, base = [], [], 0
    for _, v, f in parts:
        verts.append(v)
        faces.append(f + base)
        base += len(v)
    shell = ("Shell", np.vstack(verts), np.vstack(faces))
    result = _convert(_scene(tmp_path, {"lines": ROOM}, [shell]))
    shell_lines = [r for r in result.report["lines"] if "Shell" in r["from"]]
    assert len(shell_lines) == 3 and {r["thickness_m"] for r in shell_lines} == {0.12}
    assert _role(result, "Shell") == "wall"


def test_something_that_is_no_part_of_a_building_is_reported_not_dropped(tmp_path):
    v, f = mio.sphere(0.3)
    scene = _scene(tmp_path, {"lines": ROOM}, [("Ball", v + np.array([4, 2.5, 1.0]), f)])
    result = _convert(scene)
    assert [x["object"] for x in result.not_mapped] == ["Ball"]
    out = tmp_path / "out"
    with (
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(io.StringIO()) as err,
    ):
        code = cli.main(["--scene", str(scene), "--out-dir", str(out)])
    assert code == 5 and "NOT MAPPED: Ball" in err.getvalue()
    assert {p.name for p in out.iterdir()} == {"floorplan.json", "doors_map.json", "report.json"}
    # the caller can say it is none of the building's
    code = cli.main(["--scene", str(scene), "--out-dir", str(out), "--roles", '{"Ball": "ignore"}'])
    assert code == 0


def test_the_floorplan_builds_a_world(tmp_path):
    plan = {
        "lines": ROOM,
        "doors": [_hole(1, 0.5, 1.2, 2.1, sill=0.9), _hole(2, 0.5, 1.1, 2.1, kind="door", did=2)],
        "columns": [{"id": 1, "x_m": 4, "y_m": 2.5, "width_m": 0.3, "depth_m": 0.3}],
    }
    extra = [
        _box("Pane", (1.2, 0.01, 1.1), (4.0, 0.0, 1.5)),
        _box("Leaf", (0.04, 0.9, 2.0), (8.0, 2.5, 1.0)),
    ]
    scene = _scene(tmp_path, plan, extra)
    out = tmp_path / "out"
    with contextlib.redirect_stdout(io.StringIO()):
        assert cli.main(["--scene", str(scene), "--out-dir", str(out)]) == 0
    fp = json.loads((out / "floorplan.json").read_text())
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        world = fw.generate(
            fp,
            tmp_path / "again",
            "again",
            tmp_path / "w2" / "again.yaml",
            {},
            2.5,
            0.1,
            2.0,
            doors_map=json.loads((out / "doors_map.json").read_text()),
        )
    assert world.is_file()


@pytest.mark.parametrize(
    ("args", "match"),
    [
        (["--scene", "/nonexistent"], "no scene.json"),
        (["--roles", "{nope"], "--roles"),
        (["--roles", '{"*": "pillar"}'], "pillar"),
        (["--roles", '{"Floor": "floor", "Nothing_*": "ignore"}'], "'Nothing_*' matches no object"),
    ],
)
def test_a_wrong_input_is_one_line_and_exit_2(tmp_path, args, match):
    scene = _scene(tmp_path, {"lines": ROOM})
    argv = ["--scene", str(scene), "--out-dir", str(tmp_path / "o")]
    for k in range(0, len(args), 2):
        i = argv.index(args[k]) if args[k] in argv else None
        if i is None:
            argv += args[k : k + 2]
        else:
            argv[i + 1] = args[k + 1]
    with contextlib.redirect_stderr(io.StringIO()) as err:
        assert cli.main(argv) == 2
    assert match in err.getvalue()


def test_a_scene_without_walls_is_refused(tmp_path):
    scene = tmp_path / "s"
    v, f = mio.box("1 1 1")
    mio.write_obj(scene / "meshes" / "B.obj", v + 0.5, f)
    (scene / "scene.json").write_text(
        json.dumps({"name": "s", "objects": [{"name": "B", "mesh": "meshes/B.obj"}]})
    )
    with pytest.raises(ValueError, match="is taller than 1.5 m|no object of the scene is a wall"):
        _convert(scene)


def test_scene_to_floorplan_refuses_a_mesh_scene_and_names_this_tool(tmp_path):
    from roqsim_scenes.cli.scene_to_floorplan import floorplan_of

    scene = _scene(tmp_path, {"lines": ROOM})
    with pytest.raises(ValueError, match="meshes-to-floorplan --scene"):
        floorplan_of(scene)


def _curved_wall(name, radius, thickness, degrees, facets, skew, height=2.5):
    """One mesh: a wall faceted along an arc whose inner facets do not line up with its outer ones
    (``skew`` of a facet), as a curved wall drawn by hand often is."""
    step = math.radians(degrees) / facets
    outer = [(radius * math.cos(k * step), radius * math.sin(k * step)) for k in range(facets + 1)]
    r_in = radius - thickness
    inner = [
        (
            r_in * math.cos(min(max(k + skew, 0), facets) * step),
            r_in * math.sin(min(max(k + skew, 0), facets) * step),
        )
        for k in range(facets + 1)
    ]
    inner[0] = (r_in, 0.0)
    ring = outer + inner[::-1]  # the footprint, counter-clockwise
    n = len(ring)
    verts = [(x, y, 0.0) for x, y in ring] + [(x, y, height) for x, y in ring]
    faces = []
    for a in range(n):
        b = (a + 1) % n
        faces += [[a, b, n + b], [a, n + b, n + a]]
    for k in range(facets):  # the caps, quad by quad between the outer and the inner side
        o0, o1 = k, k + 1
        i1, i0 = n - 1 - (k + 1), n - 1 - k
        for tri in ([o0, o1, i1], [o0, i1, i0]):
            faces.append(tri[::-1])
            faces.append([t + n for t in tri])
    return name, np.array(verts), np.array(faces)


def test_a_curve_whose_inner_facets_are_skewed_is_still_one_band(tmp_path):
    wall = _curved_wall("Curve", 10.0, 0.16, 30.0, 6, skew=0.3)
    fp = _convert(_scene(tmp_path, {"lines": ROOM}, [wall])).floorplan
    curve = [s for s in _segments(fp) if min(math.hypot(*s[0]), math.hypot(*s[1])) > 9]
    assert len(curve) >= 6
    ends = [p for seg in curve for p in seg]
    # every facet joint is shared: only the two ends of the arc stand alone
    alone = [p for p in ends if sum(math.dist(p, q) < 1e-6 for q in ends) == 1]
    assert len(alone) == 2


def test_every_door_says_what_fills_it(tmp_path):
    plan = {"lines": ROOM, "doors": [_hole(2, 0.5, 1.1, 2.1, kind="door")]}
    leaf = _box("Leaf", (0.04, 0.9, 2.0), (8.0, 2.5, 1.0))
    result = _convert(_scene(tmp_path, plan, [leaf]))
    assert result.doors_map == {"1": {}}  # a leaf door: the generator's default door, no guess


ROOM_02 = [
    _line(1, (0, 0), (8, 0), thickness_m=0.2),
    _line(2, (8, 0), (8, 5), thickness_m=0.2),
    _line(3, (8, 5), (0, 5), thickness_m=0.2),
    _line(4, (0, 5), (0, 0), thickness_m=0.2),
]


@pytest.mark.parametrize(("length", "thick"), [(0.35, 0.1), (0.45, 0.12), (0.55, 0.1)])
def test_a_short_return_off_a_wall_is_one_line_along_its_length(tmp_path, length, thick):
    # a stub of wall no longer than the wall maximum: its end faces face each other too
    stub = _box("Return", (thick, length, 2.5), (4.0, 0.1 + length / 2, 1.25))
    result = _convert(_scene(tmp_path, {"lines": ROOM_02}, [stub]))
    (rec,) = [r for r in result.report["lines"] if "Return" in r["from"]]
    line = result.floorplan["lines"][rec["id"] - 1]
    assert rec["thickness_m"] == pytest.approx(thick, abs=0.005)
    assert abs(line["x0_m"] - 4.0) < 0.01 and abs(line["x1_m"] - 4.0) < 0.01  # along y
    assert result.report["not_mapped"] == []


@pytest.mark.parametrize("one_mesh", [True, False])
def test_a_faceted_arc_gets_no_crosswise_line_at_its_free_end(tmp_path, one_mesh):
    # 12 facets of 0.58 m: each facet built as its own piece, or the whole arc as one mesh
    if one_mesh:
        result = _convert(
            _scene(tmp_path, {"lines": ROOM}, [_curved_wall("Arc", 10.0, 0.2, 40.0, 12, 0)])
        )
        arc = [r for r in result.report["lines"] if "Arc" in r["from"]]
    else:
        pts = [
            (round(10 * math.cos(math.radians(a)), 6), round(10 * math.sin(math.radians(a)), 6))
            for a in np.linspace(0, 40, 13)
        ]
        lines = [_line(i + 1, pts[i], pts[i + 1], thickness_m=0.2) for i in range(12)]
        result = _convert(_scene(tmp_path, {"lines": lines}))
        arc = result.report["lines"]
    assert len(arc) >= 12
    assert all(r["thickness_m"] == pytest.approx(0.2, abs=0.01) for r in arc)


@pytest.mark.parametrize("yaw", [45, 90, 135])
def test_a_column_at_the_aspect_threshold_is_kept_and_told(tmp_path, yaw):
    col = _box("Pillar", (0.6, 0.3, 2.5), (4.0, 2.5, 1.25), yaw_deg=yaw)
    result = _convert(_scene(tmp_path, {"lines": ROOM}, [col]))
    (c,) = result.floorplan["columns"]
    assert {round(c["width_m"], 3), round(c["depth_m"], 3)} == {0.6, 0.3}
    why = next(o["why"] for o in result.report["objects"] if o["name"] == "Pillar")
    assert "aspect" in why


def test_long_inline_roles_are_read_as_json(tmp_path):
    names = [f"Some_Long_Object_Name_Number_{i:02d}" for i in range(12)]
    scene = _scene(
        tmp_path, {"lines": ROOM}, [_box(n, (0.2, 0.2, 0.2), (4, 2.5, 0.1)) for n in names]
    )
    roles = dict.fromkeys(names, "ignore")
    text = json.dumps(roles)
    assert len(text) > 300
    with contextlib.redirect_stdout(io.StringIO()):
        assert (
            cli.main(["--scene", str(scene), "--out-dir", str(tmp_path / "o"), "--roles", text])
            == 0
        )


def test_roles_from_a_file(tmp_path):
    scene = _scene(tmp_path, {"lines": ROOM})
    path = tmp_path / "roles.json"
    path.write_text('{"Floor": "floor"}')
    with contextlib.redirect_stdout(io.StringIO()):
        assert (
            cli.main(
                ["--scene", str(scene), "--out-dir", str(tmp_path / "o"), "--roles", str(path)]
            )
            == 0
        )


def _wedge(name, x0, x1, y_lo0, y_lo1, y_hi, height=2.5):
    """One mesh: a wall whose two long sides are not parallel -- a wedge between two walls."""
    foot = [(x0, y_lo0), (x1, y_lo1), (x1, y_hi), (x0, y_hi)]
    n = len(foot)
    verts = [(x, y, 0.0) for x, y in foot] + [(x, y, height) for x, y in foot]
    faces = []
    for a in range(n):
        b = (a + 1) % n
        faces += [[a, b, n + b], [a, n + b, n + a]]
    faces += [[0, 2, 1], [0, 3, 2], [n, n + 1, n + 2], [n, n + 2, n + 3]]
    return name, np.array(verts), np.array(faces)


def test_a_wedge_is_read_at_its_mean_thickness_and_reported(tmp_path):
    # 2 m long, 0.20 m thick at one end and 0.34 m at the other: its sides 4 degrees apart
    wedge = _wedge("Wedge", 2.0, 4.0, 2.30, 2.16, 2.50)
    result = _convert(_scene(tmp_path, {"lines": ROOM}, [wedge]))
    (rec,) = [r for r in result.report["lines"] if "Wedge" in r["from"]]
    assert rec["tapered"] is True and rec["thickness_m"] == pytest.approx(0.27, abs=0.01)
    assert any(
        "Wedge" in r.get("what", "") and "wedge" in r["why"] for r in result.report["residuals"]
    )


def test_a_parapet_under_an_empty_window_is_wall_and_the_window_comes_back(tmp_path):
    # floorplan-to-world builds the piece below the sill as its own box, standing on the floor
    plan = {"lines": ROOM, "doors": [_hole(1, 0.5, 1.2, 2.1, sill=0.9)]}
    result = _convert(_scene(tmp_path, plan))
    (w,) = _doors(result)
    assert w["kind"] == "window"
    assert (w["sill_m"], w["height_m"]) == (0.9, 2.1)
    assert w["width_m"] == pytest.approx(1.2, abs=0.02)
    parapets = [
        o for o in result.report["objects"] if o["role"] == "wall" and "parapet" in o["why"]
    ]
    assert len(parapets) == 1
    assert not any(r["object"] == parapets[0]["name"] for r in result.report["rebuilt"])
    assert result.doors_map == {}


def test_a_parapet_under_a_glazed_window_is_not_a_frame(tmp_path):
    plan = {"lines": ROOM, "doors": [_hole(1, 0.5, 1.2, 2.1, sill=0.9)]}
    pane = _box("Pane", (1.2, 0.01, 1.1), (4.0, 0.0, 1.5))
    result = _convert(_scene(tmp_path, plan, [pane]))
    (w,) = _doors(result)
    assert (w["kind"], w["sill_m"]) == ("window", 0.9)
    rebuilt = {r["object"] for r in result.report["rebuilt"]}
    assert all(not name.startswith("Wall_") for name in rebuilt)


def _merged(name, parts):
    verts, faces, base = [], [], 0
    for _, v, f in parts:
        verts.append(v)
        faces.append(f + base)
        base += len(v)
    return name, np.vstack(verts), np.vstack(faces)


def test_the_storey_comes_from_the_walls_not_from_door_leaves(tmp_path):
    # one wall mesh, 2.5 m, with two door holes 2.1 m high; two leaves of 2.08 m stand in them
    parts = [
        _box("a", (2.0, 0.2, 2.5), (1.0, 0, 1.25)),
        _box("b", (2.0, 0.2, 2.5), (4.0, 0, 1.25)),
        _box("c", (2.0, 0.2, 2.5), (7.0, 0, 1.25)),
        _box("l1", (1.0, 0.2, 0.4), (2.5, 0, 2.3)),
        _box("l2", (1.0, 0.2, 0.4), (5.5, 0, 2.3)),
    ]
    wall = _merged("Wall", parts)
    leaves = [_box(f"Leaf_{k}", (0.98, 0.04, 2.08), (x, 0, 1.04)) for k, x in ((1, 2.5), (2, 5.5))]
    scene = tmp_path / "s"
    for name, v, f in [wall, *leaves]:
        mio.write_obj(scene / "meshes" / f"{name}.obj", v, f)
    (scene / "scene.json").write_text(
        json.dumps(
            {
                "name": "s",
                "objects": [
                    {"name": n, "mesh": f"meshes/{n}.obj"} for n in ("Wall", "Leaf_1", "Leaf_2")
                ],
            }
        )
    )
    result = _convert(scene)
    assert result.report["storey_m"] == 2.5
    doors = _doors(result)
    assert len(doors) == 2 and all("kind" not in d for d in doors)
    assert result.report["not_mapped"] == []


def test_a_bay_too_narrow_for_a_window_is_reported(tmp_path):
    plan = {"lines": ROOM, "doors": [_hole(1, 0.5, 3.0, 2.4, sill=0.0)]}
    pane = _box("Pane", (3.0, 0.01, 2.0), (4.0, 0.0, 1.3))
    mullions = [
        _box(f"Mullion_{k}", (0.03, 0.08, 2.4), (x, 0, 1.2)) for k, x in ((1, 3.5), (2, 3.6))
    ]
    result = _convert(_scene(tmp_path, plan, [pane, *mullions]))
    assert len(_doors(result)) == 2
    assert any("bay" in r["what"] and "too narrow" in r["why"] for r in result.report["residuals"])


def test_an_opening_too_narrow_to_write_is_reported(tmp_path):
    # one wall mesh with a slot 9 cm wide under a lintel: a hole, but no opening worth writing
    parts = [
        _box("a", (2.0, 0.2, 2.5), (2.0, 2.5, 1.25)),
        _box("b", (2.0, 0.2, 2.5), (4.09, 2.5, 1.25)),
        _box("l", (0.09, 0.2, 0.5), (3.045, 2.5, 2.25)),
    ]
    result = _convert(_scene(tmp_path, {"lines": ROOM}, [_merged("Slotted", parts)]))
    assert _doors(result) == []
    assert any("too narrow" in r["why"] for r in result.report["residuals"])


def test_a_post_thinner_than_a_column_says_so(tmp_path):
    post = _box("Post", (0.08, 0.08, 2.5), (4.0, 2.5, 1.25))
    result = _convert(_scene(tmp_path, {"lines": ROOM}, [post]))
    why = next(o["why"] for o in result.report["objects"] if o["name"] == "Post")
    assert "0.1 m" in why and "aspect" not in why


@pytest.mark.parametrize(
    "second",
    [
        _box("Pane_Inner", (1.2, 0.01, 1.1), (4.0, 0.05, 1.5)),  # double glazing
        _box("Mullion", (0.025, 0.08, 1.2), (4.0, 0.0, 1.5)),  # a thin mullion read as glass
    ],
    ids=["double-glazing", "thin-mullion"],
)
def test_two_panes_in_one_bay_are_one_window(tmp_path, second):
    plan = {"lines": ROOM, "doors": [_hole(1, 0.5, 1.2, 2.1, sill=0.9)]}
    pane = _box("Pane", (1.2, 0.01, 1.1), (4.0, -0.05, 1.5))
    result = _convert(_scene(tmp_path, plan, [pane, second]))
    (w,) = _doors(result)
    assert w["kind"] == "window" and w["width_m"] == pytest.approx(1.2, abs=0.02)
    assert (w["sill_m"], w["height_m"]) == (0.9, 2.1)
    (rec,) = result.report["openings"]
    assert sorted(rec["from"]) == sorted(["Pane", second[0]])
    assert result.report["not_mapped"] == []


@pytest.mark.parametrize("said_by", ["caller", "scene"])
def test_the_storey_is_not_set_by_what_is_left_out(tmp_path, said_by):
    # five tall crates 3 m high, more than the room's four walls of 2.5 m, are none of the building
    crates = [_box(f"Crate_{k}", (0.5, 0.5, 3.0), (1 + k, 2.5, 1.5)) for k in range(5)]
    scene = _scene(tmp_path, {"lines": ROOM}, crates)
    roles = {}
    if said_by == "caller":
        roles = {"Crate_*": "ignore"}
    else:
        manifest = json.loads((scene / "scene.json").read_text())
        for entry in manifest["objects"]:
            if entry["name"].startswith("Crate_"):
                entry["role"] = "ignore"
        (scene / "scene.json").write_text(json.dumps(manifest))
    result = _convert(scene, roles)
    assert result.report["storey_m"] == 2.5
    assert not any("tops out" in r["what"] for r in result.report["residuals"])
    assert result.report["not_mapped"] == []


@pytest.mark.parametrize("kind", ["door", "window"])
def test_an_opening_narrower_than_its_wall_is_thick_is_kept(tmp_path, kind):
    # a 0.2 m opening in a 0.3 m wall: the lintel over it is shorter along the wall than it is thick
    room = [dict(ln, thickness_m=0.3) for ln in ROOM]
    sill = 0.9 if kind == "window" else 0.0
    plan = {"lines": room, "doors": [_hole(1, 0.5, 0.2, 2.1, sill=sill, kind=kind)]}
    result = _convert(_scene(tmp_path, plan))
    assert len(result.floorplan["lines"]) == 4
    (d,) = _doors(result)
    assert (d["line_id"], d["width_m"], d["height_m"]) == (1, pytest.approx(0.2, abs=0.01), 2.1)
    assert d["t"] == pytest.approx(0.5, abs=0.003)
    assert d.get("sill_m", 0.0) == sill
    assert result.report["not_mapped"] == []


def test_the_floorplan_is_written_at_version_2_for_its_thicknesses(tmp_path):
    # every wall read from meshes has its thickness: what version 2 added
    fp = _convert(_scene(tmp_path, {"lines": ROOM})).floorplan
    assert list(fp)[0] == "version" and fp["version"] == 2


def _footprint(boxes, xs, ys):
    """Which of the grid points (xs, ys) the boxes' footprints cover; each box an OBJ's vertices."""
    from roqsim_scenes.floorplan_geometry import point_in_polygon

    out = np.zeros((len(ys), len(xs)), dtype=bool)
    for v in boxes:
        lo = v[:, 2].min()
        foot = v[np.isclose(v[:, 2], lo)][:, :2]
        centre = foot.mean(axis=0)
        ring = foot[np.argsort(np.arctan2(foot[:, 1] - centre[1], foot[:, 0] - centre[0]))]
        ring = [tuple(p) for p in dict.fromkeys(map(tuple, np.round(ring, 9)))]
        for r, y in enumerate(ys):
            for c, x in enumerate(xs):
                out[r, c] |= point_in_polygon(ring, x, y)
    return out


def test_a_wall_stepping_down_to_a_thinner_one_is_joined_across_the_step(tmp_path):
    # one mesh: a 0.38 m wall and, continuing it in line, a 0.2 m wall flush with its south face --
    # the midlines are parallel and 9 cm apart, and the step lies at x = 4
    thick = _box("t", (3.0, 0.38, 2.5), (2.5, 2.5, 1.25))
    thin = _box("n", (1.0, 0.2, 2.5), (4.5, 2.41, 1.25))
    room = _scene(tmp_path, {"lines": ROOM}, [_merged("Stepped", [thick, thin])])
    result = _convert(room)
    stepped = [
        result.floorplan["lines"][r["id"] - 1]
        for r in result.report["lines"]
        if "Stepped" in r["from"]
    ]
    assert len(stepped) == 3  # the two walls and the step between them
    # each wall stays on its own midline: neither is slanted to meet the other
    along = sorted((ln for ln in stepped if ln["y0_m"] == ln["y1_m"]), key=lambda ln: ln["y0_m"])
    assert [ln["y0_m"] for ln in along] == pytest.approx([2.41, 2.5], abs=0.005)
    (step,) = [ln for ln in stepped if ln["y0_m"] != ln["y1_m"]]
    assert step["x0_m"] == step["x1_m"]
    ends = [p for ln in stepped for p in ((ln["x0_m"], ln["y0_m"]), (ln["x1_m"], ln["y1_m"]))]
    shared = [p for p in ends if sum(math.dist(p, q) < 1e-6 for q in ends) == 2]
    assert len(shared) == 4  # the step wall shares a point with each

    # built again, the walls round the step cover what the mesh does and nothing past it
    plan = tmp_path / "plan"
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        fw.generate(result.floorplan, plan, "p", tmp_path / "p.yaml", {}, 2.5, 0.1, 2.0)
    built = [
        np.vstack([s.verts for s in mio.read_obj(plan / "meshes" / f"Wall_{i:02d}.obj")])
        for i in range(1, len(result.floorplan["lines"]) + 1)
    ]
    xs = np.arange(3.5, 4.6, 0.01) + 0.005
    ys = np.arange(2.2, 2.8, 0.01) + 0.005
    mesh = _footprint([thick[1], thin[1]], xs, ys)
    assert (_footprint(built, xs, ys) == mesh).all()
