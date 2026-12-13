"""floorplan_to_world.py: the floorplan -> world emitters, tested without baking or a display.

Covers the geometry (a wall slab spans its segment and stands on the floor), the scene.json shape
(object names match floorplan.scene.yaml's globs; the floorplan is referenced, not embedded), the
world doc (one spawn_model per marker at its metre position), and the fail-loud rule (an unmapped
marker raises)."""

from __future__ import annotations

import json
import math
import re

import pytest

from roqsim import exit_status
from roqsim_scenes.cli import floorplan_to_world as fw
from roqsim_scenes.cli import scene_to_floorplan as s2f


def test_line_segments_unpacks_each_line():
    lines = [
        {"id": 1, "x0_m": 0, "y0_m": 0, "x1_m": 4, "y1_m": 0},
        {"id": 2, "x0_m": 4, "y0_m": 0, "x1_m": 4, "y1_m": 3},
    ]
    assert fw.line_segments(lines) == [((0.0, 0.0), (4.0, 0.0)), ((4.0, 0.0), (4.0, 3.0))]


def test_wall_box_spans_segment_and_stands_on_floor():
    verts, faces, uv = fw.wall_box((0.0, 0.0), (4.0, 0.0), z0=0.0, z1=3.0, thickness=0.1)
    assert verts.shape == (24, 3)  # unwrapped per face: 4 corners x 6 faces, so every face has UVs
    assert faces.shape == (12, 3)
    assert uv.shape == (24, 2)
    # spans x in [0,4] (length 4), thin in y (~0.1), floor at z=0 up to ceiling 3.
    assert verts[:, 0].min() == pytest.approx(0.0, abs=1e-6)
    assert verts[:, 0].max() == pytest.approx(4.0, abs=1e-6)
    assert (verts[:, 1].max() - verts[:, 1].min()) == pytest.approx(0.1, abs=1e-6)
    assert verts[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    assert verts[:, 2].max() == pytest.approx(3.0, abs=1e-6)


def test_wall_box_lintel_floats_between_z0_and_z1():
    # a lintel over an opening: from z=2.0 up to the 2.5 ceiling, not standing on the floor.
    verts, _, _ = fw.wall_box((0.0, 0.0), (4.0, 0.0), z0=2.0, z1=2.5, thickness=0.1)
    assert verts[:, 2].min() == pytest.approx(2.0, abs=1e-6)
    assert verts[:, 2].max() == pytest.approx(2.5, abs=1e-6)


def test_wall_box_rotated_segment():
    # a vertical segment (0,0)->(0,4): now thin in x, spanning y in [0,4].
    verts, _, _ = fw.wall_box((0.0, 0.0), (0.0, 4.0), z0=0.0, z1=2.5, thickness=0.2)
    assert verts[:, 1].min() == pytest.approx(0.0, abs=1e-6)
    assert verts[:, 1].max() == pytest.approx(4.0, abs=1e-6)
    assert (verts[:, 0].max() - verts[:, 0].min()) == pytest.approx(0.2, abs=1e-6)


def test_wall_box_rejects_degenerate_segment():
    with pytest.raises(ValueError):
        fw.wall_box((1.0, 1.0), (1.0, 1.0), z0=0.0, z1=3.0, thickness=0.1)


def test_floor_box_covers_bbox_top_at_zero():
    verts, _, _ = fw.floor_box(-1.0, 2.0, 8.0, 6.0)  # arbitrary bbox (may have negative coords)
    assert verts[:, 0].min() == pytest.approx(-1.0)
    assert verts[:, 0].max() == pytest.approx(8.0)
    assert verts[:, 1].min() == pytest.approx(2.0)
    assert verts[:, 1].max() == pytest.approx(6.0)
    assert verts[:, 2].max() == pytest.approx(0.0)  # top of the floor slab is z=0


def test_bbox_of_pads_the_walls_extent():
    lines = [{"id": 1, "x0_m": 1.0, "y0_m": 1.0, "x1_m": 5.0, "y1_m": 3.0}]
    assert fw.bbox_of(lines, margin=0.2) == (0.8, 0.8, 5.2, 3.2)


def test_scene_manifest_names_match_globs():
    manifest = fw.scene_manifest("myroom", (0.0, 0.0, 8.0, 6.0), 2.5, n_walls=4)
    names = [o["name"] for o in manifest["objects"]]
    assert names == ["Floor", "Wall_01", "Wall_02", "Wall_03", "Wall_04"]
    assert manifest["bounds_max"] == [8.0, 6.0, 2.5]
    assert manifest["ground_z"] == 0.0
    wall = next(o for o in manifest["objects"] if o["name"] == "Wall_01")
    assert wall["collide"] is True
    assert "floorplan" not in manifest  # no floorplan reference given -> no key


def test_scene_manifest_adds_the_ceiling_only_when_asked():
    # Off by default: an open plan is what most generated rooms want, and every existing scene keeps
    # the object list it was baked with.
    assert all(
        o["name"] != "Ceiling"
        for o in fw.scene_manifest("r", (0.0, 0.0, 8.0, 6.0), 2.5, n_walls=1)["objects"]
    )
    roofed = fw.scene_manifest("r", (0.0, 0.0, 8.0, 6.0), 2.5, n_walls=1, ceiling=True)
    ceiling = next(o for o in roofed["objects"] if o["name"] == "Ceiling")
    assert ceiling["collide"] is False  # visual only: a convex hull would fill the building
    assert roofed["bounds_max"][2] > 2.5  # the slab stands above the walls' top edge


def test_ceiling_box_soffit_sits_at_the_wall_top():
    verts, _, uv = fw.ceiling_box(-1.0, 2.0, 8.0, 6.0, 3.5)
    assert verts[:, 2].min() == pytest.approx(3.5)  # the underside, i.e. what the room sees
    assert verts[:, 2].max() > 3.5
    assert uv.shape == (24, 2)
    # Entirely above a 2.6 m cut, which is what lets the `ceiling` plugin delete it by height.
    assert verts[:, 2].min() > 2.6


def test_bake_config_precedence(tmp_path):
    # A scene dir's own scene.yaml beats the shared look; --bake-config beats both.
    assert fw.resolve_bake_config(tmp_path, None) == fw._SHARED_CONFIG
    own = tmp_path / "scene.yaml"
    own.write_text("materials: []\n")
    assert fw.resolve_bake_config(tmp_path, None) == own
    explicit = tmp_path / "other.yaml"
    explicit.write_text("materials: []\n")
    assert fw.resolve_bake_config(tmp_path, explicit) == explicit


def test_a_ceiling_pulls_the_bake_light_under_the_soffit(tmp_path):
    import yaml

    config = tmp_path / "look.yaml"
    config.write_text(yaml.safe_dump({"light": {"height": 4.0, "cutoff": 90.0}}))
    out = fw.light_under_ceiling(config, 3.5, tmp_path)
    assert out != config  # the shared config is copied, never edited in place
    lowered = yaml.safe_load(out.read_text())
    assert lowered["light"]["height"] < 3.5
    assert lowered["light"]["cutoff"] == 90.0  # the rest of the look is carried over
    # A light already under the soffit is left alone -- and the config file itself is reused.
    fine = tmp_path / "fine.yaml"
    fine.write_text(yaml.safe_dump({"light": {"height": 3.0}}))
    assert fw.light_under_ceiling(fine, 3.5, tmp_path) == fine


def test_scene_manifest_references_floorplan_for_roundtrip():
    # scene.json carries only the relative path to the authored floorplan, never an embedded copy.
    manifest = fw.scene_manifest(
        "r", (0.0, 0.0, 4.0, 1.0), 2.5, n_walls=3, floorplan_ref="floorplan.json"
    )
    assert manifest["floorplan"] == "floorplan.json"


def test_world_doc_spawns_mapped_markers():
    markers = [{"id": 1, "x_m": 2.5, "y_m": 3.0, "comment": "table"}]
    doc = fw.world_doc("r", "r/r.xml", (0.0, 0.0, 8.0, 6.0), markers, {"1": "industrial_table"})
    assert doc["sim"]["world"] == "r/r.xml"
    assert doc["components"] == [
        {
            "spawn_model": {
                "model": "industrial_table",
                "prefix": "marker_1_",
                "pose": {"position": {"x": 2.5, "y": 3.0, "z": 0.0}},
            },
            "name": "marker_1",
        }
    ]


def test_world_doc_errors_on_unmapped_marker():
    markers = [{"id": 1, "x_m": 2.5, "y_m": 3.0, "comment": "table"}]
    with pytest.raises(KeyError, match="marker 1"):
        fw.world_doc("r", "r/r.xml", (0.0, 0.0, 8.0, 6.0), markers, {})


def test_world_doc_yaw_from_map_and_sketch_with_map_override():
    # map value may be a bare name or {model, yaw_deg}; a map yaw wins, else the marker's own yaw
    markers = [
        {"id": 1, "x_m": 1.0, "y_m": 1.0},  # yaw from the map dict
        {"id": 2, "x_m": 2.0, "y_m": 1.0, "yaw_deg": 90},  # yaw from the sketch (bare-name map)
        {"id": 3, "x_m": 3.0, "y_m": 1.0, "yaw_deg": 90},
    ]  # map yaw_deg 0 overrides sketch 90
    mmap = {
        "1": {"model": "bed", "yaw_deg": 180},
        "2": "plant",
        "3": {"model": "desk", "yaw_deg": 0},
    }
    entries = fw.world_doc("r", "r/r.xml", (0.0, 0.0, 4.0, 4.0), markers, mmap)["components"]
    plugins = [p["spawn_model"] for p in entries]
    # Each marker answers to its own label, so the world loads with more than one of them.
    assert [p["name"] for p in entries] == ["marker_1", "marker_2", "marker_3"]
    assert plugins[0]["model"] == "bed"
    assert plugins[0]["pose"]["orientation"]["yaw"] == pytest.approx(math.pi, abs=1e-4)
    assert plugins[1]["model"] == "plant"
    assert plugins[1]["pose"]["orientation"]["yaw"] == pytest.approx(math.radians(90), abs=1e-4)
    # A heading resolved to 0 leaves the prop axis-aligned, and the pose says so by omission --
    # `orientation` defaults to the identity, so writing a zero yaw would state nothing extra.
    assert "orientation" not in plugins[2]["pose"]


def test_world_doc_errors_on_map_dict_without_model():
    markers = [{"id": 1, "x_m": 0.0, "y_m": 0.0}]
    with pytest.raises(KeyError, match="no 'model'"):
        fw.world_doc("r", "r/r.xml", (0.0, 0.0, 4.0, 4.0), markers, {"1": {"yaw_deg": 10}})


def test_world_doc_refuses_a_map_key_nothing_reads():
    markers = [{"id": 1, "x_m": 0.0, "y_m": 0.0}]
    with pytest.raises(KeyError, match="unknown key.*'yaw'"):
        fw.world_doc("r", "r/r.xml", (0.0, 0.0, 4.0, 4.0), markers, {"1": {"model": "d", "yaw": 9}})


def test_world_doc_refuses_a_map_id_that_names_no_marker():
    markers = [{"id": 1, "x_m": 0.0, "y_m": 0.0}]
    with pytest.raises(KeyError, match=re.escape("markers map: marker id: unknown key(s) '2'")):
        fw.world_doc("r", "r/r.xml", (0.0, 0.0, 4.0, 4.0), markers, {"1": "d", "2": "e"})


def test_opening_placements_defaults_to_a_passive_wooden_door():
    lines = [{"id": 1, "x0_m": 0.0, "y0_m": 0.0, "x1_m": 4.0, "y1_m": 0.0}]
    doors = [{"id": 1, "line_id": 1, "t": 0.5, "width_m": 0.9}]
    (entry,) = fw.opening_placements(lines, doors, {}, ceiling_h=2.5, opening_h=2.0)
    d = entry["door"]
    assert entry["name"] == "door_1"  # a sibling of the ref, not one of the door's config keys
    assert "name" not in d
    assert d["model"] == "door"
    assert d["pose"]["position"] == {"x": 2.0, "y": 0.0}  # opening centre on the wall
    assert d["pose"]["orientation"]["yaw"] == pytest.approx(0.0)  # yaw along the +x wall
    assert d["width"] == 0.9 and d["hinge_side"] == "left"
    assert d["controllable"] is False  # automatic is opt-in


def test_opening_placements_applies_map_overrides():
    lines = [{"id": 1, "x0_m": 0.0, "y0_m": 0.0, "x1_m": 4.0, "y1_m": 0.0}]
    doors = [{"id": 1, "line_id": 1, "t": 0.5, "width_m": 0.9}]
    dmap = {
        "1": {
            "model": "door_glass",
            "hinge_side": "right",
            "swing": -1,
            "home": {"openness": 0.3},
            "controllable": True,
            "namespace": "foyer",
            "speed": 0.6,
        }
    }
    (d,) = [e["door"] for e in fw.opening_placements(lines, doors, dmap, 2.5, 2.0)]
    assert d["model"] == "door_glass" and d["hinge_side"] == "right"
    assert d["swing"] == -1 and d["home"] == {"openness": 0.3} and "open" not in d
    assert d["controllable"] is True and d["namespace"] == "foyer"
    assert d["speed"] == 0.6


@pytest.mark.parametrize(
    ("dmap", "expect"),
    [
        ({"1": {"hinge": "right"}}, "doors map: door 1: unknown key(s) 'hinge'"),
        ({"7": {"hinge_side": "right"}}, "doors map: door id: unknown key(s) '7'"),
        (
            {"1": {"open": 0.3}},
            "door 1: 'open' is not read -- a door's start state is its 'home': home: {openness",
        ),
    ],
)
def test_opening_placements_refuses_a_map_entry_nothing_reads(dmap, expect):
    """A misspelt key or a wrong door id would leave the default leaf hanging without a word."""
    lines = [{"id": 1, "x0_m": 0.0, "y0_m": 0.0, "x1_m": 4.0, "y1_m": 0.0}]
    doors = [{"id": 1, "line_id": 1, "t": 0.5, "width_m": 0.9}]
    with pytest.raises(KeyError, match=re.escape(expect)):
        fw.opening_placements(lines, doors, dmap, 2.5, 2.0)


def test_opening_placements_skips_full_height_openings():
    lines = [{"id": 1, "x0_m": 0.0, "y0_m": 0.0, "x1_m": 4.0, "y1_m": 0.0}]
    doors = [{"id": 1, "line_id": 1, "t": 0.5, "width_m": 3.2, "height_m": 3.5}]
    assert fw.opening_placements(lines, doors, {}, ceiling_h=3.5, opening_h=2.0) == []


def test_world_doc_emits_doors_before_markers():
    markers = [{"id": 1, "x_m": 2.5, "y_m": 3.0}]
    doors = [{"door": {}, "name": "door_1"}]
    plugins = fw.world_doc(
        "r", "r/r.xml", (0.0, 0.0, 8.0, 6.0), markers, {"1": "industrial_table"}, doors=doors
    )["components"]
    assert list(plugins[0])[0] == "door" and list(plugins[1])[0] == "spawn_model"


def test_cut_openings_splits_and_drops_slivers():
    # A 4 m wall with a 0.9 m door at 2 m -> two solid pieces; a door hugging the end leaves no stub.
    assert fw.cut_openings(4.0, [(2.0, 0.9)]) == [(0.0, 1.55), (2.45, 4.0)]
    assert fw.cut_openings(4.0, [(0.46, 0.9)]) == [(0.91, 4.0)]  # 1 cm stub vanishes


def test_wall_pieces_cuts_floor_and_adds_a_lintel_on_the_door_line():
    lines = [
        {"id": 1, "x0_m": 0.0, "y0_m": 0.0, "x1_m": 4.0, "y1_m": 0.0},
        {"id": 2, "x0_m": 4.0, "y0_m": 0.0, "x1_m": 4.0, "y1_m": 3.0},
    ]
    doors = [{"id": 1, "line_id": 1, "t": 0.5, "width_m": 0.9}]  # centred on line 1
    pieces = fw.wall_pieces(lines, doors, ceiling_h=2.5, opening_h=2.0, thickness=0.1)
    # line 1: two floor pieces around the opening + one lintel over it; line 2: one full-height piece.
    assert len(pieces) == 4
    floor = [p for p in pieces if p[2] == 0.0]
    lintels = [p for p in pieces if p[2] == 2.0]
    assert floor[0] == ((0.0, 0.0), (1.55, 0.0), 0.0, 2.5)
    # The two walls meet at (4, 0): each runs on past the corner to 1 mm inside the other's outer
    # face, and the second, overlapping the first there, stands 1 mm lower.
    assert _flat(floor[1]) == pytest.approx([2.45, 0.0, 4.049, 0.0, 0.0, 2.5])
    assert _flat(floor[2]) == pytest.approx([4.0, -0.049, 4.0, 3.0, 0.0, 2.499])
    assert lintels == [
        ((1.55, 0.0), (2.45, 0.0), 2.0, 2.5)
    ]  # beam over the 0.9 m opening at z 2..2.5


def test_wall_pieces_no_lintel_when_opening_reaches_ceiling():
    lines = [{"id": 1, "x0_m": 0.0, "y0_m": 0.0, "x1_m": 4.0, "y1_m": 0.0}]
    doors = [{"id": 1, "line_id": 1, "t": 0.5, "width_m": 0.9}]
    pieces = fw.wall_pieces(
        lines, doors, ceiling_h=2.5, opening_h=2.5, thickness=0.1
    )  # opening_h == ceiling
    assert all(p[2] == 0.0 for p in pieces)  # only floor pieces, no lintel


def test_wall_pieces_per_door_height_overrides_the_global():
    lines = [{"id": 1, "x0_m": 0.0, "y0_m": 0.0, "x1_m": 4.0, "y1_m": 0.0}]
    doors = [{"id": 1, "line_id": 1, "t": 0.5, "width_m": 0.9, "height_m": 1.2}]
    pieces = fw.wall_pieces(lines, doors, ceiling_h=2.5, opening_h=2.0, thickness=0.1)
    lintels = [p for p in pieces if p[2] != 0.0]
    assert lintels == [((1.55, 0.0), (2.45, 0.0), 1.2, 2.5)]  # bottom at the door's own height


def _flat(piece):
    (x0, y0), (x1, y1), z0, z1 = piece
    return [x0, y0, x1, y1, z0, z1]


def _line(i, a, b):
    return {"id": i, "x0_m": a[0], "y0_m": a[1], "x1_m": b[0], "y1_m": b[1]}


def test_wall_pieces_in_line_or_on_another_wall_end_where_they_were_drawn():
    # Walls in line meet end to end; a wall ending on another's length (a T) already ends inside
    # it, and so do three walls ending at one point: none runs on past its end.
    for lines in (
        [_line(1, (0, 0), (2, 0)), _line(2, (2, 0), (4, 0))],
        [_line(1, (0, 0), (4, 0)), _line(2, (2, 0), (2, 3))],
        [_line(1, (0, 0), (2, 0)), _line(2, (2, 0), (4, 0)), _line(3, (2, 0), (2, 3))],
    ):
        pieces = fw.wall_pieces(lines, [], ceiling_h=2.5, opening_h=2.0, thickness=0.1)
        assert [(p0, p1) for p0, p1, _, _ in pieces] == fw.line_segments(lines)


def test_wall_pieces_at_an_angle_run_on_only_inside_the_other_wall():
    # Walls at 135 degrees: each runs on by ((t/2)(1 - |cos a|) - 1 mm) / sin a, so its end face
    # stays inside the other wall and nothing reaches past the other's outer face.
    lines = [_line(1, (0, 0), (3, 0)), _line(2, (3, 0), (5, 2))]
    (a, b) = fw.wall_pieces(lines, [], ceiling_h=2.5, opening_h=2.0, thickness=0.1)
    run_on = (0.05 * (1 - math.cos(math.pi / 4)) - 0.001) / math.sin(math.pi / 4)
    assert a[1] == pytest.approx((3 + run_on, 0.0))
    assert b[0] == pytest.approx((3 - run_on * math.sqrt(0.5), -run_on * math.sqrt(0.5)))
    assert (a[3], b[3]) == pytest.approx((2.5, 2.499))


def test_wall_pieces_step_every_box_it_overlaps_down():
    # Two walls crossing and a third through their crossing: each overlaps the other two, so each
    # takes its own step, a millimetre apart.
    lines = [
        _line(1, (-2, 0), (2, 0)),
        _line(2, (0, -2), (0, 2)),
        _line(3, (-2, -2), (2, 2)),
    ]
    pieces = fw.wall_pieces(lines, [], ceiling_h=2.5, opening_h=2.0, thickness=0.1)
    assert [p[3] for p in pieces] == pytest.approx([2.5, 2.499, 2.498])


def test_wall_pieces_lift_a_lintel_overlapping_another():
    # A door in each wall at their shared corner: the lintels overlap there, so the second one's
    # top steps down and its underside up, and the two show neither face in one plane.
    lines = [_line(1, (0, 0), (4, 0)), _line(2, (4, 0), (4, 3))]
    doors = [
        {"id": 1, "line_id": 1, "t": 1.0, "width_m": 0.9},
        {"id": 2, "line_id": 2, "t": 0.0, "width_m": 0.9},
    ]
    pieces = fw.wall_pieces(lines, doors, ceiling_h=2.5, opening_h=2.0, thickness=0.1)
    lintels = [p for p in pieces if p[2] > 0.0]
    assert [z for p in lintels for z in p[2:]] == pytest.approx([2.0, 2.5, 2.001, 2.499])


def test_wall_pieces_need_a_positive_thickness():
    with pytest.raises(ValueError, match="thickness"):
        fw.wall_pieces([_line(1, (0, 0), (4, 0))], [], 2.5, 2.0, thickness=0.0)


def test_assign_doors_errors_on_unknown_line():
    lines = [{"id": 1, "x0_m": 0.0, "y0_m": 0.0, "x1_m": 4.0, "y1_m": 0.0}]
    with pytest.raises(ValueError, match="line 9"):
        fw.assign_doors(lines, [{"id": 7, "line_id": 9, "t": 0.5, "width_m": 0.9}], opening_h=2.0)


def test_assign_doors_errors_when_wall_too_short():
    lines = [{"id": 1, "x0_m": 0.0, "y0_m": 0.0, "x1_m": 0.5, "y1_m": 0.0}]
    with pytest.raises(ValueError, match="too short|is 0.50 m|needs"):
        fw.assign_doors(lines, [{"id": 1, "line_id": 1, "t": 0.5, "width_m": 0.9}], opening_h=2.0)


def test_generate_rejects_a_wall_less_floorplan(tmp_path):
    # No wall lines -> nothing to build; fail loud rather than emit an empty world.
    floorplan = {"lines": []}
    with pytest.raises(ValueError, match="no wall lines"):
        fw.generate(floorplan, tmp_path / "s", "s", tmp_path / "w.yaml", {}, 2.5, 0.1, 2.0)


def test_scene_to_floorplan_follows_the_reference(tmp_path):
    import json

    floorplan = {"comment": "c", "rooms": [], "lines": [{"id": 1}], "doors": [], "markers": []}
    (tmp_path / "scene.json").write_text(json.dumps({"name": "r", "floorplan": "floorplan.json"}))
    (tmp_path / "floorplan.json").write_text(json.dumps(floorplan))
    assert s2f.floorplan_of(tmp_path) == floorplan


def test_scene_to_floorplan_errors_when_reference_missing_file(tmp_path):
    import json

    # scene.json references a floorplan file that is not there -> fail loud, no approximation.
    (tmp_path / "scene.json").write_text(json.dumps({"name": "r", "floorplan": "floorplan.json"}))
    with pytest.raises(ValueError, match="does not exist"):
        s2f.floorplan_of(tmp_path)


def test_scene_to_floorplan_errors_loudly_when_not_floorplan_authored(tmp_path):
    import json

    # An imported scene (e.g. USD) carries no floorplan reference -> not round-trippable.
    (tmp_path / "scene.json").write_text(json.dumps({"name": "r", "source": "lab.usd"}))
    with pytest.raises(ValueError, match="no 'floorplan' reference|not authored"):
        s2f.floorplan_of(tmp_path)


def _fp_json(tmp_path, doc: dict, name="fp.json") -> str:
    path = tmp_path / name
    path.write_text(json.dumps(doc))
    return str(path)


def _argv(tmp_path, floorplan: str, *extra: str) -> list[str]:
    return [
        "--floorplan",
        floorplan,
        "--out-dir",
        str(tmp_path / "scene"),
        "--scene-name",
        "t",
        "--world-out",
        str(tmp_path / "t.yaml"),
        *extra,
    ]


@pytest.mark.parametrize(
    ("floorplan", "extra", "expect"),
    [
        ("/no/such/floorplan.json", (), "floorplan '/no/such/floorplan.json' cannot be read"),
        ("NOT_JSON", (), "is not JSON"),
        ({"lines": []}, (), "no wall lines"),
        (
            {
                "lines": [{"id": 1, "x0_m": 0, "y0_m": 0, "x1_m": 4, "y1_m": 0}],
                "markers": [{"id": 1, "x_m": 1, "y_m": 1, "comment": "table"}],
            },
            (),
            "markers ['1'] have no model",
        ),
        (
            {
                "lines": [{"id": 1, "x0_m": 0, "y0_m": 0, "x1_m": 4, "y1_m": 0}],
                "doors": [{"id": 1, "line_id": 9, "t": 0.5, "width_m": 0.9}],
            },
            (),
            "line 9",
        ),
    ],
)
def test_main_reports_a_bad_input_on_one_line_and_exits_2(
    tmp_path, capsys, floorplan, extra, expect
):
    """The caller is a loop that greps stderr and branches on the status, so a wrong input is one
    `roqsim scenes floorplan-to-world:` line and exit 2 -- never a traceback, whose status is a crash's."""
    if floorplan == "NOT_JSON":
        target = tmp_path / "fp.json"
        target.write_text("{not json")
        floorplan = str(target)
    elif isinstance(floorplan, dict):
        floorplan = _fp_json(tmp_path, floorplan)
    assert fw.main(_argv(tmp_path, floorplan, *extra)) == exit_status.BAD_INPUT
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1, err
    assert err[0].startswith("roqsim scenes floorplan-to-world: ")
    assert expect in err[0]
    assert not (tmp_path / "scene").exists(), "nothing is written for an input that was refused"


def test_main_says_where_the_world_and_the_scene_went(tmp_path, capsys, monkeypatch):
    """A caller reads the stdout line for the two paths it needs next."""
    monkeypatch.setattr(fw, "generate", lambda *a, **k: tmp_path / "t.yaml")
    floorplan = _fp_json(
        tmp_path, {"lines": [{"id": 1, "x0_m": 0, "y0_m": 0, "x1_m": 4, "y1_m": 0}]}
    )
    assert fw.main(_argv(tmp_path, floorplan)) == 0
    out = capsys.readouterr().out.strip()
    assert out == f"wrote world {tmp_path / 't.yaml'} (scene dir {tmp_path / 'scene'})"


@pytest.mark.parametrize(
    ("flag", "doc", "expect"),
    [
        (
            "--markers-map",
            {"1": "table", "2": "chair"},
            "markers map: marker id: unknown key(s) '2'",
        ),
        ("--markers-map", {"1": {"model": "table", "yaw": 90}}, "unknown key(s) 'yaw'"),
        ("--doors-map", {"7": {"hinge_side": "right"}}, "doors map: door id: unknown key(s) '7'"),
        ("--doors-map", {"1": {"hinge": "right"}}, "doors map: door 1: unknown key(s) 'hinge'"),
    ],
)
def test_main_refuses_a_map_that_does_not_fit_the_floorplan(tmp_path, capsys, flag, doc, expect):
    """A map entry for a marker or door the floorplan has not, or a key nothing reads, is refused
    before anything is written -- a stale id or a typo would otherwise bake the default in silence."""
    floorplan = {
        "lines": [{"id": 1, "x0_m": 0, "y0_m": 0, "x1_m": 4, "y1_m": 0}],
        "doors": [{"id": 1, "line_id": 1, "t": 0.5, "width_m": 0.9}],
        "markers": [{"id": 1, "x_m": 1, "y_m": 1, "comment": "table"}],
    }
    extra = [flag, _fp_json(tmp_path, doc, "map.json")]
    if flag == "--doors-map":
        extra += ["--markers-map", _fp_json(tmp_path, {"1": "table"}, "markers.json")]
    argv = _argv(tmp_path, _fp_json(tmp_path, floorplan), *extra)
    assert fw.main(argv) == exit_status.BAD_INPUT
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1, err
    assert expect in err[0]
    assert not (tmp_path / "scene").exists(), "nothing is written for an input that was refused"


# --- windows: an opening with a sill and a head of its own ------------------------------------------

WINDOW = {"id": 2, "line_id": 1, "t": 0.5, "width_m": 1.2, "sill_m": 0.9, "height_m": 2.1}


def _window(**over):
    return {**WINDOW, "kind": "window", **over}


def test_wall_pieces_leave_the_wall_below_a_sill_and_above_a_head():
    lines = [_line(1, (0, 0), (4, 0))]
    pieces = fw.wall_pieces(lines, [_window()], ceiling_h=2.5, opening_h=2.0, thickness=0.1)
    expected = [
        [0.0, 0.0, 1.4, 0.0, 0.0, 2.5],  # solid wall beside the window
        [2.6, 0.0, 4.0, 0.0, 0.0, 2.5],
        [1.4, 0.0, 2.6, 0.0, 0.0, 0.9],  # below the sill
        [1.4, 0.0, 2.6, 0.0, 2.1, 2.5],  # the lintel above the head
    ]
    assert len(pieces) == len(expected)
    for got, want in zip(sorted(_flat(p) for p in pieces), sorted(expected), strict=True):
        assert got == pytest.approx(want)


def test_wall_pieces_cut_a_window_in_a_wall_at_any_angle():
    # A 5 m wall at 3-4-5: the window's two pieces run along it, over the opening's span only.
    lines = [_line(1, (0, 0), (3, 4))]
    pieces = fw.wall_pieces(lines, [_window()], ceiling_h=2.5, opening_h=2.0, thickness=0.1)
    under, over = (p for p in pieces if (p[2], p[3]) in ((0.0, 0.9), (2.1, 2.5)))
    for (x0, y0), (x1, y1), _, _ in (under, over):
        assert (x0, y0) == pytest.approx((1.9 * 0.6, 1.9 * 0.8))
        assert (x1, y1) == pytest.approx((3.1 * 0.6, 3.1 * 0.8))


def test_wall_pieces_a_head_at_the_wall_top_has_no_lintel():
    lines = [_line(1, (0, 0), (4, 0))]
    pieces = fw.wall_pieces(
        lines, [_window(height_m=2.5)], ceiling_h=2.5, opening_h=2.0, thickness=0.1
    )
    assert [(p[2], p[3]) for p in pieces if p[0][0] == 1.4] == [(0.0, 0.9)]


def test_a_door_without_a_sill_is_cut_as_before():
    lines = [_line(1, (0, 0), (4, 0))]
    door = {"id": 1, "line_id": 1, "t": 0.5, "width_m": 0.9}
    stated = {**door, "sill_m": 0.0, "kind": "door"}
    assert fw.wall_pieces(lines, [door], 2.5, 2.0, thickness=0.1) == fw.wall_pieces(
        lines, [stated], 2.5, 2.0, thickness=0.1
    )


def test_opening_placements_fill_a_window_opening_with_a_window():
    lines = [_line(1, (0, 0), (0, 4))]  # along +y: the window turns with its wall
    dmap = {"2": {"frame": 0.04, "glass_color": [0.5, 0.6, 0.7, 0.3], "name": "east"}}
    (entry,) = fw.opening_placements(lines, [_window()], dmap, 2.5, 2.0, wall_thickness=0.15)
    assert entry["name"] == "east"
    w = entry["window"]
    assert w["prefix"] == "window_2_"
    assert w["pose"]["position"] == {"x": 0.0, "y": 2.0}
    assert w["pose"]["orientation"]["yaw"] == round(math.pi / 2, 5)
    # 1 mm short of each reveal and each wall face, so no frame face lies in a wall face
    assert (w["width"], w["sill"], w["height"], w["depth"]) == (1.198, 0.9, 1.2, 0.148)
    assert w["frame"] == 0.04 and w["glass_color"] == [0.5, 0.6, 0.7, 0.3]


def test_a_window_opening_takes_a_shallower_depth_from_the_doors_map():
    lines = [_line(1, (0, 0), (0, 4))]
    (entry,) = fw.opening_placements(
        lines, [_window()], {"2": {"depth": 0.06}}, 2.5, 2.0, wall_thickness=0.15
    )
    assert entry["window"]["depth"] == 0.06


@pytest.mark.parametrize("depth", [0.15, 0.4, 0])
def test_a_window_depth_not_inside_its_wall_is_refused_naming_it(depth):
    # as deep as the wall its frame faces lie in the wall's; deeper, it stands out of both
    lines = [_line(1, (0, 0), (0, 4))]
    with pytest.raises(ValueError, match=r"door 2: .*depth"):
        fw.opening_placements(
            lines, [_window()], {"2": {"depth": depth}}, 2.5, 2.0, wall_thickness=0.15
        )


@pytest.mark.parametrize("thick", [0.052, 0.102, 0.172, 0.205, 0.236, 0.282])
def test_a_window_depth_at_its_limit_is_taken(thick):
    # the default the generator writes, given back, is inside the wall however the sum rounds
    lines = [_line(1, (0, 0), (0, 4))]
    limit = round(thick - 2 * fw.JOINT_INSET_M, 6)
    (entry,) = fw.opening_placements(
        lines, [_window()], {"2": {"depth": limit}}, 2.5, 2.0, wall_thickness=thick
    )
    assert entry["window"]["depth"] == limit


def test_a_window_opening_takes_its_highlights_from_the_doors_map():
    lines = [_line(1, (0, 0), (0, 4))]
    shine = {"specular": 0.25, "shininess": 0.2, "glass_specular": 0.3, "glass_shininess": 0.5}
    (entry,) = fw.opening_placements(
        lines, [_window()], {"2": shine}, 2.5, 2.0, wall_thickness=0.15
    )
    assert {k: entry["window"][k] for k in shine} == shine


def test_opening_placements_skip_a_window_and_a_door_above_the_floor():
    lines = [_line(1, (0, 0), (4, 0))]
    hatch = {"id": 1, "line_id": 1, "t": 0.2, "width_m": 0.6, "sill_m": 0.8, "height_m": 1.4}
    dmap = {"1": {"skip": True}, "2": {"skip": True}}
    assert fw.opening_placements(lines, [hatch, _window()], dmap, 2.5, 2.0) == []


@pytest.mark.parametrize(
    ("dmap", "expect"),
    [
        ({"2": {"hinge_side": "right"}}, "doors map: window 2: unknown key(s) 'hinge_side'"),
        ({"2": {"leaf": False}}, "doors map: window 2: unknown key(s) 'leaf'"),
    ],
)
def test_opening_placements_refuse_a_door_key_on_a_window(dmap, expect):
    lines = [_line(1, (0, 0), (4, 0))]
    with pytest.raises(KeyError, match=re.escape(expect)):
        fw.opening_placements(lines, [_window()], dmap, 2.5, 2.0)


def test_resolve_openings_carry_an_openings_sill_and_kind():
    ((idx, op),) = fw.resolve_openings([_line(1, (0, 0), (4, 0))], [_window()], 2.0)
    assert (idx, op.door_id, op.kind, op.sill_m, op.height_m) == (0, 2, "window", 0.9, 2.1)
    assert op.span == pytest.approx((1.4, 2.6))


_ROOM = [_line(1, (0, 0), (4, 0)), _line(2, (4, 0), (4, 3))]


@pytest.mark.parametrize(
    ("openings", "expect"),
    [
        ([_window(sill_m=2.1)], "door 2: sill_m 2.1 m is not below its head (height_m 2.1 m)"),
        ([_window(sill_m=-0.1)], "door 2: sill_m -0.1 is below the floor"),
        ([_window(height_m=2.6)], "door 2: its head (height_m 2.6 m) is above the wall top"),
        ([_window(width_m=4.5)], "door 2 needs a 4.5 m wall but line 1 is 4.00 m"),
        ([_window(kind="hatch")], "door 2: kind 'hatch' is not one of door, window"),
        (
            [{"id": 1, "line_id": 1, "t": 0.5, "width_m": 0.9, "sill_m": 0.5}],
            "door 1 starts 0.5 m above the floor (sill_m), where no door can hang",
        ),
        (
            [{"id": 1, "line_id": 1, "t": 0.3, "width_m": 0.9}, _window()],
            "doors 1 and 2 overlap on line 1",
        ),
    ],
)
def test_main_refuses_an_opening_that_cannot_be_cut_or_filled(tmp_path, capsys, openings, expect):
    """One `roqsim scenes floorplan-to-world:` line and exit 2, and nothing written."""
    floorplan = _fp_json(tmp_path, {"lines": _ROOM, "doors": openings})
    assert fw.main(_argv(tmp_path, floorplan)) == exit_status.BAD_INPUT
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1, err
    assert err[0].startswith("roqsim scenes floorplan-to-world: ")
    assert expect in err[0]
    assert not (tmp_path / "scene").exists(), "nothing is written for an input that was refused"


def test_openings_a_rounded_millimetre_apart_are_not_an_overlap():
    # A sketch stores t rounded; two openings drawn to meet may then run 0.8 mm into each other.
    door = {"id": 1, "line_id": 1, "t": (1.5 + 0.0008 - 0.45) / 4, "width_m": 0.9}
    resolved = fw.resolve_openings([_line(1, (0, 0), (4, 0))], [door, _window(t=2.1 / 4)], 2.0)
    (_, d), (_, w) = resolved
    # they are made to meet, so nothing cut over them overlaps
    assert w.span[0] == pytest.approx(d.span[1]) and w.span[1] == pytest.approx(2.7)


def test_openings_that_meet_end_to_end_are_not_an_overlap():
    # A door from 0.6 to 1.5 m and a window from 1.5 to 2.7 m share one edge.
    door = {"id": 1, "line_id": 1, "t": 1.05 / 4, "width_m": 0.9}
    window = _window(t=2.1 / 4)
    assert len(fw.resolve_openings([_line(1, (0, 0), (4, 0))], [door, window], 2.0)) == 2


def test_a_window_round_trips_through_the_scene(tmp_path):
    """The generated world carries the window, and the scene gives the same floorplan back."""
    import contextlib
    import io

    import yaml

    floorplan = {
        "lines": _ROOM,
        "doors": [{"id": 1, "line_id": 2, "t": 0.5, "width_m": 0.9}, _window()],
    }
    with contextlib.redirect_stdout(io.StringIO()):
        world = fw.generate(
            floorplan, tmp_path / "scene", "plan", tmp_path / "w" / "plan.yaml", {}, 2.5, 0.1, 2.0
        )
    components = yaml.safe_load(world.read_text())["components"]
    assert [next(iter(c)) for c in components] == ["door", "window"]
    back = s2f.floorplan_of(tmp_path / "scene")
    assert back["doors"] == floorplan["doors"]


def test_a_window_at_a_corner_fits_the_part_that_is_open():
    # The opening runs to the corner at x=4, where the 0.1 m wall it meets stands from x=3.95 on:
    # the window stops at that wall's face instead of running on into it.
    (entry,) = fw.opening_placements(_ROOM, [_window(t=1.0)], {}, 2.5, 2.0, wall_thickness=0.1)
    w = entry["window"]
    assert w["width"] == pytest.approx(1.15 - 0.002)
    assert w["pose"]["position"] == {"x": pytest.approx((2.8 + 3.95) / 2), "y": 0.0}


@pytest.mark.parametrize("deg", range(0, 360, 7))
@pytest.mark.parametrize("reverse", [False, True])
def test_a_window_at_a_corner_stops_at_the_wall_at_any_angle(deg, reverse):
    # The same L-corner turned and drawn either way round, written as the sketch writes it.
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))

    def pt(x, y):
        return (round(x * c - y * s, 2), round(x * s + y * c, 2))

    a, b, d = pt(0, 0), pt(4, 0), pt(4, 3)
    first = _line(1, b, a) if reverse else _line(1, a, b)
    lines = [first, _line(2, b, d)]
    (entry,) = fw.opening_placements(
        lines, [_window(t=0.0 if reverse else 1.0)], {}, 2.5, 2.0, wall_thickness=0.1
    )
    length = math.dist(a, b)
    # the wall it meets takes 5 cm (rounding to centimetres turns it by under a degree)
    assert entry["window"]["width"] == pytest.approx(1.15 - 0.002, abs=2e-3)
    assert length > 3.9


@pytest.mark.parametrize("deg", [30, 45, 60, 80, 100, 120, 135, 150])
def test_a_windows_frame_stays_out_of_the_wall_at_a_corner_of_any_angle(deg):
    # Line 1 runs to the corner at (4, 0); line 2 leaves it at `deg` to line 1's way back.
    a = math.radians(180 - deg)
    far = (round(4 + 3 * math.cos(a), 2), round(3 * math.sin(a), 2))
    lines = [_line(1, (0, 0), (4, 0)), _line(2, (4, 0), far)]
    (entry,) = fw.opening_placements(lines, [_window(t=1.0)], {}, 2.5, 2.0, wall_thickness=0.1)
    w = entry["window"]
    cx, half_w, half_d = w["pose"]["position"]["x"], w["width"] / 2, w["depth"] / 2
    frame = [(cx + sx * half_w, sy * half_d) for sx in (-1, 1) for sy in (-1, 1)]
    # the other wall's box, as built: 0.1 m thick, run on past the corner as wall_pieces runs it
    ux, uy = (far[0] - 4) / math.dist((4, 0), far), far[1] / math.dist((4, 0), far)
    run_on = (0.05 * (1 - abs(ux)) - 0.001) / abs(uy)
    for x, y in frame:
        along = (x - 4) * ux + y * uy
        across = abs(-(x - 4) * uy + y * ux)
        assert across >= 0.05 - 1e-6 or along <= -run_on + 1e-6, (deg, (x, y))
    assert w["width"] > 0.5  # and it is only shortened, not dropped


@pytest.mark.parametrize(
    ("opening", "expect"),
    [
        (_window(width_m=0.1), "leaves no glass inside its 0.05 m frame"),
        (_window(sill_m=2.05), "leaves no glass inside its 0.05 m frame"),
        (_window(width_m=0.1, t=1.0), "once the wall at the corner is taken off"),
        (_window(width_m=0.0), "width_m 0 is not a width"),
        (_window(width_m=-1.0), "width_m -1 is not a width"),
        (_window(sill_m=float("nan")), "must be finite numbers"),
    ],
)
def test_opening_placements_refuse_a_window_with_no_glass_or_no_width(opening, expect):
    with pytest.raises(ValueError, match=re.escape(expect)):
        fw.opening_placements(_ROOM, [opening], {}, 2.5, 2.0, wall_thickness=0.1)


def test_a_default_head_above_a_low_wall_is_a_full_height_opening():
    # A floorplan built with walls lower than --opening-h: its doors become full-height gaps, as
    # before; only a head the floorplan states itself is held to the wall top.
    lines = [_line(1, (0, 0), (4, 0))]
    door = {"id": 1, "line_id": 1, "t": 0.5, "width_m": 0.9}
    pieces = fw.wall_pieces(lines, [door], ceiling_h=1.0, opening_h=2.0, thickness=0.1)
    assert [(p[2], p[3]) for p in pieces] == [(0.0, 1.0), (0.0, 1.0)]
    assert fw.opening_placements(lines, [door], {}, ceiling_h=1.0, opening_h=2.0) == []
    with pytest.raises(ValueError, match=re.escape("door 1: its head (height_m 2 m) is above")):
        fw.wall_pieces(lines, [{**door, "height_m": 2.0}], 1.0, 2.0, thickness=0.1)
    with pytest.raises(ValueError, match=re.escape("door 2: sill_m 1.1 m is not below the wall")):
        no_head = {k: v for k, v in _window(sill_m=1.1).items() if k != "height_m"}
        fw.wall_pieces(lines, [no_head], 1.0, 2.0, thickness=0.1)


@pytest.mark.parametrize(
    "other", [_line(2, (2, 0), (2, 3)), _line(2, (2, -1), (2, 1))], ids=["t_stem", "crossing"]
)
def test_a_wall_standing_in_a_window_opening_is_refused(other):
    # No one window fills an opening a wall stands in; a part-filled hole must not pass silently.
    lines = [_line(1, (0, 0), (4, 0)), other]
    with pytest.raises(ValueError, match=re.escape("door 2: line 2 stands in it")):
        fw.opening_placements(lines, [_window(width_m=1.5)], {}, 2.5, 2.0, wall_thickness=0.1)


@pytest.mark.parametrize(
    "entry",
    [
        {"depth": 0.005},  # shallower than the default glass
        {"depth": 0.03, "glass": 0.04},  # shallower than its own glass
        {"glass": 0.2},  # glass thicker than the wall leaves room for
        {"glass": 0},
        {"glass": "thin"},
    ],
)
def test_a_window_glass_and_depth_hold_each_other_inside_the_wall(entry):
    lines = [_line(1, (0, 0), (0, 4))]
    with pytest.raises(ValueError, match=r"door 2: a window's (depth|glass)"):
        fw.opening_placements(lines, [_window()], {"2": entry}, 2.5, 2.0, wall_thickness=0.15)


def test_a_window_as_deep_as_its_glass_is_taken():
    lines = [_line(1, (0, 0), (0, 4))]
    (entry,) = fw.opening_placements(
        lines, [_window()], {"2": {"depth": 0.02, "glass": 0.02}}, 2.5, 2.0, wall_thickness=0.15
    )
    assert entry["window"]["depth"] == entry["window"]["glass"] == 0.02
