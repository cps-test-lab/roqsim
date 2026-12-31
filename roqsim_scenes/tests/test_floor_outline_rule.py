"""--floor outline's rule: the floor is everything the walls enclose and the walls, out to their
outer faces; every wall and column lies within the fin limit of a room (at least 1 m² enclosed),
measured inside the floor, or is refused by name. The plans are ``_floor_outline_corpus``'s and
the shapes a fin can take: straight, hairpin, spike, folded, beside a trapped cell, thick."""

from __future__ import annotations

import contextlib
import io
import json
import math
import re

import _floor_outline_corpus as corpus
import pytest

from roqsim.floorplan_geometry import wall_boxes
from roqsim_scenes.cli import floorplan_to_world as fw

line, BOX, L = corpus.line, corpus.BOX, corpus.FIN_LIMIT_M


def floor_of(lines, columns=()):
    """The outline floor's rectangles, asked as ``generate`` asks for them."""
    bbox = fw.bbox_of(lines, columns=list(columns), wall_thickness=0.1)
    whole = wall_boxes(lines, [], 2.5, 2.0, thickness=0.1)
    pieces = fw.column_pieces(list(columns), lines, [], 2.5, 2.0, thickness=0.1)
    ids = [c.get("id") for c in columns]
    return fw.outline_rects(lines, whole, pieces, bbox, wall_thickness=0.1, column_ids=ids)


def covers(rects, x, y):
    return any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in rects)


def refusal(lines, columns=()):
    with pytest.raises(ValueError) as refused:
        floor_of(lines, columns)
    return str(refused.value)


def test_the_tool_states_the_limit_the_corpus_is_drawn_for():
    assert fw._FIN_LIMIT_M == corpus.FIN_LIMIT_M


@pytest.mark.parametrize("name", corpus.RUN_ON)
def test_a_wall_run_on_past_a_corner_is_floored(name):
    # a wall with the outside on both its faces, within the fin limit of its room
    assert floor_of(corpus.RUN_ON[name])


def test_a_wall_run_on_1_2_m_past_a_corner_is_floored_under_it():
    rects = floor_of(corpus.RUN_ON["run_on_1.2m"])
    assert covers(rects, 3, 3) and covers(rects, 0, -1.15)
    assert not covers(rects, 0.5, -0.8)  # beside the run-on is outside


def _fin(past, degrees):
    """A box with a 0.2 m fin ``past`` metres past its east wall's outer face (x = 6.1)."""
    return corpus.rotated([*BOX, line(5, (6, 3), (6.1 + past, 3))], degrees, about=(0.013, 0.031))


@pytest.mark.parametrize("degrees", corpus.ROTATIONS)
def test_a_fin_within_the_limit_is_floored_one_past_it_refused_at_any_angle(degrees):
    # a fin reaches its length past the outer face, the 0.2 m wall and about 0.1 m of the trace
    # (its end grown by a cell, its far corner): about 2.45 m and 2.95 m
    assert floor_of(_fin(L - 0.45, degrees))
    message = refusal(_fin(L + 0.05, degrees))
    assert re.match(
        r"line 5 reaches \S+ m from every room the walls enclose, past the 2.6 m", message
    )
    assert float(re.search(r"reaches (\S+) m", message).group(1)) == pytest.approx(
        L + 0.35, abs=0.1
    )


def test_a_fin_within_the_limit_is_floored_under_it_and_nothing_beside_it():
    rects = floor_of(_fin(L - 0.45, 0))
    assert covers(rects, 6.1 + L - 0.5, 3)
    assert not covers(rects, 6.1 + L - 0.5, 3.3) and not covers(rects, 6.1 + L - 0.2, 3)


def test_a_hairpin_of_short_lines_is_refused_naming_its_lines():
    # out 2 m, across 0.3 m, back 1.6 m: no line as long as the limit
    hairpin = [*BOX, line(5, (6, 3), (8, 3), 0.1)]
    hairpin += [line(6, (8, 3), (8, 3.3), 0.1), line(7, (8, 3.3), (6.4, 3.3), 0.1)]
    assert re.match(r"line 7 reaches \S+ m from every room", refusal(hairpin))


def test_a_closed_hairpin_reaching_past_the_limit_is_refused():
    loop = [*BOX, line(5, (6, 3), (8.6, 3), 0.1), line(6, (8.6, 3), (8.6, 3.4), 0.1)]
    loop.append(line(7, (8.6, 3.4), (6, 3.4), 0.1))
    assert refusal(loop).startswith("lines 5, 6, 7 reach")


def test_a_narrow_spike_of_short_lines_is_refused_naming_both():
    spike = [*BOX, line(5, (6, 2.75), (8.55, 3), 0.1), line(6, (6, 3.25), (8.55, 3), 0.1)]
    assert refusal(spike).startswith("lines 5, 6 reach")


def test_a_fin_folded_back_onto_itself_is_refused_however_short_its_lines():
    # out 2 m, back 1 m along itself, out again 2.4 m: each line within the limit
    folded = [*BOX, line(5, (6, 3), (8, 3), 0.1), line(6, (8, 3), (7, 3.05), 0.1)]
    folded.append(line(7, (7, 3.05), (9.4, 3), 0.1))
    assert re.match(r"line 7 reaches \S+ m", refusal(folded))


def test_a_cell_trapped_beside_a_fin_carries_it_no_further():
    trapped = [*BOX, line(5, (6, 2.6), (8.6, 2.6), 0.1)]
    trapped += [line(6, (8.6, 2.6), (8.6, 2.9), 0.1), line(7, (8.6, 2.9), (6, 2.9), 0.1)]
    assert refusal(trapped).startswith("lines 5, 6, 7 reach")


def test_a_thick_fin_cannot_outrun_the_limit():
    # its centreline ends 2.45 m past the outer face, its far corners further from the room
    assert refusal([*BOX, line(5, (6, 3), (8.55, 3), 1.0)]).startswith("line 5 reaches")


def test_a_wall_lining_an_outer_wall_is_floored_under_it():
    rects = floor_of(corpus.CLOSED_PLANS["lining_outside_an_outer_wall"])
    assert covers(rects, 3, -0.25)


def test_lines_standing_apart_enclosing_no_room_are_refused_by_name():
    kiosk = corpus.shifted(corpus.poly([(0, 0), (0.8, 0), (0.8, 0.8), (0, 0.8)], 0.1), 9, 1, 5)
    message = refusal([*BOX, *kiosk])
    assert message.startswith("lines 5, 6, 7, 8 touch no room the walls enclose")
    assert "at least 1 m²" in message


def test_a_kiosk_of_its_own_room_is_floored_as_a_building():
    kiosk = corpus.shifted(corpus.poly([(0, 0), (1.6, 0), (1.6, 1.6), (0, 1.6)], 0.1), 9, 1, 5)
    rects = floor_of([*BOX, *kiosk])
    assert covers(rects, 9.8, 1.8) and not covers(rects, 7.5, 1.8)


def test_lines_standing_apart_and_open_are_refused_as_an_open_outline():
    apart = [line(5, (9, 0), (10.5, 0), 0.1), line(6, (11, 0.3), (11, 1.8), 0.1)]
    apart += [line(7, (10.7, 2.2), (9.2, 2.2), 0.1), line(8, (8.8, 1.9), (8.8, 0.4), 0.1)]
    assert refusal([*BOX, *apart]).startswith("the outline is open")


def test_a_plan_of_cells_under_a_square_metre_encloses_no_room():
    rows = [line(k + 1, (0, y), (3.2, y), 0.1) for k, y in enumerate((0, 0.8, 1.6, 2.4, 3.2))]
    cols = [line(k + 6, (x, 0), (x, 3.2), 0.1) for k, x in enumerate((0, 0.8, 1.6, 2.4, 3.2))]
    with pytest.raises(fw.NoOutline, match="enclose no room of at least 1 m²"):
        floor_of(rows + cols)


def test_a_wall_joining_two_buildings_follows_the_same_rule():
    near = [*BOX, *corpus.shifted(BOX, 7.2, 0, 5), line(9, (6, 3), (7.2, 3))]
    rects = floor_of(near)
    assert covers(rects, 6.6, 3) and not covers(rects, 6.6, 3.4)  # under the wall, and no more
    far = [*BOX, *corpus.shifted(BOX, 12, 0, 5), line(9, (6, 3), (12, 3))]
    assert refusal(far).startswith("line 9 reaches")


def test_two_refusals_are_named_together():
    kiosk = corpus.shifted(corpus.poly([(0, 0), (0.8, 0), (0.8, 0.8), (0, 0.8)], 0.1), -4, 1, 6)
    message = refusal([*BOX, line(5, (6, 3), (9, 3)), *kiosk])
    assert "lines 6, 7, 8, 9 touch no room" in message and "; line 5 reaches" in message
    assert message.endswith("; or say --floor rect")


def test_a_column_follows_the_rule_of_a_wall():
    inside = {"id": 1, "x_m": 3, "y_m": 3, "width_m": 0.3, "depth_m": 0.3}
    against = {"id": 2, "x_m": 6.25, "y_m": 3, "width_m": 0.3, "depth_m": 0.3}
    assert floor_of(BOX, [inside, against])
    alone = {"id": 3, "x_m": 9, "y_m": 3, "width_m": 0.3, "depth_m": 0.3}
    assert refusal(BOX, [inside, alone]).startswith("column 3 touches no room")


def test_a_refusal_is_one_line_on_the_command_line(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"lines": [*BOX, line(5, (6, 3), (9.4, 3))]}))
    args = ["--floorplan", str(plan), "--out-dir", str(tmp_path / "s"), "--scene-name", "s"]
    args += ["--world-out", str(tmp_path / "w.yaml"), "--floor", "outline"]
    err = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
        assert fw.main(args) == 2
    lines = err.getvalue().strip().splitlines()
    assert len(lines) == 1 and "line 5 reaches" in lines[0]


def test_a_fin_is_named_past_a_line_in_line_too_short_to_build():
    # line 5 is 2 cm, builds no box, and lies on the centreline of line 6, the fin
    plan = [*BOX, line(5, (6, 3), (6.02, 3)), line(6, (6.02, 3), (9.5, 3))]
    assert len(wall_boxes(plan, [], 2.5, 2.0, thickness=0.1)) == 5
    assert refusal(plan).startswith("line 6 reaches")


def test_a_fin_is_named_past_a_line_too_short_to_build_drawn_before_it_along_it():
    # line 5 is 2 cm, builds no box, and lies on the fin's centreline at its far end
    plan = [*BOX, line(5, (9.48, 3), (9.5, 3)), line(6, (6, 3), (9.5, 3))]
    assert len(wall_boxes(plan, [], 2.5, 2.0, thickness=0.1)) == 5
    assert refusal(plan).startswith("line 6 reaches")


@pytest.mark.parametrize(
    "column",
    [
        {"id": 1, "x_m": 3, "y_m": 3, "diameter_m": 0.05},
        {"id": 1, "x_m": 3.01, "y_m": 2.99, "width_m": 0.02, "depth_m": 0.02},
    ],
)
def test_a_column_too_thin_to_hold_a_cell_centre_is_floored_inside_a_room(column):
    # its footprint covers no centre of the 5 cm trace: it is judged by the cell it stands in
    assert covers(floor_of(BOX, [column]), 3, 3)


def test_a_column_too_thin_to_hold_a_cell_centre_standing_apart_is_refused():
    alone = {"id": 4, "x_m": 9, "y_m": 3, "diameter_m": 0.05}
    assert refusal(BOX, [alone]).startswith("column 4 touches no room")


def test_a_column_in_a_closet_too_small_to_be_a_room_is_floored():
    # a 0.8 m closet in the room's corner: floored with the rest, its column on it
    closet = [line(5, (0, 0.9), (0.9, 0.9), 0.1), line(6, (0.9, 0.9), (0.9, 0), 0.1)]
    column = {"id": 1, "x_m": 0.45, "y_m": 0.45, "width_m": 0.2, "depth_m": 0.2}
    rects = floor_of([*BOX, *closet], [column])
    assert covers(rects, 0.45, 0.45) and covers(rects, 0.3, 0.3)


@pytest.mark.parametrize("off", [0.04, 0.045, 0.05])
def test_a_column_touching_a_turned_corner_only_at_a_point_is_refused(off):
    # off the north-east corner of the box turned 17 degrees, its trace meets the walls' corner to
    # corner: a patch of its own, which the reach must not walk to across that point
    c, s = math.cos(math.radians(17)), math.sin(math.radians(17))
    d = 6.1 + off + 0.05
    column = {"id": 1, "x_m": c * d - s * d, "y_m": s * d + c * d, "width_m": 0.1, "depth_m": 0.1}
    column["yaw_deg"] = 17
    assert refusal(corpus.rotated(BOX, 17), [column]).startswith("column 1 touches no room")
