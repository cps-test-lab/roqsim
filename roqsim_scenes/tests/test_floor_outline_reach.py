"""How far a wall reaches from the rooms the walls enclose, measured inside the floor on the outline
floor's trace (``wall_reach``): what the outline rule's fin limit is judged on.

Every case is the corpus's (``_floor_outline_corpus``): a fin, a hairpin, a spike, a fold and a
trapped cell are all wall mass with a length, and no corner, joint or fold is let off."""

from __future__ import annotations

import math

import _floor_outline_corpus as corpus
import numpy as np
import pytest

from roqsim.floorplan_geometry import wall_boxes
from roqsim_scenes.cli import floorplan_to_world as fw

line, BOX = corpus.line, corpus.BOX
L = corpus.FIN_LIMIT_M


def reaches(lines):
    """Each line's farthest reach, in plan order."""
    bbox = fw.bbox_of(lines, wall_thickness=0.1)
    whole = wall_boxes(lines, [], 2.5, 2.0, thickness=0.1)
    feet, walls, outside, origin = fw.outline_trace(whole, [], bbox)
    reach = fw.wall_reach(walls, outside, fw.rooms(walls, outside))
    return [fw.foot_reach(reach, foot, origin) for foot in feet]


def test_the_walls_of_a_room_reach_across_their_own_thickness():
    # 0.2 m walls traced 0.3 m wide: the outer corner lies about 0.39 m across from the room
    assert reaches(BOX) == pytest.approx([0.39] * 4, abs=0.03)


@pytest.mark.parametrize("degrees", corpus.ROTATIONS)
def test_a_fin_reaches_its_length_past_the_room_at_any_angle(degrees):
    # 2 m past the east wall's outer face (x = 6.1), from the room's face at x = 5.9
    fin = corpus.rotated([*BOX, line(5, (6, 3), (8, 3))], degrees, about=(0.013, 0.031))
    assert reaches(fin)[4] == pytest.approx(2.2, abs=0.08)


def test_a_wall_run_on_1_2_m_past_a_corner_reaches_about_one_and_a_half_metres():
    assert max(reaches(corpus.RUN_ON["run_on_1.2m"])) == pytest.approx(1.46, abs=0.08)


THETAS = (10, 12, 15, 20, 30, 45, 60, 90, 120)
THICKNESSES = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)


@pytest.mark.parametrize("theta", THETAS)
def test_a_corner_reaches_no_further_than_its_wedge(theta):
    # every corner of the triangle is checked against the bound of its sharpest one
    sharpest = min(theta, (180 - theta) / 2)
    for t in THICKNESSES:
        for short in (False, True):
            for degrees in (0, 22.5, 45):
                plan = corpus.rotated(corpus.acute(theta, t, short), degrees, about=(0.013, 0.031))
                assert max(reaches(plan)) <= corpus.wedge_bound(sharpest, t), (t, short, degrees)


def test_the_wedge_bound_is_close_where_it_matters():
    # not a bound too loose to mean anything: a sharp corner of a thick wall nearly meets it
    turned = [corpus.rotated(corpus.acute(10, 0.3), d, about=(0.013, 0.031)) for d in (0, 22.5, 45)]
    assert max(max(reaches(plan)) for plan in turned) > corpus.wedge_bound(10, 0.3) - 0.45


def test_a_hairpin_of_short_lines_reaches_round_its_bend():
    # out 2 m, across 0.3 m, back 1.6 m: no line as long as the limit, the far end over 3.5 m away
    hairpin = [*BOX, line(5, (6, 3), (8, 3), 0.1)]
    hairpin += [line(6, (8, 3), (8, 3.3), 0.1), line(7, (8, 3.3), (6.4, 3.3), 0.1)]
    assert all(
        math.dist((ln["x0_m"], ln["y0_m"]), (ln["x1_m"], ln["y1_m"])) < L for ln in hairpin[4:]
    )
    assert reaches(hairpin)[6] > 3.5


def test_a_narrow_spike_of_short_lines_reaches_its_tip():
    spike = [*BOX, line(5, (6, 2.75), (8.55, 3), 0.1), line(6, (6, 3.25), (8.55, 3), 0.1)]
    assert all(
        math.dist((ln["x0_m"], ln["y0_m"]), (ln["x1_m"], ln["y1_m"])) < L for ln in spike[4:]
    )
    assert min(reaches(spike)[4:]) > L + 0.1


def test_a_fin_folded_back_onto_itself_reaches_its_whole_run():
    # out 2 m, back 1 m along itself, out again 2.4 m: 3.4 m from the wall, no line over 2.4 m
    folded = [*BOX, line(5, (6, 3), (8, 3), 0.1), line(6, (8, 3), (7, 3.05), 0.1)]
    folded.append(line(7, (7, 3.05), (9.4, 3), 0.1))
    assert reaches(folded)[6] > L + 0.5


def test_a_cell_trapped_beside_a_fin_is_no_room():
    # a 2.6 m fin closed into a cell of about 0.6 m² beside it: the cell measures nothing from
    trapped = [*BOX, line(5, (6, 2.6), (8.6, 2.6), 0.1)]
    trapped += [line(6, (8.6, 2.6), (8.6, 2.9), 0.1), line(7, (8.6, 2.9), (6, 2.9), 0.1)]
    bbox = fw.bbox_of(trapped, wall_thickness=0.1)
    _, walls, outside, _ = fw.outline_trace(
        wall_boxes(trapped, [], 2.5, 2.0, thickness=0.1), [], bbox
    )
    enclosed = ~outside & ~walls
    assert fw.rooms(walls, outside).sum() < enclosed.sum()  # the cell is enclosed, and no room
    assert min(reaches(trapped)[4:]) > L


def test_a_thick_fin_is_measured_to_its_far_corners():
    # a 1 m thick fin 2.45 m past the outer face: its far corners are as far as a thin fin's end
    thick = reaches([*BOX, line(5, (6, 3), (8.55, 3), 1.0)])[4]
    assert thick > L and thick >= reaches([*BOX, line(5, (6, 3), (8.55, 3), 0.1)])[4] - 0.05


def test_a_wall_lining_an_outer_wall_lies_across_it_from_the_room():
    assert max(reaches(corpus.CLOSED_PLANS["lining_outside_an_outer_wall"])) < 0.6


def test_walls_enclosing_no_room_reach_none():
    kiosk = corpus.shifted(
        corpus.poly([(0, 0), (0.8, 0), (0.8, 0.8), (0, 0.8)], 0.1), 9, first_id=5
    )
    assert reaches([*BOX, *kiosk])[4:] == [math.inf] * 4


def test_a_room_is_an_enclosed_area_of_at_least_a_square_metre():
    # 0.8 m and 1.2 m clear inside the trace: 0.64 m² is no room, 1.44 m² is one
    for inside, is_room in ((0.8, False), (1.2, True)):
        side = inside + 0.2  # 0.1 m walls, grown 5 cm each side: 0.1 m into the room
        plan = corpus.poly([(0, 0), (side, 0), (side, side), (0, side)], 0.1)
        bbox = fw.bbox_of(plan, wall_thickness=0.1)
        _, walls, outside, _ = fw.outline_trace(
            wall_boxes(plan, [], 2.5, 2.0, thickness=0.1), [], bbox
        )
        assert bool(fw.rooms(walls, outside).any()) is is_room


def test_the_reach_is_zero_in_a_room_and_unbounded_outside():
    bbox = fw.bbox_of(BOX, wall_thickness=0.1)
    _, walls, outside, _ = fw.outline_trace(wall_boxes(BOX, [], 2.5, 2.0, thickness=0.1), [], bbox)
    room = fw.rooms(walls, outside)
    reach = fw.wall_reach(walls, outside, room)
    assert (reach[room] == 0).all() and np.isinf(reach[outside]).all()
    assert np.isfinite(reach[walls]).all()
