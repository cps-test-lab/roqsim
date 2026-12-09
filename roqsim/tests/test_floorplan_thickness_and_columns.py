"""A floorplan states each wall's thickness and its columns, and the geometry builds each as stated.

A building is rarely one wall thickness: outer walls are thicker than partitions. A line's
``thickness_m`` overrides the caller's default, two walls of different thickness still close their
corner, and a column (a rectangle or round) is a part of its own that steps against the walls like
another wall would, so no two tops show in one plane.
"""

from __future__ import annotations

import math

import pytest

from roqsim.floorplan_geometry import (
    JOINT_INSET_M,
    SKETCH_VERSION,
    check_sketch,
    clear_span,
    column_footprint,
    column_pieces,
    line_thickness,
    plan_walls,
    polygon_area,
    wall_boxes,
    wall_pieces,
)


def _line(i, a, b, **extra):
    return {"id": i, "x0_m": a[0], "y0_m": a[1], "x1_m": b[0], "y1_m": b[1], **extra}


def test_the_sketch_version_is_three_and_a_version_one_sketch_still_reads():
    assert SKETCH_VERSION == 3
    assert check_sketch({"version": 1, "lines": [_line(1, (0, 0), (4, 0))]}, "plan") == 1


def test_a_line_takes_a_thickness_and_a_sketch_takes_columns():
    sketch = {
        "version": 2,
        "lines": [_line(1, (0, 0), (4, 0), thickness_m=0.38)],
        "columns": [
            {"id": 1, "x_m": 1, "y_m": 2, "width_m": 0.3, "depth_m": 0.4, "yaw_deg": 15},
            {"id": 2, "x_m": 3, "y_m": 2, "diameter_m": 0.35},
        ],
    }
    assert check_sketch(sketch, "plan") == 2


@pytest.mark.parametrize("bad", [0, -0.1, float("nan"), "0.2", True])
def test_a_thickness_that_is_not_a_positive_number_is_refused(bad):
    with pytest.raises(ValueError, match=r"lines\[0\]: thickness_m"):
        check_sketch({"lines": [_line(1, (0, 0), (4, 0), thickness_m=bad)]}, "plan")


@pytest.mark.parametrize(
    ("column", "match"),
    [
        ({"id": 1, "x_m": 0, "y_m": 0}, "neither"),
        ({"id": 1, "x_m": 0, "y_m": 0, "width_m": 0.3}, "width_m"),
        ({"id": 1, "x_m": 0, "y_m": 0, "diameter_m": 0.3, "width_m": 0.3}, "not both"),
        ({"id": 1, "x_m": 0, "y_m": 0, "diameter_m": 0.3, "yaw_deg": 10}, "not both"),
        ({"id": 1, "x_m": 0, "y_m": 0, "diameter_m": 0}, "diameter_m"),
        ({"id": 1, "x_m": 0, "y_m": 0, "width_m": 0.3, "depth_m": -1}, "depth_m"),
        ({"x_m": 0, "y_m": 0, "diameter_m": 0.3}, "'id'"),
        ({"id": 1, "y_m": 0, "diameter_m": 0.3}, "'x_m'"),
        ({"id": 1, "x_m": "a", "y_m": 0, "diameter_m": 0.3}, "x_m"),
        ({"id": 1, "x_m": 0, "y_m": 0, "diameter_m": 0.3, "height_m": 2}, "height_m"),
    ],
)
def test_a_column_is_a_rectangle_or_round_and_nothing_else(column, match):
    with pytest.raises(ValueError, match=match):
        check_sketch({"columns": [column]}, "plan")


def test_a_line_without_a_thickness_takes_the_default():
    assert line_thickness(_line(1, (0, 0), (1, 0)), 0.1) == 0.1
    assert line_thickness(_line(1, (0, 0), (1, 0), thickness_m=0.25), 0.1) == 0.25


def test_each_wall_box_is_as_thick_as_its_line():
    lines = [_line(1, (0, 0), (4, 0), thickness_m=0.38), _line(2, (0, 3), (4, 3))]
    boxes = wall_boxes(lines, [], 2.5, 2.0, thickness=0.1)
    assert sorted(round(b[4], 6) for b in boxes) == [0.1, 0.38]
    # wall_pieces keeps its four-value shape: the same boxes without their width
    assert wall_pieces(lines, [], 2.5, 2.0, thickness=0.1) == [b[:4] for b in boxes]


def test_a_corner_of_two_thicknesses_is_closed_outside():
    # An L: a 0.4 m wall along +x and a 0.2 m wall along +y, meeting at the origin.
    lines = [
        _line(1, (0, 0), (4, 0), thickness_m=0.4),
        _line(2, (0, 0), (0, 3), thickness_m=0.2),
    ]
    a, b = wall_boxes(lines, [], 2.5, 2.0, thickness=0.1)
    # each runs on past the corner by the OTHER wall's half-thickness, less the inset
    assert a[0][0] == pytest.approx(-(0.2 / 2 - JOINT_INSET_M))
    assert b[0][1] == pytest.approx(-(0.4 / 2 - JOINT_INSET_M))


def test_a_corner_at_an_angle_runs_on_by_the_other_wall_only_as_far_as_it_stays_inside():
    # walls at 60 degrees, 0.4 and 0.2 thick: the run-on keeps the end face inside the other wall
    ang = math.radians(60)
    lines = [
        _line(1, (0, 0), (4, 0), thickness_m=0.4),
        _line(2, (0, 0), (3 * math.cos(ang), 3 * math.sin(ang)), thickness_m=0.2),
    ]
    a, b = wall_boxes(lines, [], 2.5, 2.0, thickness=0.1)
    reach_a = (0.2 / 2 - 0.4 / 2 * abs(math.cos(ang)) - JOINT_INSET_M) / math.sin(ang)
    reach_b = (0.4 / 2 - 0.2 / 2 * abs(math.cos(ang)) - JOINT_INSET_M) / math.sin(ang)
    assert a[0][0] == pytest.approx(-max(0.0, reach_a))
    assert math.dist(b[0], (0, 0)) == pytest.approx(reach_b)


def test_plan_walls_carry_each_line_s_thickness():
    lines = [_line(1, (0, 0), (4, 0), thickness_m=0.38), _line(2, (0, 3), (4, 3))]
    assert [w.thickness for w in plan_walls(lines, [], thickness=0.15)] == [0.38, 0.15]


def test_a_window_fits_the_thick_wall_it_meets_at_a_corner():
    # a window running into a corner is drawn back out of the other wall as that wall is built
    lines = [_line(1, (0, 0), (4, 0)), _line(2, (0, 0), (0, 3), thickness_m=0.4)]
    t0, _ = clear_span(lines, 0, (0.0, 1.0), 0.1, depth=0.098)
    assert t0 == pytest.approx(0.2, abs=1e-6)


def test_a_rectangular_column_turns_by_its_yaw():
    foot = column_footprint(
        {"id": 1, "x_m": 1, "y_m": 2, "width_m": 0.4, "depth_m": 0.2, "yaw_deg": 90}
    )
    xs, ys = [p[0] for p in foot], [p[1] for p in foot]
    assert (max(xs) - min(xs), max(ys) - min(ys)) == (pytest.approx(0.2), pytest.approx(0.4))
    assert polygon_area(foot) == pytest.approx(0.08)


def test_a_round_column_is_a_polygon_in_its_circle():
    foot = column_footprint({"id": 1, "x_m": 0, "y_m": 0, "diameter_m": 0.4})
    assert all(math.hypot(*p) == pytest.approx(0.2) for p in foot)
    assert polygon_area(foot) == pytest.approx(math.pi * 0.04, rel=0.02)


def test_a_free_column_stands_to_the_wall_top_and_one_in_a_wall_steps_down():
    lines = [_line(1, (0, 0), (4, 0), thickness_m=0.3)]
    cols = [
        {"id": 1, "x_m": 2, "y_m": 2, "width_m": 0.3, "depth_m": 0.3},
        {"id": 2, "x_m": 1, "y_m": 0, "width_m": 0.4, "depth_m": 0.4},  # stands in the wall
    ]
    (free, in_wall) = column_pieces(cols, lines, [], 3.5, 2.0, thickness=0.1)
    assert (free[1], free[2]) == (0.0, 3.5)
    assert (in_wall[1], in_wall[2]) == (0.0, pytest.approx(3.5 - JOINT_INSET_M))
    # the wall keeps its height: a column is stepped against it, never it against the column
    assert wall_boxes(lines, [], 3.5, 2.0, thickness=0.1)[0][3] == 3.5


def test_a_column_beside_a_wall_keeps_its_height():
    lines = [_line(1, (0, 0), (4, 0), thickness_m=0.2)]  # the wall's face at y = 0.1
    (col,) = column_pieces(
        [{"id": 1, "x_m": 2, "y_m": 0.25, "width_m": 0.3, "depth_m": 0.3}],
        lines,
        [],
        3.5,
        2.0,
        thickness=0.1,
    )
    assert col[2] == 3.5


@pytest.mark.parametrize("rise", [0.0105, 0.05, 0.2])
def test_a_thin_wall_running_on_into_a_thick_one_nearly_in_line_stays_inside_it(rise):
    # the run-on that closes a corner grows without bound as two walls of different thickness come
    # into line; it stops within the two walls' thickness of the corner
    lines = [
        _line(1, (0, 0), (4, 0), thickness_m=0.1),
        _line(2, (4, 0), (6, rise), thickness_m=0.3),
    ]
    thin, thick = wall_boxes(lines, [], 2.5, 2.0, thickness=0.1)
    assert max(thin[0][0], thin[1][0]) <= 4.0 + (0.1 + 0.3) / 2 + 1e-9
    assert math.dist(thick[0], (4.0, 0.0)) <= (0.1 + 0.3) / 2 + 1e-9
    plan = plan_walls(lines, [], thickness=0.1)
    assert max(plan[0].reach) <= (0.1 + 0.3) / 2 + 1e-9


def _sides(foot):
    return [(foot[i], foot[(i + 1) % len(foot)]) for i in range(len(foot))]


def _in_one_plane(side, face):
    (p, q), (a, b) = side, face
    ux, uy = (b[0] - a[0]) / math.dist(a, b), (b[1] - a[1]) / math.dist(a, b)
    return all(abs((x - a[0]) * uy - (y - a[1]) * ux) < 1e-6 for x, y in (p, q))


@pytest.mark.parametrize(
    ("col", "moved"),
    [
        # flush with the wall's face at y = 0.1, standing out of its other face
        ({"x_m": 2, "y_m": -0.05, "width_m": 0.4, "depth_m": 0.3}, {"y1": 0.1 - JOINT_INSET_M}),
        # as deep as the wall: flush with both faces
        (
            {"x_m": 2, "y_m": 0, "width_m": 0.4, "depth_m": 0.2},
            {"y0": -0.1 + JOINT_INSET_M, "y1": 0.1 - JOINT_INSET_M},
        ),
        # flush with the wall's end face at x = 4
        ({"x_m": 3.9, "y_m": 0, "width_m": 0.2, "depth_m": 0.4}, {"x1": 4 - JOINT_INSET_M}),
    ],
    ids=["one-face", "both-faces", "end-face"],
)
def test_a_column_flush_with_a_wall_steps_its_side_back_into_itself(col, moved):
    lines = [_line(1, (0, 0), (4, 0), thickness_m=0.2)]
    col = {"id": 1, **col}
    ((foot, _, top),) = column_pieces([col], lines, [], 3.5, 2.0, thickness=0.1)
    assert top == pytest.approx(3.5 - JOINT_INSET_M)
    (wall,) = wall_boxes(lines, [], 3.5, 2.0, thickness=0.1)
    (x0, y0), (x1, y1) = wall[0], wall[1]
    faces = _sides([(x0, y0 - 0.1), (x1, y1 - 0.1), (x1, y1 + 0.1), (x0, y0 + 0.1)])
    assert not any(_in_one_plane(s, f) for s in _sides(foot) for f in faces)
    drawn = column_footprint(col)
    want = {
        "x0": min(p[0] for p in drawn),
        "x1": max(p[0] for p in drawn),
        "y0": min(p[1] for p in drawn),
        "y1": max(p[1] for p in drawn),
    } | moved
    got = {
        "x0": min(p[0] for p in foot),
        "x1": max(p[0] for p in foot),
        "y0": min(p[1] for p in foot),
        "y1": max(p[1] for p in foot),
    }
    assert got == pytest.approx(want, abs=1e-9)


def test_a_turned_column_flush_with_a_wall_keeps_its_shape():
    lines = [_line(1, (0, 0), (4, 4), thickness_m=0.2)]
    r = math.sqrt(0.5)
    # 0.3 x 0.3, turned with the wall, its one side in the wall's face 0.1 m off the line
    col = {"id": 1, "x_m": 2 - r * 0.05, "y_m": 2 + r * 0.05, "width_m": 0.3, "depth_m": 0.3}
    col["yaw_deg"] = 45
    ((foot, _, _),) = column_pieces([col], lines, [], 3.5, 2.0, thickness=0.1)
    sides = [math.dist(p, q) for p, q in _sides(foot)]
    assert sorted(sides) == pytest.approx([0.3 - JOINT_INSET_M] * 2 + [0.3] * 2, abs=1e-9)
    assert polygon_area(foot) == pytest.approx(0.3 * (0.3 - JOINT_INSET_M), abs=1e-12)


def test_a_column_beside_a_wall_keeps_its_sides():
    lines = [_line(1, (0, 0), (4, 0), thickness_m=0.2)]
    col = {"id": 1, "x_m": 2, "y_m": 0.25, "width_m": 0.3, "depth_m": 0.3}
    ((foot, _, _),) = column_pieces([col], lines, [], 3.5, 2.0, thickness=0.1)
    assert foot == column_footprint(col)


def test_a_sketch_may_state_what_its_floor_covers():
    from roqsim.floorplan_geometry import stamp_sketch

    line = _line(1, (0, 0), (4, 0))
    assert check_sketch({"version": 3, "lines": [line], "floor": "outline"}, "plan") == 3
    # version 3 added it: a reader of version 2 refuses the sketch by its version, not by the key
    assert stamp_sketch({"lines": [line], "floor": "rect"})["version"] == 3
    assert stamp_sketch({"lines": [{**line, "thickness_m": 0.2}]})["version"] == 2
    with pytest.raises(ValueError, match="floor is 'all'"):
        check_sketch({"lines": [line], "floor": "all"}, "plan")
