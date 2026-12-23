# Copyright (C) 2026 Frederik Pasch
#
# SPDX-License-Identifier: Apache-2.0
"""The layout's island arithmetic (roqsim.bake.islands) gives what an island-by-island loop gives."""

from __future__ import annotations

import numpy as np
import pytest

from roqsim.bake import islands


def _small_one_by_one(lab, uv, size, skip, min_island, min_width):
    area = (
        np.abs(
            (uv[:, 1, 0] - uv[:, 0, 0]) * (uv[:, 2, 1] - uv[:, 0, 1])
            - (uv[:, 2, 0] - uv[:, 0, 0]) * (uv[:, 1, 1] - uv[:, 0, 1])
        )
        / 2
        * size
        * size
    )
    out = {}
    for isl in np.unique(lab):
        t = lab == isl
        if skip[t].all():
            continue
        p = uv[t].reshape(-1, 2)
        span = max(float((p.max(0) - p.min(0)).max()) * size, 1e-3)
        width = float(area[t].sum()) / span
        need = max(min_island / span, min_width / max(width, 1e-3))
        if need > 1.0:
            out[int(isl)] = need * 1.5
    return out


def _grow_one_by_one(lab, uv, factors):
    a = uv.copy()
    for isl, factor in factors.items():
        t = lab == isl
        c = a[t].reshape(-1, 2).mean(0)
        a[t] = c + (a[t] - c) * factor
    return a


@pytest.fixture
def layout():
    rng = np.random.default_rng(3)
    n, k = 4000, 300
    lab = rng.integers(0, k, n)
    centre = rng.random((k, 2))
    scale = 10.0 ** rng.uniform(-4, -1, k)
    uv = centre[lab][:, None, :] + rng.normal(size=(n, 3, 2)) * scale[lab][:, None, None]
    skip = rng.random(n) < 0.3
    skip[lab == 7] = True  # one island skipped whole
    return lab, uv, skip


def test_small_islands_are_those_a_loop_finds(layout):
    lab, uv, skip = layout
    got = islands.small_islands(lab, uv, 1024, skip, 6.0, 3.0)
    want = _small_one_by_one(lab, uv, 1024, skip, 6.0, 3.0)
    assert got.keys() == want.keys() and 7 not in got
    assert [got[i] for i in want] == pytest.approx(list(want.values()), rel=1e-9)


def test_islands_grow_about_their_centres_as_a_loop_grows_them(layout):
    lab, uv, _ = layout
    factors = {1: 2.0, 5: 1.5, 299: 8.0}
    assert np.allclose(islands.grow(lab, uv, factors), _grow_one_by_one(lab, uv, factors))
    assert islands.grow(lab, uv, {}) is uv


def test_triangles_sharing_a_vertex_at_one_uv_are_one_island():
    vid = np.array([[0, 1, 2], [1, 2, 3], [4, 5, 6]])
    uv = np.array(
        [[[0, 0], [1, 0], [0, 1]], [[1, 0], [0, 1], [1, 1]], [[5, 5], [6, 5], [5, 6]]], float
    )
    lab = islands.uv_islands(vid, uv)
    assert lab[0] == lab[1] != lab[2]


def test_the_side_counts_each_islands_least_size_and_margin():
    lab = np.array([0, 0, 1])
    area = np.array([0.5, 0.5, 1e-6])  # one island of 1 m^2, one tiny
    side = islands.needed_side(lab, area, 100.0, 9.0, 4.0, 1.0)
    assert side == pytest.approx(np.sqrt((100 + 4) ** 2 + (9 + 4) ** 2))


def test_the_density_reached_is_over_the_seen_triangles():
    uv = np.array([[[0, 0], [0.5, 0], [0, 0.5]], [[0, 0], [0.01, 0], [0, 0.01]]], float)
    area = np.array([0.125, 0.125])  # both 0.5 m legs
    seen = np.array([True, False])
    assert islands.reached_density(uv, area, 100, seen) == pytest.approx(100.0)


def test_detached_faces_move_apart_and_keep_their_shape():
    uv = np.array(
        [[[0, 0], [1, 0], [0, 1]], [[1, 0], [1, 1], [0, 1]], [[2, 2], [3, 2], [2, 3]]], float
    )
    together = islands.detach(uv, np.array([0, 1]), each=False)
    assert np.allclose(together[0] - uv[0], together[1] - uv[1])  # still one group
    assert not np.allclose(together[0], uv[0]) and np.array_equal(together[2], uv[2])
    apart = islands.detach(uv, np.array([0, 1]), each=True)
    shift0, shift1 = (apart - uv)[0, 0], (apart - uv)[1, 0]
    assert not np.allclose(shift0, shift1)  # each its own island
    assert np.allclose(apart[0] - apart[0, 0], uv[0] - uv[0, 0])  # shape unchanged
    assert np.abs(shift0).min() >= 0 and np.abs(shift0).max() >= islands.DETACH_STEP


def test_uv_areas_are_the_triangles_areas():
    uv = np.array([[[0, 0], [0.5, 0], [0, 0.5]], [[0, 0], [0, 1], [1, 0]]], float)
    assert islands.uv_areas(uv) == pytest.approx([0.125, 0.5])


def test_a_texel_centre_in_two_faces_is_shared_an_edge_touch_is_not():
    a = [[0.1, 0.1], [0.6, 0.1], [0.1, 0.6]]
    on_top = [[0.12, 0.12], [0.5, 0.12], [0.12, 0.5]]  # inside a: holds its centres too
    beside = [[0.6, 0.1], [0.6, 0.6], [0.1, 0.6]]  # shares a's long edge only
    sliver = [[0.6, 0.1], [0.1, 0.6], [0.3500005, 0.3500005]]  # 1e-6 over a's edge, no centre
    uv = np.array([a, on_top], float)
    assert islands.shares_texels(uv, 16, np.array([0, 1])).tolist() == [True, True]
    uv = np.array([a, beside, sliver], float)
    assert islands.shares_texels(uv, 16, np.array([0, 1, 2])).tolist() == [False, False, False]


def test_buried_texels_take_their_valid_neighbours_light_ring_by_ring():
    light = np.full((7, 7, 1), 2.0)
    light[2:5, 2:5] = 0.0  # under a print: dark
    buried = np.zeros((7, 7), bool)
    buried[2:5, 2:5] = True
    assert islands.fill_buried([light], buried, rounds=4) == 9
    assert np.allclose(light, 2.0)


def test_a_texel_out_of_reach_keeps_its_value():
    light = np.full((9, 9, 1), 1.0)
    light[1:8, 1:8] = 0.0
    buried = light[..., 0] == 0.0
    assert islands.fill_buried([light], buried, rounds=1) == 24  # the outer ring of the 7 x 7
    assert light[4, 4, 0] == 0.0


def test_only_buried_texels_change():
    light = np.arange(25, dtype=float).reshape(5, 5, 1)
    light[2, 2] = 100.0  # its baked darkness, here a value of its own
    before = light.copy()
    buried = np.zeros((5, 5), bool)
    buried[2, 2] = True
    islands.fill_buried([light], buried, rounds=3)
    changed = ~np.isclose(light, before)[..., 0]
    assert changed.sum() == 1 and changed[2, 2]
    assert light[2, 2, 0] == pytest.approx(12.0)  # the mean of its eight neighbours


def _normal_map(size, written, n=(0.0, 0.0, 1.0)):
    """The bake's normal pass: *n* encoded where *written*, zero elsewhere."""
    out = np.zeros((size, size, 3))
    out[written] = 0.5 + 0.5 * np.asarray(n)
    return out


_UP = np.array([[0.0, 0.0, 1.0]] * 3)


def test_a_face_on_no_texel_of_its_own_borrows_a_texel_centre_of_its_neighbour():
    # two faces sharing an edge: the first stands on its texels, the second is a sliver on nothing
    pos = (
        np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 0], [0, 1, 0]]], float)
        * 1e-3
    )
    uv = np.array(
        [[[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]], [[0.9, 0.9], [0.9001, 0.9], [0.9, 0.9001]]]
    )
    written = np.zeros((8, 8), bool)
    written[0:4, 0:4] = True  # rows bottom first: v below 0.5, u below 0.5
    out, lent_by = islands.borrow_texels(
        uv, pos, np.zeros(2, int), _normal_map(8, written), _UP[:2]
    )
    assert lent_by.tolist() == [-1, 0]
    assert np.allclose(out[0], uv[0])  # the lender keeps its own
    assert np.allclose(out[1], out[1][0])  # every corner on one point
    target = out[1][0] * 8
    assert np.allclose(target % 1, 0.5) and written[int(target[1]), int(target[0])]


def test_a_face_on_another_surfaces_texel_borrows():
    """The texel under it is written, with a normal not its own: another island's margin."""
    pos = (
        np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 0], [0, 1, 0]]], float)
        * 1e-3
    )
    uv = np.array(
        [[[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]], [[0.9, 0.9], [0.9001, 0.9], [0.9, 0.9001]]]
    )
    written = np.zeros((8, 8), bool)
    written[0:4, 0:4] = True
    normal_map = _normal_map(8, written)
    normal_map[7, 7] = 0.5 + 0.5 * np.array([0.0, -1.0, 0.0])  # a wall's margin under the sliver
    _, lent_by = islands.borrow_texels(uv, pos, np.zeros(2, int), normal_map, _UP[:2])
    assert lent_by.tolist() == [-1, 0]


def test_a_face_of_another_part_does_not_lend():
    pos = (
        np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 0], [0, 1, 0]]], float)
        * 1e-3
    )
    uv = np.array(
        [[[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]], [[0.9, 0.9], [0.9001, 0.9], [0.9, 0.9001]]]
    )
    written = np.zeros((8, 8), bool)
    written[0:4, 0:4] = True
    out, lent_by = islands.borrow_texels(
        uv, pos, np.array([0, 1]), _normal_map(8, written), _UP[:2]
    )
    assert (lent_by == -1).all() and np.allclose(out, uv)


def test_a_face_borrows_from_one_neighbour_only():
    """Its corners from two lenders in islands apart would span the map between them, and drawing it
    there would paint its colour over every face it crossed."""
    pos = (
        np.array(
            [
                [[0, 0, 0], [1, 0, 0], [0, 1, 0]],  # lender A
                [[1, 0, 0], [2, 0, 0], [1, 1, 0]],  # lender B, sharing a corner of the sliver too
                [[1, 0, 0], [1, 1, 0], [0, 1, 0]],  # the sliver: corners of A and of B
            ],
            float,
        )
        * 1e-3
    )
    uv = np.array(
        [
            [[0.0, 0.0], [0.2, 0.0], [0.0, 0.2]],
            [[0.8, 0.8], [1.0, 0.8], [0.8, 1.0]],
            [[0.5, 0.5], [0.5001, 0.5], [0.5, 0.5001]],
        ]
    )
    written = np.zeros((10, 10), bool)
    written[0:2, 0:2] = True
    written[8:10, 8:10] = True
    out, lent_by = islands.borrow_texels(uv, pos, np.zeros(3, int), _normal_map(10, written), _UP)
    assert lent_by[2] in (0, 1)
    assert np.allclose(out[2], out[2][0])  # one point, a texel of that one lender
    t = (out[2][0] * 10).astype(int)
    assert written[t[1], t[0]] and (t < 2).all() == (lent_by[2] == 0)


def test_a_patch_sharing_no_corner_with_its_surface_borrows_from_the_nearest_face():
    """CAD meshes are patches: a face may share no corner with a face of its part holding light."""
    pos = (
        np.array([[[0, 0, 0], [4, 0, 0], [0, 4, 0]], [[5, 5, 0], [5.1, 5, 0], [5, 5.1, 0]]], float)
        * 1e-3
    )
    uv = np.array(
        [[[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]], [[0.9, 0.9], [0.9001, 0.9], [0.9, 0.9001]]]
    )
    written = np.zeros((8, 8), bool)
    written[0:4, 0:4] = True
    _, lent_by = islands.borrow_texels(uv, pos, np.zeros(2, int), _normal_map(8, written), _UP[:2])
    assert lent_by.tolist() == [-1, 0]


def _three(mids, size=10):
    """Faces of one part with middles at *mids* (mm): the first two stand on texels of their own,
    the last on none."""
    tri = np.array([[0, 0, 0], [0.03, 0, 0], [0, 0.03, 0]]) - [0.01, 0.01, 0]
    pos = np.array([tri + m for m in mids], float) * 1e-3
    uv = np.array(
        [
            [[0.0, 0.0], [0.2, 0.0], [0.0, 0.2]],
            [[0.8, 0.8], [1.0, 0.8], [0.8, 1.0]],
            [[0.5, 0.5], [0.5001, 0.5], [0.5, 0.5001]],
        ]
    )
    written = np.zeros((size, size), bool)
    written[0:2, 0:2] = True
    written[8:10, 8:10] = True
    return uv, pos, _normal_map(size, written)


def test_the_nearest_lender_is_taken_not_the_first_in_its_cell():
    """Both lenders lie in one 1 mm cell; the second is nearer."""
    uv, pos, nm = _three([(0.05, 0.05, 0), (0.85, 0.85, 0), (0.9, 0.9, 0)])
    _, lent_by = islands.borrow_texels(uv, pos, np.zeros(3, int), nm, _UP)
    assert lent_by.tolist() == [-1, -1, 1]


def test_no_lender_farther_than_the_reach():
    """The lenders lie in the cell next to the face's, at almost twice the reach."""
    far = 1 + 1000 * islands.BORROW_REACH[-1] * 1.9
    uv, pos, nm = _three([(1, 0, 0), (1, 0.5, 0), (far, 0, 0)])
    out, lent_by = islands.borrow_texels(uv, pos, np.zeros(3, int), nm, _UP)
    assert lent_by[2] == -1 and np.allclose(out[2], uv[2])


def test_a_face_over_half_a_large_map_is_checked_in_bounded_memory():
    """Its texel centres are taken a block at a time: all of them at once would be gigabytes."""
    import tracemalloc

    uv = np.array(
        [
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],  # half of the map
            [[0.10, 0.10], [0.11, 0.10], [0.10, 0.11]],  # a small face lying on it
        ]
    )
    tracemalloc.start()
    try:
        shared = islands.shares_texels(uv, 4096, np.array([0, 1]))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert shared.tolist() == [True, True]
    assert peak < 400e6


def test_many_faces_in_one_cell_find_their_lender_in_bounded_memory():
    """4000 lenders and 4000 borrowers in one cell are 16 M candidate pairs: taken in chunks."""
    import tracemalloc

    rng = np.random.default_rng(0)
    src = rng.random((4000, 3)) * 1e-3
    dst = rng.random((4000, 3)) * 1e-3
    part = np.zeros(4000, int)
    tracemalloc.start()
    try:
        near, d = islands._nearest_within(src, part, dst, part, 1e-3)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    brute = np.linalg.norm(dst[:, None] - src[None], axis=2)
    assert np.allclose(d, brute.min(1)) and peak < 400e6


def test_parts_too_many_for_one_key_are_taken_in_groups():
    """A cell key of part and place would not fit in an int64 for so many parts at this cell size."""
    rng = np.random.default_rng(1)
    h = 1e-6
    src = rng.random((200, 3))
    src_part = rng.integers(0, 10, 200) * 10**9  # part ids far apart, as any labels may be
    dst = src + rng.uniform(-h / 4, h / 4, src.shape)
    near, d = islands._nearest_within(src, src_part, dst, src_part, h)
    assert (src_part[near] == src_part).all() and (d <= h).all()
    assert (near == np.arange(200)).all()


def test_a_part_too_large_to_key_is_refused():
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    with pytest.raises(ValueError, match="too many to key"):
        islands._nearest_within(pts, np.zeros(2, int), pts, np.zeros(2, int), 1e-7)


def test_a_face_of_another_part_is_not_found_through_an_overflowing_key():
    """2^20 cells along each axis and part ids 16 apart: a key of part and place in one int64 wraps
    to the same value for both parts."""
    far = float(2**20 - 3)
    src = np.array([[0.2, 0.2, 0.2], [far, far, far]])
    src_part = np.array([16, 0])
    dst = np.array([[0.3, 0.3, 0.3]])
    near, d = islands._nearest_within(src, src_part, dst, np.array([0]), 1.0)
    assert near.tolist() == [-1] and np.isinf(d).all()


def test_a_large_face_among_many_small_neighbours_is_checked_quickly():
    """200 small faces lie in its box but beside it: only their own centres are tried."""
    import time

    rng = np.random.default_rng(0)
    big = np.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]])
    c = 0.55 + rng.random((200, 1, 2)) * 0.4  # above the big face's diagonal
    small = c + np.array([[0.0, 0.0], [0.002, 0.0], [0.0, 0.002]])
    uv = np.concatenate([big, small])
    t = time.perf_counter()
    shared = islands.shares_texels(uv, 4096, np.array([0]))
    assert shared.tolist() == [False] and time.perf_counter() - t < 10.0


def test_a_face_of_no_area_shares_no_texel():
    uv = np.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], [[0.3, 0.3], [0.3, 0.3], [0.3, 0.3]]])
    assert islands.shares_texels(uv, 16, np.array([0, 1])).tolist() == [False, False]


def test_a_small_island_scaled_up_does_not_lift_the_large_faces_density():
    """A 0.5 m² face at 5 texels per metre and a 0.5 cm² sliver scaled up to 1000 texels per metre:
    about 5.1 over their area, where the two taken together would say 11."""
    size = 100
    big = np.array([[0.0, 0.0], [0.05, 0.0], [0.0, 0.05]])  # (5 / 100)² x 0.5 m² of the map
    small = np.array([[0.5, 0.5], [0.6, 0.5], [0.5, 0.6]])
    uv = np.stack([big, small])
    area = np.array([0.5, 0.5e-4])
    d = islands.reached_density(uv, area, size, np.ones(2, bool))
    assert d == pytest.approx((0.5 * 5 + 0.5e-4 * 1000) / 0.50005, rel=1e-6)


def test_two_large_faces_in_one_box_are_checked_in_bounded_memory():
    """Two halves of a 2048 map sharing their diagonal: 4 M centres in their common box, taken a
    block at a time; along the edge they share, no centre lies in both."""
    import tracemalloc

    uv = np.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], [[1.0, 1.0], [0.0, 1.0], [1.0, 0.0]]])
    tracemalloc.start()
    try:
        shared = islands.shares_texels(uv, 2048, np.array([0, 1]))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert shared.tolist() == [False, False] and peak < 100e6


def test_a_lender_facing_another_way_does_not_lend():
    """The nearest standing face faces down, across a fold; the next faces up, as the borrower."""
    uv, pos, _ = _three([(0.85, 0.85, 0), (0.05, 0.05, 0), (0.9, 0.9, 0)])
    down, up = np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, 1.0])
    normal = np.stack([down, up, up])
    nm = np.zeros((10, 10, 3))
    nm[0:2, 0:2] = 0.5 + 0.5 * down  # the first face's texels, written with its normal
    nm[8:10, 8:10] = 0.5 + 0.5 * up
    _, lent_by = islands.borrow_texels(uv, pos, np.zeros(3, int), nm, normal)
    assert lent_by.tolist() == [-1, -1, 1]
    alone = islands.borrow_texels(uv[[0, 2]], pos[[0, 2]], np.zeros(2, int), nm, normal[[0, 2]])
    assert alone[1].tolist() == [-1, -1]  # with only the face across the fold, it keeps its own


def test_a_few_buried_texels_in_a_large_map_are_filled_in_bounded_memory():
    """Their memory grows with the buried texels, not with the map: a print's few dozen texels in
    a 4096 map cost no copy of it."""
    import tracemalloc

    light = np.ones((4096, 4096, 1), np.float16)
    buried = np.zeros((4096, 4096), bool)
    buried[2000:2006, 3000:3006] = True
    light[buried] = 0.0
    tracemalloc.start()
    try:
        filled = islands.fill_buried([light], buried, rounds=8)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert filled == 36 and (light[buried] == 1.0).all() and peak < 5e6


def test_a_buried_texel_takes_no_light_from_a_neighbour_facing_another_way():
    """Its right-hand column is another surface, facing down: its darkness is not this one's."""
    up, down = 0.5 + 0.5 * np.array([0.0, 0.0, 1.0]), 0.5 + 0.5 * np.array([0.0, 0.0, -1.0])
    normal = np.tile(up, (3, 3, 1))
    normal[:, 2] = down
    light = np.ones((3, 3, 1))
    light[:, 2] = 0.0
    light[1, 1] = 0.0  # the buried texel's own, its darkness under a covering
    buried = np.zeros((3, 3), bool)
    buried[1, 1] = True
    assert islands.fill_buried([light], buried, rounds=1, normal_map=normal) == 1
    assert light[1, 1, 0] == pytest.approx(1.0)
