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
