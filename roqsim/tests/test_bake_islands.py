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
