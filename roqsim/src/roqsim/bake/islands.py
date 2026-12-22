# Copyright (C) 2026 Frederik Pasch
#
# SPDX-License-Identifier: Apache-2.0

"""The lightmap layout's arithmetic on UV islands: numpy alone.

The bake's Blender side (:mod:`roqsim.bake.blender_bake`) loads this file by its path, as Blender's
Python cannot import roqsim; the tests import it as a module. Each step is one pass over the
triangles, whatever the number of islands: a part modelled as finely as a connector has tens of
thousands of them.
"""

from __future__ import annotations

import numpy as np

#: The room a packed layout takes over its islands' area (the export sizes a light map with it).
PACKING_LOSS = 1.4
#: The least fraction of the asked texels per metre a layout aims for: under it, it lays out again
#: on a larger map, up to its class's cap (``prop_cap``, else ``map_cap``), where it keeps what it
#: reaches and the bake says so.
MIN_REACHED = 0.75


def uv_islands(vid: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Per triangle, its island: triangles joined where they share a vertex at one UV.

    *vid* is ``(n, 3)`` vertex indices, *uv* ``(n, 3, 2)``; the labels count from 0."""
    key, parent = {}, list(range(len(vid)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    q = np.round(uv * 2**20).astype(np.int64)
    for t in range(len(vid)):
        for k in range(3):
            kk = (int(vid[t, k]), int(q[t, k, 0]), int(q[t, k, 1]))
            o = key.setdefault(kk, t)
            if o != t:
                ra, rb = find(o), find(t)
                if ra != rb:
                    parent[ra] = rb
    roots = np.array([find(t) for t in range(len(vid))])
    _, lab = np.unique(roots, return_inverse=True)
    return lab.ravel()


def small_islands(
    lab: np.ndarray,
    uv: np.ndarray,
    size: int,
    skip: np.ndarray,
    min_island: float,
    min_width: float,
) -> dict[int, float]:
    """The islands to scale up, with the factor each needs: under *min_island* texels across or
    *min_width* wide (its area over its span), times 1.5. An island whose every triangle is in *skip*
    is left as it is."""
    if not len(lab):
        return {}
    area = (
        np.abs(
            (uv[:, 1, 0] - uv[:, 0, 0]) * (uv[:, 2, 1] - uv[:, 0, 1])
            - (uv[:, 2, 0] - uv[:, 0, 0]) * (uv[:, 1, 1] - uv[:, 0, 1])
        )
        / 2
        * size
        * size
    )
    order = np.argsort(lab, kind="stable")
    sorted_lab = lab[order]
    starts = np.flatnonzero(np.r_[True, sorted_lab[1:] != sorted_lab[:-1]])
    lo = np.minimum.reduceat(uv[order].min(1), starts, axis=0)
    hi = np.maximum.reduceat(uv[order].max(1), starts, axis=0)
    span = np.maximum((hi - lo).max(1) * size, 1e-3)
    width = np.add.reduceat(area[order], starts) / span
    all_skipped = np.logical_and.reduceat(skip[order], starts)
    need = np.maximum(min_island / span, min_width / np.maximum(width, 1e-3))
    take = ~all_skipped & (need > 1.0)
    return {
        int(i): float(f) * 1.5 for i, f in zip(sorted_lab[starts][take], need[take], strict=True)
    }


def grow(lab: np.ndarray, uv: np.ndarray, factors: dict[int, float]) -> np.ndarray:
    """*uv* with each island of *factors* scaled by its factor about the mean of its corners."""
    if not factors:
        return uv
    n = int(lab.max()) + 1
    corners = np.repeat(lab, 3)
    flat = uv.reshape(-1, 2)
    count = np.bincount(corners, minlength=n)
    centre = (
        np.stack([np.bincount(corners, weights=flat[:, k], minlength=n) for k in (0, 1)], 1)
        / np.maximum(count, 1)[:, None]
    )
    factor = np.ones(n)
    factor[list(factors)] = list(factors.values())
    c = centre[lab][:, None, :]
    return c + (uv - c) * factor[lab][:, None, None]


def needed_side(
    lab: np.ndarray,
    area: np.ndarray,
    texels_per_m: float,
    min_side: float,
    margin: float,
    packing_loss: float,
) -> float:
    """The side, in texels, of the square the islands fill at *texels_per_m*: per island its area's
    side with room for packing, at least *min_side*, and *margin* around it. *area* is per triangle,
    in square metres, as the layout shows it (an unseen face shrunk counts shrunk)."""
    if not len(lab):
        return 0.0
    island_area = np.bincount(lab, weights=area)
    side = np.maximum(np.sqrt(island_area * packing_loss) * texels_per_m, min_side) + margin
    return float(np.sqrt(np.sum(side**2)))


def reached_density(uv: np.ndarray, area: np.ndarray, size: int, seen: np.ndarray) -> float:
    """The texels per metre the layout gives the *seen* triangles of real area: each triangle's
    own, averaged over their area, so a small island scaled up to its least size does not lift the
    large faces' figure; ``inf`` where there are none."""
    uv_area = uv_areas(uv)
    sel = seen & (area > 0)
    total = float(area[sel].sum())
    if total <= 0:
        return float("inf")
    own = np.sqrt(uv_area[sel] / area[sel]) * size
    return float((own * area[sel]).sum() / total)


#: How far a detached face or group is moved in UV before packing places it: far past the limit at
#: which Blender and :func:`uv_islands` join two corners into one island, small enough to keep a
#: single-precision UV's digits.
DETACH_STEP = 1e-3


def detach(uv: np.ndarray, faces: np.ndarray, each: bool) -> np.ndarray:
    """*uv* with *faces* detached from the faces they share corners with, so packing places them
    apart: moved together by one step (``each`` false: they stay one group among themselves), or
    each by a step of its own (``each`` true: every face its own island). Shapes are unchanged."""
    out = np.array(uv, dtype=np.float64, copy=True)
    faces = np.asarray(faces, dtype=np.int64)
    if not len(faces):
        return out
    if each:
        k = np.arange(1, len(faces) + 1)
        shift = np.stack([k % 1000, k // 1000], 1) * DETACH_STEP
    else:
        shift = np.full((len(faces), 2), DETACH_STEP)
    out[faces] += shift[:, None, :]
    return out


def uv_areas(uv: np.ndarray) -> np.ndarray:
    """Per triangle, its area in UV (the unit square)."""
    return (
        np.abs(
            (uv[:, 1, 0] - uv[:, 0, 0]) * (uv[:, 2, 1] - uv[:, 0, 1])
            - (uv[:, 2, 0] - uv[:, 0, 0]) * (uv[:, 1, 1] - uv[:, 0, 1])
        )
        / 2
    )


#: The most texel centres :func:`shares_texels` tries at once, each against its own triangle and the
#: face: a block's memory, tens of MB, whatever the faces' sizes.
SHARE_BLOCK = 1 << 18


def shares_texels(uv: np.ndarray, size: int, faces: np.ndarray) -> np.ndarray:
    """Per face of *faces*, whether a texel centre of a ``size x size`` map lies inside it and
    inside another triangle of *uv* too: Cycles bakes a texel at its centre, so two faces holding
    one centre are baked into one texel. A touch along an edge, or an overlap narrower than a
    texel, holds no centre twice and bakes as it should."""
    uv = np.asarray(uv, dtype=np.float64)
    lo, hi = uv.min(1), uv.max(1)
    out = np.zeros(len(faces), bool)

    zero = uv_areas(uv) <= 0.0  # a face of no area in the map holds no centre
    for k, f in enumerate(np.asarray(faces, dtype=np.int64)):
        if zero[f]:
            continue
        near = np.flatnonzero(
            (hi[:, 0] >= lo[f, 0])
            & (lo[:, 0] <= hi[f, 0])
            & (hi[:, 1] >= lo[f, 1])
            & (lo[:, 1] <= hi[f, 1])
            & ~zero
        )
        near = near[near != f]
        if not len(near):
            continue
        # A centre two faces hold lies where their boxes overlap: only those centres are tried,
        # per near triangle, a few for a small one whatever the face's size.
        g0 = np.floor(np.maximum(lo[near], lo[f]) * size - 0.5).astype(np.int64)
        g1 = np.ceil(np.minimum(hi[near], hi[f]) * size - 0.5).astype(np.int64)
        span = np.maximum(g1 - g0 + 1, 0)
        out[k] = _holds_twice(uv, size, f, near, g0, span)
    return out


def _holds_twice(uv, size, f, near, g0, span) -> bool:
    """Whether a texel centre in the grid ``g0 + [0, span)`` of a triangle of *near* lies inside
    that triangle and inside face *f*; centres taken at most :data:`SHARE_BLOCK` at a time."""
    own = uv[f]
    count = span[:, 0] * span[:, 1]
    cum = np.cumsum(count)
    total = int(cum[-1]) if len(cum) else 0
    for a in range(0, total, SHARE_BLOCK):
        c = np.arange(a, min(a + SHARE_BLOCK, total), dtype=np.int64)
        t = np.searchsorted(cum, c, "right")  # the near triangle each centre is of
        local = c - (cum[t] - count[t])
        ix = g0[t, 0] + local % np.maximum(span[t, 0], 1)
        iy = g0[t, 1] + local // np.maximum(span[t, 0], 1)
        p = (np.stack([ix, iy], 1) + 0.5) / size
        mine = _inside(p, own[None], strict=False)  # the face, broadcast over the centres
        tri = uv[near[t]]
        if (mine & _inside(p, tri, strict=True)).any():
            return True
    return False


def _inside(p, tri, strict: bool) -> np.ndarray:
    """Per point of *p*, whether it lies inside its triangle of *tri*; on an edge counts only when
    not *strict*."""
    d = [
        (p[:, 0] - tri[:, (i + 1) % 3, 0]) * (tri[:, i, 1] - tri[:, (i + 1) % 3, 1])
        - (tri[:, i, 0] - tri[:, (i + 1) % 3, 0]) * (p[:, 1] - tri[:, (i + 1) % 3, 1])
        for i in range(3)
    ]
    if strict:
        return ((d[0] > 0) & (d[1] > 0) & (d[2] > 0)) | ((d[0] < 0) & (d[1] < 0) & (d[2] < 0))
    return ((d[0] >= 0) & (d[1] >= 0) & (d[2] >= 0)) | ((d[0] <= 0) & (d[1] <= 0) & (d[2] <= 0))
