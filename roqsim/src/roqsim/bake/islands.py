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
#: The largest light map a layout may grow to for its islands; past it the bake fails, naming it.
LAYOUT_CAP = 8192
#: The least fraction of the asked texels per metre a layout must reach: under it, it lays out again
#: on a larger map, and at LAYOUT_CAP the bake fails, naming the entity.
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
    """The texels per metre the layout gives the *seen* triangles of real area, taken together."""
    uv_area = uv_areas(uv)
    sel = seen & (area > 0)
    total = float(area[sel].sum())
    return float(np.sqrt(uv_area[sel].sum() / total) * size) if total > 0 else float("inf")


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


def shares_texels(uv: np.ndarray, size: int, faces: np.ndarray) -> np.ndarray:
    """Per face of *faces*, whether a texel centre of a ``size x size`` map lies inside it and
    inside another triangle of *uv* too: Cycles bakes a texel at its centre, so two faces holding
    one centre are baked into one texel. A touch along an edge, or an overlap narrower than a
    texel, holds no centre twice and bakes as it should."""
    uv = np.asarray(uv, dtype=np.float64)
    lo, hi = uv.min(1), uv.max(1)
    out = np.zeros(len(faces), bool)

    def side(p, a, b):
        return (p[:, None, 0] - b[None, :, 0]) * (a[None, :, 1] - b[None, :, 1]) - (
            a[None, :, 0] - b[None, :, 0]
        ) * (p[:, None, 1] - b[None, :, 1])

    for k, f in enumerate(np.asarray(faces, dtype=np.int64)):
        x0, y0 = np.floor(lo[f] * size - 0.5).astype(int)
        x1, y1 = np.ceil(hi[f] * size - 0.5).astype(int)
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        pts = (np.stack([xs.ravel(), ys.ravel()], 1) + 0.5) / size
        own = uv[f][None]
        d = [side(pts, own[:, i], own[:, (i + 1) % 3])[:, 0] for i in range(3)]
        mine = pts[
            ((d[0] >= 0) & (d[1] >= 0) & (d[2] >= 0)) | ((d[0] <= 0) & (d[1] <= 0) & (d[2] <= 0))
        ]
        if not len(mine):
            continue
        near = np.flatnonzero(
            (hi[:, 0] >= lo[f, 0])
            & (lo[:, 0] <= hi[f, 0])
            & (hi[:, 1] >= lo[f, 1])
            & (lo[:, 1] <= hi[f, 1])
        )
        near = near[near != f]
        if not len(near):
            continue
        t = uv[near]
        e = [side(mine, t[:, i], t[:, (i + 1) % 3]) for i in range(3)]
        inside = ((e[0] > 0) & (e[1] > 0) & (e[2] > 0)) | ((e[0] < 0) & (e[1] < 0) & (e[2] < 0))
        out[k] = bool(inside.any())
    return out


def fill_buried(maps: list[np.ndarray], buried: np.ndarray, rounds: int) -> int:
    """Give each buried texel of *maps* (``(h, w, c)`` arrays, changed in place) the mean of its valid
    neighbours, ring by ring from the valid texels inward, *rounds* rings at most; returns how many
    were filled. A texel is buried where its sample point lies under a surface: its value is the
    darkness there, which none of the surface it stands for shows. One out of reach of every valid
    texel keeps its value: it lies under a covering too large to be seen past."""
    valid = ~np.asarray(buried, bool)
    h, w = valid.shape
    filled = 0
    for _ in range(rounds):
        todo = ~valid
        if not todo.any():
            break
        count = np.zeros((h, w))
        sums = [np.zeros(m.shape, np.float64) for m in maps]
        pad = np.pad(valid, 1)
        padded = [np.pad(m, ((1, 1), (1, 1), (0, 0))) for m in maps]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == dx == 0:
                    continue
                n = pad[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
                count += n
                for s, p in zip(sums, padded, strict=True):
                    s += p[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w] * n[..., None]
        ring = todo & (count > 0)
        if not ring.any():
            break
        for m, s in zip(maps, sums, strict=True):
            m[ring] = (s[ring] / count[ring][:, None]).astype(m.dtype)
        valid |= ring
        filled += int(ring.sum())
    return filled
