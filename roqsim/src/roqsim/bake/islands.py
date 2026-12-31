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

import math

import numpy as np

#: The room a packed layout takes over its islands' area (the export sizes a light map with it).
PACKING_LOSS = 1.4
#: The least fraction of the asked texels per metre a layout aims for: under it, it lays out again
#: on a larger map, up to its class's cap (``prop_cap``, else ``map_cap``), where it keeps what it
#: reaches and the bake says so.
MIN_REACHED = 0.75
#: The least fraction of what a map at its cap could hold (the asked texels per metre, or less
#: where the cap holds less of its area) it may keep: under it the bake fails, naming the density
#: to ask for and, under the largest cap, the cap to raise.
MIN_KEPT = 0.5


def density_held(kept: float) -> float:
    """The most texels per metre a map whose faces reach *kept* at its cap may be asked and pass
    :data:`MIN_KEPT`: what the islands reach does not depend on what is asked. Rounded down to a
    thousandth, so the value said holds."""
    return math.floor(kept / MIN_KEPT * 1000) / 1000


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


def _unit(encoded: np.ndarray) -> np.ndarray:
    """Normals as the bake's normal pass encodes them (``0.5 + 0.5 n``), as unit vectors."""
    n = 2.0 * np.asarray(encoded, np.float64) - 1.0
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def fill_buried(
    maps: list[np.ndarray], buried: np.ndarray, rounds: int, normal_map: np.ndarray | None = None
) -> int:
    """Give each buried texel of *maps* (``(h, w, c)`` arrays, changed in place) the mean of its valid
    neighbours, ring by ring from the valid texels inward, *rounds* rings at most; returns how many
    were filled. A texel is buried where its sample point lies under a surface: its value is the
    darkness there, which none of the surface it stands for shows. One out of reach of every valid
    texel keeps its value: it lies under a covering too large to be seen past.

    With the bake's normal pass (*normal_map*, encoded as ``0.5 + 0.5 n``), a neighbour counts only
    where it faces the texel's way (:data:`SAME_SIDE`): one of another surface, a wall's edge
    beside a floor or another island across the margin, lends no light it does not see.

    Only the buried texels and their eight neighbours are visited: the memory and the time grow with
    the buried texels, not with the map."""
    buried = np.asarray(buried, bool)
    h, w = buried.shape
    flat = np.flatnonzero(buried)  # sorted: a buried texel's place in it by searchsorted
    if not len(flat):
        return 0
    done = np.zeros(len(flat), bool)  # filled in an earlier ring
    ys, xs = np.divmod(flat, w)
    offsets = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    filled = 0
    for _ in range(rounds):
        todo = np.flatnonzero(~done)
        if not len(todo):
            break
        count = np.zeros(len(todo))
        sums = [np.zeros((len(todo), m.shape[2]), np.float64) for m in maps]
        for dy, dx in offsets:
            ny, nx = ys[todo] + dy, xs[todo] + dx
            inside = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
            ny, nx = np.where(inside, ny, 0), np.where(inside, nx, 0)
            # valid: not buried, or buried and filled in an earlier ring
            under = buried[ny, nx]
            at = np.clip(np.searchsorted(flat, ny * w + nx), 0, len(flat) - 1)
            valid = inside & (~under | done[at])
            if normal_map is not None:
                mine = _unit(normal_map[ys[todo], xs[todo]])
                theirs = _unit(normal_map[ny, nx])
                valid &= np.einsum("ij,ij->i", mine, theirs) > SAME_SIDE
            count += valid
            for acc, m in zip(sums, maps, strict=True):
                acc += m[ny, nx].astype(np.float64) * valid[:, None]
        ring = count > 0
        if not ring.any():
            break
        rows = todo[ring]
        for acc, m in zip(sums, maps, strict=True):
            m[ys[rows], xs[rows]] = (acc[ring] / count[ring][:, None]).astype(m.dtype)
        done[rows] = True
        filled += len(rows)
    return filled


#: The least cosine between two normals that face the same way: a texel's and its face's, a
#: borrowing face's and its lender's.
SAME_SIDE = 0.8
#: The cell sides, in metres, a face holding no texel of its own looks for a lender in, finest first;
#: the last is the farthest a lender may be.
BORROW_REACH = (1e-3, 2e-3, 4e-3, 8e-3, 16e-3, 32e-3)
#: Candidate pairs compared at once, however many points share a cell.
_BORROW_CHUNK = 1 << 21


#: How many cells, times parts, one int64 cell key holds.
_KEY_ROOM = 1 << 62


def lenders_searchable(points: np.ndarray) -> bool:
    """Whether the faces of a light map, by their middles *points*, can be searched for lenders:
    the cells of the finest :data:`BORROW_REACH` round them fit one int64 key. A map more than
    about 1.6 km across does not; the bake refuses it before Blender runs, naming it."""
    points = np.asarray(points, np.float64).reshape(-1, 3)
    if not len(points):
        return True
    h = BORROW_REACH[0]
    cells = np.floor(points / h).astype(np.int64)
    span = [int(v) + 3 for v in cells.max(0) - cells.min(0)]
    return span[0] * span[1] * span[2] <= _KEY_ROOM


def _nearest_within(
    src: np.ndarray,
    src_part: np.ndarray,
    dst: np.ndarray,
    dst_part: np.ndarray,
    h: float,
    src_n: np.ndarray | None = None,
    dst_n: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per point of *dst*, the nearest point of *src* of its part among the 27 cells of side *h*
    round it, and its distance (-1 and inf where there is none). A nearest found within *h* is the
    nearest of all: a nearer one would lie in those cells. With unit normals *src_n* and *dst_n*,
    only a point of *src* whose normal agrees with the *dst* point's (:data:`SAME_SIDE`) counts.

    Candidate pairs are compared at most :data:`_BORROW_CHUNK` at a time, however many share a cell.
    A cell is keyed by its part and its place in one int64; parts are taken in groups small enough
    for the key to fit, and faces spanning more cells than one key holds are refused."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    best = np.full(len(dst), -1, np.int64)
    dist = np.full(len(dst), np.inf)
    if not len(src) or not len(dst):
        return best, dist
    parts, inv = np.unique(np.concatenate([src_part, dst_part]), return_inverse=True)
    sp, dp = inv[: len(src)], inv[len(src) :]
    cell_src = np.floor(src / h).astype(np.int64)
    cell_dst = np.floor(dst / h).astype(np.int64)
    lo = np.minimum(cell_src.min(0), cell_dst.min(0)) - 1
    span = [int(v) for v in np.maximum(cell_src.max(0), cell_dst.max(0)) - lo + 2]
    room = _KEY_ROOM // (span[0] * span[1] * span[2])
    if room < 1:
        raise ValueError(
            f"the faces span {span} cells of {h} m, too many to key in one int64: a light map this "
            "large cannot be searched for lenders"
        )
    for g0 in range(0, len(parts), room):
        s_sel = np.flatnonzero((sp >= g0) & (sp < g0 + room))
        d_sel = np.flatnonzero((dp >= g0) & (dp < g0 + room))
        if not len(s_sel) or not len(d_sel):
            continue

        def key(cells, part, g0=g0):
            c = cells - lo
            return (((part - g0) * span[0] + c[:, 0]) * span[1] + c[:, 1]) * span[2] + c[:, 2]

        src_key = key(cell_src[s_sel], sp[s_sel])
        order = s_sel[np.argsort(src_key, kind="stable")]
        ordered = np.sort(src_key, kind="stable")
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    k = key(cell_dst[d_sel] + [dx, dy, dz], dp[d_sel])
                    first = np.searchsorted(ordered, k, "left")
                    count = np.searchsorted(ordered, k, "right") - first
                    _nearest_pairs(src, dst, order, d_sel, first, count, best, dist, src_n, dst_n)
    return best, dist


def _nearest_pairs(
    src, dst, order, d_sel, first, count, best, dist, src_n=None, dst_n=None
) -> None:
    """Lower *best*/*dist* of each point ``d_sel[i]`` over its ``count[i]`` candidates
    ``order[first[i]:first[i] + count[i]]``, the pairs taken :data:`_BORROW_CHUNK` at a time; with
    normals, only the candidates whose normal agrees with the point's."""
    cum = np.cumsum(count)
    total = int(cum[-1]) if len(cum) else 0
    for a in range(0, total, _BORROW_CHUNK):
        pair = np.arange(a, min(a + _BORROW_CHUNK, total), dtype=np.int64)
        i = np.searchsorted(cum, pair, "right")  # the point each pair is of
        cand = order[first[i] + pair - (cum[i] - count[i])]
        who = d_sel[i]
        d = np.linalg.norm(src[cand] - dst[who], axis=1)
        if src_n is not None:
            d[np.einsum("ij,ij->i", src_n[cand], dst_n[who]) <= SAME_SIDE] = np.inf
        o = np.lexsort((d, who))  # by point, then distance: the first of each point is its nearest
        who, cand, d = who[o], cand[o], d[o]
        head = np.ones(len(who), bool)
        head[1:] = who[1:] != who[:-1]
        who, cand, d = who[head], cand[head], d[head]
        better = d < dist[who]  # an infinite distance, a lender facing elsewhere, is never better
        best[who[better]], dist[who[better]] = cand[better], d[better]


def borrow_texels(
    uv: np.ndarray,
    pos: np.ndarray,
    part: np.ndarray,
    normal_map: np.ndarray,
    normal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """*uv* with each face that stands on no texel of its own laid onto a near face's; returns it and,
    per face, the face it borrows from (-1 for one that keeps its own).

    The bake's normal pass (*normal_map*, object space encoded as ``0.5 + 0.5 n``, rows bottom first)
    says whose surface a texel is: the face whose centre it holds, or past an island's edge, the
    island the bake's margin extends. A face stands on its own where the texel at its middle is
    written with its own normal (*normal*, per face). One narrower than a texel (a sliver round a
    hole, a thread's flank) may stand on another surface's texel, or on none baked. It takes the
    light of the nearest face of its part that stands and faces its way (:data:`SAME_SIDE`), by
    their middles, within the last of :data:`BORROW_REACH` (32 mm), all its corners on the centre of
    the texel at that face's middle; one with none that near keeps its own: a face across a fold
    sees other light. A lender
    found by shared corners alone would miss the many CAD meshes whose patches share none. *part*
    is per face; a face of another part does not lend, as its material is not this one's."""
    uv = np.array(uv, dtype=np.float64, copy=True)
    n = len(uv)
    lent_by = np.full(n, -1, np.int64)
    if not n:
        return uv, lent_by
    part = np.asarray(part)
    size = normal_map.shape[0]
    cell = np.clip(np.floor(uv.mean(1) * size).astype(int), 0, size - 1)
    texel = np.asarray(normal_map[cell[:, 1], cell[:, 0]], np.float64)
    face_n = np.asarray(normal, np.float64)
    face_n = face_n / np.maximum(np.linalg.norm(face_n, axis=1, keepdims=True), 1e-12)
    texel_n = 2.0 * texel - 1.0
    texel_n /= np.maximum(np.linalg.norm(texel_n, axis=1, keepdims=True), 1e-12)
    stands = (texel.sum(1) > 0) & ((texel_n * face_n).sum(1) > SAME_SIDE)
    point = (cell + 0.5) / size  # the centre of the texel at each face's middle
    lender = np.flatnonzero(stands)
    todo = np.flatnonzero(~stands)
    if not len(lender) or not len(todo):
        return uv, lent_by
    mid = np.asarray(pos, np.float64).mean(1)
    for h in BORROW_REACH:
        if not len(todo):
            break
        near, d = _nearest_within(
            mid[lender], part[lender], mid[todo], part[todo], h, face_n[lender], face_n[todo]
        )
        found = d <= h  # the nearest of all, within h
        faces, chosen = todo[found], lender[near[found]]
        uv[faces] = point[chosen][:, None, :]
        lent_by[faces] = chosen
        todo = todo[~found]
    return uv, lent_by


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
