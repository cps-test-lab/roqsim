"""Static wall footprints for the planner and the avoidance model, read from the compiled MuJoCo
model -- the single source of truth.

Walls live in the model as *collidable, static, non-floor* geoms: the ``floorplan`` plugin's wall
colliders, and any environment MJCF attached as welded bodies -- so reading the model needs no
external map files. "Static" means welded to the world (``body_weldid == 0``); the robot has DOFs
(excluded) and walkers are mocap bodies (excluded).

A body with DOFs that is **standing still and nobody is driving** is the one exception, and the
caller opts into it by naming those bodies in ``resting_roots``: a crate someone parked in a doorway
is a wall for as long as it stays there, and planning through it and then stopping in front of it is
worse than planning around it. The caller decides which bodies qualify -- see
:func:`~roqsim_nav.grid.build_grid` -- because "nobody is driving it" is knowledge about the world's
components, not about the model.

Each such geom is reduced to a 2D convex **footprint** (counter-clockwise, solid inside -- ORCA's
convention for an obstacle agents stay outside). The same polygons rasterize the planner grid and
feed the avoidance model, so global plan and local avoidance always agree. Geoms whose height
doesn't overlap the mover's band are skipped (e.g. ceiling beams).
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from roqsim.kinematics import body_twist

_CIRCLE_SEG = 12  # polygon segments approximating a round footprint


#: Linear speed (m/s) below which a body in ``resting_roots`` counts as parked rather than moving.
#: Well under a walking pace, and above the jitter of a settled contact.
RESTING_SPEED = 0.05


def wall_polygons(
    model,
    data,
    z_lo: float = 0.1,
    z_hi: float = 1.8,
    *,
    resting_roots=(),
    labels: bool = False,
):
    """CCW ``[(x, y), ...]`` footprints for every static collidable wall geom
    whose vertical extent overlaps ``[z_lo, z_hi]`` (a walking body).

    ``resting_roots`` are weld-root body ids the caller has judged to be undriven props; each is
    included as a wall for this call only while it is moving slower than :data:`RESTING_SPEED`. The
    test is per call, so the same prop is a wall in one run's grid and not in the next.

    ``labels``: each footprint as ``(polygon, body name)`` instead, so a caller that finds no way
    can say what is in it.
    """
    resting = frozenset(int(b) for b in resting_roots)
    polys = []
    for g in range(model.ngeom):
        b = int(model.geom_bodyid[g])
        if model.body_weldid[b] != 0:  # has DOFs (e.g. robot)
            if int(model.body_weldid[b]) not in resting or not _at_rest(model, data, b):
                continue
        if model.body_mocapid[b] >= 0:  # mocap (a walker, a navigated prop)
            continue
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue  # the floor
        if (model.geom_contype[g] | model.geom_conaffinity[g]) == 0:
            continue  # visual-only
        pts, zlo, zhi = _footprint(model, data, g)
        if pts is None or zhi < z_lo or zlo > z_hi:
            continue
        hull = _convex_hull_2d(pts)
        if len(hull) >= 3:
            poly = [(float(x), float(y)) for x, y in _ccw(hull)]
            if labels:
                # a geom on the world body is named by itself: "world" names nothing
                name = (
                    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)
                    if b
                    else mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)
                ) or ("the world" if not b else f"body {b}")
                polys.append((poly, name))
            else:
                polys.append(poly)
    return polys


def holdable_roots(model, holder: str) -> set:
    """The weld roots of the bodies with DOFs ``holder`` can hold: the other side of each weld
    equality one of whose bodies is ``holder``'s (named ``<holder>/...``, a hand) -- active or not,
    as a hold is switched on when it is taken. What ``holder`` can take is carried away by it, so
    its own grid, built once a run, does not keep it as a wall."""
    prefix = f"{holder}/"

    def body_of(eq, obj):
        if int(model.eq_objtype[eq]) == mujoco.mjtObj.mjOBJ_SITE:
            return int(model.site_bodyid[obj])
        return obj

    def holders(body):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or ""
        return name.startswith(prefix)

    out = set()
    for eq in range(model.neq):
        if int(model.eq_type[eq]) != mujoco.mjtEq.mjEQ_WELD:
            continue
        a, b = (body_of(eq, int(o)) for o in (model.eq_obj1id[eq], model.eq_obj2id[eq]))
        for held, hand in ((a, b), (b, a)):
            if holders(hand) and not holders(held) and 0 < held < model.nbody:
                if int(model.body_weldid[held]) != 0:
                    out.add(int(model.body_weldid[held]))
    return out


def _at_rest(model, data, body_id: int) -> bool:
    """Whether ``body_id`` is moving slower than :data:`RESTING_SPEED`.

    The body's own velocity, which is only meaningful after a forward pass -- every caller here runs
    one before rasterizing, for the same reason ``geom_xpos`` needs it.
    """
    return float(np.linalg.norm(body_twist(model, data, int(body_id)).linear)) < RESTING_SPEED


def _footprint(model, data, g):
    """``(xy_points (n,2), z_min, z_max)`` for geom ``g`` in world frame, or
    ``(None, 0, 0)`` for an unsupported type."""
    t = int(model.geom_type[g])
    R = data.geom_xmat[g].reshape(3, 3)
    p = np.asarray(data.geom_xpos[g], dtype=float)
    s = model.geom_size[g]
    G = mujoco.mjtGeom

    if t == G.mjGEOM_MESH:
        did = int(model.geom_dataid[g])
        adr = int(model.mesh_vertadr[did])
        n = int(model.mesh_vertnum[did])
        V = model.mesh_vert[adr : adr + n].reshape(-1, 3)
        W = V @ R.T + p
    elif t == G.mjGEOM_BOX:
        corners = np.array(
            [[sx, sy, sz] for sx in (-s[0], s[0]) for sy in (-s[1], s[1]) for sz in (-s[2], s[2])]
        )
        W = corners @ R.T + p
    elif t in (G.mjGEOM_CYLINDER, G.mjGEOM_CAPSULE, G.mjGEOM_SPHERE):
        # Built from the geom's own axis, in the world: a cylinder or capsule lying on its side (a
        # rail, a pipe, a beam placed by `fromto`) spans its length across the floor, and a footprint
        # drawn in its local xy plane would be a sliver at its centre.
        ang = np.linspace(0.0, 2 * np.pi, _CIRCLE_SEG, endpoint=False)
        r = float(s[0])
        half = 0.0 if t == G.mjGEOM_SPHERE else float(s[1])
        ends = [p + R[:, 2] * half, p - R[:, 2] * half]
        if t == G.mjGEOM_CYLINDER:
            # The two end faces: circles of radius r about the axis, in the geom's frame.
            ring = np.stack([r * np.cos(ang), r * np.sin(ang), np.zeros_like(ang)], 1) @ R.T
            W = np.concatenate([ring + e for e in ends])
            return W[:, :2], float(W[:, 2].min()), float(W[:, 2].max())
        # Capsule and sphere: a sphere of radius r at each end, which projects to a disc.
        disc = np.stack([r * np.cos(ang), r * np.sin(ang)], 1)
        xy = np.concatenate([disc + e[:2] for e in ends])
        zs = [e[2] for e in ends]
        return xy, float(min(zs) - r), float(max(zs) + r)
    elif t == G.mjGEOM_ELLIPSOID:
        ang = np.linspace(0.0, 2 * np.pi, _CIRCLE_SEG, endpoint=False)
        el = np.linspace(-np.pi / 2, np.pi / 2, 7)
        a, e = np.meshgrid(ang, el)
        unit = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1).reshape(
            -1, 3
        )
        W = (unit * np.asarray(s[:3], dtype=float)) @ R.T + p
    else:
        return None, 0.0, 0.0
    return W[:, :2], float(W[:, 2].min()), float(W[:, 2].max())


def dynamic_obstacle_bodies(model, exclude_mocapids):
    """``[(body_id, radius), ...]`` for every collidable **mocap** body that is
    not one of ``exclude_mocapids`` (the caller's own articulated parts).

    These are the things that move without having DOFs: a navigated prop, a
    walker's peers, a prop teleported in at runtime via ``/spawn_entity``.
    :func:`wall_polygons` deliberately skips them because they are not walls,
    and a local-avoidance model's *static* geometry cannot represent them
    because they move. A caller instead refreshes each one's xy into the model
    as an immovable agent every step -- the same ground-truth-overwrite a
    non-yielding participant gets -- so navigating agents steer around them too.

    ``radius`` circumscribes the body's collidable geoms about its origin in its xy
    plane, which is yaw-invariant, so a rotating box keeps a footprint that never
    shrinks below its true extent."""
    out = []
    for b in range(model.nbody):
        mid = int(model.body_mocapid[b])
        if mid < 0 or mid in exclude_mocapids:
            continue
        r = 0.0
        adr, num = int(model.body_geomadr[b]), int(model.body_geomnum[b])
        for g in range(adr, adr + num):
            if (model.geom_contype[g] | model.geom_conaffinity[g]) == 0:
                continue  # visual-only geom
            r = max(r, _geom_xy_radius(model, g))
        if r > 0.0:
            out.append((b, r))
    return out


def _geom_xy_radius(model, g) -> float:
    """Radius about its body's origin, in the body's xy plane, that circumscribes geom ``g``
    (independent of the body's yaw).

    Taken in the body frame with the geom's own offset and orientation: the caller places the disc
    at the body's position, and a capsule lying along x (a rail, a cart's handle) reaches its full
    half-length, not its radius."""
    t = int(model.geom_type[g])
    s = model.geom_size[g]
    c = np.asarray(model.geom_pos[g], dtype=float)
    R = np.empty(9)
    mujoco.mju_quat2Mat(R, model.geom_quat[g])
    R = R.reshape(3, 3)
    G = mujoco.mjtGeom
    if t == G.mjGEOM_BOX:
        corners = np.array(
            [[sx, sy, sz] for sx in (-s[0], s[0]) for sy in (-s[1], s[1]) for sz in (-s[2], s[2])]
        )
        return _max_xy_norm(corners @ R.T + c)
    if t in (G.mjGEOM_CYLINDER, G.mjGEOM_CAPSULE, G.mjGEOM_SPHERE):
        # An end cap's rim or sphere lies within ``r`` of its centre, whatever the axis.
        half = 0.0 if t == G.mjGEOM_SPHERE else float(s[1])
        ends = np.stack([c + R[:, 2] * half, c - R[:, 2] * half])
        return _max_xy_norm(ends) + float(s[0])
    if t == G.mjGEOM_ELLIPSOID:
        # The largest xy reach of an ellipsoid about its centre is the top singular value of the
        # xy rows of R @ diag(size).
        return float(math.hypot(c[0], c[1]) + np.linalg.norm(R[:2, :] * s[:3], 2))
    if t == G.mjGEOM_MESH:
        did = int(model.geom_dataid[g])
        adr, n = int(model.mesh_vertadr[did]), int(model.mesh_vertnum[did])
        if n <= 0:
            return 0.0
        V = model.mesh_vert[adr : adr + n].reshape(-1, 3)
        return _max_xy_norm(V @ R.T + c)
    return 0.0


def _max_xy_norm(points: np.ndarray) -> float:
    return float(np.max(np.hypot(points[:, 0], points[:, 1])))


def _convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain 2D convex hull (no SciPy). Returns the hull
    vertices CCW; fewer than 3 unique points -> the unique points as-is."""
    pts = np.unique(np.round(np.asarray(points, dtype=float), 9), axis=0)
    if len(pts) < 3:
        return pts
    if len(pts) > 16:
        pts = _outer(pts)
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def half(chain_pts):
        out = []
        for q in chain_pts:
            while len(out) >= 2 and _cross(out[-2], out[-1], q) <= 0:
                out.pop()
            out.append(q)
        return out[:-1]

    return np.array(half(pts) + half(pts[::-1]))


def _outer(pts: np.ndarray) -> np.ndarray:
    """``pts`` less those strictly inside the polygon of its extreme points in eight directions:
    none of them is on the hull, and a mesh's points are mostly among them, so the chain that
    follows walks a few dozen points rather than every vertex (Akl-Toussaint)."""
    dirs = np.array([[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]], float)
    ext = pts[np.unique(np.argmax(pts @ dirs.T, axis=0))]
    if len(ext) < 3:
        return pts
    # the extreme points in the order of their directions are a convex polygon, counter-clockwise
    centre = ext.mean(0)
    ext = ext[np.argsort(np.arctan2(ext[:, 1] - centre[1], ext[:, 0] - centre[0]))]
    edge = np.roll(ext, -1, axis=0) - ext
    rel = pts[:, None, :] - ext[None, :, :]
    inside = np.all(
        edge[None, :, 0] * rel[:, :, 1] - edge[None, :, 1] * rel[:, :, 0] > 1e-12, axis=1
    )
    return pts[~inside]


def _cross(o, a, b) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _ccw(poly: np.ndarray) -> np.ndarray:
    """Ensure counter-clockwise winding (positive signed area)."""
    x, y = poly[:, 0], poly[:, 1]
    area = float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return poly if area > 0 else poly[::-1]


class WallLines:
    """Whether a straight line between two points passes the walls: the footprints of
    :func:`wall_polygons`, each edge kept, so the test is one vectorised pass over them."""

    def __init__(self, polygons):
        starts, ends = [], []
        for poly in polygons:
            p = np.asarray(poly, dtype=float).reshape(-1, 2)
            if len(p) < 2:
                continue
            starts.append(p)
            ends.append(np.roll(p, -1, axis=0))
        self._a = np.concatenate(starts) if starts else np.zeros((0, 2))
        self._b = np.concatenate(ends) if ends else np.zeros((0, 2))

    def clear(self, p, q, radius: float = 0.0) -> bool:
        """Whether a disc of ``radius`` goes from ``p`` to ``q`` in a straight line without
        touching a wall's edge: the segment ``p``-``q`` stays further than ``radius`` from each."""
        if not len(self._a):
            return True
        p, q = np.asarray(p, dtype=float)[:2], np.asarray(q, dtype=float)[:2]
        return bool(np.all(_segment_distance(p, q, self._a, self._b) > radius))


def _segment_distance(p, q, a, b) -> np.ndarray:
    """The least distance between the segment ``p``-``q`` and each segment ``a[i]``-``b[i]``."""
    d1, d2 = q - p, b - a

    def side(o, d, x):
        return d[..., 0] * (x[..., 1] - o[..., 1]) - d[..., 1] * (x[..., 0] - o[..., 0])

    # Crossing: each segment's ends on either side of the other's line.
    crossing = (side(p, d1, a) * side(p, d1, b) < 0.0) & (side(a, d2, p) * side(a, d2, q) < 0.0)

    def to_segment(x, s, d):
        t = np.clip(np.sum((x - s) * d, axis=-1) / np.maximum(np.sum(d * d, axis=-1), 1e-12), 0, 1)
        return np.linalg.norm(x - (s + t[..., None] * d), axis=-1)

    n = len(a)
    pp, qq = np.broadcast_to(p, (n, 2)), np.broadcast_to(q, (n, 2))
    dd = np.broadcast_to(d1, (n, 2))
    dist = np.minimum.reduce(
        [to_segment(pp, a, d2), to_segment(qq, a, d2), to_segment(a, pp, dd), to_segment(b, pp, dd)]
    )
    return np.where(crossing, 0.0, dist)
