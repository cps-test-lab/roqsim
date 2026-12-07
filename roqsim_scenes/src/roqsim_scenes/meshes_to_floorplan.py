# SPDX-License-Identifier: Apache-2.0
"""Read a building's floorplan back out of its meshes: walls, openings and columns.

A scene imported from a 3D source (USD, SDF, a generator) is a set of meshes: walls with holes cut
in them, door leaves, glass panes, frames, columns, a floor. ``floorplan-to-world`` builds a world
with doors that open, windows, a ceiling and walls of the right thickness from a *floorplan* instead.
This turns the one into the other, for any building given as meshes:

* each **wall** becomes line segments with their thickness: the midlines between opposite faces of its
  footprint, one line per facet where a curved wall is faceted, joined where they meet;
* each **hole** in a wall becomes openings on the line it cuts, with width, sill and head: a door where
  door leaves stand in it (two leaves are one opening), windows where glass fills it, one per bay
  between the frame's mullions;
* each **column** becomes a column element, a rectangle or round;
* frames and the floor are what the door and window plugins and the generator rebuild.

Which mesh is which is read from the scene and its geometry, never from a name: the caller's
``roles`` (a glob of object names to a role) win, then a ``role`` an object states in ``scene.json``,
then the object's shape. Everything that could not be mapped is in the report, with why -- nothing is
dropped quietly.

Pure numpy and scipy over :mod:`roqsim_scenes.mesh_section`; no MuJoCo.
"""

from __future__ import annotations

import fnmatch
import math
from dataclasses import dataclass, field

import numpy as np

from roqsim.floorplan_geometry import check_sketch, resolve_openings, stamp_sketch, wall_pieces
from roqsim_scenes.mesh_section import SceneObject, section

#: What an object can be. ``frame`` and ``floor`` are rebuilt by the plugins and the generator;
#: ``ignore`` is the caller saying an object is none of the building's.
ROLES = ("wall", "column", "door", "window", "frame", "floor", "ignore")


@dataclass
class Tolerances:
    """How the shapes are told apart, in metres and degrees. The defaults suit a building."""

    max_wall_thickness: float = 0.6  # a strip thicker than this is not a wall
    max_column_side: float = 1.2  # a prism wider than this is not a column
    column_aspect: float = 2.0  # ... nor one longer than this many times its width: a wall piece
    max_slab_thickness: float = 0.07  # a door leaf or a pane is no thicker
    max_pane_thickness: float = 0.03  # ... and a pane no thicker than this
    leaf_width: tuple = (0.5, 1.6)  # a door leaf's width ...
    leaf_height: tuple = (1.7, 2.6)  # ... and height
    parallel_deg: float = 0.6  # two faces this near parallel are a wall's two sides
    taper_deg: float = (
        6.0  # ... and a side no face is that parallel to pairs this far off (a wedge)
    )
    merge_deg: float = 0.5  # two midlines this near in line are one wall
    grid_m: float = 0.01  # the step the holes are measured at, along the wall and up
    frame_border_m: float = 0.05  # the window plugin's frame border, which the glass sits inside

    def as_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class _Line:
    p0: np.ndarray
    p1: np.ndarray
    thickness: float
    sources: list
    openings: list = field(default_factory=list)
    tapered: bool = False

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.p1 - self.p0))

    @property
    def u(self) -> np.ndarray:
        n = self.length
        return (self.p1 - self.p0) / n if n > 0 else np.zeros(2)


@dataclass
class Conversion:
    """The floorplan, what fills its openings, and the report of how every object was read."""

    floorplan: dict
    doors_map: dict
    report: dict

    @property
    def not_mapped(self) -> list:
        return self.report["not_mapped"]


# --- roles --------------------------------------------------------------------------------------


def _shape(obj: SceneObject) -> dict:
    """What the role rules read of an object: its extent, its thinnest axis and its footprint."""
    v = obj.verts
    centred = v - v.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    thin_axis = vt[2]
    thin = float(np.ptp(centred @ thin_axis))
    wide = float(np.ptp(centred @ vt[0]))
    lo, hi = obj.lo, obj.hi
    return {
        "lo": lo,
        "hi": hi,
        "height": float(hi[2] - lo[2]),
        "thin": thin,
        "upright": abs(float(thin_axis[2])) < 0.1,  # a slab standing up: its thin axis is level
        "wide": wide,
        "rect": _min_area_rect(v[:, :2]),
    }


def _min_area_rect(points: np.ndarray) -> dict:
    """The smallest rectangle round ``points`` (2D): centre, long side, short side, long axis yaw."""
    from scipy.spatial import ConvexHull

    pts = np.unique(np.round(points, 6), axis=0)
    if len(pts) < 3:
        c = pts.mean(axis=0)
        return {"centre": c, "long": 0.0, "short": 0.0, "yaw": 0.0, "hull": pts}
    try:
        hull = pts[ConvexHull(pts).vertices]
    except Exception:  # noqa: BLE001 - a degenerate (collinear) footprint: no area to hull
        hull = pts
    best = None
    for i in range(len(hull)):
        e = hull[(i + 1) % len(hull)] - hull[i]
        n = float(np.hypot(*e))
        if n < 1e-9:
            continue
        u = e / n
        w = np.array([-u[1], u[0]])
        a, b = hull @ u, hull @ w
        area = np.ptp(a) * np.ptp(b)
        if best is None or area < best[0]:
            centre = u * (a.max() + a.min()) / 2 + w * (b.max() + b.min()) / 2
            best = (area, u, float(np.ptp(a)), float(np.ptp(b)), centre)
    _, u, la, lb, centre = best
    if lb > la:
        la, lb, u = lb, la, np.array([-u[1], u[0]])
    return {
        "centre": centre,
        "long": la,
        "short": lb,
        "yaw": math.degrees(math.atan2(u[1], u[0])),
        "hull": hull,
    }


def _storey(shapes: dict, given: dict, tol: Tolerances) -> float:
    """The walls' common top: the most frequent top (to the centimetre) of the tall objects that may
    be wall. An object the caller or the scene gives a role other than wall or column takes no part
    (what is left out cannot set the walls' height); of the rest, neither do thin upright slabs:
    door leaves and panes are tall too, and in a building whose walls are one mesh, two leaves of
    one height would otherwise outnumber it. A slab the caller says is a wall counts."""
    tops = [
        round(float(s["hi"][2]), 2)
        for name, s in shapes.items()
        if s["height"] > 1.5
        and (
            given.get(name) in ("wall", "column")
            or (name not in given and not (s["upright"] and s["thin"] <= tol.max_slab_thickness))
        )
    ]
    if not tops:
        raise ValueError(
            "no object but thin slabs and objects given another role is taller than 1.5 m: the "
            "scene has no walls to read"
        )
    values, counts = np.unique(tops, return_counts=True)
    return float(values[np.argmax(counts)])


def _role_by_shape(shape: dict, ground: float, storey: float, tol: Tolerances) -> tuple[str, str]:
    """``(role, why)`` from the shape alone; ``("", why)`` when no rule fits."""
    lo, hi, rect = shape["lo"], shape["hi"], shape["rect"]
    if shape["height"] <= 0.1 and abs(hi[2] - ground) <= 0.05 and rect["short"] >= 2.0:
        return (
            "floor",
            f"a slab {shape['height']:.3f} m thin at the ground, {rect['long']:.1f} m across",
        )
    reaches_top = hi[2] >= storey - 0.05
    on_floor = lo[2] <= ground + 0.05
    if (
        shape["upright"]
        and shape["thin"] <= tol.max_slab_thickness
        and lo[2] <= ground + 0.02
        and tol.leaf_width[0] <= rect["long"] <= tol.leaf_width[1] + 1e-9
        and tol.leaf_height[0] <= shape["height"] <= tol.leaf_height[1]
    ):
        return "door", (
            f"an upright slab {shape['thin'] * 100:.1f} cm thick standing on the floor, "
            f"{rect['long']:.2f} x {shape['height']:.2f} m: a door leaf"
        )
    if shape["upright"] and shape["thin"] <= tol.max_pane_thickness:
        return "window", f"an upright pane {shape['thin'] * 100:.1f} cm thick: glass"
    if (
        reaches_top
        and on_floor
        and rect["long"] <= tol.max_column_side
        and rect["short"] >= 0.1
        and rect["long"] <= tol.column_aspect * rect["short"] * (1 + 1e-6)
    ):
        why = (
            f"an upright prism {rect['long']:.2f} x {rect['short']:.2f} m from the floor to the top"
        )
        if rect["long"] >= 0.9 * tol.column_aspect * rect["short"]:
            why += (
                f"; at the column/wall aspect threshold ({tol.column_aspect:g}:1), a wall piece "
                "if longer"
            )
        return "column", why
    if reaches_top and shape["height"] >= 0.1:
        why = f"solid up to the walls' top ({hi[2]:.2f} m)"
        if (
            on_floor
            and rect["long"] <= tol.max_column_side
            and rect["long"] <= tol.column_aspect * rect["short"] * (1 + 1e-6)
            and rect["short"] < 0.1
        ):
            why += (
                f"; {rect['long']:.2f} x {rect['short']:.2f} m, thinner than a column's least "
                "side of 0.1 m"
            )
        elif (
            on_floor
            and rect["long"] <= tol.max_column_side
            and rect["long"] <= 1.1 * tol.column_aspect * rect["short"]
        ):
            why += (
                f"; {rect['long']:.2f} x {rect['short']:.2f} m, just past the column/wall aspect "
                f"threshold ({tol.column_aspect:g}:1)"
            )
        return "wall", why
    return "", "fits no role by its shape"


def assign_roles(
    objects: list[SceneObject], roles: dict, ground: float, tol: Tolerances
) -> tuple[dict, dict, float, dict]:
    """``(role, why, storey height, shape)`` per object name; one no rule fits has role ``""``."""
    for pattern, role in roles.items():
        if role not in ROLES:
            raise ValueError(f"roles: {pattern!r} -> {role!r} is not one of {', '.join(ROLES)}")
        # a pattern that matches nothing is a misspelt name, and its role would silently not apply
        if not any(fnmatch.fnmatchcase(o.name, pattern) for o in objects):
            raise ValueError(f"roles: {pattern!r} matches no object of the scene")
    shapes = {o.name: _shape(o) for o in objects}
    role, why = {}, {}
    for o in objects:
        given = next((r for pat, r in roles.items() if fnmatch.fnmatchcase(o.name, pat)), None)
        if given is not None:
            role[o.name], why[o.name] = given, "the caller's roles"
        elif o.entry.get("role") is not None:
            if o.entry["role"] not in ROLES:
                raise ValueError(
                    f"scene object {o.name!r}: role {o.entry['role']!r} is not one of "
                    f"{', '.join(ROLES)}"
                )
            role[o.name], why[o.name] = o.entry["role"], "the scene's own role"
    # the storey after the given roles, which the shape rules need: what is left out sets no height
    storey = _storey(shapes, role, tol)
    for o in objects:
        if o.name not in role:
            role[o.name], why[o.name] = _role_by_shape(shapes[o.name], ground, storey, tol)
    return role, why, storey, shapes


# --- walls to lines -------------------------------------------------------------------------------


def _merge_collinear(segs: np.ndarray, tol: float = 1e-3) -> list[tuple[np.ndarray, np.ndarray]]:
    """Section segments merged into maximal straight edges (collinear and touching)."""
    out: list[list[np.ndarray]] = []
    for a, b in segs:
        if np.linalg.norm(b - a) > 1e-6:
            out.append([a.copy(), b.copy()])
    changed = True
    while changed:
        changed = False
        for i in range(len(out)):
            a, b = out[i]
            u = (b - a) / np.linalg.norm(b - a)
            for j in range(i + 1, len(out)):
                c, d = out[j]
                v = (d - c) / np.linalg.norm(d - c)
                if abs(u[0] * v[1] - u[1] * v[0]) > 1e-4:
                    continue
                if abs((c - a)[0] * u[1] - (c - a)[1] * u[0]) > tol:
                    continue
                ts = [0.0, float((b - a) @ u), float((c - a) @ u), float((d - a) @ u)]
                if max(min(ts[:2]), min(ts[2:])) <= min(max(ts[:2]), max(ts[2:])) + tol:
                    lo, hi = min(ts), max(ts)
                    out[i] = [a + lo * u, a + hi * u]
                    out.pop(j)
                    changed = True
                    break
            if changed:
                break
    return [(a, b) for a, b in out]


def _midlines(edges, tol: Tolerances, source: str, segs) -> tuple[list[_Line], list[dict]]:
    """Pair each footprint edge with the nearest edge facing it across solid wall, parallel within
    ``parallel_deg`` (else, for an edge nothing faces that closely, within ``taper_deg``: a wedge);
    the midline over their overlap is a wall line, their distance its thickness."""
    found: list[_Line] = []
    paired: set[int] = set()
    for strict in (True, False):
        limit = tol.parallel_deg if strict else tol.taper_deg
        sin_tol = math.sin(math.radians(limit))
        for i, (a, b) in enumerate(edges):
            if not strict and i in paired:
                continue
            la = float(np.linalg.norm(b - a))
            u = (b - a) / la
            n = np.array([-u[1], u[0]])
            cands = []
            for j, (c, d) in enumerate(edges):
                if j == i:
                    continue
                v = (d - c) / np.linalg.norm(d - c)
                if abs(u[0] * v[1] - u[1] * v[0]) > sin_tol:
                    continue
                t = sorted([float((c - a) @ u), float((d - a) @ u)])
                lo_, hi_ = max(0.0, t[0]), min(la, t[1])
                if hi_ - lo_ < 0.01:
                    continue
                pm = a + (lo_ + hi_) / 2 * u
                qm = c + float((pm - c) @ v) * v
                off = float((qm - pm) @ n)
                if not (0.03 <= abs(off) <= tol.max_wall_thickness):
                    continue
                # the two must face each other across the wall, not lie side by side
                if not _inside(segs, ((pm + qm) / 2)[None, :])[0]:
                    continue
                cands.append((abs(off), j, lo_, hi_))
            if not cands:
                continue
            # every edge facing this one across the wall, not only the nearest: where a faceted
            # wall's two sides do not line up, one facet faces parts of two on the other side
            nearest = min(c[0] for c in cands)
            for off, j, lo_, hi_ in cands:
                if off > nearest * 1.25 + 0.005:
                    continue
                paired.update({i, j})
                c, d = edges[j]
                v = (d - c) / np.linalg.norm(d - c)
                p0, p1 = a + lo_ * u, a + hi_ * u
                q0 = c + float((p0 - c) @ v) * v
                q1 = c + float((p1 - c) @ v) * v
                m0, m1 = (p0 + q0) / 2, (p1 + q1) / 2
                thick = float((np.linalg.norm(p0 - q0) + np.linalg.norm(p1 - q1)) / 2)
                ln = _Line(m0, m1, thick, [source])
                if not strict:
                    ln.tapered = True
                found.append(ln)
    unique: list[_Line] = []
    for ln in found:
        if any(
            (
                np.allclose(ln.p0, o.p0, atol=5e-3)
                and np.allclose(ln.p1, o.p1, atol=5e-3)
                or np.allclose(ln.p0, o.p1, atol=5e-3)
                and np.allclose(ln.p1, o.p0, atol=5e-3)
            )
            for o in unique
        ):
            continue
        unique.append(ln)
    # an edge of the footprint no other edge faces: an end cap is expected, anything longer is told
    unpaired = []
    for i, (a, b) in enumerate(edges):
        length = float(np.linalg.norm(b - a))
        if i not in paired and length > tol.max_wall_thickness + 0.01:
            unpaired.append(
                {
                    "object": source,
                    "edge": [_r(a), _r(b)],
                    "length_m": round(length, 3),
                    "why": "a footprint edge no edge faces across the wall",
                }
            )
    return unique, unpaired


def _drop_overlapping(lines: list[_Line]) -> list[_Line]:
    """Of midlines lying on one another (a face paired from both sides), keep the longer."""
    keep: list[_Line] = []
    for ln in sorted(lines, key=lambda x: -x.length):
        u = ln.u
        dup = False
        for k in keep:
            if abs(u[0] * k.u[1] - u[1] * k.u[0]) > 0.02:
                continue
            if (
                abs(float((ln.p0 - k.p0) @ np.array([-k.u[1], k.u[0]])))
                > min(ln.thickness, k.thickness) / 2
            ):
                continue
            t = sorted([float((ln.p0 - k.p0) @ k.u), float((ln.p1 - k.p0) @ k.u)])
            if t[0] >= -0.01 and t[1] <= k.length + 0.01:
                dup = True
                break
        if not dup:
            keep.append(ln)
    return keep


def _drop_crosswise(lines: list[_Line], others: list[_Line], tol: Tolerances) -> list[_Line]:
    """Of a wall piece no longer than the wall maximum, the end faces face each other too: one
    midline is shorter than its thickness and crosses the other. Keep the pairing along the piece:
    the one in line with another object's wall at its thickness (a lintel over an opening narrower
    than its wall is thick runs on in the wall beside it), else the one with the longer midline."""
    drop: set[int] = set()
    for ln in lines:
        if ln.length >= ln.thickness:
            continue
        for o in lines:
            if (
                o is ln
                or o.length <= ln.length
                or abs(ln.u[0] * o.u[1] - ln.u[1] * o.u[0]) <= 0.7  # along it, not across it
                or not _crosses(ln.p0, ln.p1, o.p0, o.p1, ln.thickness / 2)
            ):
                continue
            if _continues(ln, others, tol) and not _continues(o, others, tol):
                drop.add(id(o))
            else:
                drop.add(id(ln))
    return [ln for ln in lines if id(ln) not in drop]


def _continues(ln: _Line, others: list[_Line], tol: Tolerances) -> bool:
    """Whether ``ln`` runs on in line with one of ``others`` at its thickness, end to end."""
    sin_tol = math.sin(math.radians(tol.merge_deg))
    n = np.array([-ln.u[1], ln.u[0]])
    for o in others:
        if abs(ln.u[0] * o.u[1] - ln.u[1] * o.u[0]) > sin_tol:
            continue
        if abs(ln.thickness - o.thickness) > 0.01:
            continue
        if abs(float((o.p0 - ln.p0) @ n)) > 0.01 or abs(float((o.p1 - ln.p0) @ n)) > 0.01:
            continue
        t = sorted([float((o.p0 - ln.p0) @ ln.u), float((o.p1 - ln.p0) @ ln.u)])
        if t[0] <= ln.length + 0.02 and t[1] >= -0.02:
            return True
    return False


def _crosses(p0, p1, q0, q1, slack: float) -> bool:
    """Whether segment ``q0-q1`` passes within ``slack`` of segment ``p0-p1`` across it."""
    u = p1 - p0
    n = float(np.linalg.norm(u))
    if n == 0:
        return False
    u = u / n
    w = np.array([-u[1], u[0]])
    a, b = float((q0 - p0) @ w), float((q1 - p0) @ w)
    if a * b > 0 and min(abs(a), abs(b)) > slack:
        return False  # q lies to one side of p's line
    if abs(a - b) < 1e-12:
        return False
    s = a / (a - b)
    hit = q0 + s * (q1 - q0)
    t = float((hit - p0) @ u)
    return -slack <= t <= n + slack


def _merge_in_line(lines: list[_Line], tol: Tolerances) -> list[_Line]:
    """Join midlines that continue one another in a straight line at one thickness."""
    sin_tol = math.sin(math.radians(tol.merge_deg))
    changed = True
    while changed:
        changed = False
        for i, a in enumerate(lines):
            for j, b in enumerate(lines):
                if j <= i:
                    continue
                if abs(a.u[0] * b.u[1] - a.u[1] * b.u[0]) > sin_tol:
                    continue
                if abs(a.thickness - b.thickness) > 0.01:
                    continue
                n = np.array([-a.u[1], a.u[0]])
                if abs(float((b.p0 - a.p0) @ n)) > 0.01 or abs(float((b.p1 - a.p0) @ n)) > 0.01:
                    continue
                ts = [0.0, a.length, float((b.p0 - a.p0) @ a.u), float((b.p1 - a.p0) @ a.u)]
                if max(min(ts[:2]), min(ts[2:])) > min(max(ts[:2]), max(ts[2:])) + 0.02:
                    continue
                lo, hi = min(ts), max(ts)
                lines[i] = _Line(
                    a.p0 + lo * a.u,
                    a.p0 + hi * a.u,
                    (a.thickness * a.length + b.thickness * b.length) / (a.length + b.length),
                    a.sources + [x for x in b.sources if x not in a.sources],
                    tapered=a.tapered or b.tapered,
                )
                lines.pop(j)
                changed = True
                break
            if changed:
                break
    return lines


def _intersect(p, u, q, v):
    """The point where the lines ``p + s u`` and ``q + t v`` cross, or ``None`` if parallel."""
    den = u[0] * v[1] - u[1] * v[0]
    if abs(den) < 1e-9:
        return None
    w = q - p
    s = (w[0] * v[1] - w[1] * v[0]) / den
    return p + s * u


#: m: how far apart two wall ends may lie and still be one corner, whatever the walls' thickness
_JOIN_REACH_M = 0.4


def _third_wall_at(lines: list[_Line], pair: tuple, p) -> bool:
    """Whether a wall other than the two of ``pair`` meets at ``p``: passes within its own
    half-thickness of it, or ends within join reach of it and nearer it than any other end of the
    pair. A joint there is a T or a corner of three, which the other rules settle, not a step
    between two walls."""
    others = [q for k in pair for q in (lines[k].p0, lines[k].p1)]
    for k, ln in enumerate(lines):
        if k in pair or ln.length <= 0:
            continue
        t = float(np.clip((p - ln.p0) @ ln.u, 0.0, ln.length))
        if float(np.linalg.norm(ln.p0 + t * ln.u - p)) <= ln.thickness / 2 + 0.02:
            return True
        for q in (ln.p0, ln.p1):
            d = float(np.linalg.norm(q - p))
            if d <= _JOIN_REACH_M and all(
                d < float(np.linalg.norm(q - o))
                for o in others
                if float(np.linalg.norm(o - p)) > 0.05
            ):
                return True
    return False


def _join(lines: list[_Line]) -> list[_Line]:
    """Make walls that meet share a point: two ends near each other become one corner where their
    midlines cross, and an end near another wall's side ends on that wall's midline (a T).

    A wall that steps down to a thinner one in line with it, flush with one face, keeps both walls
    on their own midlines: a short wall across the step, as thick as the thinner one, joins their
    ends. Returns these step walls, appended to ``lines``."""
    ends = [(i, k) for i in range(len(lines)) for k in (0, 1)]

    def end(i, k):
        return lines[i].p0 if k == 0 else lines[i].p1

    def set_end(i, k, p):
        if k == 0:
            lines[i].p0 = np.asarray(p, dtype=float)
        else:
            lines[i].p1 = np.asarray(p, dtype=float)

    # corners first: the two nearest ends of different lines within reach of each other
    taken = set()
    steps: list[_Line] = []
    pairs = []
    for a in range(len(ends)):
        for b in range(a + 1, len(ends)):
            (i, k), (j, m) = ends[a], ends[b]
            if i == j:
                continue
            # ends of two walls meeting lie within their thickness of each other; facets of a
            # curve whose sides do not line up stop short of one another by up to a facet's skew
            reach = max((lines[i].thickness + lines[j].thickness) / 2 + 0.02, _JOIN_REACH_M)
            d = float(np.linalg.norm(end(i, k) - end(j, m)))
            if d <= reach:
                pairs.append((d, (i, k), (j, m)))
    for _, (i, k), (j, m) in sorted(pairs, key=lambda x: x[0]):
        if (i, k) in taken or (j, m) in taken:
            continue
        a, b = lines[i], lines[j]
        if abs(a.u[0] * b.u[1] - a.u[1] * b.u[0]) < 1e-3:
            # parallel: in line they meet halfway; one continuing the other with a jog inside the
            # thicker wall -- a wall that steps down to a thinner one -- is joined across the step;
            # side by side they are two walls that do not meet
            n = np.array([-a.u[1], a.u[0]])
            lateral = abs(float((end(j, m) - end(i, k)) @ n))
            if lateral <= 0.01:
                p = (end(i, k) + end(j, m)) / 2
            else:
                away_i = (a.p1 if k == 0 else a.p0) - end(i, k)
                away_j = (b.p1 if m == 0 else b.p0) - end(j, m)
                if (
                    float(away_i @ away_j) >= 0
                    or lateral > max(a.thickness, b.thickness) / 2
                    or _third_wall_at(lines, (i, j), (end(i, k) + end(j, m)) / 2)
                ):
                    continue
                (t, tk), (h, hk) = (
                    ((i, k), (j, m)) if a.thickness >= b.thickness else ((j, m), (i, k))
                )
                thick, thin = lines[t], lines[h]
                # Both ends move back from the step into the thicker wall by half the step wall's
                # thickness, each along its own midline; each then runs on by the other's
                # half-thickness at its corner, so the walls end at the step and on both faces, as
                # the mesh does, with nothing showing past them.
                inward = (thick.p1 if tk == 0 else thick.p0) - end(t, tk)
                inward = inward / max(float(np.linalg.norm(inward)), 1e-12)
                p = end(t, tk) + inward * thin.thickness / 2
                q = end(h, hk) + inward * (float((p - end(h, hk)) @ inward))
                set_end(t, tk, p)
                set_end(h, hk, q)
                steps.append(
                    _Line(
                        p.copy(),
                        q.copy(),
                        thin.thickness,
                        thick.sources + [x for x in thin.sources if x not in thick.sources],
                    )
                )
                taken.update({(i, k), (j, m)})
                continue
        else:
            p = _intersect(a.p0, a.u, b.p0, b.u)
            reach = max((a.thickness + b.thickness) / 2 + 0.05, _JOIN_REACH_M)
            if (
                p is None
                or np.linalg.norm(p - end(i, k)) > reach
                or np.linalg.norm(p - end(j, m)) > reach
            ):
                continue
        set_end(i, k, p)
        set_end(j, m, p)
        taken.update({(i, k), (j, m)})
    # T: a free end within reach of another wall's side ends on that wall's midline
    for i, k in ends:
        if (i, k) in taken:
            continue
        a = lines[i]
        p = end(i, k)
        best = None
        for j, b in enumerate(lines):
            if j == i or abs(a.u[0] * b.u[1] - a.u[1] * b.u[0]) < 0.05:
                continue
            q = _intersect(a.p0, a.u, b.p0, b.u)
            if q is None:
                continue
            s = float((q - b.p0) @ b.u)
            if not (0.0 < s < b.length):
                continue
            d = float(np.linalg.norm(q - p))
            if d <= b.thickness / 2 + a.thickness / 2 + 0.02 and (best is None or d < best[0]):
                best = (d, q)
        if best is not None:
            set_end(i, k, best[1])
    lines += steps
    return steps


def wall_lines(walls: list[SceneObject], tol: Tolerances) -> tuple[list[_Line], list[dict]]:
    """Every wall object's footprint as midlines with their thickness, joined where they meet."""
    per_object: list[list[_Line]] = []
    unpaired: list[dict] = []
    for obj in walls:
        z = float(obj.hi[2]) - min(0.05, (float(obj.hi[2]) - float(obj.lo[2])) / 2)
        segs = section(obj.verts, obj.faces, z)
        edges = _merge_collinear(segs)
        found, loose = _midlines(edges, tol, obj.name, segs)
        per_object.append([ln for ln in _drop_overlapping(found) if ln.length >= 0.02])
        unpaired += loose
    # which of a short piece's two pairings is along it can depend on the walls beside it
    lines: list[_Line] = []
    for k, found in enumerate(per_object):
        others = [ln for j, f in enumerate(per_object) if j != k for ln in f]
        lines += _drop_crosswise(found, others, tol)
    # a wall built of pieces (beside and over its openings) is one line again
    lines = _merge_in_line(lines, tol)
    steps = {id(ln) for ln in _join(lines)}
    # a step wall is as long as the step, which may be shorter than a line is otherwise kept
    return [ln for ln in lines if ln.length >= 0.02 or id(ln) in steps], unpaired


# --- holes to openings ----------------------------------------------------------------------------


def _inside(segs: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Even-odd point-in-section of ``pts`` (N, 2) against a section's segments (K, 2, 2)."""
    if len(segs) == 0:
        return np.zeros(len(pts), dtype=bool)
    a, b = segs[:, 0], segs[:, 1]
    out = np.zeros(len(pts), dtype=bool)
    for k in range(0, len(pts), 4000):
        p = pts[k : k + 4000]
        py, px = p[:, 1:2], p[:, 0:1]
        ay, by, ax, bx = a[None, :, 1], b[None, :, 1], a[None, :, 0], b[None, :, 0]
        crosses = (ay > py) != (by > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            xc = ax + (py - ay) * (bx - ax) / (by - ay)
        out[k : k + 4000] = ((crosses & (px < xc)).sum(axis=1) % 2) == 1
    return out


def holes(walls: list[SceneObject], lines: list[_Line], ground: float, top: float, tol: Tolerances):
    """The holes along each line: what is open at its midline under solid wall, over every wall
    object there (a wall may be one mesh with holes cut in it, or pieces beside and over its
    openings). Each is ``{line, t0, t1, sill, head, rectangular}``, metres along the line and above
    the ground."""
    from scipy import ndimage

    out = []
    step = tol.grid_m
    zs = np.arange(ground + step / 2, top, step)
    cache: dict[str, list] = {}

    def sections_of(obj):
        if obj.name not in cache:
            cache[obj.name] = [
                section(obj.verts, obj.faces, z) if obj.lo[2] <= z <= obj.hi[2] else None
                for z in zs
            ]
        return cache[obj.name]

    for li, ln in enumerate(lines):
        ts = np.arange(step / 2, ln.length, step)
        if len(ts) == 0:
            continue
        pts = ln.p0[None, :] + ts[:, None] * ln.u[None, :]
        lo, hi = pts.min(axis=0) - ln.thickness, pts.max(axis=0) + ln.thickness
        near = [
            o
            for o in walls
            if (o.lo[:2] <= hi).all() and (o.hi[:2] >= lo).all() and o.name in ln.sources
        ]
        grid = np.zeros((len(zs), len(ts)), dtype=bool)
        for o in near:
            for zi, segs in enumerate(sections_of(o)):
                if segs is not None and len(segs):
                    grid[zi] |= _inside(segs, pts)
        if not grid.any():
            continue
        # open below a solid top: from the top down, a column is covered once it met solid
        covered = np.flip(np.logical_or.accumulate(np.flip(grid, axis=0), axis=0), axis=0)
        labels, n = ndimage.label(covered & ~grid)
        for k in range(1, n + 1):
            zi, ti = np.nonzero(labels == k)
            t0, t1 = ts[ti.min()] - step / 2, ts[ti.max()] + step / 2
            z0, z1 = zs[zi.min()] - step / 2, zs[zi.max()] + step / 2
            if t1 - t0 < 0.05 or z1 - z0 < 0.05:
                continue
            fill = len(zi) / ((ti.max() - ti.min() + 1) * (zi.max() - zi.min() + 1))
            out.append(
                {
                    "line": li,
                    "t0": float(max(0.0, t0)),
                    "t1": float(min(ln.length, t1)),
                    "sill": float(max(0.0, z0 - ground)),
                    "head": float(z1 - ground),
                    "rectangular": bool(fill > 0.95),
                }
            )
    return out


def _span_on(ln: _Line, verts: np.ndarray) -> tuple[float, float, float]:
    """``(t0, t1, lateral)``: where ``verts`` lie along ``ln`` and how far beside its midline."""
    rel = verts[:, :2] - ln.p0[None, :]
    t = rel @ ln.u
    n = np.array([-ln.u[1], ln.u[0]])
    lat = np.abs(rel @ n)
    return float(t.min()), float(t.max()), float(lat.max())


def _mullions(frames: list[SceneObject], ln: _Line, t0: float, t1: float, z0: float, z1: float):
    """Centres along ``ln`` of the frame members standing the full height ``z0..z1`` inside
    ``t0..t1`` -- what splits a glazed hole into bays."""
    if not frames or z1 - z0 < 0.2:
        return []
    occupied = None
    for z in (z0 + 0.1, (z0 + z1) / 2, z1 - 0.1):
        hits = np.zeros(int(math.ceil((t1 - t0) / 0.005)) + 1, dtype=bool)
        for f in frames:
            segs = section(f.verts, f.faces, z)
            if not len(segs):
                continue
            n = np.array([-ln.u[1], ln.u[0]])
            for s in segs:
                rel = s - ln.p0[None, :]
                lat = np.abs(rel @ n)
                if lat.max() > 0.5:
                    continue
                a, b = sorted(rel @ ln.u)
                ia, ib = int(math.floor((a - t0) / 0.005)), int(math.ceil((b - t0) / 0.005))
                ia, ib = max(0, ia), min(len(hits) - 1, ib)
                if ib >= ia:
                    hits[ia : ib + 1] = True
        occupied = hits if occupied is None else occupied & hits
    if occupied is None:
        return []
    from scipy import ndimage

    labels, n = ndimage.label(occupied)
    centres = []
    for k in range(1, n + 1):
        idx = np.nonzero(labels == k)[0]
        c = t0 + (idx.min() + idx.max() + 1) / 2 * 0.005
        if t0 + 0.05 < c < t1 - 0.05:
            centres.append(c)
    return centres


@dataclass
class _Opening:
    line: int
    t0: float
    t1: float
    sill: float
    head: float
    kind: str  # door | window
    sources: list
    leaves: int = 0
    glazed_leaf: bool = False
    notes: list = field(default_factory=list)


def fill_holes(
    hole_list: list[dict],
    lines: list[_Line],
    by_role: dict,
    tol: Tolerances,
    report: dict,
    claimed: set,
) -> list[_Opening]:
    """Turn each hole into the openings that fill it: doors where leaves stand, windows per bay."""
    border = tol.frame_border_m
    openings: list[_Opening] = []

    def in_hole(obj, ln, h):
        t0, t1, lat = _span_on(ln, obj.verts)
        overlap = min(t1, h["t1"]) - max(t0, h["t0"])
        return lat <= ln.thickness / 2 + 0.15 and overlap > 0.02, t0, t1

    for h in hole_list:
        ln = lines[h["line"]]
        leaves, panes, frames = [], [], []
        for role, objs in by_role.items():
            for obj in objs:
                ok, a, b = in_hole(obj, ln, h)
                if not ok:
                    continue
                item = (obj, max(a, h["t0"]), min(b, h["t1"]))
                if role == "door":
                    # a door is a leaf, or a pane the caller says is one
                    leaves.append(item)
                elif role == "window":
                    panes.append(item)
                elif role == "frame":
                    frames.append(obj)
        for obj in frames:
            claimed.add(obj.name)
        doors = []
        side_panes = []  # bays of a glazed leaf's pane beside the bay the door is in
        for obj, a, b in sorted(leaves, key=lambda x: x[1]):
            claimed.add(obj.name)
            top = float(obj.hi[2]) - h["ground"]
            bottom = float(obj.lo[2]) - h["ground"]
            pane = _shape_thin(obj) <= tol.max_pane_thickness and bottom > 0.02
            if pane:  # a glazed leaf: the bay it stands in, up to its glass and the frame border
                cuts = _mullions(frames, ln, a, b, max(bottom, h["sill"]), min(top, h["head"]))
                if cuts:  # one pane over several bays: the widest is the door, the rest glass
                    bays = list(zip([a, *cuts], [*cuts, b], strict=True))
                    widest = max(bays, key=lambda x: x[1] - x[0])
                    side_panes += [(obj, c0, c1) for c0, c1 in bays if (c0, c1) != widest]
                    a, b = widest
                a, b = max(h["t0"], a - border), min(h["t1"], b + border)
                top = min(h["head"], top + border)
            if doors and a <= doors[-1].t1 + 0.05:  # a second leaf beside the first: one opening
                d = doors[-1]
                d.t1, d.head, d.leaves = max(d.t1, b), max(d.head, top), d.leaves + 1
                d.sources.append(obj.name)
                d.glazed_leaf = d.glazed_leaf and pane
                continue
            doors.append(
                _Opening(h["line"], a, b, 0.0, min(top, h["head"]), "door", [obj.name], 1, pane)
            )
        # panes inside a leaf are its glazing, not a window
        rest = []
        for obj, a, b in panes:
            z0, z1 = float(obj.lo[2]) - h["ground"], float(obj.hi[2]) - h["ground"]
            host = next(
                (d for d in doors if a >= d.t0 - 0.01 and b <= d.t1 + 0.01 and z1 <= d.head + 0.01),
                None,
            )
            if host is not None:
                claimed.add(obj.name)
                host.notes.append(f"{obj.name} is glass in its leaf ({z0:.2f}-{z1:.2f} m)")
                host.sources.append(obj.name)
                continue
            rest.append((obj, a, b, z0, z1))
        for obj, a, b in side_panes:
            rest.append((obj, a, b, float(obj.lo[2]) - h["ground"], float(obj.hi[2]) - h["ground"]))
        windows = []
        for obj, a, b, z0, z1 in rest:
            claimed.add(obj.name)
            cuts = [h["t0"]] + _mullions(frames, ln, a, b, max(z0, h["sill"]), min(z1, h["head"]))
            cuts += [h["t1"]]
            sill = h["sill"] if z0 - border <= h["sill"] + border else z0 - border
            head = h["head"] if z1 + border >= h["head"] - border else z1 + border
            for c0, c1 in zip(cuts, cuts[1:], strict=False):
                lo_, hi_ = max(c0, a - border, h["t0"]), min(c1, b + border, h["t1"])
                for d in doors:  # beside a door, a window runs up to it
                    if lo_ < d.t1 and hi_ > d.t0:
                        if (lo_ + hi_) / 2 < (d.t0 + d.t1) / 2:
                            hi_ = min(hi_, d.t0)
                        else:
                            lo_ = max(lo_, d.t1)
                        if z1 > d.head + 0.1 and obj.name not in d.notes:
                            report["residuals"].append(
                                {
                                    "what": f"glass {obj.name} above door on line "
                                    f"{h['line'] + 1} ({d.head:.2f}-{min(z1, h['head']):.2f} m)",
                                    "why": "an opening over a door is not in the floorplan; "
                                    "the wall closes it",
                                }
                            )
                            d.notes.append(obj.name)
                if hi_ - lo_ < 2 * border + 0.02:
                    report["residuals"].append(
                        {
                            "what": f"bay of {obj.name} on line {h['line'] + 1} at "
                            f"{lo_:.2f}-{hi_:.2f} m, {hi_ - lo_:.2f} m wide",
                            "why": f"too narrow for a window inside the window plugin's "
                            f"{border:g} m frame: the wall closes it",
                        }
                    )
                    continue
                windows.append(_Opening(h["line"], lo_, hi_, sill, head, "window", [obj.name]))
        found = sorted(doors + _one_window_per_bay(windows), key=lambda o: o.t0)
        if not found and not panes and h["sill"] > 0.05:
            # above the floor no door can stand: an empty opening with a sill is a window opening
            openings.append(
                _Opening(h["line"], h["t0"], h["t1"], h["sill"], h["head"], "window", [])
            )
            report["residuals"].append(
                {
                    "what": f"hole on line {h['line'] + 1} at {h['t0']:.2f}-{h['t1']:.2f} m, "
                    f"{h['sill']:.2f}-{h['head']:.2f} m high, with no glass",
                    "why": "an opening above the floor: a window opening, which the window plugin "
                    "glazes",
                }
            )
            continue
        if not found:
            what = "glass" if panes else "nothing"
            openings.append(
                _Opening(h["line"], h["t0"], h["t1"], h["sill"], h["head"], "door", [], 0)
            )
            report["residuals"].append(
                {
                    "what": f"hole on line {h['line'] + 1} at {h['t0']:.2f}-{h['t1']:.2f} m, "
                    f"{h['sill']:.2f}-{h['head']:.2f} m high",
                    "why": f"{what} fills it: a bare opening",
                }
            )
            continue
        for o in found:  # what is left of the hole beside its fills is wall again
            o.t0, o.t1 = max(o.t0, h["t0"]), min(o.t1, h["t1"])
        covered = sum(o.t1 - o.t0 for o in found)
        if h["t1"] - h["t0"] - covered > 0.02:
            report["residuals"].append(
                {
                    "what": f"{h['t1'] - h['t0'] - covered:.2f} m of the "
                    f"{h['t1'] - h['t0']:.2f} m hole on line {h['line'] + 1} beside its fills",
                    "why": "a frame's jambs and mullions there: the wall closes it, the door and "
                    "window plugins' frames cover part of it",
                }
            )
        openings += found
    return openings


#: m: two windows of one hole overlapping by more than this fill one bay
_BAY_OVERLAP_M = 0.001


def _one_window_per_bay(windows: list[_Opening]) -> list[_Opening]:
    """Windows of one hole that overlap along its line made one: two panes in one bay (double
    glazing, or a thin mullion read as glass) are one window over the bay, from the lowest sill to
    the highest head."""
    out: list[_Opening] = []
    for w in sorted(windows, key=lambda o: o.t0):
        if out and w.t0 < out[-1].t1 - _BAY_OVERLAP_M:
            m = out[-1]
            m.t1, m.sill, m.head = max(m.t1, w.t1), min(m.sill, w.sill), max(m.head, w.head)
            m.sources += [s for s in w.sources if s not in m.sources]
            m.notes.append(f"{', '.join(w.sources)} is glass in the same bay as {m.sources[0]}")
            continue
        out.append(w)
    return out


def _wall_pieces_in_holes(objects, role, lines, hole_list, ground, storey):
    """``(name, line, what)`` of each object no rule fit that is wall in a hole: as deep across the
    line as the hole's wall is thick (within a third), across most of its width, from the floor (a
    parapet) or from the walls' top (a lintel). Its depth is read across the line, not as its
    footprint's short side: under an opening narrower than the wall is thick, that side is along
    the line."""
    out = []
    for o in objects:
        if role[o.name] != "":
            continue
        lo, hi = float(o.lo[2]) - ground, float(o.hi[2]) - ground
        for h in hole_list:
            ln = lines[h["line"]]
            t0, t1, lat = _span_on(ln, o.verts)
            span = min(t1, h["t1"]) - max(t0, h["t0"])
            if lat > ln.thickness / 2 + 0.02 or span < 0.9 * (h["t1"] - h["t0"]):
                continue
            depth = float(np.ptp((o.verts[:, :2] - ln.p0[None, :]) @ np.array([-ln.u[1], ln.u[0]])))
            if abs(depth - ln.thickness) > ln.thickness / 3:
                continue
            if lo <= 0.02 and hi < h["head"]:
                out.append((o.name, h["line"], "a parapet under an opening"))
                break
            if hi >= storey - 0.02 and lo > 0.05:
                out.append((o.name, h["line"], "a lintel over an opening"))
                break
    return out


def _shape_thin(obj: SceneObject) -> float:
    centred = obj.verts - obj.verts.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    return float(np.ptp(centred @ vt[2]))


# --- columns --------------------------------------------------------------------------------------


def column_entry(obj: SceneObject, cid: int) -> dict:
    """A column element from a prism: round when its outline is a circle, else its rectangle."""
    mid = (float(obj.lo[2]) + float(obj.hi[2])) / 2
    segs = section(obj.verts, obj.faces, mid)
    pts = segs.reshape(-1, 2) if len(segs) else obj.verts[:, :2]
    rect = _min_area_rect(pts)
    centre = rect["centre"]
    r = np.linalg.norm(rect["hull"] - centre[None, :], axis=1)
    if len(rect["hull"]) >= 12 and r.std() < 0.03 * r.mean():
        return {
            "id": cid,
            "x_m": _r1(centre[0]),
            "y_m": _r1(centre[1]),
            "diameter_m": _r1(2 * r.mean()),
        }
    yaw = rect["yaw"] % 180.0
    if yaw >= 90.0:  # a rectangle turned by 90 deg is the same with width and depth swapped
        yaw -= 90.0
        width, depth = rect["short"], rect["long"]
    else:
        width, depth = rect["long"], rect["short"]
    if yaw > 45.0:
        yaw -= 90.0
        width, depth = depth, width
    entry = {
        "id": cid,
        "x_m": _r1(centre[0]),
        "y_m": _r1(centre[1]),
        "width_m": _r1(width),
        "depth_m": _r1(depth),
    }
    if abs(yaw) > 0.05:
        entry["yaw_deg"] = round(yaw, 2)
    return entry


# --- the whole ------------------------------------------------------------------------------------


def _r(p) -> list:
    return [round(float(p[0]), 4), round(float(p[1]), 4)]


def _r1(x) -> float:
    return round(float(x), 4)


def convert(
    manifest: dict,
    objects: list[SceneObject],
    roles: dict | None = None,
    tol: Tolerances | None = None,
) -> Conversion:
    """The floorplan of the building in ``objects``, what fills its openings, and the report."""
    tol = tol or Tolerances()
    roles = roles or {}
    if not objects:
        raise ValueError("the scene has no objects")
    ground = float(manifest.get("ground_z", 0.0))
    role, why, storey, shapes = assign_roles(objects, roles, ground, tol)
    report: dict = {
        "source": manifest.get("name", ""),
        "ground_z": ground,
        "storey_m": storey,
        "tolerances": tol.as_dict(),
        "objects": [],
        "lines": [],
        "openings": [],
        "columns": [],
        "rebuilt": [],
        "ambiguous": [],
        "residuals": [],
        "not_mapped": [],
    }
    walls = [o for o in objects if role[o.name] == "wall"]
    if not walls:
        raise ValueError("no object of the scene is a wall: there is no floorplan to read")
    lines, unpaired = wall_lines(walls, tol)
    report["residuals"] += unpaired
    for o in walls:
        if not any(o.name in ln.sources for ln in lines):
            report["not_mapped"].append(
                {"object": o.name, "why": "a wall whose footprint gave no pair of facing sides"}
            )

    # walls lower than the storey: the floorplan has one wall height
    for o in walls:
        if abs(float(o.hi[2]) - ground - storey) > 0.02:
            report["residuals"].append(
                {
                    "what": f"wall {o.name} tops out at {float(o.hi[2]):.2f} m",
                    "why": f"the floorplan has one wall height, the storey's {storey:.2f} m",
                }
            )

    # holes, and what fills them
    hole_list = holes(walls, lines, ground, ground + storey + 0.01, tol)
    for h in hole_list:
        h["ground"] = ground
    # an object no rule fit that fills a hole's width at the wall's thickness, standing on the floor
    # (a parapet) or hanging from the top (a lintel), is part of the wall: the hole ends at it
    pieces = _wall_pieces_in_holes(objects, role, lines, hole_list, ground, storey)
    if pieces:
        for name, li, what in pieces:
            role[name] = "wall"
            why[name] = f"{what}: as thick as wall line {li + 1}, across its opening"
            if name not in lines[li].sources:
                lines[li].sources.append(name)
        walls = [o for o in objects if role[o.name] == "wall"]
        hole_list = holes(walls, lines, ground, ground + storey + 0.01, tol)
        for h in hole_list:
            h["ground"] = ground
    # an object no rule fit that stands in a hole is that hole's frame
    for o in objects:
        if role[o.name] != "":
            continue
        for h in hole_list:
            ln = lines[h["line"]]
            t0, t1, lat = _span_on(ln, o.verts)
            if lat <= ln.thickness / 2 + 0.15 and min(t1, h["t1"]) - max(t0, h["t0"]) > 0.02:
                role[o.name], why[o.name] = "frame", "it stands in a hole of a wall: a frame"
                break
    by_role = {r: [o for o in objects if role[o.name] == r] for r in ("door", "window", "frame")}
    claimed: set = set()
    openings = fill_holes(hole_list, lines, by_role, tol, report, claimed)

    # a pane standing on the floor at door height in a hole with no leaf: a glazed door or not?
    for o in openings:
        said = any(role.get(src) == "door" for src in o.sources)  # a side bay of a door's pane
        if (
            not said
            and o.kind == "window"
            and o.sill <= 0.1
            and 1.8 <= o.head <= 2.4
            and o.t1 - o.t0 <= 1.5
        ):
            report["ambiguous"].append(
                {
                    "opening": o.sources,
                    "what": f"glass from {o.sill:.2f} to {o.head:.2f} m, {o.t1 - o.t0:.2f} m wide, "
                    "with no leaf",
                    "why": "a glazed door or fixed glazing: geometry cannot tell; it is a window "
                    "unless --roles names the pane a door",
                }
            )

    # the floorplan
    fp_lines = []
    for i, ln in enumerate(lines, start=1):
        fp_lines.append(
            {
                "id": i,
                "x0_m": _r1(ln.p0[0]),
                "y0_m": _r1(ln.p0[1]),
                "x1_m": _r1(ln.p1[0]),
                "y1_m": _r1(ln.p1[1]),
                "thickness_m": round(ln.thickness, 3),
            }
        )
        report["lines"].append(
            {
                "id": i,
                "from": list(ln.sources),
                "thickness_m": round(ln.thickness, 3),
                "tapered": ln.tapered,
            }
        )
        if ln.tapered:
            report["residuals"].append(
                {
                    "what": f"line {i} of {', '.join(ln.sources)}",
                    "why": "a wedge: its sides are not parallel, it is one line at its mean "
                    f"thickness {ln.thickness:.3f} m",
                }
            )
    doors, doors_map = [], {}
    for o in sorted(openings, key=lambda o: (o.line, o.t0)):
        ln = lines[o.line]
        width = o.t1 - o.t0
        if width < 0.1:
            report["residuals"].append(
                {
                    "what": f"{o.kind} on line {o.line + 1} at {o.t0:.2f}-{o.t1:.2f} m, "
                    f"{width:.2f} m wide" + (f", from {', '.join(o.sources)}" if o.sources else ""),
                    "why": "too narrow to be an opening (under 0.1 m): the wall closes it",
                }
            )
            continue
        did = len(doors) + 1
        entry = {
            "id": did,
            "line_id": o.line + 1,
            "t": round(float((o.t0 + o.t1) / 2 / ln.length), 4),
            "width_m": round(float(width), 3),
            "height_m": round(float(min(o.head, storey)), 3),
        }
        if o.sill > 0.005:
            entry["sill_m"] = round(float(o.sill), 3)
        if o.kind == "window":
            entry["kind"] = "window"
        elif o.leaves == 0:
            doors_map[str(did)] = {"leaf": False}
        elif o.glazed_leaf:
            doors_map[str(did)] = {"model": "door_glass"}
        else:  # a leaf door, said so: the generator's default door (its hinge is not in a mesh)
            doors_map[str(did)] = {}
        doors.append(entry)
        rec = {"id": did, "kind": o.kind, "from": o.sources}
        if o.leaves > 1:
            rec["leaves"] = o.leaves
            report["residuals"].append(
                {
                    "what": f"door {did}: {o.leaves} leaves in one opening",
                    "why": "the door plugin hangs one leaf per opening; it hangs one as wide",
                }
            )
        if o.notes:
            rec["notes"] = list(o.notes)
        report["openings"].append(rec)
    columns = []
    for o in objects:
        if role[o.name] == "column":
            entry = column_entry(o, len(columns) + 1)
            columns.append(entry)
            report["columns"].append({"id": entry["id"], "from": o.name})

    # everything else: rebuilt, ignored, or not mapped -- and why
    for o in objects:
        r = role[o.name]
        rec = {"name": o.name, "role": r or None, "why": why[o.name]}
        report["objects"].append(rec)
        if r == "floor":
            report["rebuilt"].append({"object": o.name, "by": "the generator's floor"})
        elif r == "frame" and o.name in claimed:
            report["rebuilt"].append(
                {"object": o.name, "by": "the door and window plugins' frames"}
            )
        elif r in ("door", "window") and o.name not in claimed:
            report["not_mapped"].append({"object": o.name, "why": f"a {r} in no hole of a wall"})
        elif r == "frame" and o.name not in claimed:
            report["not_mapped"].append({"object": o.name, "why": "a frame in no hole of a wall"})
        elif r == "":
            report["not_mapped"].append({"object": o.name, "why": why[o.name]})
    floorplan = stamp_sketch(
        {
            "comment": "",
            "description": f"converted from the meshes of scene {manifest.get('name', '')!r}",
            "rooms": [],
            "lines": fp_lines,
            "doors": doors,
            **({"columns": columns} if columns else {}),
            "markers": [],
        }
    )
    check_sketch(floorplan, "converted floorplan")
    # what the generator would refuse is a converter fault, not the caller's: fail loud
    resolve_openings(fp_lines, doors, 2.0)
    wall_pieces(fp_lines, doors, storey, 2.0, thickness=0.1)
    return Conversion(floorplan=floorplan, doors_map=doors_map, report=report)
