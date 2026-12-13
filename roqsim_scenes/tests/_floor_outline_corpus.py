# SPDX-License-Identifier: Apache-2.0
"""The plans ``--floor outline`` is tested on: named cases, and closed polygons drawn at random.

Shared by the outline-floor tests. A plan is a list of floorplan ``lines`` (metres, y-up), each with
its own ``thickness_m``. The named cases are closed plans (acute corners, thick and thin walls,
a wall lining an outer wall, two buildings, each at five rotations) and walls run on past a corner;
:func:`random_plans` draws closed polygons from a fixed seed, within the bounds
:func:`check_random_plan` states.
"""

from __future__ import annotations

import math
import random

#: m: the fin limit the corpus is drawn for: a corner's wedge stays within it (:func:`wedge_bound`).
#: The tool states the same number as ``_FIN_LIMIT_M``; a test keeps the two equal.
FIN_LIMIT_M = 2.6

#: The seed the random corpus is drawn from.
SEED = 20261212

#: deg: the sharpest corner the corpus holds.
MIN_ANGLE_DEG = 10.0


def line(i, a, b, t=0.2):
    return {"id": i, "x0_m": a[0], "y0_m": a[1], "x1_m": b[0], "y1_m": b[1], "thickness_m": t}


def poly(points, t=0.2, first_id=1):
    """A closed polygon of walls, one line per edge, ``t`` thick (one number, or one per edge)."""
    n = len(points)
    ts = t if isinstance(t, (list, tuple)) else [t] * n
    return [line(first_id + k, points[k], points[(k + 1) % n], ts[k]) for k in range(n)]


def rotated(lines, degrees, about=(0.0, 0.0)):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))

    def rot(x, y):
        x, y = x - about[0], y - about[1]
        return round(about[0] + c * x - s * y, 6), round(about[1] + s * x + c * y, 6)

    out = []
    for ln in lines:
        x0, y0 = rot(ln["x0_m"], ln["y0_m"])
        x1, y1 = rot(ln["x1_m"], ln["y1_m"])
        out.append({**ln, "x0_m": x0, "y0_m": y0, "x1_m": x1, "y1_m": y1})
    return out


def shifted(lines, dx, dy=0.0, first_id=None):
    out = []
    for k, ln in enumerate(lines):
        moved = {**ln, "x0_m": ln["x0_m"] + dx, "x1_m": ln["x1_m"] + dx}
        moved.update(y0_m=ln["y0_m"] + dy, y1_m=ln["y1_m"] + dy)
        if first_id is not None:
            moved["id"] = first_id + k
        out.append(moved)
    return out


def traced_half_width(t):
    """m: half the width a wall ``t`` thick is traced at: at least a cell and a half (7.5 cm) wide,
    then grown by a 5 cm cell each side."""
    return max(t, 0.075) / 2 + 0.05


def wedge_bound(theta_deg, t):
    """m: how far the corner of two walls up to ``t`` thick, meeting at ``theta_deg``, reaches from
    its room at most, as the 5 cm trace measures it: from the room's tip, blunted by half a cell, to
    where the traced walls meet, ``(h + 0.025) / sin(theta / 2)``, then across them, ``2 h``, and a
    cell's slack of the walk, 0.1 m (``h``: :func:`traced_half_width`)."""
    h = traced_half_width(t)
    return (h + 0.025) / math.sin(math.radians(theta_deg) / 2) + 2 * h + 0.1


def thickest_wall(theta_deg, limit=FIN_LIMIT_M):
    """m: the thickest wall, to the mm below, whose corner of ``theta_deg`` stays within ``limit``
    by :func:`wedge_bound`; 0 where even the thinnest does not."""
    s = math.sin(math.radians(theta_deg) / 2)
    t = (limit - 0.2 - 0.075 / s) / (0.5 / s + 1)
    if t < 0.075:
        return 0.075 if wedge_bound(theta_deg, 0.075) <= limit else 0.0
    return math.floor(t * 1000) / 1000


def acute(theta_deg, t, short=False):
    """A triangle with a corner of ``theta_deg`` at the origin, its arms 8 m long. ``short``: each
    arm is drawn as a 0.6 m wall at the corner and the rest, end to end."""
    u = (math.cos(math.radians(theta_deg)), math.sin(math.radians(theta_deg)))
    far = (8 * u[0], 8 * u[1])
    if not short:
        return poly([(0, 0), (8, 0), far], t)
    return poly([(0, 0), (0.6, 0), (8, 0), far, (0.6 * u[0], 0.6 * u[1])], t)


# a 6 m square room and an L of two wings, so the bounding rectangle's north-east is outside
BOX = poly([(0, 0), (6, 0), (6, 6), (0, 6)])
L_ROOM = poly([(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)], [0.3, 0.3, 0.2, 0.2, 0.3, 0.3])


def _buildings(n=4, size=4.0, street=1.1):
    out = []
    for i in range(n):
        for j in range(n):
            x, y = i * (size + street), j * (size + street)
            sq = [(x, y), (x + size, y), (x + size, y + size), (x, y + size)]
            out += poly(sq, 0.2, first_id=len(out) + 1)
    return out


def _run_on(past=1.2):
    """A box whose west wall runs on ``past`` m beyond the south-west corner."""
    return [*BOX[:3], line(4, (0, 6), (0, -past))]


def _base_plans():
    plans = {
        "l_room": L_ROOM,
        "box": BOX,
        "triangle": poly([(0, 0), (8, 0), (1, 5)]),
        "corners_of_45_degrees": poly([(0, 0), (8, 0), (4, 4)]),
        "trapezoid": poly([(0, 0), (10, 0), (7, 4), (3, 4)]),
        "diagonal_partition": [*BOX, line(5, (0, 0), (6, 6), 0.12)],
        "buildings_4x4": _buildings(),
        "thin_walls_5cm": poly([(0, 0), (6, 0), (6, 6), (0, 6)], 0.05),
        "thin_walls_2cm": [dict(ln, thickness_m=0.02) for ln in L_ROOM],
        "thick_walls_45cm": poly([(0, 0), (6, 0), (6, 6), (0, 6)], 0.45),
        "mixed_thickness_corner": poly([(0, 0), (6, 0), (6, 6), (0, 6)], [0.05, 0.3, 0.05, 0.3]),
        "lining_outside_an_outer_wall": [*BOX, line(5, (0.5, -0.2), (5.5, -0.2))],
        "two_buildings_apart": [*BOX, *shifted(BOX, 9, first_id=5)],
    }
    for theta in (10, 12, 15):
        t = thickest_wall(theta)
        plans[f"acute_{theta}deg_{t:g}m"] = acute(theta, t)
        plans[f"acute_{theta}deg_short_walls_{t:g}m"] = acute(theta, t, short=True)
        plans[f"acute_{theta}deg_5cm"] = acute(theta, 0.05)
    return plans


ROTATIONS = (0, 10, 22.5, 30, 45)


def _with_rotations(plans):
    out = {}
    for name, lines in plans.items():
        for deg in ROTATIONS:
            out[f"{name}@{deg:g}" if deg else name] = rotated(lines, deg, about=(0.013, 0.031))
    return out


#: Closed plans, every wall bordering a room and every corner within the fin limit, at every
#: rotation: the outline floor builds each of them.
CLOSED_PLANS = _with_rotations(_base_plans())

#: Plans with a wall run on past a corner, within the fin limit: the outline floor builds each.
RUN_ON = _with_rotations(
    {
        **{f"run_on_{p:g}m": _run_on(p) for p in (0.3, 0.9, 1.2)},
        # a 0.97 m wall continuing the south wall past the corner, its midline 9 cm off the other's
        "stepping_down_unjoined_at_a_corner": [
            *poly([(0, 0), (6, 0), (6, 6), (0, 6)], 0.38),
            line(5, (6.0, -0.09), (6.97, -0.09)),
        ],
    }
)


# --- the random corpus ---------------------------------------------------------------------------


def _distance(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    n2 = dx * dx + dy * dy
    t = 0.0 if n2 == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / n2))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def _cross(p, q, a, b):
    def side(u, v, w):
        return (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])

    return side(p, q, a) * side(p, q, b) < 0 and side(a, b, p) * side(a, b, q) < 0


def _segment_gap(e, f):
    (p, q), (a, b) = e, f
    if _cross(p, q, a, b):
        return 0.0
    return min(_distance(p, a, b), _distance(q, a, b), _distance(a, p, q), _distance(b, p, q))


def corner_angles(points):
    """deg: the angle between the two walls at each corner of a closed polygon, 0 to 180."""
    n = len(points)
    out = []
    for k in range(n):
        a, b, c = points[k - 1], points[k], points[(k + 1) % n]
        u, v = (a[0] - b[0], a[1] - b[1]), (c[0] - b[0], c[1] - b[1])
        out.append(
            abs(math.degrees(math.atan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1])))
        )
    return out


def check_random_plan(lines, t_max):
    """The bounds a random plan keeps, or the first it breaks, as a string (``""``: none).

    A closed polygon of 3 to 12 corners, every corner at least ``MIN_ANGLE_DEG``, every wall at
    least 0.6 m long, walls that do not meet at a corner at least 1 m apart and never crossing,
    every wall 0.05 m to ``t_max`` thick, and at least 2 m² left inside the walls: the polygon's
    area less the band each wall covers, its half thickness and a 5 cm cell of the trace along it."""
    n = len(lines)
    if not 3 <= n <= 12:
        return f"{n} corners"
    points = [(ln["x0_m"], ln["y0_m"]) for ln in lines]
    for k, ln in enumerate(lines):
        nxt = lines[(k + 1) % n]
        if (ln["x1_m"], ln["y1_m"]) != (nxt["x0_m"], nxt["y0_m"]):
            return f"line {ln['id']} does not end where the next starts"
        if not 0.05 <= ln["thickness_m"] <= t_max:
            return f"line {ln['id']} is {ln['thickness_m']} m thick"
        if math.dist((ln["x0_m"], ln["y0_m"]), (ln["x1_m"], ln["y1_m"])) < 0.6:
            return f"line {ln['id']} is shorter than 0.6 m"
    if min(corner_angles(points)) < MIN_ANGLE_DEG:
        return f"a corner of {min(corner_angles(points)):.1f} deg"
    area = (
        abs(
            sum(
                p[0] * q[1] - q[0] * p[1]
                for p, q in zip(points, points[1:] + points[:1], strict=True)
            )
        )
        / 2
    )
    band = sum(
        math.dist((ln["x0_m"], ln["y0_m"]), (ln["x1_m"], ln["y1_m"]))
        * (ln["thickness_m"] / 2 + 0.05)
        for ln in lines
    )
    if area - band < 2.0:
        return f"{area - band:.2f} m² inside the walls"
    edges = [(points[k], points[(k + 1) % n]) for k in range(n)]
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if _segment_gap(edges[i], edges[j]) < 1.0:
                return f"lines {lines[i]['id']} and {lines[j]['id']} closer than 1 m"
    return ""


def random_plans(count, t_max=None, seed=SEED):
    """``count`` closed polygons drawn from ``seed``: star-shaped round a random centre, each in the
    bounds :func:`check_random_plan` states, each wall's thickness drawn on its own, turned and set
    off at random. ``t_max`` defaults to the thickest wall a corner of ``MIN_ANGLE_DEG`` allows."""
    t_max = thickest_wall(MIN_ANGLE_DEG) if t_max is None else t_max
    rng = random.Random(seed)
    plans = []
    while len(plans) < count:
        n = rng.randint(3, 12)
        angles = sorted(rng.uniform(0, 2 * math.pi) for _ in range(n))
        radii = [rng.uniform(2.0, 10.0) for _ in range(n)]
        cx, cy = rng.uniform(-20, 20), rng.uniform(-20, 20)
        points = [
            (round(cx + r * math.cos(a), 4), round(cy + r * math.sin(a), 4))
            for a, r in zip(angles, radii, strict=True)
        ]
        thick = [round(rng.uniform(0.05, t_max), 3) for _ in range(n)]
        lines = poly(points, thick)
        if not check_random_plan(lines, t_max):
            plans.append(lines)
    return plans
