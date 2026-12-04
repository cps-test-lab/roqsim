# SPDX-License-Identifier: Apache-2.0
"""The 2D geometry of a floorplan sketch -- one answer, for everything that reads one.

A floorplan JSON (metres, y-up: ``{version, comment, description, rooms, lines, doors, columns,
markers}``, checked by :func:`check_sketch`) is read by several things that must agree about it: what builds the walls, what draws the plan view, what bakes
a mesh. Where a doorway is has one answer, so the arithmetic lives here rather than in any of them
-- an opening one cuts and another draws differently would make a preview lie about the world it
claims to show, and neither would look wrong on its own.

In core for that reason, beside :mod:`roqsim.floorplan_collision`: a fact about a layout is not the
property of whichever package happened to need it first.

Pure metric geometry over the JSON: no MuJoCo, no meshes, no plotting, no numpy.

The room reconstruction (:func:`room_polygons`) chains a room's unordered ``line_ids`` into a closed
loop. Coverage regions are reconstructed the same way, with a z-banded region type on top.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .document import check_version, refuse_unknown_keys

# --- the document ------------------------------------------------------------------------------

#: The sketch version this code reads, stated with a top-level ``version:`` (absent is 1). Bumped
#: when a key is added, renamed or changes meaning, so a reader that predates it refuses the sketch by
#: its version rather than by a key it has never heard of. Version 2 added a line's ``thickness_m``
#: and the ``columns`` list, version 3 the top-level ``floor``; an older sketch is still read. A
#: sketch is written at the least version that states it (:func:`sketch_version`).
SKETCH_VERSION = 3

#: The keys each version after the first added: ``(level, key)``, the level ``None`` for the top.
_ADDED_IN = {2: ((None, "columns"), ("lines", "thickness_m")), 3: ((None, "floor"),)}

#: What a sketch's ``floor`` says the floor (and a ceiling) covers: the walls' bounding rectangle, or
#: what they enclose. Absent, the generator takes the outline where the walls enclose their rooms.
FLOOR_KINDS = ("rect", "outline")

#: Every key a sketch carries, by level. A key outside these is refused: nothing reads it, so a
#: misspelt ``width_m`` would otherwise build the default door.
SKETCH_KEYS = frozenset(
    {"version", "comment", "description", "floor", "rooms", "lines", "doors", "columns", "markers"}
)
SKETCH_ITEM_KEYS = {
    "rooms": frozenset({"id", "name", "line_ids", "description"}),
    "lines": frozenset({"id", "x0_m", "y0_m", "x1_m", "y1_m", "thickness_m"}),
    "doors": frozenset({"id", "line_id", "t", "width_m", "height_m", "sill_m", "kind"}),
    "columns": frozenset({"id", "x_m", "y_m", "width_m", "depth_m", "yaw_deg", "diameter_m"}),
    "markers": frozenset({"id", "x_m", "y_m", "comment", "in_room", "yaw_deg"}),
}


def sketch_version(sketch: dict) -> int:
    """The least version that states *sketch*: the newest whose keys it uses, else 1. A floorplan
    that uses no key a later version added stays readable by a roqsim that predates that version."""
    for version in sorted(_ADDED_IN, reverse=True):
        for level, key in _ADDED_IN[version]:
            if level is None and key in sketch:
                return version
            if level is not None and any(key in item for item in sketch.get(level) or []):
                return version
    return 1


def stamp_sketch(sketch: dict) -> dict:
    """*sketch* with ``version`` first, at the least version that states it
    (:func:`sketch_version`), as every writer emits it."""
    rest = {k: v for k, v in sketch.items() if k != "version"}
    return {"version": sketch_version(rest), **rest}


def check_sketch(sketch: dict, where: str) -> int:
    """Return the sketch's version, refusing a newer one or a key no reader reads, at every level."""
    if not isinstance(sketch, dict):
        raise ValueError(f"{where}: a floorplan sketch is a mapping, not {type(sketch).__name__}")
    # The version first: a newer sketch's new keys are its version's, not typos.
    version = check_version(
        sketch, "version", reads=SKETCH_VERSION, document="floorplan sketch", where=where
    )
    refuse_unknown_keys(sketch, SKETCH_KEYS, where)
    for level, known in SKETCH_ITEM_KEYS.items():
        for i, item in enumerate(sketch.get(level) or []):
            refuse_unknown_keys(item, known, f"{where}: {level}[{i}]")
    for i, line in enumerate(sketch.get("lines") or []):
        if "thickness_m" in line:
            _positive(line["thickness_m"], f"{where}: lines[{i}]: thickness_m")
    for i, col in enumerate(sketch.get("columns") or []):
        _check_column(col, f"{where}: columns[{i}]")
    if "floor" in sketch and sketch["floor"] not in FLOOR_KINDS:
        raise ValueError(
            f"{where}: floor is {sketch['floor']!r}; it is one of {', '.join(FLOOR_KINDS)}"
        )
    return version


def _positive(value, where: str) -> float:
    """``value`` as a finite number above 0, or a ``ValueError`` naming ``where``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where} is {value!r}, not a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{where} is {value!r}; it must be a finite number above 0")
    return float(value)


def _check_column(col: dict, where: str) -> None:
    """A column is a rectangle (``width_m`` and ``depth_m``, optional ``yaw_deg``) or round
    (``diameter_m``), never both and never neither, placed at ``x_m``, ``y_m`` with an ``id``."""
    for key in ("id", "x_m", "y_m"):
        if key not in col:
            raise ValueError(f"{where}: a column needs '{key}'")
    for key in ("x_m", "y_m", "yaw_deg"):
        if key in col and (
            isinstance(col[key], bool)
            or not isinstance(col[key], (int, float))
            or not math.isfinite(col[key])
        ):
            raise ValueError(f"{where}: {key} is {col[key]!r}, not a finite number")
    rect = [k for k in ("width_m", "depth_m") if k in col]
    if "diameter_m" in col:
        if rect or "yaw_deg" in col:
            raise ValueError(
                f"{where}: a round column (diameter_m) takes no "
                f"{', '.join(rect + (['yaw_deg'] if 'yaw_deg' in col else []))}; a column is round "
                f"or a rectangle, not both"
            )
        _positive(col["diameter_m"], f"{where}: diameter_m")
        return
    if len(rect) != 2:
        raise ValueError(
            f"{where}: a column is a rectangle (width_m and depth_m) or round (diameter_m); "
            f"it states {', '.join(rect) or 'neither'}"
        )
    for key in rect:
        _positive(col[key], f"{where}: {key}")


def line_thickness(line: dict, default: float) -> float:
    """A wall line's thickness: its own ``thickness_m``, else ``default`` (the caller's
    ``--wall-thickness``)."""
    return float(line.get("thickness_m", default))


#: Sides of the prism a round column is built and drawn as.
ROUND_COLUMN_SIDES = 24


def column_footprint(col: dict) -> list[tuple[float, float]]:
    """A column's footprint, counter-clockwise: its rectangle turned by ``yaw_deg`` (``width_m``
    along its own x), or a round column as a ``ROUND_COLUMN_SIDES``-gon inscribed in its circle."""
    x, y = float(col["x_m"]), float(col["y_m"])
    if "diameter_m" in col:
        r = float(col["diameter_m"]) / 2
        n = ROUND_COLUMN_SIDES
        return [
            (x + r * math.cos(2 * math.pi * k / n), y + r * math.sin(2 * math.pi * k / n))
            for k in range(n)
        ]
    hw, hd = float(col["width_m"]) / 2, float(col["depth_m"]) / 2
    yaw = math.radians(float(col.get("yaw_deg", 0.0)))
    c, s = math.cos(yaw), math.sin(yaw)
    return [
        (x + c * u - s * v, y + s * u + c * v)
        for u, v in ((-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd))
    ]


# --- walls and openings --------------------------------------------------------------------------

_MIN_WALL_STUB_M = 0.05  # solid wall pieces shorter than this are dropped rather than built


def line_segments(lines: list[dict]) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Each structured wall line as an ``((x0,y0),(x1,y1))`` segment -- one wall box each.

    Lines are independent (corners are not shared), so this is a straight unpacking, not a polygon.
    """
    return [
        ((float(x["x0_m"]), float(x["y0_m"])), (float(x["x1_m"]), float(x["y1_m"]))) for x in lines
    ]


def cut_openings(length: float, openings: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Solid sub-intervals ``(t0, t1)`` of a wall of ``length`` after cutting door openings.

    ``openings`` are ``(centre_t_m, width_m)`` along the wall. Overlapping openings merge; stubs
    shorter than ``_MIN_WALL_STUB_M`` vanish (a 3 cm sliver of wall is a mesh artifact, not a wall).
    """
    spans = sorted((t - w / 2, t + w / 2) for t, w in openings)
    out, cur = [], 0.0
    for s0, s1 in spans:
        if s0 - cur >= _MIN_WALL_STUB_M:
            out.append((cur, s0))
        cur = max(cur, s1)
    if length - cur >= _MIN_WALL_STUB_M:
        out.append((cur, length))
    return out


#: What fills an opening: a ``door`` (the default) or a ``window``. The geometry is the same for
#: both -- a hole from ``sill_m`` to ``height_m`` -- so the kind only decides what a builder puts in it.
OPENING_KINDS = ("door", "window")

#: m: a head may reach this far past the wall top.
_OPENING_TOL_M = 1e-9
#: m: how far two openings on one line may run into each other before they are refused. A drawn
#: sketch stores ``t`` rounded, which can leave two openings that met a fraction of this apart.
_OPENING_OVERLAP_M = 0.001


@dataclass
class Opening:
    """One opening, resolved onto its wall: metres along the wall, not a fraction.

    It is cut from ``sill_m`` (its bottom, 0 = from the floor) up to ``height_m`` (its head, measured
    from the floor), so the wall stays below the sill and above the head.
    """

    door_id: int | None
    t_m: float  # centre, measured from the wall's (x0,y0) end
    width_m: float
    height_m: float  # the head: the top of the opening above the floor
    sill_m: float = 0.0  # the bottom of the opening above the floor
    kind: str = "door"

    @property
    def span(self) -> tuple[float, float]:
        return (self.t_m - self.width_m / 2, self.t_m + self.width_m / 2)


def resolve_openings(
    lines: list[dict], doors: list[dict], opening_h: float
) -> list[tuple[int, Opening]]:
    """Each entry of ``doors`` as ``(line index, Opening)``, in the order of ``doors``.

    An opening names its line by ``line_id`` and its centre by ``t`` (0..1) along it -- no
    nearest-wall guessing; the centre is clamped so the whole width stays on the wall. Its head is
    ``height_m`` if it sets one, else ``opening_h``; its sill is ``sill_m`` (default 0). A
    ``ValueError`` names the opening when it cannot be cut as stated: an unknown line or ``kind``, a
    value that is not a finite number, a width not above 0, a line shorter than the opening, a sill below the floor or not below the head, or two openings
    overlapping on one line by more than 1 mm. An opening that cannot be cut must not silently vanish or merge.
    """
    by_id = {int(x["id"]): i for i, x in enumerate(lines)}
    out: list[tuple[int, Opening]] = []
    for d in doors:
        did = d.get("id", "?")
        try:
            line_id, t, width = int(d["line_id"]), float(d["t"]), float(d.get("width_m", 0.9))
            head = float(d.get("height_m", opening_h))
            sill = float(d.get("sill_m", 0.0))
        except (TypeError, ValueError) as err:
            raise ValueError(f"door {did}: {err}") from None
        if not all(math.isfinite(v) for v in (t, width, head, sill)):
            raise ValueError(f"door {did}: t, width_m, height_m and sill_m must be finite numbers")
        if width <= 0:
            raise ValueError(f"door {did}: width_m {width:g} is not a width")
        kind = d.get("kind", "door")
        if kind not in OPENING_KINDS:
            raise ValueError(f"door {did}: kind {kind!r} is not one of {', '.join(OPENING_KINDS)}")
        if line_id not in by_id:
            raise ValueError(f"door {did} references line {line_id}, which does not exist")
        if sill < 0:
            raise ValueError(f"door {did}: sill_m {sill:g} is below the floor")
        if sill >= head:
            raise ValueError(
                f"door {did}: sill_m {sill:g} m is not below its head (height_m {head:g} m)"
            )
        idx = by_id[line_id]
        (x0, y0), (x1, y1) = (
            (lines[idx]["x0_m"], lines[idx]["y0_m"]),
            (lines[idx]["x1_m"], lines[idx]["y1_m"]),
        )
        length = math.hypot(x1 - x0, y1 - y0)
        if length < width:
            raise ValueError(
                f"door {did} needs a {width:g} m wall but line {line_id} is {length:.2f} m"
            )
        t_m = min(
            max(t * length, width / 2), length - width / 2
        )  # keep the opening inside the wall
        out.append(
            (
                idx,
                Opening(
                    door_id=d.get("id"),
                    t_m=t_m,
                    width_m=width,
                    height_m=head,
                    sill_m=sill,
                    kind=kind,
                ),
            )
        )
    _meet_or_refuse_overlaps(lines, out)
    return out


def _meet_or_refuse_overlaps(lines: list[dict], openings: list[tuple[int, Opening]]) -> None:
    """Raise when two openings on one line overlap by more than ``_OPENING_OVERLAP_M``; two that
    overlap by less are made to meet, the later one starting where the earlier ends, so no two
    pieces cut over them share a face."""
    per_line: dict[int, list[Opening]] = {}
    for idx, op in openings:
        per_line.setdefault(idx, []).append(op)
    for idx, ops in per_line.items():
        ops = sorted(ops, key=lambda o: o.span[0])
        for a, b in zip(ops, ops[1:], strict=False):
            if b.span[0] < a.span[1] - _OPENING_OVERLAP_M:
                raise ValueError(
                    f"doors {a.door_id} and {b.door_id} overlap on line {lines[idx]['id']}: "
                    f"{a.span[0]:.2f}..{a.span[1]:.2f} m and {b.span[0]:.2f}..{b.span[1]:.2f} m"
                )
            if b.span[0] < a.span[1]:
                start, end = a.span[1], b.span[1]
                b.t_m, b.width_m = (start + end) / 2, end - start


def assign_doors(
    lines: list[dict], doors: list[dict], opening_h: float
) -> dict[int, list[tuple[float, float, float]]]:
    """Group each door's opening onto the wall (line): ``{line index: [(t_m, width, head)]}``.

    The plan-view summary of :func:`resolve_openings`, which says what is refused.
    """
    per_seg: dict[int, list[tuple[float, float, float]]] = {}
    for idx, op in resolve_openings(lines, doors, opening_h):
        per_seg.setdefault(idx, []).append((op.t_m, op.width_m, op.height_m))
    return per_seg


@dataclass
class WallPlan:
    """A drawn wall line in plan view: its solid pieces and the openings cut out of it."""

    line_id: int
    p0: tuple[float, float]
    p1: tuple[float, float]
    length: float
    solid: list[tuple[float, float]] = field(default_factory=list)  # (t0, t1) metres along the wall
    openings: list[Opening] = field(default_factory=list)
    thickness: float = 0.1  # the line's own thickness_m, else the caller's default
    #: How far the wall runs on past its start and its end where it closes a corner, as
    #: :func:`wall_pieces` builds it.
    reach: tuple[float, float] = (0.0, 0.0)

    def point_at(self, t: float) -> tuple[float, float]:
        """The world point ``t`` metres along the wall from ``p0``."""
        ux, uy = self.direction
        return (self.p0[0] + ux * t, self.p0[1] + uy * t)

    @property
    def direction(self) -> tuple[float, float]:
        (x0, y0), (x1, y1) = self.p0, self.p1
        return ((x1 - x0) / self.length, (y1 - y0) / self.length)


def plan_walls(
    lines: list[dict], doors: list[dict], opening_h: float = 2.0, thickness: float = 0.1
) -> list[WallPlan]:
    """Every wall line with its openings cut out -- the plan-view counterpart of ``wall_pieces``.

    Same arithmetic the world generator bakes (:func:`resolve_openings` + :func:`cut_openings`),
    reduced to 2D: no lintels, no z. Every opening, a window above a sill included, is a gap in the
    plan. ``opening_h`` is only the fallback head for an opening that does not set ``height_m``, and
    is carried so a caller can tell a door-height opening from a full-height one. Each wall carries
    its thickness (the line's ``thickness_m``, else ``thickness``) and how far it runs on past each
    end to close a corner, so a plan closes its corners as the world does.
    """
    per_seg: dict[int, list[Opening]] = {}
    for idx, op in resolve_openings(lines, doors, opening_h):
        per_seg.setdefault(idx, []).append(op)

    out: list[WallPlan] = []
    segs = line_segments(lines)
    reach = _corner_extensions(segs, [line_thickness(line, thickness) for line in lines])
    for idx, ((x0, y0), (x1, y1)) in enumerate(segs):
        length = math.hypot(x1 - x0, y1 - y0)
        if length <= 0:
            raise ValueError(f"degenerate wall line {lines[idx].get('id', '?')} (zero length)")
        openings = per_seg.get(idx, [])
        out.append(
            WallPlan(
                line_id=int(lines[idx]["id"]),
                p0=(float(x0), float(y0)),
                p1=(float(x1), float(y1)),
                length=length,
                solid=cut_openings(length, [(o.t_m, o.width_m) for o in openings]),
                openings=openings,
                thickness=line_thickness(lines[idx], thickness),
                reach=reach[idx],
            )
        )
    return out


def bounds(lines: list[dict]) -> tuple[float, float, float, float]:
    """``(xmin, ymin, xmax, ymax)`` over every wall endpoint. Raises on an empty floorplan."""
    segs = line_segments(lines)
    if not segs:
        raise ValueError("floorplan has no wall lines, so it has no extent")
    xs = [p[0] for seg in segs for p in seg]
    ys = [p[1] for seg in segs for p in seg]
    return (min(xs), min(ys), max(xs), max(ys))


def wall_pieces(
    lines: list[dict], doors: list[dict], ceiling_h: float, opening_h: float, *, thickness: float
):
    """The wall boxes to build as ``(p0, p1, z0, z1)``, with each line's openings cut out.

    A drawn line becomes full-height solid pieces ``(0, ceiling_h)`` around its openings and, over
    each opening's width, a piece below its sill ``(0, sill)`` when the sill is above the floor and a
    lintel above its head ``(head, ceiling_h)`` when the head is below the wall top. So a door is a
    hole up to its head with a beam above it, and a window is a hole between a parapet and a lintel.
    Each box is its own convex collider, as wide as its line (its ``thickness_m``, else
    ``thickness``) and centred on the segment ``p0``->``p1``.
    An opening whose stated head (``height_m``) is above ``ceiling_h`` raises ``ValueError``, as
    does any opening :func:`resolve_openings` refuses; one whose head is ``opening_h`` by default
    reaches the wall top as a full-height opening, as on a wall lower than a door.

    Where walls meet, no two boxes show a face in one plane, which would flicker in every render as
    the camera moves (:func:`_wall_joints`): a box overlapping another stands ``JOINT_INSET_M`` lower
    (and a lintel's underside that much higher) per step, and at a corner of two walls each runs on
    past the corner point until its end face lies ``JOINT_INSET_M`` inside the other wall.
    """
    return [p[:4] for p in wall_boxes(lines, doors, ceiling_h, opening_h, thickness=thickness)]


def wall_boxes(
    lines: list[dict], doors: list[dict], ceiling_h: float, opening_h: float, *, thickness: float
):
    """:func:`wall_pieces` with each box's width: ``(p0, p1, z0, z1, thickness)``, the thickness of
    the line it was cut from (its ``thickness_m``, else ``thickness``). What a builder of walls of
    several thicknesses reads."""
    return _pieces(lines, doors, [], ceiling_h, opening_h, thickness)[0]


def column_pieces(
    columns: list[dict],
    lines: list[dict],
    doors: list[dict],
    ceiling_h: float,
    opening_h: float,
    *,
    thickness: float,
):
    """The columns to build as ``(footprint, z0, z1)``: each from the floor to the wall top.

    A column standing in a wall, or in another column, keeps its top ``JOINT_INSET_M`` lower per step,
    as two walls that overlap do (:func:`wall_pieces`), so no two tops show in one plane. A side of
    such a column that lies in the plane of a face of the wall (or earlier column) it stands in, a
    column flush with the wall, is set ``JOINT_INSET_M`` back into the column, so no two sides show in
    one plane either. The walls keep their heights and faces: a column is stepped against them, never
    they against it.
    """
    return _pieces(lines, doors, columns, ceiling_h, opening_h, thickness)[1]


def _pieces(lines, doors, columns, ceiling_h, opening_h, thickness):
    """Wall boxes and column prisms, stepped together: walls first, so a column never moves one."""
    if thickness <= 0:
        raise ValueError(f"wall thickness must be positive, not {thickness:g}")
    per_seg: dict[int, list[Opening]] = {}
    for (idx, op), d in zip(resolve_openings(lines, doors, opening_h), doors, strict=True):
        if op.height_m > ceiling_h + _OPENING_TOL_M:
            if "height_m" in d:
                raise ValueError(
                    f"door {op.door_id}: its head (height_m {op.height_m:g} m) is above the wall "
                    f"top ({ceiling_h:g} m)"
                )
            op.height_m = ceiling_h  # the default head on a lower wall: a full-height opening
        if op.sill_m >= op.height_m:
            raise ValueError(
                f"door {op.door_id}: sill_m {op.sill_m:g} m is not below the wall top "
                f"({ceiling_h:g} m)"
            )
        per_seg.setdefault(idx, []).append(op)
    segs = line_segments(lines)
    widths = [line_thickness(line, thickness) for line in lines]
    reach = _corner_extensions(segs, widths)
    pieces = []
    for i, ((x0, y0), (x1, y1)) in enumerate(segs):
        length = math.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / length, (y1 - y0) / length
        # A piece ending at the line's end runs on past it by that corner's extension.
        ends = {0.0: -reach[i][0], length: length + reach[i][1]}

        def at(t: float, x0=x0, y0=y0, ux=ux, uy=uy, ends=ends) -> tuple[float, float]:
            t = ends.get(t, t)
            return (x0 + ux * t, y0 + uy * t)

        openings = per_seg.get(i, [])
        w = widths[i]
        for t0, t1 in cut_openings(length, [(o.t_m, o.width_m) for o in openings]):
            pieces.append((at(t0), at(t1), 0.0, ceiling_h, w))
        for op in openings:
            g0, g1 = max(0.0, op.t_m - op.width_m / 2), min(length, op.t_m + op.width_m / 2)
            if op.sill_m > 0.0:
                pieces.append((at(g0), at(g1), 0.0, op.sill_m, w))
            if op.height_m < ceiling_h:  # a full-height opening has no lintel above it
                pieces.append((at(g0), at(g1), op.height_m, ceiling_h, w))
    feet = [_footprint(p0, p1, w) for p0, p1, _, _, w in pieces]
    feet += [column_footprint(c) for c in columns]
    heights = [(z0, z1) for _, _, z0, z1, _ in pieces] + [(0.0, ceiling_h)] * len(columns)
    stepped = _wall_joints(feet, heights)
    walls = [
        (p0, p1, z0, z1, w)
        for (p0, p1, _, _, w), (z0, z1) in zip(pieces, stepped[: len(pieces)], strict=True)
    ]
    cols = []
    for k, (z0, z1) in enumerate(stepped[len(pieces) :]):
        foot = feet[len(pieces) + k]
        others = feet[: len(pieces)] + [c[0] for c in cols]
        cols.append((_step_flush_sides(foot, others), z0, z1))
    return walls, cols


def _step_flush_sides(foot: list, others: list) -> list:
    """``foot`` (convex, counter-clockwise) with each side that lies in the plane of a side of a
    footprint in ``others`` it overlaps moved ``JOINT_INSET_M`` inward, its corners where the moved
    sides meet: a column flush with a wall it stands in would otherwise show a face in the wall's."""
    n = len(foot)
    shift = [0.0] * n
    for other in others:
        if _overlap_area(foot, other) <= _OVERLAP_M2:
            continue
        for i in range(n):
            if not shift[i] and any(
                _in_plane(foot[i], foot[(i + 1) % n], other[j], other[(j + 1) % len(other)])
                for j in range(len(other))
            ):
                shift[i] = JOINT_INSET_M
    if not any(shift):
        return foot
    # each side as a point on it and its direction, moved inward (to its left) by its shift
    sides = []
    for i in range(n):
        (px, py), (qx, qy) = foot[i], foot[(i + 1) % n]
        length = math.hypot(qx - px, qy - py)
        ux, uy = (qx - px) / length, (qy - py) / length
        sides.append(((px - uy * shift[i], py + ux * shift[i]), (ux, uy)))
    out = []
    for i in range(n):
        (ax, ay), (aux, auy) = sides[i - 1]
        (bx, by), (bux, buy) = sides[i]
        den = aux * buy - auy * bux
        if abs(den) < 1e-12:  # two sides in line: the corner moves with them
            out.append((bx, by))
            continue
        s = ((bx - ax) * buy - (by - ay) * bux) / den
        out.append((ax + aux * s, ay + auy * s))
    return out


def _in_plane(p, q, a, b) -> bool:
    """Whether segment ``p``-``q`` lies on the line through ``a``-``b`` and shares a length of it."""
    length = math.dist(a, b)
    if length <= 0 or math.dist(p, q) <= 0:
        return False
    ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    off = [abs((x - a[0]) * uy - (y - a[1]) * ux) for x, y in (p, q)]
    if max(off) > _FLUSH_TOL_M:
        return False
    tp, tq = sorted((p[0] - a[0]) * ux + (p[1] - a[1]) * uy for p in (p, q))
    return min(tq, length) - max(tp, 0.0) > _JOINT_TOL_M


def clear_span(
    lines: list[dict], idx: int, span: tuple[float, float], thickness: float, depth: float = 0.0
) -> tuple[float, float]:
    """``span`` (metres along line ``idx``) without the ends that lie inside another wall.

    An opening that reaches a corner runs on into the wall it meets, where nothing of it can be
    seen. What fills the opening fits the part that is open: each end is drawn back until a box
    ``depth`` deep, centred on the line, stays out of the other wall's box as :func:`wall_pieces`
    builds it (its own thickness, else ``thickness``, run on past a corner), at a corner of any angle. A wall that
    meets the span nearer its upper end shortens that end, otherwise the lower one; a wall that
    only touches the span within ``_JOINT_TOL_M`` leaves it as it is, and one standing in it away
    from both ends raises ``ValueError``.
    """
    segs = line_segments(lines)
    widths = [line_thickness(line, thickness) for line in lines]
    reach = _corner_extensions(segs, widths)
    (x0, y0), (x1, y1) = segs[idx]
    length = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    nx, ny = -uy, ux
    lo, hi = span
    t0, t1 = span
    for j, (p0, p1) in enumerate(segs):
        n = math.dist(p0, p1)
        if j == idx or n <= 0:
            continue
        vx, vy = (p1[0] - p0[0]) / n, (p1[1] - p0[1]) / n
        built = _footprint(
            (p0[0] - vx * reach[j][0], p0[1] - vy * reach[j][0]),
            (p1[0] + vx * reach[j][1], p1[1] + vy * reach[j][1]),
            widths[j],
        )
        # The part of the other wall's box within the band the filling box sweeps along the line
        # (its depth, or the line itself), in metres along the line.
        local = [
            ((px - x0) * ux + (py - y0) * uy, (px - x0) * nx + (py - y0) * ny) for px, py in built
        ]
        band = _clip_half(_clip_half(local, (0.0, 1.0), depth / 2), (0.0, -1.0), depth / 2)
        if not band:
            continue
        a, b = min(p[0] for p in band), max(p[0] for p in band)
        if b <= lo + _JOINT_TOL_M or a >= hi - _JOINT_TOL_M:
            continue  # beside the span, not in it
        if a > lo + _JOINT_TOL_M and b < hi - _JOINT_TOL_M:
            raise ValueError(
                f"line {lines[j].get('id', '?')} stands in it {a:.2f}..{b:.2f} m along line "
                f"{lines[idx].get('id', '?')}, so no one window can fill it"
            )
        if (a + b) / 2 > (lo + hi) / 2:
            t1 = min(t1, a)
        else:
            t0 = max(t0, b)
    return t0, t1


def _clip_half(polygon, normal, limit):
    """The part of ``polygon`` where ``normal . p <= limit`` (Sutherland-Hodgman, one edge)."""
    out = []
    for i in range(len(polygon)):
        p, q = polygon[i], polygon[(i + 1) % len(polygon)]
        dp = normal[0] * p[0] + normal[1] * p[1] - limit
        dq = normal[0] * q[0] + normal[1] * q[1] - limit
        if dp <= _JOINT_TOL_M:
            out.append(p)
        if (dp < -_JOINT_TOL_M and dq > _JOINT_TOL_M) or (dp > _JOINT_TOL_M and dq < -_JOINT_TOL_M):
            f = dp / (dp - dq)
            out.append((p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f))
    return out


#: m: how far apart two wall boxes keep their faces where they meet. A render cannot show 1 mm, and
#: it keeps the depth test from having to choose between two faces in one plane.
JOINT_INSET_M = 0.001
#: m: wall ends this close are one corner, and a wall end this close to another wall's line meets it.
_JOINT_TOL_M = 1e-6
#: m²: an overlap of two boxes' footprints smaller than this is two boxes touching, not overlapping.
_OVERLAP_M2 = 1e-9
#: m: a column's side this close to the plane of a wall's face is flush with it.
_FLUSH_TOL_M = 1e-6


def _corner_extensions(
    segs: list[tuple[tuple[float, float], tuple[float, float]]], widths: list[float]
) -> list[tuple[float, float]]:
    """How far each wall runs on past its start and its end, in metres: ``[(before, after)]``.

    A box ending at the corner point leaves the outside of the corner open, a notch half the
    thickness square at a right angle. Where exactly two walls end at one point and no other wall
    passes through it, each runs on past that point as far as its end face stays ``JOINT_INSET_M``
    inside the other wall's sides: ``(t_o/2 - (t/2)|cos a| - inset) / sin a`` for the angle ``a``
    between them, its own thickness ``t`` and the other's ``t_o``; ``t_o/2 - inset`` at a right angle,
    so two walls of different thickness close their corner too. The corner is closed but for a sliver
    of that inset, the inner faces end where they did and nothing reaches past the other wall's outer
    face. No wall runs on further than half the two thicknesses together: nearly in line, a wall
    thinner than the one it meets would otherwise run on without bound, though it is inside the other
    from the start. Walls in line (``a`` = 180 degrees) meet end to end and run on by nothing; so does
    any end at a point three or more walls share, or on another wall's length (a T), which already
    lies inside a wall.
    """
    ends = [(i, k, seg[k]) for i, seg in enumerate(segs) for k in (0, 1)]
    near = _near_pairs([(p, p) for _, _, p in ends] + [_aabb(seg) for seg in segs])
    meets: dict[int, list[int]] = {}  # end -> the other ends at its point
    through: set[int] = set()  # ends lying on another wall's length
    for e, f in near:
        if f < len(ends):
            if ends[e][0] != ends[f][0] and math.dist(ends[e][2], ends[f][2]) <= _JOINT_TOL_M:
                meets.setdefault(e, []).append(f)
                meets.setdefault(f, []).append(e)
        elif e < len(ends) and ends[e][0] != f - len(ends):
            if _on_interior(ends[e][2], segs[f - len(ends)]):
                through.add(e)
    out = [[0.0, 0.0] for _ in segs]
    for e, (i, k, _) in enumerate(ends):
        others = meets.get(e, [])
        if len(others) != 1 or e in through:
            continue
        j, m, _ = ends[others[0]]
        a, b = _away(segs[i], k), _away(segs[j], m)
        cos_a = a[0] * b[0] + a[1] * b[1]
        sin_a = abs(a[0] * b[1] - a[1] * b[0])
        if sin_a <= 1e-9:
            continue
        reach = widths[j] / 2 - widths[i] / 2 * abs(cos_a) - JOINT_INSET_M
        # Nearly in line, a wall thinner than the one it meets stays inside it however far it runs
        # on, and the formula grows without bound: the corner is closed within the walls' thickness.
        out[i][k] = min(max(0.0, reach / sin_a), (widths[i] + widths[j]) / 2)
    return [(before, after) for before, after in out]


def _aabb(points) -> tuple[tuple[float, float], tuple[float, float]]:
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return ((min(xs), min(ys)), (max(xs), max(ys)))


def _near_pairs(boxes: list) -> list[tuple[int, int]]:
    """The pairs ``(i, j)``, ``i < j``, of ``((xmin, ymin), (xmax, ymax))`` boxes that touch, within
    ``_JOINT_TOL_M``: hashed into a grid of cells, so a plan of many walls is not compared all to all.
    """
    if not boxes:
        return []
    cell = max(
        1.0, max(max(hi[0] - lo[0], hi[1] - lo[1]) for lo, hi in boxes) / 4
    )  # a long wall spans a few cells, not thousands
    grid: dict[tuple[int, int], list[int]] = {}
    for i, (lo, hi) in enumerate(boxes):
        for cx in range(
            math.floor((lo[0] - _JOINT_TOL_M) / cell), math.floor((hi[0] + _JOINT_TOL_M) / cell) + 1
        ):
            for cy in range(
                math.floor((lo[1] - _JOINT_TOL_M) / cell),
                math.floor((hi[1] + _JOINT_TOL_M) / cell) + 1,
            ):
                grid.setdefault((cx, cy), []).append(i)
    pairs = set()
    for members in grid.values():
        for a, i in enumerate(members):
            for j in members[a + 1 :]:
                (alo, ahi), (blo, bhi) = boxes[i], boxes[j]
                if all(
                    alo[d] <= bhi[d] + _JOINT_TOL_M and blo[d] <= ahi[d] + _JOINT_TOL_M
                    for d in (0, 1)
                ):
                    pairs.add((min(i, j), max(i, j)))
    return sorted(pairs)


def _away(seg, end: int) -> tuple[float, float]:
    """The unit direction from a segment's ``end`` along the segment."""
    (x0, y0), (x1, y1) = seg if end == 0 else (seg[1], seg[0])
    n = math.hypot(x1 - x0, y1 - y0)
    return ((x1 - x0) / n, (y1 - y0) / n)


def _on_interior(p, seg) -> bool:
    """Whether point ``p`` lies on ``seg`` away from both its ends."""
    (x0, y0), (x1, y1) = seg
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    t = ((p[0] - x0) * dx + (p[1] - y0) * dy) / length
    if t <= _JOINT_TOL_M or t >= length - _JOINT_TOL_M:
        return False
    return abs((p[0] - x0) * dy - (p[1] - y0) * dx) / length <= _JOINT_TOL_M


def _wall_joints(feet: list, heights: list) -> list:
    """The ``(z0, z1)`` of each part, its footprint in ``feet``, so that no two overlapping parts
    stand at one height: each steps ``JOINT_INSET_M`` down.

    Two boxes whose footprints overlap and whose heights overlap show their tops in one plane where
    they overlap (and two lintels their undersides). Taken in order, each box takes the lowest step
    no earlier box it overlaps holds -- at a corner one wall stays at full height and the other
    stands 1 mm lower -- and a step lowers its top and raises a floating box's underside by
    ``JOINT_INSET_M`` each. Boxes that only touch, end to end or side to side, keep their heights.
    """
    overlaps: dict[int, list[int]] = {}  # part -> the earlier parts it overlaps
    for i, j in _near_pairs([_aabb(f) for f in feet]):
        (zi0, zi1), (zj0, zj1) = heights[i], heights[j]
        if zi0 < zj1 and zj0 < zi1 and _overlap_area(feet[i], feet[j]) > _OVERLAP_M2:
            overlaps.setdefault(j, []).append(i)
    steps: list[int] = []
    for i in range(len(feet)):
        taken = {steps[j] for j in overlaps.get(i, [])}
        steps.append(next(k for k in range(len(taken) + 1) if k not in taken))
    out = []
    for (z0, z1), k in zip(heights, steps, strict=True):
        lift = k * JOINT_INSET_M
        out.append((z0 + lift if z0 > 0.0 else z0, z1 - lift))
    return out


def _footprint(p0, p1, thickness: float) -> list[tuple[float, float]]:
    """A wall box's footprint: the rectangle ``thickness`` wide round ``p0``->``p1``, counter-clockwise."""
    (x0, y0), (x1, y1) = p0, p1
    length = math.hypot(x1 - x0, y1 - y0)
    nx, ny = -(y1 - y0) / length * thickness / 2, (x1 - x0) / length * thickness / 2
    return [(x0 - nx, y0 - ny), (x1 - nx, y1 - ny), (x1 + nx, y1 + ny), (x0 + nx, y0 + ny)]


def _overlap_area(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    """The area two convex counter-clockwise polygons share (Sutherland-Hodgman)."""
    out = a
    for i in range(len(b)):
        (ax, ay), (bx, by) = b[i], b[(i + 1) % len(b)]

        def side(p, ax=ax, ay=ay, bx=bx, by=by):
            return (bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax)

        kept = []
        for j in range(len(out)):
            p, q = out[j], out[(j + 1) % len(out)]
            sp, sq = side(p), side(q)
            if sp >= 0:
                kept.append(p)
            if (sp >= 0) != (sq >= 0):
                f = sp / (sp - sq)
                kept.append((p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f))
        out = kept
        if not out:
            return 0.0
    return polygon_area(out)


# --- rooms ---------------------------------------------------------------------------------------


@dataclass
class Room:
    """A room recovered as a closed polygon, with its name and floor area."""

    id: int | None
    name: str
    polygon: list[tuple[float, float]]
    description: str = ""

    @property
    def area_m2(self) -> float:
        return polygon_area(self.polygon)


def room_polygons(floorplan: dict, bridge: float = 1.6) -> list[Room]:
    """One closed polygon per room in the floorplan.

    Rooms are stored as *unordered* wall-line id lists, so this chains the segments end-to-end,
    bridging gaps up to ``bridge`` metres (walls meet only approximately, and a room's boundary can run
    across a doorway). A room whose walls do not chain into >= 3 vertices is skipped: an open loop has
    no area, and a polygon closed through a guess would report a wrong one.
    """
    by_id = {int(line["id"]): line for line in floorplan.get("lines", [])}
    out: list[Room] = []
    for room in floorplan.get("rooms", []):
        segs = [
            (
                (float(line["x0_m"]), float(line["y0_m"])),
                (float(line["x1_m"]), float(line["y1_m"])),
            )
            for lid in room.get("line_ids", [])
            if (line := by_id.get(int(lid))) is not None
        ]
        if len(segs) < 3:
            continue
        used = [False] * len(segs)
        chain = [segs[0][0], segs[0][1]]
        used[0] = True
        for _ in range(len(segs) - 1):
            cur = chain[-1]
            best_i, best_end, best_d = -1, None, bridge
            for i, (a, b) in enumerate(segs):
                if used[i]:
                    continue
                for p, q in ((a, b), (b, a)):
                    d = math.dist(cur, p)
                    if d < best_d:
                        best_i, best_end, best_d = i, q, d
            if best_i < 0:
                break
            used[best_i] = True
            chain.append(best_end)
        if len(chain) >= 3:
            out.append(
                Room(
                    id=room.get("id"),
                    name=str(room.get("name", room.get("id", "room"))),
                    polygon=chain,
                    description=str(room.get("description", "")),
                )
            )
    return out


def polygon_area(polygon: list[tuple[float, float]]) -> float:
    """Shoelace area in m^2, unsigned (winding does not matter here)."""
    if len(polygon) < 3:
        return 0.0
    acc = 0.0
    for (x0, y0), (x1, y1) in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        acc += x0 * y1 - x1 * y0
    return abs(acc) / 2.0


def point_in_polygon(polygon: list[tuple[float, float]], x: float, y: float) -> bool:
    """Even-odd ray-casting test. Boundary membership is unspecified."""
    inside = False
    n = len(polygon)
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[i - 1]
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
    return inside


def _distance_to_edges(polygon: list[tuple[float, float]], x: float, y: float) -> float:
    """Shortest distance from ``(x, y)`` to any polygon edge."""
    best = math.inf
    for i in range(len(polygon)):
        (x0, y0), (x1, y1) = polygon[i - 1], polygon[i]
        dx, dy = x1 - x0, y1 - y0
        seg_len2 = dx * dx + dy * dy
        t = 0.0 if seg_len2 == 0 else max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / seg_len2))
        best = min(best, math.dist((x, y), (x0 + t * dx, y0 + t * dy)))
    return best


_SPOT_TOL = 0.02  # samples this close to the best clearance count as equally clear


def label_point(polygon: list[tuple[float, float]], samples: int = 48) -> tuple[float, float]:
    """A point well inside ``polygon`` -- where a room label can go. See :func:`label_spot`."""
    x, y, _ = label_spot(polygon, samples)
    return (x, y)


def label_spot(polygon: list[tuple[float, float]], samples: int = 48) -> tuple[float, float, float]:
    """``(x, y, clearance)``: a point well inside ``polygon``, and its distance to the nearest wall.

    The area centroid falls outside an L-shaped or diagonally-cut room, so this takes the sampled
    interior point furthest from any wall instead (a coarse pole of inaccessibility). In a rectangular
    room that maximum is not a point but a whole segment of the medial axis -- every point down the middle
    of a 6 x 8 m room is 3 m from a wall -- so the *mean* of the equally-clear samples is returned, which
    is the room's middle rather than an arbitrary end of that segment. Falls back to the centroid only
    when no sample lands inside, i.e. for a polygon too thin to sample at this density. The clearance is
    how much room a label has there -- what a renderer needs to size text that fits.
    """
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    inside: list[tuple[float, float, float]] = []
    best_d = 0.0
    for i in range(samples):
        x = min(xs) + (max(xs) - min(xs)) * (i + 0.5) / samples
        for j in range(samples):
            y = min(ys) + (max(ys) - min(ys)) * (j + 0.5) / samples
            if not point_in_polygon(polygon, x, y):
                continue
            d = _distance_to_edges(polygon, x, y)
            inside.append((x, y, d))
            best_d = max(best_d, d)
    clearest = [(x, y) for x, y, d in inside if d >= best_d * (1.0 - _SPOT_TOL)]
    if clearest:
        n = len(clearest)
        return (sum(p[0] for p in clearest) / n, sum(p[1] for p in clearest) / n, best_d)
    cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
    return (cx, cy, _distance_to_edges(polygon, cx, cy))
