# SPDX-License-Identifier: Apache-2.0
"""Generate a roqsim world from a floorplan -- deterministically, no LLM in the loop.

This is stage 1 of the scene pipeline for a *hand-drawn* source: it consumes the floorplan JSON that the
scene-builder's ``sketch_floorplan_by_human`` tool returns (``lines`` = independent wall segments in
metres, one wall box each; ``doors`` = openings, each cut from its sill (``sill_m``, default the
floor) to its head (``height_m``, default ``--opening-h``) with the wall left standing below and above
it; a door opening gets a swing-door leaf via the ``door`` plugin -- unless it is full-height, then it
stays a bare opening -- and a ``kind: window`` opening a ``window`` plugin filling it exactly; markers
= labelled interior features) and emits the same artifacts every other
importer does -- world-space OBJs + ``scene.json`` -- then bakes them with the shared stage 2
(``scene_to_mjcf.py``) using the shared generated-room look (``floorplan.scene.yaml``), and writes the world
YAML. The marker -> prop model choice is the one thing left to the caller: it is passed in as a
``--markers-map`` and a marker with no mapping is a hard error, never a silent placeholder.

``--ceiling`` roofs the building with a concrete slab whose soffit is the wall top (``--ceiling-h``),
and pulls the bake's overhead light under it so the room is not lit from above a solid slab. The roof
comes back off at run time through the core ``ceiling`` plugin, which deletes by height rather than by
name -- so a world screenshots from inside with the ceiling and from above without it.

The bake's look comes from ``--bake-config``, else the scene dir's own ``scene.yaml``, else the shared
``floorplan.scene.yaml``: a building with its own floor/wall/soffit surfaces carries that scene.yaml
beside its ``floorplan.json`` instead of repainting the look every other generated room inherits.

The floorplan is the single source of truth: ``generate`` writes it verbatim to
``<out_dir>/floorplan.json`` and ``scene.json`` only *references* it (``"floorplan": "floorplan.json"``),
so a scene round-trips back to a floorplan JSON via ``scene_to_floorplan.py``. The floorplan-level
``description`` and the per-room ``description`` (carried inside ``rooms``) are the object-placement
intent an agent reads when choosing props; edit them in ``floorplan.json`` -- they are not baked into
geometry, so a description-only change takes effect with no re-run.

Where walls meet, no two drawn wall parts show a face in one place, which would flicker in every
render as the camera moves (:func:`roqsim.floorplan_geometry.wall_pieces`): at a corner of two walls
each runs on past the corner point until its end face lies 1 mm inside the other wall, which closes
the corner's outside at a right angle (and narrows it at others) and leaves the inner faces and the
outer size as drawn; and of two parts that
overlap -- at a corner, a T, a crossing, or a lintel there -- one stands 1 mm lower (a lintel's
underside 1 mm higher). Each wall part -- a piece below a sill and a lintel above a head included -- is
its own convex collider, so collision follows the same boxes.

Reuses ``scene_mesh_io`` (``box``/``transform``/``write_obj``) for the geometry and ``scene_to_mjcf.py``
for the bake, so the generated world sits on exactly the same collision/material/lighting path as the
imported scenes.

Usage::

    roqsim scenes floorplan-to-world --floorplan floorplan.json \\
        --out-dir  ../src/roqsim_scenes/scenes/myroom --scene-name myroom \\
        --world-out ../src/roqsim_scenes/worlds/myroom.yaml \\
        --markers-map markers.json          # {"1": "industrial_table",
                                            #  "2": {"model": "single_bed", "yaw_deg": 180}}

Exit status (``roqsim.exit_status``): ``0`` and one line naming the world and the scene dir written;
``2`` and one ``roqsim scenes floorplan-to-world: ...`` line on stderr when an input is wrong -- a
floorplan or map file that is missing or is not JSON, a floorplan with no walls, a marker without a
model, a map entry for a marker or door the floorplan has not or with a key nothing reads, an opening
on a line that is not there, wider than its line, overlapping another on that line, with its sill not
below its head or its head above the wall top, a door leaf on an opening above the floor, or with
``--floor outline``: walls that enclose no room of at least 1 m², an outline left open by a gap of
up to about 1 m, or a wall or a column that touches no room the walls enclose or reaches further
than the fin limit from one (:func:`outline_rects`). A caller in a loop greps that line; it does not
read a traceback.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from roqsim import exit_status
from roqsim.document import refuse_unknown_keys
from roqsim.floorplan_geometry import FLOOR_KINDS, JOINT_INSET_M, check_sketch, stamp_sketch
from roqsim_scenes import scene_manifest as scene_manifest_format
from roqsim_scenes import scene_mesh_io as mio

# The wall/opening arithmetic is shared with the plan-view renderer (roqsim_scenes.floorplan_to_png), so it
# lives in the installed package: a preview drawing different openings than this baker cuts would lie.
from roqsim_scenes.floorplan_geometry import (  # noqa: F401 - re-exported: the tool's public geometry
    assign_doors,
    clear_span,
    column_footprint,
    column_pieces,
    cut_openings,
    line_segments,
    line_thickness,
    resolve_openings,
    wall_boxes,
    wall_pieces,
)

from . import scene_to_mjcf

_FLOOR_THICKNESS = 0.05
_CEILING_THICKNESS = 0.25  # a slab of structural concrete, not a suspended tile grid
_FLOOR_MARGIN_M = 0.2  # the floor extends this far beyond the outermost walls
_LIGHT_UNDER_CEILING_M = 0.15  # how far below a ceiling the bake's overhead light is pulled
_SHARED_CONFIG = Path(__file__).resolve().parent / "floorplan.scene.yaml"
_SCENE_CONFIG_NAME = "scene.yaml"  # a scene dir may carry its own look, overriding the shared one
_FLOORPLAN_NAME = (
    "floorplan.json"  # the authored floorplan, written beside scene.json and referenced by it
)
# What a --markers-map dict entry and a --doors-map entry may carry. A key outside these is refused:
# nothing would read it, so a misspelt `hinge` would hang the default leaf without a word.
_MARKER_MAP_KEYS = ("model", "yaw_deg")
_DOOR_FORWARDED_KEYS = (  # passed to the door plugin unchanged when present
    "namespace",
    "max_angle",
    "thickness",
    "kp",
    "kv",
    "speed",
    "color",
    "frame_color",
    "leaf",
    "leaves",
    "home",
)
_DOOR_MAP_KEYS = (
    "skip",
    "name",
    "prefix",
    "model",
    "hinge_side",
    "swing",
    "controllable",
    *_DOOR_FORWARDED_KEYS,
)
#: What a --doors-map entry for a ``kind: window`` opening may carry: the window plugin's look. Its
#: size and place come from the opening itself, so they are not keys here.
_WINDOW_FORWARDED_KEYS = (
    "depth",
    "frame",
    "glass",
    "color",
    "glass_color",
    "specular",
    "shininess",
    "glass_specular",
    "glass_shininess",
)
_WINDOW_MAP_KEYS = ("skip", "name", "prefix", *_WINDOW_FORWARDED_KEYS)
_WINDOW_FRAME_M = 0.05  # the window plugin's default frame border
_WINDOW_GLASS_M = 0.012  # the window plugin's default glass thickness
_JOINT_TOL = 1e-6  # m: a window this much narrower than its opening was not shortened
#: m: how far a door leaf hangs proud of its wall's face, so it swings clear of the reveal. The door
#: plugin's own default (0.06 m from the centreline) is this on the generator's default 0.1 m wall.
_LEAF_CLEARANCE_M = 0.01
_DOOR_MOUNT_OFFSET_DEFAULT = 0.06
#: A doors-map key that stated a door's start state outside ``home:``, and what to write instead.
_DOOR_START_KEYS = {"open": "home: {openness: <0..1>}"}


# --- geometry (pure) -----------------------------------------------------------------------------


def _yaw_matrix(yaw: float, translate) -> np.ndarray:
    """4x4 = rotate ``yaw`` about +Z, then translate."""
    c, s = math.cos(yaw), math.sin(yaw)
    mat = np.eye(4)
    mat[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    mat[:3, 3] = translate
    return mat


def wall_box(
    p0, p1, z0: float, z1: float, thickness: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World-space (verts, faces, uv) for a wall slab spanning ``p0``->``p1``, from z=``z0`` to z=``z1``.

    ``z0``/``z1`` let a piece be a floor-standing wall (``0``..ceiling) or a lintel above an opening
    (``opening_h``..ceiling). The UVs are metric and per face (:func:`scene_mesh_io.box_uv`), so a
    wall texture tiles at true scale instead of being smeared along one axis.
    """
    (x0, y0), (x1, y1) = p0, p1
    length = math.hypot(x1 - x0, y1 - y0)
    if length <= 0:
        raise ValueError(f"degenerate wall segment {p0}->{p1} (zero length)")
    height = z1 - z0
    if height <= 0:
        raise ValueError(f"wall piece {p0}->{p1} has non-positive height (z {z0}->{z1})")
    verts, faces, uv = mio.box_uv(f"{length} {thickness} {height}")
    mid = ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
    return mio.transform(verts, _yaw_matrix(math.atan2(y1 - y0, x1 - x0), mid)), faces, uv


def prism(footprint, z0: float, z1: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World-space (verts, faces, uv) for an upright prism over a convex counter-clockwise
    ``footprint``, from z=``z0`` to z=``z1`` -- a column. Unwrapped per face with metric UVs, as
    :func:`scene_mesh_io.box_uv` is, so a texture tiles at true scale on every side."""
    pts = [(float(x), float(y)) for x, y in footprint]
    verts, faces, uv = [], [], []
    for (px, py), (qx, qy) in zip(pts, pts[1:] + pts[:1], strict=True):
        length = math.hypot(qx - px, qy - py)
        base = len(verts)
        verts += [(px, py, z0), (qx, qy, z0), (qx, qy, z1), (px, py, z1)]
        uv += [(0.0, z0), (length, z0), (length, z1), (0.0, z1)]
        faces += [[base, base + 1, base + 2], [base, base + 2, base + 3]]
    for z, up in ((z1, True), (z0, False)):
        base = len(verts)
        verts += [(x, y, z) for x, y in pts]
        uv += pts
        for k in range(1, len(pts) - 1):
            faces.append([base, base + k, base + k + 1] if up else [base, base + k + 1, base + k])
    return (
        np.array(verts, dtype=np.float64),
        np.array(faces, dtype=np.int64),
        np.array(uv, dtype=np.float64),
    )


def floor_box(x0: float, y0: float, x1: float, y1: float, thickness: float = _FLOOR_THICKNESS):
    """World-space (verts, faces, uv) for a floor slab covering [x0,x1]x[y0,y1], top at z=0."""
    w, h = x1 - x0, y1 - y0
    verts, faces, uv = mio.box_uv(f"{w} {h} {thickness}")
    return (
        mio.transform(verts, _yaw_matrix(0.0, ((x0 + x1) / 2, (y0 + y1) / 2, -thickness / 2))),
        faces,
        uv,
    )


def ceiling_box(
    x0: float, y0: float, x1: float, y1: float, z: float, thickness: float = _CEILING_THICKNESS
):
    """World-space (verts, faces, uv) for a ceiling slab over [x0,x1]x[y0,y1], **soffit at z=``z``**.

    The slab sits entirely above the walls' top edge, which is what lets the core ``ceiling`` plugin
    take the roof off by height (it deletes geoms whose whole AABB clears its ``above_z``) without a
    per-object name list.
    """
    w, h = x1 - x0, y1 - y0
    verts, faces, uv = mio.box_uv(f"{w} {h} {thickness}")
    return (
        mio.transform(verts, _yaw_matrix(0.0, ((x0 + x1) / 2, (y0 + y1) / 2, z + thickness / 2))),
        faces,
        uv,
    )


# --- manifests (pure) ----------------------------------------------------------------------------


def scene_manifest(
    name: str,
    bbox: tuple[float, float, float, float],
    ceiling_h: float,
    n_walls: int,
    floorplan_ref: str | None = None,
    ceiling: bool = False,
    n_columns: int = 0,
    floor: str = "rect",
) -> dict:
    """The ``scene.json`` for the floor + N walls + M columns (object names match floorplan.scene.yaml
    globs: ``Floor``, ``Wall_NN``, ``Column_NN``, ``Ceiling``).

    When ``floorplan_ref`` is given it is stored under ``"floorplan"`` as a *relative path* to the
    authored floorplan JSON (written beside this manifest, see :func:`generate`) -- not an embedded
    copy. That file is the single source of truth for the lines/rooms/doors/markers and the
    object-placement ``description``\\ s; ``scene_to_floorplan.py`` follows the reference to
    round-trip a scene back to its floorplan JSON (the baked geometry alone loses lines/rooms/doors).
    """
    x0, y0, x1, y1 = bbox
    objects = [{"name": "Floor", "mesh": "meshes/Floor.obj", "collide": False}]
    for i in range(1, n_walls + 1):
        objects.append(
            {"name": f"Wall_{i:02d}", "mesh": f"meshes/Wall_{i:02d}.obj", "collide": True}
        )
    for i in range(1, n_columns + 1):
        objects.append(
            {"name": f"Column_{i:02d}", "mesh": f"meshes/Column_{i:02d}.obj", "collide": True}
        )
    if ceiling:
        # Visual only, like the Floor: a convex collider over the whole plan would be a solid block
        # filling the building, and nothing in a ground-robot world touches the soffit anyway.
        objects.append({"name": "Ceiling", "mesh": "meshes/Ceiling.obj", "collide": False})
    manifest = {
        "name": name,
        "source": "floorplan_sketch",
        "ground_z": 0.0,
        "bounds_min": [float(x0), float(y0), -_FLOOR_THICKNESS],
        "bounds_max": [
            float(x1),
            float(y1),
            float(ceiling_h) + (_CEILING_THICKNESS if ceiling else 0.0),
        ],
        "objects": objects,
    }
    if floorplan_ref is not None:
        manifest["floorplan"] = floorplan_ref
    if floor != "rect":
        # the scene's own floor follows its outline: the bake draws no ground plane round it
        manifest["floor"] = floor
    return scene_manifest_format.stamp(manifest)


def _view(bbox: tuple[float, float, float, float]) -> dict:
    x0, y0, x1, y1 = bbox
    span = max(x1 - x0, y1 - y0)
    return {
        "lookat": [round((x0 + x1) / 2, 3), round((y0 + y1) / 2, 3), 1.0],
        "distance": round(span * 1.8, 3),
        "azimuth": 90.0,
        "elevation": -55.0,
    }


def _map_entry(entry) -> tuple[str, float | None]:
    """Normalise a ``--markers-map`` value into ``(model, yaw_deg)``.

    A value is either a bare model name (``"single_bed"``) or a dict carrying the model plus optional
    placement detail (``{"model": "single_bed", "yaw_deg": 180}``). Orientation is a *caller* decision,
    like the model choice, so it lives here in the map -- not in the human-drawn sketch. A marker whose
    heading came from the sketch UI is honoured too (see :func:`world_doc`); a map ``yaw_deg`` overrides.
    """
    if isinstance(entry, dict):
        refuse_unknown_keys(entry, _MARKER_MAP_KEYS, "markers-map entry", error=KeyError)
        model = entry.get("model")
        if not model:
            raise KeyError(f"markers-map entry {entry!r} has no 'model'")
        yaw = entry.get("yaw_deg")
        return str(model), (float(yaw) if yaw is not None else None)
    return str(entry), None


def opening_placements(
    lines: list[dict],
    doors: list[dict],
    doors_map: dict,
    ceiling_h: float,
    opening_h: float,
    wall_thickness: float = 0.1,
) -> list[dict]:
    """One plugin entry per opening that gets one: a ``door`` or a ``window``, in floorplan order.

    ``wall_thickness`` is the default for a line without its own ``thickness_m``.

    The opening geometry is :func:`resolve_openings`' (the same the walls are cut by), so a fill is
    placed by the opening's **centre** and the wall's yaw and sized by the opening itself.

    A ``kind: window`` opening gets a ``window`` filling it: ``width_m`` wide (less what of it runs
    on into a wall it meets, :func:`clear_span`), from its ``sill_m`` to its head (``height_m``), as
    deep as its wall -- each 1 mm short at both sides, so no frame face lies in a wall face. A
    window that leaves no glass inside its frame raises ``ValueError``. Its doors-map entry may set the look
    (``depth``, ``frame``, ``glass``, ``color``, ``glass_color``, ``specular``, ``shininess``,
    ``glass_specular``, ``glass_shininess``), ``name`` and ``prefix``, or ``skip``. A ``depth`` under
    the wall's thickness leaves the reveal to the wall, for a shallow frame set in it; it is no
    shallower than the ``glass`` it holds, and the glass no thicker than the depth the wall leaves,
    or ``ValueError`` names the opening.

    A door gets a swing leaf through the ``door`` plugin; ``hinge_side`` / ``swing`` / ``home`` /
    ``model`` / ``controllable`` come from ``doors_map[id]`` (defaults: a passive, closed wooden door
    hinged on the ``left`` -- automatic doors are opt-in), hung ``0.01`` m proud of its wall's face
    (``mount_offset``) so the leaf swings clear of the reveal of a wall of any thickness. A **full-height** door opening
    (``height >= ceiling``) is a true doorway/gate, not a swing door: it gets no leaf (a candidate for
    a future sliding door), reported on stderr so the drop is never silent. Two doors-map keys
    say a door opening is not a swinging door; both leave the cut as it is, only what fills it changes:

    * ``{"leaf": false}`` -- a **cased opening** (a *Türblatt*-less door). Forwarded to the plugin, which
      welds the casing and hangs no leaf, so the gap still reads as a doorway.
    * ``{"skip": true}`` -- **no plugin at all**, for an opening something else fills or a
      deliberately bare gap.

    A door opening above the floor (``sill_m > 0``) can hold no door, which stands on the floor: it
    raises ``ValueError`` unless its entry says ``skip``. A ``doors_map`` id that names no opening, or
    an entry key nothing reads for its kind, raises ``KeyError``: either would otherwise leave the
    default without a word.
    """
    check_doors_map(doors, doors_map)
    out: list[dict] = []
    for idx, op in resolve_openings(lines, doors, opening_h):
        did = str(op.door_id if op.door_id is not None else "?")
        entry = dict(doors_map.get(did, {}))
        if entry.pop("skip", False):
            continue  # filled by something else, or left a bare gap on purpose
        line = lines[idx]
        thick = line_thickness(line, wall_thickness)
        (x0, y0), (x1, y1) = (line["x0_m"], line["y0_m"]), (line["x1_m"], line["y1_m"])
        length = math.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / length, (y1 - y0) / length
        yaw = {"yaw": round(math.atan2(uy, ux), 5)}
        if op.kind == "window":
            # A window fits the part of the opening that is open: at a corner, not into the wall
            # the opening runs on into. It keeps JOINT_INSET_M off the reveals and the wall's faces,
            # so no face of its frame lies in a face of the wall, and is written precisely enough
            # that rounding does not eat that inset.
            depth = thick - 2 * JOINT_INSET_M
            try:
                t0, t1 = clear_span(lines, idx, op.span, wall_thickness, depth)
            except ValueError as err:
                raise ValueError(f"door {did}: {err}") from None
            t_m = (t0 + t1) / 2
            # a default head on a wall lower than it is the wall top, as wall_pieces cuts it
            width = t1 - t0 - 2 * JOINT_INSET_M
            height = min(op.height_m, ceiling_h) - op.sill_m
            # the glass, and the depth that holds it: the glass no thicker than the unit is deep,
            # the unit no deeper than the wall, 1 mm inside each face
            most = round(depth, 6)
            glass = entry.get("glass", _WINDOW_GLASS_M)
            if (
                isinstance(glass, bool)
                or not isinstance(glass, int | float)
                or not 0 < glass <= most
            ):
                raise ValueError(
                    f"door {did}: a window's glass must be a number above 0 and up to {most:g} m, "
                    f"inside its {thick:g} m wall, not {glass!r}"
                )
            if "depth" in entry:
                # against the default as it is written, so the value it writes itself passes
                stated = entry["depth"]
                if (
                    isinstance(stated, bool)
                    or not isinstance(stated, int | float)
                    or not glass <= stated <= most
                ):
                    raise ValueError(
                        f"door {did}: a window's depth must be a number from its glass, {glass:g} "
                        f"m, up to {most:g} m, inside its {thick:g} m wall, not {stated!r}"
                    )
            frame = float(entry.get("frame", _WINDOW_FRAME_M))
            if min(width, height) <= 2 * frame:
                raise ValueError(
                    f"door {did}: a window {width:.3f} m wide and {height:.3f} m high leaves no "
                    f"glass inside its {frame:g} m frame"
                    + (
                        " once the wall at the corner is taken off"
                        if t1 - t0 < op.width_m - _JOINT_TOL
                        else ""
                    )
                )
            window = {
                "prefix": entry.get("prefix", f"window_{did}_"),
                "pose": {
                    "position": {"x": round(x0 + ux * t_m, 6), "y": round(y0 + uy * t_m, 6)},
                    "orientation": yaw,
                },
                "width": round(width, 6),
                "height": round(height, 6),
                "sill": round(op.sill_m, 6),
                "depth": round(depth, 6),
            }
            for key in _WINDOW_FORWARDED_KEYS:
                if key in entry:
                    window[key] = entry[key]
            out.append({"window": window, "name": entry.get("name", f"window_{did}")})
            continue
        if op.sill_m > 0.0:
            raise ValueError(
                f"door {did} starts {op.sill_m:g} m above the floor (sill_m), where no door can "
                f"hang: make it 'kind': 'window', or give it {{\"skip\": true}} in the doors map"
            )
        if op.height_m >= ceiling_h:
            print(
                f"floorplan_to_world: door {did} is full-height ({op.height_m:g} m >= ceiling "
                f"{ceiling_h:g} m); left as a bare opening (no swing leaf)",
                file=sys.stderr,
            )
            continue
        cx, cy = x0 + ux * op.t_m, y0 + uy * op.t_m
        door = {
            "prefix": entry.get("prefix", f"door_{did}_"),
            "pose": {"position": {"x": round(cx, 3), "y": round(cy, 3)}, "orientation": yaw},
            "width": round(op.width_m, 3),
            "height": round(op.height_m, 3),
            "model": entry.get("model", "door"),
            "hinge_side": entry.get("hinge_side", "left"),
            "swing": int(entry.get("swing", 1)),
            "controllable": bool(entry.get("controllable", False)),
        }
        # The leaf hangs on the wall's face, not inside the reveal: the plugin's default suits only
        # the default wall, and in a thicker one the leaf would swing into the jamb.
        mount = round(thick / 2 + _LEAF_CLEARANCE_M, 4)
        if mount != _DOOR_MOUNT_OFFSET_DEFAULT:
            door["mount_offset"] = mount
        for key in _DOOR_FORWARDED_KEYS:
            if key in entry:
                door[key] = entry[key]
        # `name` is the entry's reserved SIBLING, not one of the door plugin's config keys. Inside
        # the config it never reaches the label, so every door would answer to the plugin default
        # and a floorplan with two of them is refused for duplicate labels.
        out.append({"door": door, "name": entry.get("name", f"door_{did}")})
    return out


def check_doors_map(doors: list[dict], doors_map: dict) -> None:
    """Refuse a ``doors_map`` id that names no opening in ``doors``, or an entry key nothing reads.

    Which keys are read depends on the opening's ``kind``: a window's entry takes the window keys,
    a door's the door keys.
    """
    kinds = {str(d.get("id", "?")): d.get("kind", "door") for d in doors}
    refuse_unknown_keys(doors_map, kinds, "doors map: door id", error=KeyError)
    for did, entry in doors_map.items():
        if kinds[did] == "window":
            refuse_unknown_keys(entry, _WINDOW_MAP_KEYS, f"doors map: window {did}", error=KeyError)
            continue
        for key, there in _DOOR_START_KEYS.items():
            if key in entry:
                raise KeyError(
                    f"doors map: door {did}: {key!r} is not read -- a door's start state is its "
                    f"'home': {there}"
                )
        refuse_unknown_keys(entry, _DOOR_MAP_KEYS, f"doors map: door {did}", error=KeyError)


def check_markers_map(markers: list[dict], markers_map: dict) -> None:
    """Refuse a ``markers_map`` that misses a marker or names one the floorplan does not have."""
    missing = [str(m["id"]) for m in markers if str(m["id"]) not in markers_map]
    if missing:
        raise KeyError(
            f"markers {missing} have no model in --markers-map; resolve each to a roqsim model "
            f"(import one if needed) before generating"
        )
    known = {str(m["id"]) for m in markers}
    refuse_unknown_keys(markers_map, known, "markers map: marker id", error=KeyError)
    for entry in markers_map.values():
        _map_entry(entry)


def world_doc(
    name: str,
    xml_relpath: str,
    bbox: tuple[float, float, float, float],
    markers: list[dict],
    markers_map: dict,
    doors: list[dict] | None = None,
) -> dict:
    """The world-YAML document: the baked scene as ``sim.world`` + one spawn_model per marker.

    Every marker id must be in ``markers_map``; a missing one raises (fail loud, no placeholder), and
    so does a ``markers_map`` id that names no marker, which nothing would place. A map value is a bare model name or ``{"model", "yaw_deg"}``. A prop is placed axis-aligned unless a
    heading is given: the map's ``yaw_deg`` wins, else the marker's own ``yaw_deg`` (set in the sketch
    UI's Mark mode); the chosen yaw is emitted as the pose's ``orientation.yaw`` (roll/pitch stay 0 --
    a floor-standing prop only turns about +Z).
    """
    known = {str(m["id"]) for m in markers}
    refuse_unknown_keys(markers_map, known, "markers map: marker id", error=KeyError)
    plugins = []
    for m in markers:
        mid = str(m["id"])
        if mid not in markers_map:
            raise KeyError(
                f"marker {mid} ('{m.get('comment', '')}') has no model in --markers-map; "
                f"resolve it to a roqsim model (import one if needed) before generating"
            )
        model, yaw_deg = _map_entry(markers_map[mid])
        if (
            yaw_deg is None
        ):  # caller gave no heading -> honour a heading the human drew in the sketch
            yaw_deg = m.get("yaw_deg")
        pose = {
            "position": {
                "x": round(float(m["x_m"]), 3),
                "y": round(float(m["y_m"]), 3),
                "z": 0.0,
            }
        }
        if yaw_deg:
            pose["orientation"] = {"yaw": round(math.radians(float(yaw_deg)), 5)}
        spawn = {"model": model, "prefix": f"marker_{mid}_", "pose": pose}
        # `name` is a sibling of the plugin ref, not part of its config -- see the door entries.
        plugins.append({"spawn_model": spawn, "name": f"marker_{mid}"})
    # Doors first (structural), then the marker props.
    plugins = list(doors or []) + plugins
    return {
        "sim": {"world": xml_relpath, "pacing": "realtime", "view": _view(bbox)},
        "components": plugins,
    }


# --- orchestration -------------------------------------------------------------------------------


def bbox_of(
    lines: list[dict],
    margin: float = _FLOOR_MARGIN_M,
    columns: list[dict] = (),
    wall_thickness: float = 0.1,
) -> tuple[float, float, float, float]:
    """The floorplan's extent (x0, y0, x1, y1) -- the walls' and columns' bounding box, padded by
    ``margin``, and reaching 5 cm past every wall box as built (its thickness, its run-on past a
    corner) and every column, so no wall stands off the floor."""
    pts = [(ln[f"x{k}_m"], ln[f"y{k}_m"]) for ln in lines for k in (0, 1)]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    lo_x, lo_y, hi_x, hi_y = min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin
    built = [
        p
        for p0, p1, _, _, t in wall_boxes(lines, [], 1.0, 1.0, thickness=wall_thickness)
        for p in _box_corners(p0, p1, t)
    ]
    built += [p for col in columns for p in column_footprint(col)]
    for x, y in built:
        lo_x, lo_y = min(lo_x, x - 0.05), min(lo_y, y - 0.05)
        hi_x, hi_y = max(hi_x, x + 0.05), max(hi_y, y + 0.05)
    return lo_x, lo_y, hi_x, hi_y


def _box_corners(p0, p1, thickness: float) -> list[tuple[float, float]]:
    """The four corners of a wall box's footprint."""
    (x0, y0), (x1, y1) = p0, p1
    n = math.hypot(x1 - x0, y1 - y0)
    nx, ny = -(y1 - y0) / n * thickness / 2, (x1 - x0) / n * thickness / 2
    return [(x0 + nx, y0 + ny), (x0 - nx, y0 - ny), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny)]


#: m: the cell an outline floor is traced on, and about how far it reaches past the walls' outer faces.
_OUTLINE_CELL_M = 0.05


#: m: the widest gap in the outer walls that still counts as part of an outline left open
_OPEN_GAP_M = 1.0


#: m²: the least enclosed area that is a room (:func:`rooms`).
_ROOM_M2 = 1.0

#: m: the farthest a wall or a column may reach from the rooms the walls enclose, measured inside
#: the floor (:func:`wall_reach`); one reaching further stands apart and is refused by name. Its
#: reason: a corner is wall mass like a fin, and the sharpest corner the limit is set for, 10 degrees
#: between walls up to 0.23 m thick, reaches at most about 2.6 m from its room on the trace (its wedge,
#: ``(h + 0.025) / sin(theta / 2) + 2 h + 0.1`` for a traced half-width ``h``). A wall run on 1.2 m
#: past a corner reaches about 1.5 m.
_FIN_LIMIT_M = 2.6


class NoOutline(ValueError):
    """The walls enclose no room (an enclosed area of at least 1 m²): the plan is open, and its floor
    is the rectangle."""


def _foot_cells(foot, origin, cell, shape):
    """The cells of the grid at ``origin`` (``shape`` cells of ``cell``) whose centres lie in the
    convex footprint ``foot``: ``(i0, j0, mask)``, the mask over the window its extent covers,
    ``None`` where that window is off the grid."""
    ox, oy = origin
    ny, nx = shape
    xs, ys = [p[0] for p in foot], [p[1] for p in foot]
    i0, i1 = int((min(ys) - oy) / cell), int((max(ys) - oy) / cell) + 1
    j0, j1 = int((min(xs) - ox) / cell), int((max(xs) - ox) / cell) + 1
    i0, i1, j0, j1 = max(i0, 0), min(i1 + 1, ny), max(j0, 0), min(j1 + 1, nx)
    if i1 <= i0 or j1 <= j0:
        return None
    gx, gy = np.meshgrid(
        ox + (np.arange(j0, j1) + 0.5) * cell, oy + (np.arange(i0, i1) + 0.5) * cell
    )
    # a convex footprint: inside every edge, whichever way round it runs
    signs = np.stack(
        [
            (bx - ax) * (gy - ay) - (by - ay) * (gx - ax)
            for (ax, ay), (bx, by) in zip(foot, foot[1:] + foot[:1], strict=True)
        ]
    )
    return i0, j0, (signs >= -1e-12).all(axis=0) | (signs <= 1e-12).all(axis=0)


def _trace(feet, bbox, cell):
    """The footprints ``feet`` rasterised on a ``cell`` grid over ``bbox``: ``(solid, origin)``."""
    x0, y0, x1, y1 = bbox
    nx, ny = int(math.ceil((x1 - x0) / cell)) + 2, int(math.ceil((y1 - y0) / cell)) + 2
    origin = (x0 - cell, y0 - cell)
    solid = np.zeros((ny, nx), dtype=bool)
    for foot in feet:
        found = _foot_cells(foot, origin, cell, solid.shape)
        if found is not None:
            i0, j0, mask = found
            solid[i0 : i0 + mask.shape[0], j0 : j0 + mask.shape[1]] |= mask
    return solid, origin


def outline_trace(whole, columns, bbox, cell: float = _OUTLINE_CELL_M):
    """The trace an outline floor is drawn from: ``(feet, walls, outside, origin)``.

    ``feet`` are the footprints of the wall boxes ``whole`` (each at least a cell and a half
    thick) and then of the columns, in that order; ``walls`` their cells on a ``cell`` grid over
    ``bbox``, grown by a cell so nothing seeps between them; ``outside`` the cells reached from the
    grid's border without crossing ``walls``; ``origin`` the grid's lower-left corner."""
    from scipy import ndimage

    feet = []
    for p0, p1, _, _, t in whole:
        f = _box_corners(p0, p1, max(t, 1.5 * cell))
        feet.append([f[0], f[2], f[3], f[1]])  # the corners in order round the box
    feet += [list(foot) for foot, _, _ in columns]
    solid, origin = _trace(feet, bbox, cell)
    # cells a thin diagonal passes between are closed by a cell's growth, so nothing seeps through
    walls = ndimage.binary_dilation(solid)
    return feet, walls, _outside(walls), origin


def rooms(walls, outside, cell: float = _OUTLINE_CELL_M):
    """The cells of the rooms the walls enclose: each part enclosed (neither wall nor outside) of
    at least ``_ROOM_M2`` on the trace, where each wall is grown by a cell a side (a square room
    is one from about 1.1 m clear across). A smaller part -- a cell trapped beside a fin, a closet of 0.8 m -- is
    floored with the rest, but is no room: no reach is measured from it (:func:`wall_reach`)."""
    from scipy import ndimage

    parts, _ = ndimage.label(~outside & ~walls)
    sizes = np.bincount(parts.ravel()) * cell * cell
    big = np.nonzero(sizes >= _ROOM_M2)[0]
    return np.isin(parts, big[big > 0])


#: The steps of the reach's walk: a cell's 16 neighbours, half of them (the other half walks back).
#: A knight's move passes two cells, and is taken only where both are inside the floor; a diagonal
#: step, only where one of the two cells beside it is.
_REACH_STEPS = ((0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (2, 1), (2, -1), (1, -2))


def wall_reach(walls, outside, room, cell: float = _OUTLINE_CELL_M):
    """m: how far each cell of the floor lies from the nearest room, along the shortest path that
    stays inside the floor (the walls and all they enclose, ``~outside``); ``0`` in a room, ``inf``
    outside and where no such path reaches a room.

    The path starts at the centre of a room cell beside the walls and steps through the walls and
    the enclosed parts too small to be rooms, to a cell's 16 neighbours (:data:`_REACH_STEPS`), so
    it is measured to within 2.8 % at any angle. Only a room starts one: a cell trapped beside a fin
    is walked through, never measured from. A shortest-path search (Dijkstra) over those cells, so
    it costs ``O(W log W)`` for ``W`` of them, however many lines drew them."""
    from scipy import ndimage
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    rim = room & ndimage.binary_dilation(walls, np.ones((3, 3), bool))
    nodes = (~outside & ~room) | rim
    ids = np.flatnonzero(nodes)
    index = np.full(nodes.shape, -1)
    index.flat[ids] = np.arange(len(ids))
    ii, jj = np.unravel_index(ids, nodes.shape)
    padded = np.zeros((nodes.shape[0] + 4, nodes.shape[1] + 4), bool)
    padded[2:-2, 2:-2] = nodes
    floor = np.zeros_like(padded)
    floor[2:-2, 2:-2] = ~outside
    a_s, b_s, w_s = [], [], []
    for di, dj in _REACH_STEPS:
        ok = padded[ii + 2 + di, jj + 2 + dj]
        if abs(dj) == 2:
            ok &= padded[ii + 2, jj + 2 + dj // 2] & padded[ii + 2 + di, jj + 2 + dj // 2]
        elif abs(di) == 2:
            ok &= padded[ii + 2 + di // 2, jj + 2] & padded[ii + 2 + di // 2, jj + 2 + dj]
        elif di and dj:
            # a diagonal step only where the floor joins the two cells along a side, as the floor
            # is traced: never across the point where two patches of it touch corner to corner
            ok &= floor[ii + 2 + di, jj + 2] | floor[ii + 2, jj + 2 + dj]
        a, b = index[ii[ok], jj[ok]], index[ii[ok] + di, jj[ok] + dj]
        a_s += [a, b]
        b_s += [b, a]
        w_s += [np.full(len(a), math.hypot(di, dj) * cell)] * 2
    out = np.full(nodes.shape, np.inf)
    out[room] = 0.0
    sources = index[rim]
    if len(sources) == 0 or len(ids) == len(sources):
        return out
    graph = csr_matrix(
        (np.concatenate(w_s), (np.concatenate(a_s), np.concatenate(b_s))), shape=(len(ids),) * 2
    )
    reach = dijkstra(graph, indices=sources, min_only=True)
    out.flat[ids] = np.where(rim.flat[ids], 0.0, reach)
    return out


def foot_reach(reach, foot, origin, cell: float = _OUTLINE_CELL_M) -> float:
    """m: the farthest :func:`wall_reach` of a footprint's cells, grown by a cell as the walls are
    traced; ``inf`` where any of them reaches no room. A footprint too small to hold a cell's
    centre (a column of a few cm) is judged by the cell its centre lies in."""
    from scipy import ndimage

    found = _foot_cells(foot, origin, cell, reach.shape)
    if found is None or not found[2].any():
        cx, cy = sum(p[0] for p in foot) / len(foot), sum(p[1] for p in foot) / len(foot)
        i, j = int((cy - origin[1]) / cell), int((cx - origin[0]) / cell)
        inside = 0 <= i < reach.shape[0] and 0 <= j < reach.shape[1]
        return float(reach[i, j]) if inside else math.inf
    i0, j0, mask = found
    # grown by a cell inside a window a cell larger each way
    lo_i, lo_j = max(i0 - 1, 0), max(j0 - 1, 0)
    hi_i = min(i0 + mask.shape[0] + 1, reach.shape[0])
    hi_j = min(j0 + mask.shape[1] + 1, reach.shape[1])
    grown = np.zeros((hi_i - lo_i, hi_j - lo_j), bool)
    grown[i0 - lo_i : i0 - lo_i + mask.shape[0], j0 - lo_j : j0 - lo_j + mask.shape[1]] = mask
    grown = ndimage.binary_dilation(grown)  # as outline_trace grows the walls
    cells = reach[lo_i:hi_i, lo_j:hi_j][grown]
    return float(cells.max()) if cells.size else math.inf


def _outside(walls):
    """The cells reached from the grid's border without crossing ``walls``."""
    import numpy as np
    from scipy import ndimage

    labels, _ = ndimage.label(~walls)
    border = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    return np.isin(labels, np.unique(border[border > 0]))


def _steps(seed, free, most):
    """How many cell steps through ``free`` each cell lies from ``seed``, up to ``most`` (else inf)."""
    import numpy as np
    from scipy import ndimage

    ring = np.ones((3, 3), bool)
    out = np.full(seed.shape, np.inf)
    reached, front = seed.copy(), seed
    for n in range(1, most + 1):
        front = ndimage.binary_dilation(front, ring) & free & ~reached
        if not front.any():
            break
        out[front] = n
        reached |= front
    return out


def outline_rects(
    lines,
    whole,
    columns,
    bbox,
    cell: float = _OUTLINE_CELL_M,
    gap: float = _OPEN_GAP_M,
    *,
    wall_thickness: float = 0.1,
    column_ids=None,
) -> list:
    """The building's footprint as rectangles ``(x0, y0, x1, y1)``: what the walls and columns
    enclose and the walls themselves, traced on a ``cell`` grid over ``bbox``. It ends up to 8 cm
    past their outer faces, as measured: a cell past a face along the grid, down to flush with one
    running across it at an angle, and up to 11 cm past a wall thinner than its traced 7.5 cm.

    ``whole`` are the wall boxes with no opening cut, one per line of ``lines`` in its order, so
    neither a door to the outside nor a doorway without a lintel lets the outside in. A wall is
    traced at least a cell and a half thick (7.5 cm on the 5 cm grid), so a thinner one still closes
    the trace.

    The rule: the floor is everything the walls enclose and the walls themselves, and every wall
    and column must lie within ``_FIN_LIMIT_M`` of a room (:func:`rooms`, an enclosed part of at
    least 1 m²), measured inside the floor (:func:`wall_reach`). A smaller enclosure is floored but
    measures nothing. No corner, joint or
    fold is let off: a hairpin, a spike or a fin folded back is wall mass with a length like any
    other. What it cannot floor is refused, not guessed: walls that enclose no room raise
    :class:`NoOutline`; walls that would enclose a room but for a gap of up to about ``gap`` metres
    raise ``ValueError`` naming the gap; and so do the lines and columns that touch no room (one
    standing apart) or reach past the limit (a fin, a wall joining two buildings far apart, an open
    hall beside a closed room), naming them. Its cost follows the grid's cells and the walls'
    cells, never pairs of lines. ``wall_thickness`` is accepted for the callers and unused: each
    box in ``whole`` carries its own.
    """
    import numpy as np
    from scipy import ndimage

    feet, walls, outside, origin = outline_trace(whole, columns, bbox, cell)
    ox, oy = origin
    # the same walls with every gap up to `gap` bridged: a room they then close is one left open.
    # The walls are already a cell wider each side, so each side grows half the gap less a cell.
    # A round step, so a gap is bridged to the same width whichever way it runs.
    grow = max(1, int(round(gap / cell / 2)) - 1)
    yy, xx = np.mgrid[-grow : grow + 1, -grow : grow + 1]
    bridged = ndimage.binary_dilation(walls, structure=xx * xx + yy * yy <= grow * grow)
    leaking = _outside(bridged) | bridged
    # each pocket the bridging closes is judged on its own: the small pockets left where separate
    # buildings stand close together are no room, however many of them there are
    pockets, _ = ndimage.label(~leaking & outside)
    sizes = np.bincount(pockets.ravel())[1:] * cell * cell
    open_room = np.isin(pockets, 1 + np.nonzero(sizes >= 1.0)[0])
    if open_room.any():
        # The gap: the narrowest bridging that closes the room closes it there, so the cells that
        # bridging adds between the room and the outside lie in the gap, and set its width.
        dist = ndimage.distance_transform_edt(~walls)
        for r in range(1, grow + 1):
            shut = dist <= r
            room = ~_outside(shut) & ~shut & outside
            if (room & open_room).any():
                break
        # one step narrower they still met: the shortest way between them then runs through it
        far = _outside(shut)
        free = (dist > r - 1) & ~room & ~far
        steps = _steps(room, free, 4 * grow) + _steps(far, free, 4 * grow)
        ii, jj = np.nonzero(steps == steps.min())
        cx = float(ox + (jj.mean() + 0.5) * cell)
        cy = float(oy + (ii.mean() + 0.5) * cell)
        width = 2 * (r + 1) * cell  # the walls were grown a cell each side
        raise ValueError(
            f"the outline is open: a gap of about {width:.2f} m at ({cx:.2f}, {cy:.2f}) leaves a "
            "room unclosed; close it, or say --floor rect"
        )
    # The rule: every wall and column lies within _FIN_LIMIT_M of a room, measured inside the floor
    room = rooms(walls, outside, cell)
    if not room.any():
        raise NoOutline("the walls enclose no room of at least 1 m²")
    reach = wall_reach(walls, outside, room, cell)
    owners = _box_lines(lines, whole)
    refused = _refusals(
        [foot_reach(reach, foot, origin, cell) for foot in feet],
        [lines[k].get("id", k + 1) for k in owners],
        column_ids or [c + 1 for c in range(len(columns))],
    )
    if refused:
        raise ValueError("; ".join(refused) + "; or say --floor rect")
    covered = ~outside
    rects, runs_above = [], {}
    ny, nx = covered.shape
    for i in range(ny):
        row = covered[i]
        runs, j = [], 0
        while j < nx:
            if row[j]:
                k = j
                while k < nx and row[k]:
                    k += 1
                runs.append((j, k))
                j = k
            else:
                j += 1
        open_now = {}
        for run in runs:
            open_now[run] = runs_above.pop(run, i)
        for (j0, j1), start in runs_above.items():
            rects.append((ox + j0 * cell, oy + start * cell, ox + j1 * cell, oy + i * cell))
        runs_above = open_now
    for (j0, j1), start in runs_above.items():
        rects.append((ox + j0 * cell, oy + start * cell, ox + j1 * cell, oy + ny * cell))
    return rects


def _box_lines(lines, whole) -> list[int]:
    """The index in ``lines`` of the line each box of ``whole`` was cut from. With no opening cut,
    :func:`wall_boxes` builds one box per line, in the lines' order, but for a line too short to
    build any (:func:`cut_openings` keeps nothing of it): the same test picks the lines that built
    one, so a short line lying along another is never taken for it."""
    owners = [
        k for k, (a, b) in enumerate(line_segments(lines)) if cut_openings(math.dist(a, b), [])
    ]
    if len(owners) != len(whole):
        raise ValueError("the wall boxes match no lines")  # wall_boxes broke its order
    return owners


def _it(items) -> str:
    return "it" if len(items) == 1 else "them"


def _named(kind, ids) -> str:
    return f"{kind} {ids[0]}" if len(ids) == 1 else f"{kind}s {', '.join(str(i) for i in ids)}"


def _refusals(reaches, line_ids, column_ids) -> list[str]:
    """What the outline rule refuses, one clause per kind: the lines, then the columns, that touch
    no room, and those that reach past ``_FIN_LIMIT_M`` from one. ``reaches`` are the walls' and
    then the columns' :func:`foot_reach`, in the order of ``line_ids`` and ``column_ids``."""
    out = []
    for kind, ids, values in (
        ("line", line_ids, reaches[: len(line_ids)]),
        ("column", column_ids, reaches[len(line_ids) :]),
    ):
        alone = [i for i, r in zip(ids, values, strict=True) if math.isinf(r)]
        far = [(i, r) for i, r in zip(ids, values, strict=True) if _FIN_LIMIT_M < r < math.inf]
        if alone:
            verb = "touches" if len(alone) == 1 else "touch"
            out.append(
                f"{_named(kind, alone)} {verb} no room the walls enclose (an enclosed area of at "
                f"least 1 m² as traced, about 1.1 m square clear), where an outline floor cannot "
                f"reach {_it(alone)}; close "
                f"{_it(alone)} into a room or take {_it(alone)} out"
            )
        if far:
            verb = "reaches" if len(far) == 1 else "reach"
            # rounded up, so a reach just past the limit never reads as the limit
            how_far = " and ".join(f"{math.ceil(r * 100) / 100:.2f} m" for _, r in far)
            out.append(
                f"{_named(kind, [i for i, _ in far])} {verb} {how_far} from every room the walls "
                f"enclose, past the {_FIN_LIMIT_M:g} m a wall may stand from one; shorten "
                f"{_it(far)} or take {_it(far)} out"
            )
    return out


def _slabs(rects, make) -> tuple:
    """One mesh of the slabs ``make(*rect)`` builds over each rectangle, textured as one surface.

    Each slab is a :func:`~roqsim_scenes.scene_mesh_io.box_uv` box, whose UVs are metres from its own
    centre in each face's plane; they are moved to metres from the centre of all the rectangles, so
    the texture runs on across the joins. A single rectangle keeps its UVs."""
    import numpy as np

    xs = [x for r in rects for x in (r[0], r[2])]
    ys = [y for r in rects for y in (r[1], r[3])]
    mid = np.array([(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, 0.0])
    axes = np.array([(u, v) for _, u, v in mio._BOX_FACES], dtype=np.float64)  # (face, u|v, xyz)
    verts, faces, uvs, base = [], [], [], 0
    for rect in rects:
        v, f, uv = make(*rect)
        shift = np.array([(rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2, 0.0]) - mid
        verts.append(v)
        faces.append(f + base)
        uvs.append(uv + np.repeat(axes @ shift, 4, axis=0))  # 4 corners per face, in face order
        base += len(v)
    return np.vstack(verts), np.vstack(faces), np.vstack(uvs)


def _write_geometry(
    out_dir: Path, bbox, pieces, columns=(), ceiling_h: float | None = None, floor_rects=None
) -> None:
    """The floor, one OBJ per wall box ``(p0, p1, z0, z1, thickness)``, one per column
    ``(footprint, z0, z1)``, and the ceiling when ``ceiling_h`` is given. Floor and ceiling cover
    ``bbox``, or the rectangles ``floor_rects`` of the building's outline when given."""
    meshes = out_dir / "meshes"
    rects = floor_rects or [bbox]
    fv, ff, fuv = _slabs(rects, floor_box)
    mio.write_obj(meshes / "Floor.obj", fv, ff, fuv)
    for i, (p0, p1, z0, z1, thickness) in enumerate(pieces, start=1):
        wv, wf, wuv = wall_box(p0, p1, z0, z1, thickness)
        mio.write_obj(meshes / f"Wall_{i:02d}.obj", wv, wf, wuv)
    for i, (foot, z0, z1) in enumerate(columns, start=1):
        cv, cf, cuv = prism(foot, z0, z1)
        mio.write_obj(meshes / f"Column_{i:02d}.obj", cv, cf, cuv)
    if ceiling_h is not None:
        cv, cf, cuv = _slabs(rects, lambda *r: ceiling_box(*r, ceiling_h))
        mio.write_obj(meshes / "Ceiling.obj", cv, cf, cuv)


def resolve_bake_config(out_dir: Path, explicit: Path | None) -> Path:
    """Which look the bake uses: ``--bake-config`` > the scene dir's own ``scene.yaml`` > the shared one.

    The middle rung is what lets a *building* differ from the shared reference look (carpet instead of
    plaster underfoot, an exposed concrete soffit) without every generated room inheriting that
    choice: drop a ``scene.yaml`` beside the scene's ``floorplan.json``. It is authored, never
    generated, so a rebake keeps it. Same filename/precedence as ``scene_to_mjcf.py``'s own default.
    """
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"--bake-config {explicit} does not exist")
        return explicit
    own = out_dir / _SCENE_CONFIG_NAME
    return own if own.is_file() else _SHARED_CONFIG


def light_under_ceiling(config_path: Path, ceiling_h: float, tmp_dir: Path) -> Path:
    """Return a bake config whose overhead light hangs *below* ``ceiling_h`` (copying only if needed).

    The bake puts one hemispherical light at ``light.height`` above the floor. With a ceiling slab in
    the world, a light at or above the soffit is trapped above it and the room renders black -- a
    failure that looks like a broken texture, not a misplaced light. So a ceiling always pulls the
    light under it; the config is copied to ``tmp_dir`` rather than edited in place, since it may be
    the shared one every other scene bakes against.
    """
    import yaml

    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    height = float((config.get("light") or {}).get("height", 4.0))
    if height < ceiling_h:
        return config_path
    lowered = round(ceiling_h - _LIGHT_UNDER_CEILING_M, 3)
    config.setdefault("light", {})["height"] = lowered
    print(
        f"  ceiling {ceiling_h:g} m: overhead light lowered {height:g} -> {lowered:g} m "
        f"(a light above the soffit leaves the room unlit)"
    )
    out = tmp_dir / "bake.scene.yaml"
    out.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return out


def generate(
    floorplan: dict,
    out_dir: Path,
    scene_name: str,
    world_out: Path,
    markers_map: dict[str, str],
    ceiling_h: float,
    wall_thickness: float,
    opening_h: float,
    doors_map: dict[str, dict] | None = None,
    ceiling: bool = False,
    bake_config: Path | None = None,
    floor: str | None = None,
) -> Path:
    """Emit floorplan.json + scene.json + OBJs, bake the MJCF, write the world YAML. Returns it.

    ``floor`` is what the floor and a ceiling cover: ``rect``, the walls' bounding rectangle, or
    ``outline``, what the walls enclose and the walls, ending up to 8 cm past their outer faces
    (:func:`outline_rects`, which says what it refuses). Unset, it is the floorplan's own ``floor``,
    else ``rect``. A stated ``floor`` is written into the scene's floorplan.json, so a rebuild
    keeps it; an outline floor is recorded in scene.json."""
    import tempfile

    import yaml

    check_sketch(floorplan, "floorplan")
    lines = floorplan.get("lines") or []
    if len(lines) < 1:
        raise ValueError("floorplan has no wall lines to build")
    # floor + scene bounds come from the walls' and columns' extent
    bbox = bbox_of(lines, columns=floorplan.get("columns") or [], wall_thickness=wall_thickness)
    markers = floorplan.get("markers") or []
    # Fail loud on a map that does not fit the floorplan BEFORE doing any work (writing meshes,
    # baking the MJCF).
    check_markers_map(markers, markers_map)
    check_doors_map(floorplan.get("doors") or [], doors_map or {})

    # Openings are attached to a line: cut each wall into floor pieces, and over each opening a
    # piece below its sill and a lintel above its head. What fills each opening is settled here
    # too, so an opening nothing can fill is refused before anything is written.
    pieces = wall_boxes(
        lines, floorplan.get("doors") or [], ceiling_h, opening_h, thickness=wall_thickness
    )
    columns = column_pieces(
        floorplan.get("columns") or [],
        lines,
        floorplan.get("doors") or [],
        ceiling_h,
        opening_h,
        thickness=wall_thickness,
    )
    opening_plugins = opening_placements(
        lines, floorplan.get("doors") or [], doors_map or {}, ceiling_h, opening_h, wall_thickness
    )
    if floor is not None and floor not in FLOOR_KINDS:
        raise ValueError(f"--floor {floor!r} is not one of {', '.join(FLOOR_KINDS)}")
    stated = floor or floorplan.get("floor") or "rect"
    if floor is not None:
        floorplan = {**floorplan, "floor": floor}
    rects, kind = None, "rect"
    if stated == "outline":
        # whole walls: a doorway, with a lintel or without, does not open the outline
        whole = wall_boxes(lines, [], ceiling_h, opening_h, thickness=wall_thickness)
        try:
            ids = [c.get("id") for c in floorplan.get("columns") or []]
            rects, kind = (
                outline_rects(
                    lines, whole, columns, bbox, wall_thickness=wall_thickness, column_ids=ids
                ),
                "outline",
            )
        except NoOutline:
            raise ValueError(
                "--floor outline: the walls enclose no room of at least 1 m² (an open plan); use "
                "--floor rect"
            ) from None
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_geometry(out_dir, bbox, pieces, columns, ceiling_h if ceiling else None, rects)
    # The floorplan is the single source of truth: write it verbatim beside scene.json and reference
    # it (scene.json carries only the path, never a copy).
    (out_dir / _FLOORPLAN_NAME).write_text(
        json.dumps(stamp_sketch(floorplan), indent=2), encoding="utf-8"
    )
    (out_dir / "scene.json").write_text(
        json.dumps(
            scene_manifest(
                scene_name,
                bbox,
                ceiling_h,
                len(pieces),
                _FLOORPLAN_NAME,
                ceiling=ceiling,
                n_columns=len(columns),
                floor=kind,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )

    # Bake with the shared stage 2. The look is the scene's own scene.yaml if it has one, else the
    # shared generated-room look. Output beside the world YAML.
    config_path = resolve_bake_config(out_dir, bake_config)
    baked_xml = world_out.parent / scene_name / f"{scene_name}.xml"
    baked_xml.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        if ceiling:
            config_path = light_under_ceiling(config_path, ceiling_h, Path(tmp))
        # Stage 2 is a module, so call it directly: a subprocess would need a path to a script file,
        # and an installed package has no such path.
        if scene_to_mjcf.main(
            ["--scene", str(out_dir), "--config", str(config_path), "--out", str(baked_xml)]
        ):
            raise RuntimeError(f"baking {scene_name} failed; see the stage-2 output above")

    doc = world_doc(
        scene_name,
        f"{scene_name}/{scene_name}.xml",
        bbox,
        markers,
        markers_map,
        doors=opening_plugins,
    )
    world_out.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Generated from a floorplan by floorplan_to_world.py. Edit the scene's floorplan.json and\n"
        "# re-run to change walls; edit --markers-map to change props, --doors-map to change door\n"
        "# leaves. sim.world points at the baked MJCF.\n"
    )
    world_out.write_text(header + yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return world_out


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Generate a roqsim world from a floorplan.",
        epilog=exit_status.epilog(exit_status.BAD_INPUT),
    )
    ap.add_argument(
        "--floorplan", required=True, help="floorplan JSON from sketch_floorplan_by_human"
    )
    ap.add_argument(
        "--out-dir",
        required=True,
        help="scene dir to write (floorplan.json + scene.json + meshes/)",
    )
    ap.add_argument("--scene-name", required=True, help="scene/world name")
    ap.add_argument("--world-out", required=True, help="world YAML path to write")
    ap.add_argument(
        "--markers-map",
        help="JSON {marker_id: model}; required if the floorplan has markers. A value is a "
        'model name ("single_bed") or {"model": ..., "yaw_deg": ...} to also set '
        "the prop's heading (else the marker's own drawn yaw is used). A marker id the "
        "floorplan has not, or any other key, is refused",
    )
    ap.add_argument(
        "--doors-map",
        help="JSON {door_id: {...}} overriding what fills each opening (optional; an unmapped "
        "door gets a passive, closed wooden door hinged 'left', an unmapped 'kind: window' "
        "opening a window filling it). Door keys: model "
        "(door|door_glass), hinge_side (left|right), swing (+1/-1), home ({openness: 0..1}), "
        "controllable (bool -> automatic door), name, prefix, namespace, max_angle, thickness, "
        "kp, kv, speed (rad/s of open and close), color, frame_color, leaf (false -> a cased "
        "opening: casing welded, no leaf hung), leaves (2 -> a double door). Window keys: name, "
        "prefix, depth (at most the wall less 1 mm a side, shallower for a frame in its reveal), "
        "frame, glass, "
        "color, glass_color, specular, shininess, glass_specular, glass_shininess. Both: skip "
        "(true -> emit no plugin at all, for an opening something else "
        "fills or a deliberately bare gap). An id the floorplan has not, or any other key, is "
        "refused",
    )
    ap.add_argument(
        "--ceiling-h", type=float, default=2.5, help="wall/ceiling height in metres (default 2.5)"
    )
    ap.add_argument(
        "--opening-h",
        type=float,
        default=2.0,
        help="head height of an opening in metres; the wall above it becomes a lintel up to the "
        "ceiling (default 2.0; an opening's own height_m overrides this)",
    )
    ap.add_argument(
        "--wall-thickness",
        type=float,
        default=0.1,
        help="thickness in metres of a wall whose line states no thickness_m (default 0.1)",
    )
    ap.add_argument(
        "--ceiling",
        action="store_true",
        help="roof the building: a concrete slab over the whole plan, soffit at --ceiling-h. Off by "
        "default (an open plan reads better from above); the core `ceiling` plugin takes it back "
        "off at run time (`- ceiling: {keep: false, above_z: ...}`) -- `enabled:` is the reserved "
        "sibling that switches a component OFF, which for this one would leave the roof standing",
    )
    ap.add_argument(
        "--floor",
        choices=FLOOR_KINDS,
        default=None,
        help="what the floor, and a --ceiling, cover: 'rect', the walls' bounding rectangle, or "
        "'outline', what the walls enclose and the walls, ending up to 8 cm past their outer "
        "faces with no ground plane drawn round it. Default: the "
        "floorplan's own 'floor', else 'rect'. 'outline' refuses, naming the gap, the lines or "
        "the columns: walls enclosing no room, an outline left open by a gap of up to about 1 m, "
        f"a wall or column touching no room or reaching more than {_FIN_LIMIT_M:g} m from one, "
        "measured inside the floor (a fin; a shorter run-on past a corner is floored). Stated, it "
        "is kept in the scene's floorplan.json",
    )
    ap.add_argument(
        "--bake-config",
        help="scene.yaml giving the bake its look/collision/lighting (default: the scene dir's own "
        "scene.yaml if it has one, else the shared floorplan.scene.yaml)",
    )
    args = ap.parse_args(argv)

    # Every way an input can be wrong ends here as one line and exit 2 (see the module docstring).
    try:
        floorplan = _read_json(args.floorplan, "floorplan")
        markers_map = _read_json(args.markers_map, "markers map") if args.markers_map else {}
        doors_map = _read_json(args.doors_map, "doors map") if args.doors_map else {}
        out = generate(
            floorplan,
            Path(args.out_dir),
            args.scene_name,
            Path(args.world_out),
            {str(k): v for k, v in markers_map.items()},
            args.ceiling_h,
            args.wall_thickness,
            args.opening_h,
            {str(k): v for k, v in doors_map.items()},
            ceiling=args.ceiling,
            floor=args.floor,
            bake_config=Path(args.bake_config) if args.bake_config else None,
        )
    except (KeyError, ValueError, OSError) as err:
        # A KeyError's str() is the repr of its argument, quotes included; the message is the argument.
        message = err.args[0] if isinstance(err, KeyError) and err.args else err
        print(f"roqsim scenes floorplan-to-world: {message}", file=sys.stderr)
        return exit_status.BAD_INPUT
    print(f"wrote world {out} (scene dir {Path(args.out_dir)})")
    return exit_status.OK


def _read_json(path: str, what: str) -> dict:
    """A JSON document from *path*, or a ``ValueError`` saying which input is missing or not JSON."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as err:
        raise ValueError(f"{what} {path!r} cannot be read: {err.strerror or err}") from None
    try:
        return json.loads(text)
    except json.JSONDecodeError as err:
        raise ValueError(f"{what} {path!r} is not JSON: {err}") from None


if __name__ == "__main__":
    raise SystemExit(main())
