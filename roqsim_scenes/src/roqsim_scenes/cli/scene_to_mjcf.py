"""Bake an imported static scene (scene.json + meshes) into a plain MuJoCo MJCF world.

Stage 2 of the import pipeline (after ``usd_to_scene.py`` produces ``scene.json`` + per-object OBJs):
emits a self-contained ``<scene>.xml`` you load with any MuJoCo tool -- no roqsim runtime, no
plugin. It bakes, once and offline:

- one mesh geom per object (rendered from its true triangles, collided by its convex hull),
- per-object colours or textured materials (textures resolved via :mod:`roqsim.textures`, UVs scaled
  to honour ``physical_size`` -- MuJoCo ignores ``texrepeat`` on a UV'd mesh; a ``materials`` entry
  may also set ``reflectance``, ``emission``, ``specular``, ``shininess``, ``metallic`` and
  ``roughness``); an object's own ``metallic`` and ``roughness`` from the importer go on its
  material, which MuJoCo's Filament renderer and a glTF export draw and its classic renderer does
  not,
- a ground plane + hemispherical light (the plane is not drawn round a scene whose own floor
  follows its outline, ``"floor": "outline"`` in ``scene.json``; it still collides),
- the backdrop of the world's sky (:mod:`roqsim.sky`): a grey of the ambient its ``light`` gives,
  which a ``scene.yaml`` changes through ``light.fill``,
- optional extra props dropped in with ``--prop PATH,X,Y[,YAW]`` (footprint centre at X,Y, YAW in
  radians about it).

The look/collision/lighting come from a ``scene.yaml`` next to ``scene.json`` (``--config`` to override).
All referenced meshes/textures are copied next to the XML into ``assets/`` (relative paths), so the
output dir is a portable world. No git.

Usage::

    roqsim scenes scene-to-mjcf --scene depot \
        --prop ../roqsim_assets/src/roqsim_assets/models/industrial_table/industrial_table.obj,12.9,10.4

    python -m mujoco.viewer --mjcf worlds/depot/depot.xml
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np
import yaml

from roqsim import double_sided, surfaces
from roqsim.document import refuse_unknown_keys
from roqsim.pose import parse_pose
from roqsim.sky import add_backdrop
from roqsim.textures import UVScaler, resolve_texture, texture_manifest
from roqsim_scenes import scene_manifest as scene_manifest_format
from roqsim_scenes import scene_mesh_io as mio

_HERE = os.path.dirname(os.path.abspath(__file__))
# The bundled scenes ship inside the package, so resolve them through it rather than by walking up
# from this file: a relative path is only correct while the file stays where it was written.
_SCENES_DIR = os.path.join(os.path.dirname(_HERE), "scenes")

_DEFAULT_PHYSICAL_SIZE = 2.0
_LIGHT_DEFAULTS = {
    "height": 4.0,
    "diffuse": [0.4, 0.4, 0.4],
    "cutoff": 90.0,
    "fill": [0.3, 0.3, 0.3],
    # A single lamp a few metres over a furnished floor throws each prop's shadow metres wide across
    # it; a scene that would rather not see them says `castshadow: false`.
    "castshadow": True,
}


def _resolve_scene(scene: str) -> str:
    """A bundled scene name (``depot``) -> ``scenes/<name>/scene.json``; else a path to a scene.json."""
    bundled = os.path.join(_SCENES_DIR, scene, "scene.json")
    if os.path.isfile(bundled):
        return bundled
    path = os.path.abspath(scene)
    return os.path.join(path, "scene.json") if os.path.isdir(path) else path


#: Every key the bake reads from its config, by block. A key outside these is refused: a misspelt
#: ``ground_z`` or ``physical_size`` would otherwise bake the default in its place.
CONFIG_KEYS = frozenset(
    {"ground_plane", "ground_z", "floor", "light", "materials", "collision", "origin"}
)
FLOOR_KEYS = frozenset({"texture", "rgb1", "rgb2", "reflectance", "physical_size", "rgba"})
LIGHT_KEYS = frozenset({"height", "diffuse", "cutoff", "fill", "castshadow"})
MATERIAL_KEYS = frozenset(
    {
        "match",
        "texture",
        "rgba",
        "reflectance",
        "emission",
        "specular",
        "shininess",
        "metallic",
        "roughness",
        "physical_size",
    }
)
#: The material keys MuJoCo takes as a fraction from 0 to 1, set as written.
_UNIT_MATERIAL_KEYS = ("specular", "shininess", "metallic", "roughness")
#: An object's keys from the importer that go on its material as written (scene_manifest version 4).
_PBR_KEYS = ("metallic", "roughness")


def _load_config(scene_json: str, explicit: str | None) -> dict:
    """Load the generation config: ``--config`` if given, else ``scene.yaml`` beside scene.json, else {}.

    Checked by :func:`check_config` before anything reads it.
    """
    path = explicit or os.path.join(os.path.dirname(scene_json), "scene.yaml")
    if os.path.isfile(path):
        with open(path) as fh:
            config = yaml.safe_load(fh) or {}
        check_config(config, path)
        return config
    return {}


def check_config(config: dict, where: str) -> None:
    """Refuse a bake config carrying a key no block reads (see :data:`CONFIG_KEYS`)."""
    refuse_unknown_keys(config, CONFIG_KEYS, where)
    refuse_unknown_keys(config.get("floor") or {}, FLOOR_KEYS, f"{where}: floor")
    refuse_unknown_keys(config.get("light") or {}, LIGHT_KEYS, f"{where}: light")
    castshadow = (config.get("light") or {}).get("castshadow", True)
    if not isinstance(castshadow, bool):
        # a quoted "false" is a true string: it would leave the shadows on while saying otherwise
        raise ValueError(f"{where}: light: castshadow must be true or false, not {castshadow!r}")
    for i, entry in enumerate(config.get("materials") or []):
        refuse_unknown_keys(entry, MATERIAL_KEYS, f"{where}: materials[{i}]")
        for key in _UNIT_MATERIAL_KEYS:
            if key not in entry:
                continue
            value = entry[key]
            if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value <= 1:
                raise ValueError(
                    f"{where}: materials[{i}]: {key} must be a number from 0 to 1, not {value!r}"
                )


def _physical_size(entry: dict) -> float:
    png = resolve_texture(entry["texture"])
    return float(
        entry.get(
            "physical_size", texture_manifest(png).get("physical_size", _DEFAULT_PHYSICAL_SIZE)
        )
    )


def _make_material(
    spec: mujoco.MjSpec, idx: int, entry: dict, tex_names: dict[str, str]
) -> tuple[str, float]:
    """Create material ``scene_mat_{idx}`` (deduping textures by file); return (name, uv_scale)."""
    mat_name = f"scene_mat_{idx}"
    texture = entry.get("texture")
    if not texture:
        mat = spec.add_material()
        mat.name = mat_name
        mat.rgba = [float(c) for c in entry["rgba"]]
        if "reflectance" in entry:
            mat.reflectance = float(entry["reflectance"])
        if "emission" in entry:
            mat.emission = float(entry["emission"])
        _set_highlight(mat, entry)
        return mat_name, 1.0

    png = str(resolve_texture(texture))
    if png not in tex_names:
        tex = spec.add_texture()
        tex.name = f"scene_tex_{len(tex_names)}"
        tex.type = mujoco.mjtTexture.mjTEXTURE_2D
        tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_NONE
        tex.file = png
        tex_names[png] = tex.name

    size = _physical_size(entry)
    mat = spec.add_material()
    mat.name = mat_name
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex_names[png]
    mat.reflectance = float(entry.get("reflectance", texture_manifest(png).get("reflectance", 0.0)))
    mat.texuniform = (
        True  # scales UV-less / auto-projected meshes; a UV'd mesh is scaled via its UVs
    )
    mat.texrepeat = [1.0 / size, 1.0 / size]
    if entry.get("rgba") is not None:
        mat.rgba = [float(c) for c in entry["rgba"]]
    # Self-illumination. A ceiling soffit faces away from every light in the room and would otherwise
    # render near-black; a little emission is what makes it read as the lit concrete it is.
    if "emission" in entry:
        mat.emission = float(entry["emission"])
    _set_highlight(mat, entry)
    return mat_name, (1.0 / size if size > 0 else 1.0)


def _set_highlight(mat, entry: dict) -> None:
    """The highlight a material shows: MuJoCo's defaults (0.5) unless the entry says otherwise. A
    matt wall under a camera-borne headlight reads as glare round anything at its angle without it.
    ``metallic`` and ``roughness`` stay unset (MuJoCo's -1) unless the entry says them."""
    for key in _UNIT_MATERIAL_KEYS:
        if key in entry:
            setattr(mat, key, float(entry[key]))


def _scene_material(
    spec: mujoco.MjSpec,
    png: str,
    rgba: list[float] | None,
    tex_names: dict[str, str],
    mat_names: dict[tuple, str],
    pbr: dict | None = None,
) -> str:
    """Material for a texture the *importer* pinned beside scene.json (``obj['texture']``), deduped by file.

    Distinct from :func:`_make_material`, which serves ``scene.yaml`` entries: those repaint UV-less
    geometry and are auto-projected (``texuniform``), whereas this mesh arrived with the author's own
    UVs. Projecting over them would ignore the unwrap and smear the atlas — so texrepeat stays 1:1.
    """
    if png not in tex_names:
        tex = spec.add_texture()
        tex.name = f"scene_tex_src_{len(tex_names)}"
        tex.type = mujoco.mjtTexture.mjTEXTURE_2D
        tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_NONE
        tex.file = png
        tex_names[png] = tex.name
    key = (png, tuple(sorted((pbr or {}).items())))
    if key not in mat_names:
        mat = spec.add_material()
        mat.name = f"scene_mat_src_{len(mat_names)}"
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex_names[png]
        mat.texuniform = False
        mat.texrepeat = [1.0, 1.0]
        mat.rgba = [1.0, 1.0, 1.0, float(rgba[3])] if rgba else [1.0, 1.0, 1.0, 1.0]
        _set_highlight(mat, pbr or {})
        mat_names[key] = mat.name
    return mat_names[key]


def _object_material(
    spec: mujoco.MjSpec, rgba: list[float], pbr: dict, mat_names: dict[tuple, str]
) -> str:
    """The material of an untextured object the importer gave a ``metallic`` or ``roughness``: its
    colour and those, one material per distinct look."""
    key = (tuple(float(c) for c in rgba), tuple(sorted(pbr.items())))
    if key not in mat_names:
        mat = spec.add_material()
        mat.name = f"scene_mat_pbr_{len(mat_names)}"
        mat.rgba = list(key[0])
        _set_highlight(mat, pbr)
        mat_names[key] = mat.name
    return mat_names[key]


def _bounds(manifest: dict, origin: list[float]) -> tuple[list[float], list[float]]:
    lo = [manifest["bounds_min"][i] + origin[i] for i in range(3)]
    hi = [manifest["bounds_max"][i] + origin[i] for i in range(3)]
    return lo, hi


#: How far under everything visible the drawn floor sits. Big enough that no depth buffer confuses it
#: with a scene's own floor (a single coplanar geom z-fights), small enough that the
#: step at the scene's edge is not a visible cliff.
_FLOOR_VISUAL_DROP = 0.002

#: Beyond this much drop the backdrop is far enough below the walkable floor to look wrong at the
#: scene's edge, so the bake says so instead of leaving it to be discovered by looking.
_FLOOR_VISUAL_DROP_WARN = 0.1

#: Default look of the drawn floor -- the same light-gray checker the floorplan plugin uses, so a baked
#: scene and a generated room put the same floor under the robot.
_FLOOR_DEFAULTS = {
    "rgb1": [0.85, 0.85, 0.85],
    "rgb2": [0.78, 0.78, 0.79],
    "reflectance": 0.2,
    "texture": None,
}


def _add_ground_plane(
    spec: mujoco.MjSpec, manifest: dict, origin: list[float], config: dict, meshdir: str = ""
) -> None:
    """The ground, as **two** geoms: one the robot stands on, one a viewer sees.

    They are separate because they answer to different constraints. The collider must sit exactly at
    the ground height; the visual must never hide the floor a scene brought of its own. One geom
    doing both makes a drawn plane z-fight with a scene's own floor mesh across the whole room.

    A scene whose ``scene.json`` says ``"floor": "outline"`` brings a floor that ends just past its
    outer walls; it gets the collider alone, since a drawn plane would carry the floor on round it.
    """
    if not config.get("ground_plane", True):
        return
    lo, hi = _bounds(manifest, origin)
    # Precedence: explicit scene.yaml override -> the ground height the SOURCE world stated (importers
    # record it from the <plane> they skip) -> the scene's lowest point. That last one is only a guess,
    # and it is wrong for any scene with geometry below its walkable floor (an outdoor apron, a drain,
    # a loading dock): the floor lands low and everything standing on it appears sunk into it.
    ground_z = config.get("ground_z")
    if ground_z is None:
        ground_z = manifest.get("ground_z")
        if ground_z is not None:
            ground_z = float(ground_z) + origin[2]
    stated = ground_z is not None
    z = float(ground_z) if stated else lo[2]
    centre = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2]
    size = [max((hi[0] - lo[0]) / 2, 1.0), max((hi[1] - lo[1]) / 2, 1.0), 0.05]

    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.pos = [*centre, z]
    floor.size = size
    floor.rgba = [0.0, 0.0, 0.0, 0.0]  # the collider; `floor_visual` below is what anyone sees
    floor.group = 3
    floor.friction = [2.0, 0.005, 0.0001]

    if not stated:
        # Drawing a floor at a guessed height is worse than drawing none: everything standing on it
        # appears to hover or sink. Say so, though -- an unexplained void under the robot in the run
        # view otherwise reads as a broken bake.
        print(
            "  note: this scene states no ground height, so no floor is DRAWN (it still collides).\n"
            "        The run view, `roqsim render` and the viewer will show the void under the robot.\n"
            "        Fix by setting `ground_z` in the scene config, or by recording it in the "
            "importer that wrote this scene.json."
        )
        return

    if manifest.get("floor") == "outline":
        # The scene's own floor follows its outline and ends just past its outer walls; a plane
        # drawn under it would carry the floor on round the building.
        return

    visual = spec.worldbody.add_geom()
    visual.name = "floor_visual"
    visual.type = mujoco.mjtGeom.mjGEOM_PLANE
    # Under EVERY renderable vertex, not a fixed drop below `z`: a scene whose own floor is modelled
    # below its stated ground height (a recessed slab, a floor with thickness downward) would be
    # covered by a plane at a fixed offset. Under the minimum it cannot be, whatever the scene's shape.
    visual.pos = [
        *centre,
        min(z, _lowest_renderable_z(manifest, origin, meshdir, ground_z=z if stated else None))
        - _FLOOR_VISUAL_DROP,
    ]
    visual.size = size
    visual.contype = 0
    visual.conaffinity = 0
    visual.material = surfaces.surface_material(
        spec, "ground_tex", "ground_mat", config.get("floor") or {}, _FLOOR_DEFAULTS
    )
    drop = z - visual.pos[2]
    if drop > _FLOOR_VISUAL_DROP_WARN:
        print(
            f"  note: the drawn floor sits {drop:.2f} m below the ground height, because the scene has "
            f"geometry that far down. It shows only past the scene's own floor, so a large drop reads "
            f"as a step at the edge."
        )


def _lowest_renderable_z(
    manifest: dict, origin: list[float], meshdir: str, ground_z: float | None = None
) -> float:
    """The lowest point of anything a viewer *draws*, so the drawn floor can go under all of it.

    Renderable objects only. A collision-only part routinely reaches below the floor -- a wall's
    footing, a plinth -- and it cannot be covered up by definition, so letting it decide the height
    would drop the backdrop for nothing and put a visible step at the scene's edge.

    An object that RISES above a stated *ground_z* is treated the same way: it is a prop standing on
    the floor with part of itself buried (a source world sinks a decoration to hide its underside),
    and a floor drawn at the ground hides only the buried part -- which is what the source shows too.
    Lowering the whole backdrop to expose it would draw MORE than the original did, and put a 0.5 m
    step around a room to show the underside of an ornament. Geometry lying entirely below the ground
    still counts: a recessed slab or an outdoor apron IS floor down there, and covering it is the
    failure this function exists to prevent. Without a stated ground height nothing can be classified
    this way, so every renderable object counts -- the conservative read.

    The manifest bounds are the fallback for a mesh that will not read, and only then: they cover every
    object including the ones that do not render, so using them unconditionally would hit
    exactly the footing problem. Falling back keeps the guarantee that matters -- the floor lands lower
    than it needed to, never higher, so it can still hide nothing.
    """
    lowest = math.inf
    unreadable = False
    for obj in manifest["objects"]:
        if not obj.get("render", True):
            continue
        try:
            subs = mio.read_mesh(Path(meshdir) / obj["mesh"])
        except Exception:
            unreadable = True
            continue
        for sub in subs:
            if not len(sub.verts):
                continue
            top = float(sub.verts[:, 2].max()) + origin[2]
            if ground_z is not None and top > ground_z:
                continue  # a prop standing on the floor, part buried: the floor is meant to hide that
            lowest = min(lowest, float(sub.verts[:, 2].min()) + origin[2])
    if unreadable:
        lo, _ = _bounds(manifest, origin)
        return min(lowest, lo[2])
    # Nothing to go under: every renderable object either starts at the ground or rises above it. That
    # is not a missing answer -- it is "a floor at the ground height hides nothing" -- so say so, and
    # let the caller keep its stated height rather than dropping the backdrop to a scene-bounds guess.
    if lowest is math.inf:
        return math.inf
    return lowest


def _add_lights(spec: mujoco.MjSpec, manifest: dict, origin: list[float], config: dict) -> None:
    cfg = {**_LIGHT_DEFAULTS, **(config.get("light") or {})}
    fill = [float(v) for v in cfg["fill"]]
    if any(fill):
        spec.visual.headlight.ambient = fill
    lo, hi = _bounds(manifest, origin)
    light = spec.worldbody.add_light()
    light.pos = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2] + float(cfg["height"])]
    light.dir = [0, 0, -1]
    light.diffuse = [float(v) for v in cfg["diffuse"]]
    light.exponent = 0.0
    light.cutoff = float(cfg["cutoff"])
    light.castshadow = bool(cfg["castshadow"])
    # The world's sky behind it: a grey of the ambient above (roqsim.sky), not MuJoCo's black.
    add_backdrop(spec)


def _obj_footprint(path: str) -> tuple[float, float, float]:
    """(center_x, center_y, min_z) of an OBJ's vertices -- to centre a prop at (x, y) on the floor."""
    xs, ys, zs = [], [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                _, x, y, z = line.split()[:4]
                xs.append(float(x))
                ys.append(float(y))
                zs.append(float(z))
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, min(zs)


def _slug(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z_]", "_", name).strip("_") or "prop"


def _parse_prop(spec_str: str) -> tuple[str, list[float], list[float]]:
    """``(path, [x, y], quat)`` from ``PATH,X,Y[,YAW]``, YAW in radians as in a world's ``pose:``."""
    parts = spec_str.split(",")
    if len(parts) not in (3, 4):
        sys.exit(f"--prop {spec_str!r}: expected PATH,X,Y[,YAW]")
    values = {}
    for field, text in zip(("X", "Y", "YAW"), parts[1:], strict=False):
        try:
            values[field] = float(text)
        except ValueError:
            sys.exit(f"--prop {spec_str!r}: {field} must be a number, got {text!r}")
    pose = {"position": {"x": values["X"], "y": values["Y"]}}
    if "YAW" in values:
        pose["orientation"] = {"yaw": values["YAW"]}
    (x, y, _), quat = parse_pose(pose)
    return os.path.abspath(parts[0]), [x, y], quat


def _add_prop(spec: mujoco.MjSpec, spec_str: str) -> str:
    path, (x, y), quat = _parse_prop(spec_str)
    if not os.path.isfile(path):
        sys.exit(f"prop mesh not found: {path}")
    cx, cy, zmin = _obj_footprint(path)
    name = f"prop_{_slug(os.path.splitext(os.path.basename(path))[0])}"

    m = spec.add_mesh()
    m.name = name
    m.file = path
    m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL  # imported props can be non-watertight
    g = spec.worldbody.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_MESH
    g.meshname = name
    # Footprint centred at (x, y), base on the floor. The geom turns about the OBJ's origin, not its
    # footprint centre, so the centre is subtracted rotated.
    centre = np.zeros(3)
    mujoco.mju_rotVecQuat(centre, np.array([cx, cy, 0.0]), np.array(quat))
    g.pos = [x - centre[0], y - centre[1], -zmin]
    g.quat = quat
    g.rgba = [0.62, 0.5, 0.38, 1.0]  # MuJoCo ignores OBJ .mtl; give the prop a neutral wood tone
    return name


def twin_obj(src: str, dst: str) -> int:
    """Write *src*'s OBJ to *dst* as triangles (a polygon fanned from its first corner), each then a second time, wound the other way with its normal turned round, in the
    same order (:func:`roqsim.double_sided.twinned`); returns the triangles written. Positions and
    texture coordinates are shared, so each twin lies on its face.

    Every face corner must carry a normal: without one MuJoCo smooths a vertex's normal over the
    faces and their twins together, which shades both sides wrongly. A polygon of more than three
    corners must be flat and convex: only there is a fan from its first corner the surface MuJoCo
    draws of it, which splits a concave one along another diagonal."""
    if Path(src).suffix.lower() != ".obj":
        raise SystemExit(f"scene-to-mjcf: a double-sided object needs an OBJ mesh, not {src}")
    lines, tris, normals, points = [], [], [], []
    counts = {"v": 0, "vt": 0, "vn": 0}
    with open(src) as fh:
        for line in fh:
            key = line.split(maxsplit=1)[0] if line.strip() else ""
            if key == "f":
                c = [_absolute(x, counts) for x in line.split()[1:]]
                if any(vn is None for _, _, vn in c):
                    raise SystemExit(
                        f"scene-to-mjcf: a double-sided object's mesh needs a normal at every face "
                        f"corner, and {src} has a face without: {line.strip()} "
                        "(write its normals, or pass --single-sided)"
                    )
                if len(c) > 3 and not _flat_convex(np.array([points[v - 1] for v, _, _ in c])):
                    raise SystemExit(
                        f"scene-to-mjcf: a double-sided object's polygons must be flat and convex, "
                        f"and {src} has one that is not: {line.strip()} "
                        "(triangulate it, or pass --single-sided)"
                    )
                tris += [(c[0], c[i], c[i + 1]) for i in range(1, len(c) - 1)]
                continue
            if key in counts:
                counts[key] += 1
                if key == "v":
                    points.append([float(x) for x in line.split()[1:4]])
                if key == "vn":
                    normals.append([-float(x) for x in line.split()[1:4]])
            lines.append(line if line.endswith("\n") else line + "\n")
    base = counts["vn"]
    lines += ["vn " + " ".join(repr(x) for x in n) + "\n" for n in normals]
    lines += ["f " + " ".join(_corner(*c) for c in t) + "\n" for t in tris]
    for t in tris:
        twin = [(v, vt, None if vn is None else vn + base) for v, vt, vn in reversed(t)]
        lines.append("f " + " ".join(_corner(*c) for c in twin) + "\n")
    with open(dst, "w") as fh:
        fh.writelines(lines)
    return 2 * len(tris)


def _flat_convex(p: np.ndarray) -> bool:
    """Whether the polygon of corners *p* (in order) lies in one plane and turns one way round."""
    n = np.zeros(3)
    for a, b in zip(p, np.roll(p, -1, axis=0), strict=True):  # Newell's normal
        n += np.cross(a, b)
    size = float(np.ptp(p, axis=0).max())
    if np.linalg.norm(n) <= 1e-12 * max(size, 1e-12) ** 2:
        return False
    n /= np.linalg.norm(n)
    if np.abs((p - p[0]) @ n).max() > 1e-6 * size:
        return False
    turns = (
        np.cross(np.roll(p, -1, axis=0) - p, np.roll(p, -2, axis=0) - np.roll(p, -1, axis=0)) @ n
    )
    return bool((turns >= -1e-12 * size**2).all())


def _corner(v: int, vt: int | None, vn: int | None) -> str:
    if vt is None and vn is None:
        return str(v)
    return f"{v}/{'' if vt is None else vt}/{'' if vn is None else vn}"


def _absolute(corner: str, counts: dict) -> tuple:
    """An OBJ face corner ``v[/vt][/vn]`` as absolute indices (``None`` where it has none); a
    negative index counts back from the elements read so far."""
    parts = corner.split("/") + ["", ""]
    out = []
    for value, key in zip(parts[:3], ("v", "vt", "vn"), strict=True):
        if not value:
            out.append(None)
            continue
        i = int(value)
        out.append(i if i > 0 else counts[key] + 1 + i)
    return tuple(out)


def build_spec(
    scene_json: str,
    config: dict,
    props: list[str],
    uv_scaler: UVScaler,
    twin_dir: str | None = None,
) -> mujoco.MjSpec:
    """Build the MjSpec for a scene + props. ``uv_scaler`` must outlive the caller's asset relocation,
    as must *twin_dir*, where the meshes of double-sided objects are written with their twin faces;
    without one (``None``), a double-sided object is drawn from its front only."""
    with open(scene_json) as fh:
        manifest = json.load(fh)
    scene_manifest_format.check(manifest, scene_json)
    meshdir = os.path.dirname(scene_json)
    materials = config.get("materials") or []
    collide_scene = config.get("collision", "convex") == "convex"
    origin = [float(v) for v in config.get("origin", [0.0, 0.0, 0.0])]

    spec = mujoco.MjSpec()
    # Name the model after the scene so the viewer never shows MuJoCo's default "MuJoCo Model" title.
    spec.modelname = str(manifest.get("name") or "scene")
    tex_names: dict[str, str] = {}
    mat_names: dict[int, str] = {}
    uv_scales: dict[int, float] = {}
    src_mat_names: dict[tuple, str] = {}
    pbr_mat_names: dict[tuple, str] = {}
    sided: list[str] = []

    for obj in manifest["objects"]:
        name = f"scene_{obj['name']}"
        mesh_file = os.path.join(meshdir, obj["mesh"])
        mat_idx = next(
            (i for i, e in enumerate(materials) if fnmatch.fnmatch(obj["name"], e["match"])), None
        )
        if mat_idx is not None and mat_idx not in mat_names:
            mat_names[mat_idx], uv_scales[mat_idx] = _make_material(
                spec, mat_idx, materials[mat_idx], tex_names
            )
        if mat_idx is not None and uv_scales[mat_idx] != 1.0:
            mesh_file = uv_scaler.scaled(mesh_file, uv_scales[mat_idx], name)
        if obj.get("double_sided") and twin_dir is not None and obj.get("render", True):
            # MuJoCo draws a face from its front only: the mesh holds each face again, reverse-
            # wound, and stays one geom, so every reader sees one object (roqsim.double_sided).
            twin_file = os.path.join(twin_dir, f"{name}{Path(mesh_file).suffix}")
            twin_obj(mesh_file, twin_file)
            mesh_file = twin_file
            sided.append(name)

        m = spec.add_mesh()
        m.name = name
        m.file = mesh_file
        # Scene geoms hang off worldbody and are static, so their inertia is never used -- but MuJoCo
        # still computes it, and refuses a zero-volume mesh. Splitting a visual per material isolates
        # exactly such meshes (a floor decal is a flat quad), so ask for shell inertia instead.
        m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        g = spec.worldbody.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_MESH
        g.meshname = name
        g.pos = origin
        pbr = {k: float(obj[k]) for k in _PBR_KEYS if k in obj}
        if mat_idx is not None:
            g.material = mat_names[mat_idx]
        elif obj.get("texture"):
            # The importer carried the source model's own texture + UVs through. A scene.yaml `materials`
            # entry still wins above: that is the deliberate override, this is the faithful default.
            g.material = _scene_material(
                spec,
                os.path.join(meshdir, obj["texture"]),
                obj.get("rgba"),
                tex_names,
                src_mat_names,
                pbr,
            )
        elif pbr:
            g.material = _object_material(
                spec, obj.get("rgba", [0.7, 0.7, 0.72, 1.0]), pbr, pbr_mat_names
            )
        else:
            g.rgba = [float(c) for c in obj.get("rgba", [0.7, 0.7, 0.72, 1.0])]
        if not (collide_scene and obj.get("collide", True)):
            g.contype = 0
            g.conaffinity = 0
        if not obj.get("render", True):
            # A collision stand-in with a distinct visual mesh: keep it in group 3 so it still
            # collides and can be toggled on for debugging, but does not box in the mesh it stands for.
            g.group = 3

    double_sided.record(spec, sided)
    _add_ground_plane(spec, manifest, origin, config, meshdir)
    _add_lights(spec, manifest, origin, config)
    for p in props:
        print(f"+ prop {_add_prop(spec, p)}  <- {p}")
    return spec


def _relocate_assets(spec: mujoco.MjSpec, assets_dir: str) -> None:
    """Copy every referenced mesh/texture into ``assets_dir``, rewriting refs to relative basenames.

    ``to_xml()`` opens the files (relative to ``meshdir``) while serialising, so the dirs are set to the
    absolute ``assets_dir`` here and :func:`main` rewrites that prefix to a relative ``assets/``.
    """
    os.makedirs(assets_dir, exist_ok=True)
    for coll in (spec.meshes, spec.textures):
        for asset in coll:
            src = getattr(asset, "file", "") or ""
            if src:
                shutil.copyfile(src, os.path.join(assets_dir, os.path.basename(src)))
                asset.file = os.path.basename(src)
    spec.meshdir = assets_dir
    spec.texturedir = assets_dir


def main(argv: list | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scene", default="depot", help="bundled scene name or path to a scene.json")
    ap.add_argument(
        "--config", help="generation config YAML (default: scene.yaml beside scene.json)"
    )
    ap.add_argument("--out", help="output MJCF path (default: worlds/<scene>/<scene>.xml)")
    ap.add_argument(
        "--prop",
        action="append",
        default=[],
        help="prop to add: 'PATH,X,Y[,YAW]', footprint centre at X,Y, YAW in radians",
    )
    ap.add_argument(
        "--single-sided",
        action="store_true",
        help="draw a double-sided object from its front only, without its twin faces",
    )
    args = ap.parse_args(argv)

    scene_json = _resolve_scene(args.scene)
    if not os.path.isfile(scene_json):
        sys.exit(f"scene.json not found: {scene_json}")
    config = _load_config(scene_json, args.config)
    name = os.path.basename(os.path.dirname(scene_json))
    out = os.path.abspath(
        args.out or os.path.join(os.path.dirname(_HERE), "worlds", name, f"{name}.xml")
    )

    uv_scaler = UVScaler(prefix="scene_to_mjcf_uv_")  # kept alive until the assets are copied
    twins = tempfile.TemporaryDirectory(prefix="scene_to_mjcf_twins_")
    spec = build_spec(
        scene_json, config, args.prop, uv_scaler, None if args.single_sided else twins.name
    )
    with open(scene_json) as fh:
        sided = sum(1 for o in json.load(fh)["objects"] if o.get("double_sided"))
    if sided:
        print(
            f"  {sided} double-sided object(s): "
            + (
                "drawn from their front only (--single-sided)"
                if args.single_sided
                else "drawn from both sides, each face twice (--single-sided: front only)"
            )
        )

    outdir = os.path.dirname(out)
    assets_dir = os.path.join(outdir, "assets")
    os.makedirs(outdir, exist_ok=True)
    _relocate_assets(spec, assets_dir)

    xml = spec.to_xml().replace(assets_dir, "assets")  # abs meshdir -> relative 'assets/'
    with open(out, "w") as fh:
        fh.write(xml)

    model = mujoco.MjModel.from_xml_path(out)  # verify it loads as a plain MJCF
    print(f"wrote {out}\n  loads OK: ngeom={model.ngeom} nmesh={model.nmesh} ntex={model.ntex}")


if __name__ == "__main__":
    main()
