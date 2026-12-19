"""Convert an IsaacSim/USD world into a roqsim static scene (per-object OBJ + a JSON manifest).

It runs inside Blender (4.x, which ships a USD importer); ``roqsim`` starts Blender for it::

    roqsim scenes usd-to-scene <input.usd> src/roqsim_scenes/scenes/<name> <name> \
        [--unit-scale S] [--material-rgba NAME=R,G,B[,A]]

For each USD mesh prim it writes ``<name>/meshes/<obj>.obj`` (world-space, in **metres**, MuJoCo
Z-up) and records the prim in ``<name>/scene.json`` with its diffuse ``rgba``, its material, where
that colour came from (``rgba_from``), its triangle count and a ``collide`` flag. Stage 2,
``scene_to_mjcf.py``, reads that manifest and bakes one MuJoCo geom per object into a plain MJCF
world -- rendered from the true triangles, collided by each object's own convex hull.

Why per-object (not one merged mesh): MuJoCo collides a mesh by its **convex hull**. One merged
building mesh hulls into a solid block that fills the interior (why ``roqsim_mobile``'s floorplan
disables mesh collision); keeping the USD's separate prims means each wall/desk hulls into a sane
solid on its own, so the scene is collidable for free.

**Units.** The stage's ``metersPerUnit`` scales it to metres; a stage that does not author it is in
centimetres, USD's fallback. Blender's importer does not apply it, so this
tool does. ``--unit-scale`` overrides the stage, and the manifest records which one was used
(``unit_scale_from``). Blender's USD importer already resolves the stage up-axis to Blender's Z-up,
MuJoCo's too, so the OBJ holds Blender's world coordinates unchanged, written by :func:`write_obj`
to single-precision round-trip (Blender's own exporter rounds to the micrometre).

**Materials.** A MuJoCo geom has one material, so a mesh whose faces are bound to several materials
(``GeomSubset``) becomes one object per material, ``<prim>__<material>``, holding exactly that
material's faces. A ``UsdPreviewSurface`` gives its diffuse colour (``rgba_from: preview``). A material
that only an MDL shader describes cannot be carried (MuJoCo, glTF and Blender do not read MDL); its
object takes ``--material-rgba`` for that material when given, else the shader's own diffuse colour
input when it has one (``OmniSurface``'s ``diffuse_reflection_color``, ``OmniPBR``'s
``diffuse_color_constant``), else a neutral grey -- and either way the manifest names the MDL module
(``mdl``) and the stand-in, and the summary lists every such material.

**Both sides.** A mesh the stage marks ``doubleSided`` is meant to be seen from both sides; its
objects say so (``double_sided``), and the summary counts them. ``scene-to-mjcf`` draws their backs
for MuJoCo, whose renderer shows a face from its front only (:mod:`roqsim.double_sided`).

**What is not drawn.** Blender imports what the stage draws: a prim authored ``invisible``, or of
purpose ``guide`` or ``proxy``, is skipped. Each such mesh is listed in the manifest (``hidden``) with
its triangle count, so a part the file hides is named, not lost.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

# Default gray for a prim whose material carries no usable diffuse colour.
_DEFAULT_RGBA = [0.7, 0.7, 0.72, 1.0]

#: The diffuse colour inputs of the MDL shaders that have one, in the order they are tried.
_MDL_COLOUR_INPUTS = ("diffuse_reflection_color", "diffuse_color_constant")


def _argv() -> list[str]:
    """Args after the ``--`` separator Blender uses to hand script args through."""
    return sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []


def _safe(name: str, used: set[str]) -> str:
    """A filesystem-safe, unique slug for a prim name (OBJ filename + geom name)."""
    slug = re.sub(r"[^0-9A-Za-z_.-]", "_", name).strip("_") or "mesh"
    base, i = slug, 1
    while slug in used:
        slug = f"{base}_{i}"
        i += 1
    used.add(slug)
    return slug


def stage_unit_scale(stage) -> float:
    """Metres per stage unit: the authored ``metersPerUnit``, else USD's fallback, centimetres."""
    from pxr import UsdGeom

    return float(UsdGeom.GetStageMetersPerUnit(stage))


def material_table(stage) -> dict[str, dict]:
    """Each USD material by prim name: ``{"mdl": module or None, "rgba": colour or None}``.

    ``mdl`` is set for a material only an MDL shader describes (no ``UsdPreviewSurface``); ``rgba`` is
    then that shader's own diffuse colour input, when it has one. A name two materials share maps to
    ``None``: which of them Blender kept under that name cannot be told.
    """
    from pxr import Usd, UsdShade

    table: dict[str, dict | None] = {}
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdShade.Material):
            continue
        mat = UsdShade.Material(prim)
        entry: dict = {"mdl": None, "rgba": None}
        if not mat.ComputeSurfaceSource()[0]:
            shader = mat.ComputeSurfaceSource("mdl")[0]
            if shader:
                asset = shader.GetPrim().GetAttribute("info:mdl:sourceAsset").Get()
                entry["mdl"] = os.path.basename(asset.path) if asset else "unknown.mdl"
                for key in _MDL_COLOUR_INPUTS:
                    inp = shader.GetInput(key)
                    if inp and inp.Get() is not None:
                        entry["rgba"] = [round(float(c), 4) for c in inp.Get()] + [1.0]
                        break
        name = prim.GetName()
        table[name] = None if name in table else entry
    return table


def double_sided_table(stage) -> dict[str, bool | None]:
    """Each drawn mesh prim's ``doubleSided``, by prim name; ``None`` for a name two prims share
    with different values, as which of them Blender kept under that name cannot be told."""
    from pxr import Usd, UsdGeom

    table: dict[str, bool | None] = {}
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        value = bool(UsdGeom.Mesh(prim).GetDoubleSidedAttr().Get())
        name = prim.GetName()
        table[name] = value if table.get(name, value) == value else None
    return table


def hidden_meshes(stage) -> list[dict]:
    """The mesh prims the stage does not draw (invisible, or of purpose guide or proxy)."""
    from pxr import Usd, UsdGeom

    out = []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        img = UsdGeom.Imageable(prim)
        if img.ComputeVisibility() == "invisible" or img.ComputePurpose() in ("guide", "proxy"):
            counts = UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get() or []
            out.append(
                {"prim": str(prim.GetPath()), "triangles": int(sum(max(0, n - 2) for n in counts))}
            )
    return out


def parse_material_rgba(items: list[str]) -> dict[str, list[float]]:
    """``NAME=R,G,B[,A]`` (linear, 0..1) -> {NAME: [R, G, B, A]}."""
    out = {}
    for item in items:
        name, sep, value = item.partition("=")
        parts = value.split(",") if sep else []
        if not name or len(parts) not in (3, 4):
            raise SystemExit(f"--material-rgba wants NAME=R,G,B[,A], not {item!r}")
        rgba = [float(v) for v in parts] + ([1.0] if len(parts) == 3 else [])
        if not all(0.0 <= v <= 1.0 for v in rgba):
            raise SystemExit(f"--material-rgba: each component is from 0 to 1, not {item!r}")
        out[name] = rgba
    return out


def _preview_rgba(mat) -> list[float]:
    """Diffuse RGBA of a Blender material (Principled BSDF base colour, else viewport colour)."""
    if mat.use_nodes:
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is not None:
            c = bsdf.inputs["Base Color"].default_value
            a = bsdf.inputs["Alpha"].default_value
            return [round(c[0], 4), round(c[1], 4), round(c[2], 4), round(float(a), 4)]
    c = mat.diffuse_color
    return [round(c[0], 4), round(c[1], 4), round(c[2], 4), round(c[3], 4)]


def _usd_name(mat) -> str:
    """The USD prim name of a Blender material (Blender suffixes a repeated name with ``.NNN``)."""
    return re.sub(r"\.\d{3}$", "", mat.name)


def _look(mat, table: dict, override: dict) -> dict:
    """What a part is drawn with: its ``rgba``, where that came from, and its material."""
    if mat is None:
        return {"rgba": list(_DEFAULT_RGBA), "rgba_from": "default"}
    name = _usd_name(mat)
    info = table.get(name)
    look: dict = {"material": name}
    if info and info["mdl"]:
        look["mdl"] = info["mdl"]
        if name in override:
            look.update(rgba=override[name], rgba_from="--material-rgba")
        elif info["rgba"]:
            look.update(rgba=info["rgba"], rgba_from="mdl-input")
        else:
            look.update(rgba=list(_DEFAULT_RGBA), rgba_from="default")
    elif name in override:
        look.update(rgba=override[name], rgba_from="--material-rgba")
    else:
        look.update(rgba=_preview_rgba(mat), rgba_from="preview")
    return look


def write_obj(path: str, obj) -> int:
    """Write *obj*'s triangles in world space to an OBJ and return how many there are.

    Positions are written with nine significant digits, which round-trips the single-precision
    coordinates Blender holds, where Blender's own OBJ exporter rounds to the micrometre. Each corner
    keeps its normal (the source's split normals) and, where the mesh has them, its UV.
    """
    import numpy as np

    me = obj.data
    me.calc_loop_triangles()
    n_v, n_l, n_t = len(me.vertices), len(me.loops), len(me.loop_triangles)
    co = np.empty(n_v * 3, np.float32)
    me.vertices.foreach_get("co", co)
    m = np.array(obj.matrix_world, dtype=np.float64)
    co = co.reshape(-1, 3).astype(np.float64) @ m[:3, :3].T + m[:3, 3]
    nrm = np.empty(n_l * 3, np.float32)
    me.corner_normals.foreach_get("vector", nrm)
    nrm = nrm.reshape(-1, 3).astype(np.float64) @ np.linalg.inv(m[:3, :3])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)
    nrm, n_idx = np.unique(np.round(nrm, 6), axis=0, return_inverse=True)
    tv = np.empty(n_t * 3, np.int64)
    tl = np.empty(n_t * 3, np.int64)
    me.loop_triangles.foreach_get("vertices", tv)
    me.loop_triangles.foreach_get("loops", tl)
    lines = [f"o {obj.name}"]
    lines += [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in co]
    lines += [f"vn {x:.6g} {y:.6g} {z:.6g}" for x, y, z in nrm]
    v1, n1 = tv + 1, n_idx.reshape(-1)[tl] + 1
    if me.uv_layers.active is not None:
        uv = np.empty(n_l * 2, np.float32)
        me.uv_layers.active.data.foreach_get("uv", uv)
        uv, uv_idx = np.unique(uv.reshape(-1, 2), axis=0, return_inverse=True)
        lines += [f"vt {u:.9g} {v:.9g}" for u, v in uv]
        t1 = uv_idx.reshape(-1)[tl] + 1
        corners = [f"{a}/{b}/{c}" for a, b, c in zip(v1, t1, n1, strict=True)]
    else:
        corners = [f"{a}//{c}" for a, c in zip(v1, n1, strict=True)]
    lines += [
        f"f {a} {b} {c}"
        for a, b, c in zip(corners[0::3], corners[1::3], corners[2::3], strict=True)
    ]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return n_t


def _parts(obj):
    """``(material, object)`` per material of *obj*: itself when it has one material, else a temporary
    object per material slot holding exactly that slot's faces (vertices and normals untouched)."""
    import bmesh
    import bpy

    slots = [s.material for s in obj.material_slots]
    if len(slots) <= 1:
        yield (slots[0] if slots else None), obj, False
        return
    for i, mat in enumerate(slots):
        me = obj.data.copy()
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index != i], context="FACES")
        bm.to_mesh(me)
        bm.free()
        if not me.polygons:
            bpy.data.meshes.remove(me)
            continue
        part = bpy.data.objects.new(f"{obj.name}__{mat.name if mat else i}", me)
        part.matrix_world = obj.matrix_world
        yield mat, part, True


def main() -> None:
    import bpy
    import mathutils
    from pxr import Usd

    # Named explicitly: this parser runs inside Blender's interpreter, whose argv[0] is `blender`,
    # and a usage line reading `usage: blender ...` sends the reader off to spell an invocation
    # that does not exist.
    ap = argparse.ArgumentParser(prog="roqsim scenes usd-to-scene")
    ap.add_argument("input_usd")
    ap.add_argument("out_dir")
    ap.add_argument("scene_name")
    ap.add_argument(
        "--unit-scale",
        type=float,
        default=None,
        help="USD units -> metres; default: the stage's metersPerUnit (unauthored: 0.01)",
    )
    ap.add_argument(
        "--material-rgba",
        action="append",
        default=[],
        metavar="NAME=R,G,B[,A]",
        help="the colour a USD material is drawn with (linear 0..1); for an MDL material, its stand-in",
    )
    args = ap.parse_args(_argv())
    override = parse_material_rgba(args.material_rgba)

    stage = Usd.Stage.Open(os.path.abspath(args.input_usd))
    if args.unit_scale is None:
        unit_scale, unit_from = stage_unit_scale(stage), "metersPerUnit"
    else:
        unit_scale, unit_from = args.unit_scale, "--unit-scale"
    table = material_table(stage)
    sides = double_sided_table(stage)
    hidden = hidden_meshes(stage)
    del stage

    meshes_dir = os.path.join(args.out_dir, "meshes")
    os.makedirs(meshes_dir, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.usd_import(filepath=os.path.abspath(args.input_usd), import_materials=True)

    scale = mathutils.Matrix.Scale(unit_scale, 4)
    objs = [o for o in bpy.data.objects if o.type == "MESH" and o.data.polygons]

    used: set[str] = set()
    entries: list[dict] = []
    unknown_sides: set[str] = set()
    lo = [float("inf")] * 3
    hi = [float("-inf")] * 3

    for obj in objs:
        # Bake the unit scale into the world transform so the exported OBJ is metres at the origin.
        obj.matrix_world = scale @ obj.matrix_world

        for c in obj.bound_box:
            w = obj.matrix_world @ mathutils.Vector(c)
            for i in range(3):
                lo[i] = min(lo[i], w[i])
                hi[i] = max(hi[i], w[i])

        two_sided = sides.get(re.sub(r"\.\d{3}$", "", obj.name))
        for mat, part, temporary in _parts(obj):
            slug = _safe(part.name, used)
            rel = os.path.join("meshes", f"{slug}.obj")
            triangles = write_obj(os.path.join(args.out_dir, rel), part)
            entry = {"name": slug, "mesh": rel, **_look(mat, table, override)}
            entry.update(triangles=triangles, collide=True)
            if two_sided:
                entry["double_sided"] = True
            elif two_sided is None:
                unknown_sides.add(obj.name)
            entries.append(entry)
            if temporary:
                me = part.data
                bpy.data.objects.remove(part)
                bpy.data.meshes.remove(me)

    stand_ins: dict[str, dict] = {}
    for e in entries:
        if e.get("mdl"):
            s = stand_ins.setdefault(
                e["material"], {"mdl": e["mdl"], "rgba": e["rgba"], "from": e["rgba_from"], "n": 0}
            )
            s["n"] += 1

    # The stamp of roqsim_scenes.scene_manifest, written literally: this runs under Blender's own
    # Python, which cannot import the package. A test keeps the two equal.
    manifest = {
        "format": "roqsim_scenes.scene_manifest",
        "version": 1,
        "name": args.scene_name,
        "source": os.path.basename(args.input_usd),
        "unit_scale": unit_scale,
        "unit_scale_from": unit_from,
        "bounds_min": [round(v, 4) for v in lo],
        "bounds_max": [round(v, 4) for v in hi],
        "objects": entries,
        "hidden": hidden,
    }
    with open(os.path.join(args.out_dir, "scene.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)

    for name, s in sorted(stand_ins.items()):
        print(
            f"  MDL material {name!r} ({s['mdl']}) cannot be carried: {s['n']} object(s) drawn "
            f"rgba {s['rgba']} ({s['from']})"
        )
    sided = sum(1 for e in entries if e.get("double_sided"))
    print(
        f"  {sided} of {len(entries)} object(s) are double-sided (doubleSided): scene-to-mjcf draws "
        "their backs for MuJoCo"
    )
    if unknown_sides:
        print(
            f"  {len(unknown_sides)} mesh(es) match no single prim's doubleSided (a name two prims "
            f"share with different values, or none), drawn one-sided: "
            f"{', '.join(sorted(unknown_sides)[:5])}"
        )
    if hidden:
        print(
            f"  {len(hidden)} mesh prim(s) the stage does not draw were skipped "
            f"({sum(h['triangles'] for h in hidden)} triangles); scene.json lists them under 'hidden'"
        )
    print(
        f"SCENE_OK objects={len(entries)} triangles={sum(e['triangles'] for e in entries)} "
        f"unit_scale={unit_scale} ({unit_from}) bounds_min={manifest['bounds_min']} "
        f"bounds_max={manifest['bounds_max']}"
    )


if __name__ == "__main__":
    main()
