r"""Convert an IsaacSim/USD world into a roqsim static scene (per-object OBJ + a JSON manifest).

It runs inside Blender (4.1 or later, which ships a USD importer and the corner normals it reads);
``roqsim`` starts Blender for it::

    roqsim scenes usd-to-scene <input.usd> src/roqsim_scenes/scenes/<name> <name> \
        [--unit-scale S] [--material-rgba NAME=R,G,B[,A]] [--material-pbr NAME=METALLIC,ROUGHNESS]

For each USD mesh prim, and each gprim defined by its parameters (a ``Cube``, ``Sphere``,
``Cylinder``, ``Cone``, ``Capsule``, ``Plane``, ...) that the running Blender turns into a mesh, it
writes ``<name>/meshes/<obj>.obj`` (world-space, in **metres**, MuJoCo
Z-up) and records the prim in ``<name>/scene.json`` with its diffuse ``rgba``, its material, where
that colour came from (``rgba_from``), its triangle count and a ``collide`` flag. Stage 2,
``scene_to_mjcf.py``, reads that manifest and bakes one MuJoCo geom per object into a plain MJCF
world -- rendered from the true triangles, collided by each object's own convex hull.

Why per-object (not one merged mesh): MuJoCo collides a mesh by its **convex hull**. One merged
building mesh hulls into a solid block that fills the interior (why ``roqsim_mobile``'s floorplan
disables mesh collision); keeping the USD's separate prims means each wall/desk hulls into a sane
solid on its own, so the scene is collidable for free.

**Units.** The stage's ``metersPerUnit`` scales it to metres; a stage that does not author it is in
centimetres, USD's fallback. The tool applies it, and tells Blender's importer not to (from
Blender 4.4 on, the importer scales by it unless told otherwise). ``--unit-scale`` overrides the
stage, and the manifest records which one was used (``unit_scale_from``). Blender's USD importer
already resolves the stage up-axis to Blender's Z-up, MuJoCo's too, so the OBJ holds Blender's world
coordinates unchanged, written by :func:`write_obj` to single-precision round-trip (Blender's own
exporter rounds to the micrometre).

**Materials.** A MuJoCo geom has one material, so a mesh whose faces are bound to several materials
becomes one object per material, ``<prim>__<material>``, holding exactly that material's faces. Which
face is bound to what is read from the stage, not from Blender's import: the ``GeomSubset``\ s of
family ``materialBind`` (another family's subsets are ignored), and for a face in none of them the
mesh's own binding, else none (the default grey). A face two of a mesh's subsets claim takes the first,
and the manifest lists such meshes (``overlapping_subsets``). A gprim takes its own binding. Materials
are told apart by prim path, so two of one name stay two.

A ``UsdPreviewSurface`` gives its diffuse colour and opacity (``rgba_from: preview``), each read where
its input's connections lead (a material's interface input, another shader's input); one an input
leaves to a texture or another shader's output has no colour to read, and the part takes the neutral
grey (``rgba_from: default``). A material whose surface is an MDL shader, on the ``mdl`` output or the
universal one, cannot be carried (MuJoCo, glTF and Blender do not read MDL); its object takes
``--material-rgba`` for that material when given, else the shader's own diffuse colour input when it
gives a value (``OmniSurface``'s ``diffuse_reflection_color``, ``OmniPBR``'s
``diffuse_color_constant``), else the grey -- and either way the manifest names the MDL module
(``mdl``) and the stand-in, and the summary lists every such material.
``--material-rgba`` names a material by prim name (every material of that name) or path; a name the
stage does not hold is an error.

How metallic and how rough a surface is goes with its colour: a ``UsdPreviewSurface``'s ``metallic``
and ``roughness``, an MDL shader's own inputs for them (``OmniSurface``'s ``metalness`` and
``specular_reflection_roughness``, ``OmniPBR``'s ``metallic_constant`` and
``reflection_roughness_constant``), or ``--material-pbr`` for a material, which wins and names
materials as ``--material-rgba`` does. The object carries each value the source authors
(``metallic``, ``roughness``, where from in ``pbr_from``), held to 0..1 as a renderer reads it and
named in the summary where it was not, and none it leaves to a fallback, to a texture or to a map
``OmniPBR`` weighs in beside its constant; MuJoCo's classic renderer draws neither, its Filament
renderer and a glTF export do.

**Which prim a face is.** Blender's importer renames prims and merges a mesh into its parent, so the
tool does not match by name: it imports the stage through a layer over it (written beside the output,
removed after) that tags every face of every mesh with its prim and its index (``primvars:roqsim_prim``,
``primvars:roqsim_face``), with instancing turned off so every mesh can be tagged. The layer carries
the stage's time codes per second, frames per second and start and end time codes, so an animated
transform is read at the stage's start time code, or at time 0 where it authors none, as USD
reads it: the scene's frame when Blender imports it. A gprim carries no tag through Blender's
import, so each is imported on its own (``prim_path_mask``), and the mesh that import makes is it;
which types the running Blender makes meshes of is tried once per type, and a gprim of a type it
makes no mesh of (a ``Plane`` on Blender 4.2) is named in the manifest (``not_imported``) and the
summary.
An object whose world transform collapses a dimension (a zero scale) draws nothing; it is listed in
the manifest (``collapsed``) and not written.

**Both sides.** A mesh the stage marks ``doubleSided`` is meant to be seen from both sides; its
objects say so (``double_sided``), matched by prim path, and the summary counts them.
``scene-to-mjcf`` draws each of their faces a second time, reverse-wound, for MuJoCo, whose
renderer shows a face from its front only (:mod:`roqsim.double_sided`).

**What is not drawn.** Blender imports what the stage draws: a prim authored ``invisible``, or of
purpose ``guide`` or ``proxy``, is skipped. Each such mesh is listed in the manifest (``hidden``) with
its triangle count, and each such gprim without one, so a part the file hides is named, not lost. A
``PointInstancer`` is not imported (Blender would draw its prototypes alone, and none of its
instances): the manifest names it with its instance count (``point_instancers``). A stage with
nothing to draw is refused.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

# Default gray for a prim whose material carries no usable diffuse colour.
_DEFAULT_RGBA = [0.7, 0.7, 0.72, 1.0]

#: The scene manifest versions that added an object's ``double_sided``, and its ``metallic``,
#: ``roughness`` and ``pbr_from`` (:mod:`roqsim_scenes.scene_manifest`, which Blender's Python
#: cannot import; a test keeps them equal).
MANIFEST_VERSION_DOUBLE_SIDED = 3
MANIFEST_VERSION_PBR = 4


#: The diffuse colour inputs of the MDL shaders that have one, in the order they are tried.
_MDL_COLOUR_INPUTS = ("diffuse_reflection_color", "diffuse_color_constant")
#: Per surface term, its input on a ``UsdPreviewSurface`` and on the MDL shaders that have one
#: (``OmniSurface``, ``OmniPBR``), in the order they are tried.
_PREVIEW_PBR_INPUTS = {"metallic": ("metallic",), "roughness": ("roughness",)}
_MDL_PBR_INPUTS = {
    "metallic": ("metalness", "metallic_constant"),
    "roughness": ("specular_reflection_roughness", "reflection_roughness_constant"),
}
#: An MDL constant a texture map stands beside, as ``OmniPBR`` has them: the map's input and the
#: input weighing it. The constant is what is drawn only where no map is given or its weight is 0.
_MDL_PBR_MAPS = {
    "metallic_constant": ("metallic_texture", "metallic_texture_influence"),
    "reflection_roughness_constant": (
        "reflectionroughness_texture",
        "reflection_roughness_texture_influence",
    ),
}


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
    """Each USD material by prim path: ``{"name", "mdl", "rgba", "pbr"}``.

    ``mdl`` is the module of a material whose surface is an MDL shader, and ``rgba`` then that
    shader's own diffuse colour input, when it gives a value; for a ``UsdPreviewSurface``, ``rgba``
    is its diffuse colour and opacity, ``None`` where an input gives no value to read. ``pbr`` holds
    the ``metallic`` and ``roughness`` the shader authors as values (:func:`_pbr`).
    """
    from pxr import Usd, UsdShade

    table: dict[str, dict] = {}
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdShade.Material):
            continue
        mat = UsdShade.Material(prim)
        entry: dict = {"name": prim.GetName(), "mdl": None, "rgba": None, "pbr": {}, "held": []}
        universal = mat.ComputeSurfaceSource()[0]
        if universal and universal.GetIdAttr().Get() == "UsdPreviewSurface":
            entry["rgba"] = _preview_rgba(universal)
            # In the specular workflow a preview surface's metallic is not read: its specularColor is.
            specular = _input_value(universal, "useSpecularWorkflow")
            inputs = dict(_PREVIEW_PBR_INPUTS)
            if specular not in (None, _NO_VALUE) and int(specular):
                inputs.pop("metallic")
            entry["pbr"], entry["held"] = _pbr(universal, inputs)
        else:
            # A shader is MDL by its MDL module, on the mdl output or the universal one, as
            # Omniverse writes it; one naming none is not taken for MDL.
            shader = next(
                (x for x in (mat.ComputeSurfaceSource("mdl")[0], universal) if x and _mdl_asset(x)),
                None,
            )
            if shader:
                entry["mdl"] = os.path.basename(_mdl_asset(shader))
                for key in _MDL_COLOUR_INPUTS:
                    value = _input_value(shader, key)
                    if value is not None and value is not _NO_VALUE:
                        entry["rgba"] = [round(float(c), 4) for c in value] + [1.0]
                        break
                entry["pbr"], entry["held"] = _pbr(shader, _MDL_PBR_INPUTS)
        table[str(prim.GetPath())] = entry
    return table


def _mdl_asset(shader) -> str:
    """The path of *shader*'s MDL module, or ``""`` for a shader that is not MDL."""
    if shader.GetImplementationSource() != "sourceAsset":
        return ""
    asset = shader.GetSourceAsset("mdl")
    return asset.path if asset else ""


#: What an input means where its connection is not a value (a texture), as opposed to unauthored.
_NO_VALUE = object()


def _input_value(shader, name: str):
    """The value *shader*'s input *name* takes, read where its connections lead (an interface input
    of its material, another shader's input): ``None`` where it is not authored there, ``_NO_VALUE``
    where it leads to a shader's output, whose value is computed (a texture)."""
    from pxr import UsdShade

    inp = shader.GetInput(name)
    if not inp:
        return None
    sources = inp.GetValueProducingAttributes()
    if not sources:
        return None
    src = sources[0]
    if UsdShade.Utils.GetType(src.GetName()) == UsdShade.AttributeType.Output:
        return _NO_VALUE
    return src.Get()


def _preview_rgba(shader) -> list[float] | None:
    """A ``UsdPreviewSurface``'s diffuse colour and opacity, its own fallbacks where unauthored;
    ``None`` where either is computed (a texture), with no value to read."""
    c = _input_value(shader, "diffuseColor")
    a = _input_value(shader, "opacity")
    if c is _NO_VALUE or a is _NO_VALUE:
        return None
    c = (0.18, 0.18, 0.18) if c is None else c
    a = 1.0 if a is None else a
    return [round(float(v), 4) for v in c] + [round(float(a), 4)]


def _pbr(shader, inputs: dict[str, tuple[str, ...]]) -> tuple[dict[str, float], list[str]]:
    """The ``metallic`` and ``roughness`` *shader* authors as values, each from the first of its
    *inputs* that gives one, and the terms held to 0..1 from outside it. A term left to the
    shader's fallback, to a texture, or to a map that weighs in beside its constant is not there."""
    out, held = {}, []
    for term, names in inputs.items():
        for name in names:
            value = _input_value(shader, name)
            if value is None or value is _NO_VALUE:
                continue
            if _mapped(shader, name):
                break
            value = float(value)
            out[term] = round(min(max(value, 0.0), 1.0), 4)
            if not 0.0 <= value <= 1.0:
                held.append(f"{term} {value:g}")
            break
    return out, held


def _mapped(shader, constant: str) -> bool:
    """Whether a texture map weighs in beside *shader*'s *constant* (:data:`_MDL_PBR_MAPS`): a map
    given, and a weight that is not authored 0."""
    if constant not in _MDL_PBR_MAPS:
        return False
    texture, weight = _MDL_PBR_MAPS[constant]
    given = _input_value(shader, texture)
    if given is _NO_VALUE:
        return True
    if given is None or not getattr(given, "path", given):
        return False
    w = _input_value(shader, weight)
    return w is None or w is _NO_VALUE or float(w) != 0.0


def face_materials(mesh) -> tuple[list[str | None], list[int], list[str]]:
    r"""Per face of a ``UsdGeom.Mesh``, the index of the material it is bound to.

    Returns ``(materials, index per face, overlapping)``: the bound materials' paths (``None`` for no
    material), each face's index into them, and the names of the subsets that claim a face another
    claims first. Only ``GeomSubset``\ s of family ``materialBind`` bind; a face in none of them
    takes the mesh's own binding.
    """
    from pxr import UsdGeom, UsdShade

    n = len(mesh.GetFaceVertexCountsAttr().Get() or [])
    own = UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()[0]
    materials: list[str | None] = [str(own.GetPath()) if own else None]
    index = [0] * n
    claimed = [None] * n  # the subset that claimed each face first
    overlapping: list[str] = []
    subsets = UsdGeom.Subset.GetGeomSubsets(mesh, UsdGeom.Tokens.face, "materialBind")
    for sub in subsets:
        bound = UsdShade.MaterialBindingAPI(sub.GetPrim()).ComputeBoundMaterial()[0]
        path = str(bound.GetPath()) if bound else None
        if path not in materials:
            materials.append(path)
        k = materials.index(path)
        for f in sub.GetIndicesAttr().Get() or []:
            if not 0 <= f < n:
                continue
            name = sub.GetPrim().GetName()
            if claimed[f] is not None:
                if claimed[f] != name and name not in overlapping:
                    overlapping.append(name)  # a face another subset claimed (not its own again)
                continue
            claimed[f] = name
            index[f] = k
    return materials, index, overlapping


def tag_stage(stage, layer_path: str) -> tuple[list[str], dict[int, tuple], list[tuple], list]:
    """Write at *layer_path* a layer over *stage*'s root that tags every face of every mesh with its
    prim (``primvars:roqsim_prim``, an index into the returned paths) and its index
    (``primvars:roqsim_face``), with every instance made a plain prim so its meshes can be tagged.

    Returns the mesh prims' paths, per index :func:`face_materials` of that mesh, the drawn
    gprims Blender turns into meshes, as ``(path, bound material path or None)``, and the point
    instancers the layer leaves out, as ``{"prim", "instances"}``.
    """
    from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt

    layer = Sdf.Layer.CreateNew(layer_path)
    layer.subLayerPaths.append(stage.GetRootLayer().identifier)
    over = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(over, UsdGeom.GetStageUpAxis(stage))
    UsdGeom.SetStageMetersPerUnit(over, UsdGeom.GetStageMetersPerUnit(stage))
    # A sublayer's time samples are scaled by its time codes per second over the root's, and Blender
    # reads the frame range from the root: the layer takes the stage's own.
    over.SetTimeCodesPerSecond(stage.GetTimeCodesPerSecond())
    over.SetFramesPerSecond(stage.GetFramesPerSecond())
    if stage.HasAuthoredTimeCodeRange():
        over.SetStartTimeCode(stage.GetStartTimeCode())
        over.SetEndTimeCode(stage.GetEndTimeCode())
    while True:  # an instance may hold instances
        instances = [p.GetPath() for p in over.Traverse() if p.IsInstance()]
        if not instances:
            break
        for path in instances:
            over.OverridePrim(path).SetInstanceable(False)
    instancers = []  # after the instances are plain prims, so one inside an instance is found
    for prim in [p for p in over.Traverse() if p.IsA(UsdGeom.PointInstancer)]:
        # Blender imports its prototypes alone, at their own place, and none of its instances:
        # the layer leaves it out, and the manifest names it with its instances.
        ids = UsdGeom.PointInstancer(prim).GetProtoIndicesAttr().Get() or []
        instancers.append({"prim": str(prim.GetPath()), "instances": len(ids)})
        over.OverridePrim(prim.GetPath()).SetActive(False)
    paths: list[str] = []
    faces: dict[int, tuple] = {}
    gprims: list[tuple] = []
    for prim in over.Traverse():
        if _is_shape(prim) and _drawn(prim):
            bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            above = prim.GetPath().GetParentPath().GetAncestorsRange()  # its own path left out
            kinds = [str(over.GetPrimAtPath(a).GetTypeName()) for a in above if _is_gprim(over, a)]
            gprims.append(
                (
                    str(prim.GetPath()),
                    str(bound.GetPath()) if bound else None,
                    kinds,  # its gprim ancestors' types
                    str(prim.GetTypeName()),
                )
            )
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        n = len(mesh.GetFaceVertexCountsAttr().Get() or [])
        i = len(paths)
        paths.append(str(prim.GetPath()))
        faces[i] = face_materials(mesh)
        api = UsdGeom.PrimvarsAPI(over.OverridePrim(prim.GetPath()))
        uniform = UsdGeom.Tokens.uniform
        api.CreatePrimvar("roqsim_prim", Sdf.ValueTypeNames.IntArray, uniform).Set(
            Vt.IntArray([i] * n)
        )
        api.CreatePrimvar("roqsim_face", Sdf.ValueTypeNames.IntArray, uniform).Set(
            Vt.IntArray(list(range(n)))
        )
    layer.Save()
    return paths, faces, gprims, instancers


def _is_shape(prim) -> bool:
    """Whether *prim* is a gprim defined by its parameters, not its points (a ``Cube``, a ``Plane``,
    a ``Cylinder_1``, ...): one the running Blender may make a mesh of, or drop."""
    from pxr import UsdGeom

    return prim.IsA(UsdGeom.Gprim) and not prim.IsA(UsdGeom.PointBased)


def _is_gprim(stage, path) -> bool:
    """Whether the prim at *path* is a gprim Blender makes a mesh of."""
    prim = stage.GetPrimAtPath(path)
    return bool(prim) and _is_shape(prim)


def _drawn(prim) -> bool:
    """Whether Blender's import draws *prim*: visible, and of purpose neither guide nor proxy."""
    from pxr import UsdGeom

    img = UsdGeom.Imageable(prim)
    return img.ComputeVisibility() != "invisible" and img.ComputePurpose() not in ("guide", "proxy")


def double_sided_table(stage) -> dict[str, bool]:
    """Each mesh's and gprim's ``doubleSided``, by prim path (an instance's by their proxies'
    paths, which the tagged stage gives them)."""
    from pxr import Usd, UsdGeom

    return {
        str(prim.GetPath()): bool(UsdGeom.Gprim(prim).GetDoubleSidedAttr().Get())
        for prim in stage.Traverse(Usd.TraverseInstanceProxies())
        if prim.IsA(UsdGeom.Gprim)
    }


def hidden_meshes(stage) -> list[dict]:
    """The mesh prims and gprims the stage does not draw (invisible, or of purpose guide or proxy);
    a gprim's triangles are Blender's to make, and are not counted (``None``)."""
    from pxr import Usd, UsdGeom

    out = []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if _is_shape(prim) and not _drawn(prim):
            out.append({"prim": str(prim.GetPath()), "triangles": None})
            continue
        if not prim.IsA(UsdGeom.Mesh):
            continue
        if not _drawn(prim):
            counts = UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get() or []
            out.append(
                {"prim": str(prim.GetPath()), "triangles": int(sum(max(0, n - 2) for n in counts))}
            )
    return out


def _numbers(parts: list[str], option: str, form: str, item: str) -> list[float]:
    """*parts* as numbers, or the option's own message naming *item*."""
    try:
        return [float(v) for v in parts]
    except ValueError:
        raise SystemExit(f"{option} wants {form}, not {item!r}") from None


def parse_material_rgba(items: list[str]) -> dict[str, list[float]]:
    """``NAME=R,G,B[,A]`` (linear, 0..1) -> {NAME: [R, G, B, A]}."""
    out = {}
    for item in items:
        name, sep, value = item.partition("=")
        parts = value.split(",") if sep else []
        if not name or len(parts) not in (3, 4):
            raise SystemExit(f"--material-rgba wants NAME=R,G,B[,A], not {item!r}")
        rgba = _numbers(parts, "--material-rgba", "NAME=R,G,B[,A]", item)
        rgba += [1.0] if len(parts) == 3 else []
        if not all(0.0 <= v <= 1.0 for v in rgba):
            raise SystemExit(f"--material-rgba: each component is from 0 to 1, not {item!r}")
        out[name] = rgba
    return out


def parse_material_pbr(items: list[str]) -> dict[str, dict[str, float]]:
    """``NAME=METALLIC,ROUGHNESS`` (0..1) -> {NAME: {"metallic": M, "roughness": R}}."""
    out = {}
    for item in items:
        name, sep, value = item.partition("=")
        parts = value.split(",") if sep else []
        if not name or len(parts) != 2:
            raise SystemExit(f"--material-pbr wants NAME=METALLIC,ROUGHNESS, not {item!r}")
        metallic, roughness = _numbers(parts, "--material-pbr", "NAME=METALLIC,ROUGHNESS", item)
        if not (0.0 <= metallic <= 1.0 and 0.0 <= roughness <= 1.0):
            raise SystemExit(f"--material-pbr: each value is from 0 to 1, not {item!r}")
        out[name] = {"metallic": metallic, "roughness": roughness}
    return out


def check_material_names(override: dict, table: dict, option: str) -> None:
    """Every name *option* gives is a material of the stage, by prim name or path."""
    known = {e["name"] for e in table.values()} | set(table)
    unknown = sorted(set(override) - known)
    if unknown:
        raise SystemExit(
            f"{option} names no material of the stage: {', '.join(unknown)} "
            f"(its materials: {', '.join(sorted({e['name'] for e in table.values()})) or 'none'})"
        )


def _look(path: str | None, table: dict, override: dict, pbr_override: dict | None = None) -> dict:
    """What a part bound to the material at *path* is drawn with: its ``rgba``, where that came
    from, and its material; its ``metallic`` and ``roughness`` where stated or authored."""
    if path is None or path not in table:
        return {"rgba": list(_DEFAULT_RGBA), "rgba_from": "default"}
    info = table[path]
    name = info["name"]
    stated = override.get(path, override.get(name))
    look: dict = {"material": name, "material_path": path}
    if info["mdl"]:
        look["mdl"] = info["mdl"]
    if stated is not None:
        look.update(rgba=stated, rgba_from="--material-rgba")
    elif info["mdl"] and info["rgba"]:
        look.update(rgba=info["rgba"], rgba_from="mdl-input")
    elif info["rgba"] and not info["mdl"]:
        look.update(rgba=info["rgba"], rgba_from="preview")
    else:
        look.update(rgba=list(_DEFAULT_RGBA), rgba_from="default")
    stated_pbr = (pbr_override or {}).get(path, (pbr_override or {}).get(name))
    if stated_pbr is not None:
        look.update(stated_pbr, pbr_from="--material-pbr")
    elif info.get("pbr"):
        look.update(info["pbr"], pbr_from="mdl-input" if info["mdl"] else "preview")
    return look


def write_obj(path: str, obj) -> int:
    """Write *obj*'s triangles in world space to an OBJ and return how many there are.

    Positions are written with nine significant digits, which round-trips the single-precision
    coordinates Blender holds, where Blender's own OBJ exporter rounds to the micrometre. Each corner
    keeps its normal (the source's split normals) and, where the mesh has them, its UV. A world
    transform that mirrors (negative determinant) turns the faces inside out, so their corners are
    written in the reverse order, keeping each face's winding with its normal. A transform that
    collapses a dimension (:func:`collapsed`) is refused: its faces have no normal to keep.
    """
    import numpy as np

    if collapsed(obj):
        raise ValueError(f"{obj.name!r}: its world transform collapses a dimension")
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
    first, second, third = corners[0::3], corners[1::3], corners[2::3]
    if np.linalg.det(m[:3, :3]) < 0:
        second, third = third, second
    lines += [f"f {a} {b} {c}" for a, b, c in zip(first, second, third, strict=True)]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return n_t


def collapsed(obj) -> bool:
    """Whether *obj*'s world transform maps space onto a plane, a line or a point (a zero scale)."""
    import numpy as np

    sv = np.linalg.svd(np.array(obj.matrix_world, dtype=np.float64)[:3, :3], compute_uv=False)
    return bool(sv[0] == 0.0 or sv[-1] <= 1e-12 * sv[0])


def usd_import(path: str, **options) -> None:
    """Blender's USD import of the stage at *path*, scaled by nothing of its own: from Blender 4.4
    on, the importer scales by the stage's ``metersPerUnit`` unless told not to, and the tool applies
    the unit itself (``--unit-scale`` or the stage's)."""
    import bpy

    if "apply_unit_conversion_scale" in bpy.ops.wm.usd_import.get_rna_type().properties:
        options["apply_unit_conversion_scale"] = False
    bpy.ops.wm.usd_import(filepath=path, **options)


def meshed_types(kinds) -> set[str]:
    """The gprim types of *kinds* the running Blender makes a mesh of, each tried once on a stage
    of that one prim (which ones changes from one Blender to the next: a ``Plane`` is an empty on
    4.2). The scene is left as it was."""
    import tempfile

    import bpy
    from pxr import Usd

    out = set()
    with tempfile.TemporaryDirectory(prefix="usd_to_scene_kind_") as tmp:
        for kind in sorted(set(kinds)):
            path = os.path.join(tmp, f"{kind}.usda")
            stage = Usd.Stage.CreateNew(path)
            stage.DefinePrim("/T", kind)
            stage.Save()
            before = set(bpy.data.objects)
            usd_import(path, import_materials=False)
            new = [o for o in bpy.data.objects if o not in before]
            if any(o.type == "MESH" and o.data.polygons for o in new):
                out.add(kind)
            for o in new:
                _remove(o)
    return out


def import_gprims(path: str, gprims: list[tuple]) -> tuple[list[tuple], list[dict]]:
    """``(prim path, material path, object)`` per gprim of *gprims* the running Blender makes a mesh
    of, each imported on its own from the stage at *path*, and ``{"prim", "type"}`` of those it makes none of
    (which gprims it turns into meshes changes from one Blender to the next). Blender's import
    carries no tag through a gprim, so the mesh an import of that prim alone makes is it. The
    gprims the full import made are removed first (it tags every mesh prim, so they are its
    untagged meshes), and they must be as many as those imported on their own."""
    import bpy

    untagged = [
        o
        for o in bpy.data.objects
        if o.type == "MESH" and o.data.polygons and "roqsim_prim" not in o.data.attributes
    ]
    for o in untagged:
        _remove(o)
    meshed = meshed_types([g[3] for g in gprims])
    out, dropped = [], []
    for prim, material, above, kind in gprims:
        if kind not in meshed:  # this Blender makes no mesh of its type
            dropped.append({"prim": prim, "type": kind})
            continue
        # Its mesh is under as many meshes as it has ancestors of a type this Blender meshes.
        depth = sum(1 for k in above if k in meshed)
        before = set(bpy.data.objects)
        usd_import(path, import_materials=False, import_meshes=False, prim_path_mask=prim)
        new = [o for o in bpy.data.objects if o not in before]
        made = [o for o in new if o.type == "MESH" and o.data.polygons]
        # The mask brings the prim's gprim ancestors and descendants too, each imported on its
        # own: the prim's mesh is the one under as many of them as the prim has gprim ancestors.
        made = [o for o in made if _depth(o, made) == depth]
        if len(made) != 1:
            raise SystemExit(
                f"usd-to-scene: Blender made {len(made)} meshes of the gprim {prim}, not one"
            )
        obj = made[0]
        world = obj.matrix_world.copy()
        obj.parent = None
        obj.matrix_world = world  # its parents, the prim's ancestors, are imported again: drop them
        for o in new:
            if o is not obj:
                _remove(o)
        out.append((prim, material, obj))
    if len(untagged) != len(out):
        raise SystemExit(
            f"usd-to-scene: Blender made {len(untagged)} untagged mesh(es) in the full import and "
            f"{len(out)} of the stage's gprims imported on their own; the tool cannot tell which "
            "prim each is"
        )
    return out, dropped


def _depth(obj, among) -> int:
    """How many of *among* are ancestors of *obj*."""
    n, p = 0, obj.parent
    while p is not None:
        n += p in among
        p = p.parent
    return n


def _remove(obj) -> None:
    """Remove *obj*; its children keep their place in the world (a mesh under a moved gprim)."""
    import bpy

    for child in list(obj.children):
        world = child.matrix_world.copy()
        child.parent = None
        child.matrix_world = world
    data = obj.data
    bpy.data.objects.remove(obj)
    if data is not None and data.users == 0:
        if isinstance(data, bpy.types.Mesh):
            bpy.data.meshes.remove(data)


def _face_attr(obj, name: str):
    import numpy as np

    attr = obj.data.attributes.get(name)
    if attr is None or attr.domain != "FACE":
        raise SystemExit(
            f"usd-to-scene: Blender's object {obj.name!r} carries no {name} tag; the tool cannot tell "
            "which prim it is"
        )
    out = np.empty(len(obj.data.polygons), np.int64)
    attr.data.foreach_get("value", out)
    return out


def _parts(obj, faces: dict[int, tuple], paths: list[str]):
    """``(prim path, material path, object)`` per material of *obj*'s faces, as the stage binds them
    (:func:`face_materials`): *obj* itself when all its faces share one, else a temporary object per
    material holding exactly its faces. Its vertices are *obj*'s; a corner's normal is kept where the
    stage authors normals, and where it does not, Blender computes it from the faces the part keeps,
    so a smooth corner on the edge between two materials is smoothed over its own part's faces."""
    import bmesh
    import bpy
    import numpy as np

    prims = np.unique(_face_attr(obj, "roqsim_prim"))
    if len(prims) != 1:
        raise SystemExit(
            f"usd-to-scene: Blender's object {obj.name!r} holds faces of several prims"
        )
    i = int(prims[0])
    materials, index, _ = faces[i]
    per_face = np.asarray(index, np.int64)[_face_attr(obj, "roqsim_face")]
    used = np.unique(per_face)
    if len(used) == 1:
        yield paths[i], materials[int(used[0])], obj, False
        return
    for k in used:
        keep = per_face == k
        me = obj.data.copy()
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if not keep[f.index]], context="FACES")
        bm.to_mesh(me)
        bm.free()
        path = materials[int(k)]
        label = path.rsplit("/", 1)[-1] if path else "default"
        part = bpy.data.objects.new(f"{obj.name}__{label}", me)
        part.matrix_world = obj.matrix_world
        yield paths[i], path, part, True


def main() -> None:
    import bpy
    import mathutils
    import numpy as np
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
    ap.add_argument(
        "--material-pbr",
        action="append",
        default=[],
        metavar="NAME=METALLIC,ROUGHNESS",
        help="how metallic and how rough a USD material is (0..1); for MDL, its stand-in",
    )
    args = ap.parse_args(_argv())
    override = parse_material_rgba(args.material_rgba)
    pbr_override = parse_material_pbr(args.material_pbr)

    stage = Usd.Stage.Open(os.path.abspath(args.input_usd))
    if args.unit_scale is None:
        unit_scale, unit_from = stage_unit_scale(stage), "metersPerUnit"
    else:
        unit_scale, unit_from = args.unit_scale, "--unit-scale"
    table = material_table(stage)
    check_material_names(override, table, "--material-rgba")
    check_material_names(pbr_override, table, "--material-pbr")
    sides = double_sided_table(stage)
    hidden = hidden_meshes(stage)

    meshes_dir = os.path.join(args.out_dir, "meshes")
    os.makedirs(meshes_dir, exist_ok=True)
    tagged = os.path.join(os.path.abspath(args.out_dir), ".usd_to_scene_tagged.usdc")
    if os.path.exists(tagged):
        os.remove(tagged)
    paths, faces, gprims, instancers = tag_stage(stage, tagged)
    # USD reads a stage that authors no start time code at time 0; Blender would read frame 1.
    start = stage.GetStartTimeCode() if stage.HasAuthoredTimeCodeRange() else 0.0
    del stage
    overlapping = [{"prim": paths[i], "subsets": f[2]} for i, f in sorted(faces.items()) if f[2]]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    # Blender's import reads the stage at the scene's current frame, a time code: the stage's.
    whole = math.floor(start)
    bpy.context.scene.frame_set(int(whole), subframe=float(start - whole))
    try:
        usd_import(tagged, import_materials=False)
        shapes, dropped = import_gprims(tagged, gprims)
    finally:
        os.remove(tagged)
    shape_objs = {id(obj) for _p, _m, obj in shapes}

    scale = mathutils.Matrix.Scale(unit_scale, 4)
    objs = [o for o in bpy.data.objects if o.type == "MESH" and o.data.polygons]

    used: set[str] = set()
    entries: list[dict] = []
    collapsed_prims: list[str] = []
    lo = [float("inf")] * 3
    hi = [float("-inf")] * 3

    def pieces(obj):
        if id(obj) in shape_objs:
            prim, mat, _ = next(s for s in shapes if s[2] is obj)
            return [(prim, mat, obj, False)]
        return _parts(obj, faces, paths)

    for obj in objs:
        # Bake the unit scale into the world transform so the exported OBJ is metres at the origin.
        obj.matrix_world = scale @ obj.matrix_world
        if collapsed(obj):
            if id(obj) in shape_objs:
                collapsed_prims.append(next(s[0] for s in shapes if s[2] is obj))
            else:
                collapsed_prims += [
                    paths[int(i)] for i in np.unique(_face_attr(obj, "roqsim_prim"))
                ]
            continue

        for c in obj.bound_box:
            w = obj.matrix_world @ mathutils.Vector(c)
            for i in range(3):
                lo[i] = min(lo[i], w[i])
                hi[i] = max(hi[i], w[i])

        for prim, mat, part, temporary in pieces(obj):
            slug = _safe(part.name, used)
            rel = os.path.join("meshes", f"{slug}.obj")
            triangles = write_obj(os.path.join(args.out_dir, rel), part)
            entry = {
                "name": slug,
                "mesh": rel,
                "prim": prim,
                **_look(mat, table, override, pbr_override),
            }
            entry.update(triangles=triangles, collide=True)
            if sides.get(prim):
                entry["double_sided"] = True
            entries.append(entry)
            if temporary:
                me = part.data
                bpy.data.objects.remove(part)
                bpy.data.meshes.remove(me)

    stand_ins: dict[str, dict] = {}
    for e in entries:
        if e.get("mdl"):
            s = stand_ins.setdefault(
                e["material_path"],
                {"name": e["material"], "mdl": e["mdl"], "rgba": e["rgba"], "from": e["rgba_from"]},
            )
            if "pbr_from" in e:
                s["pbr"] = {k: e[k] for k in ("metallic", "roughness") if k in e}
                s["pbr_from"] = e["pbr_from"]
            s["n"] = s.get("n", 0)
            s["n"] += 1

    if not entries:
        raise SystemExit(
            f"usd-to-scene: {args.input_usd} holds nothing the tool draws"
            + (f" ({len(hidden)} prim(s) the stage hides)" if hidden else "")
            + (f" ({len(instancers)} point instancer(s), not imported)" if instancers else "")
            + (f" ({len(dropped)} gprim(s) Blender makes no mesh of)" if dropped else "")
        )

    # The stamp of roqsim_scenes.scene_manifest, written literally: this runs under Blender's own
    # Python, which cannot import the package. A test keeps the two equal.
    manifest = {
        "format": "roqsim_scenes.scene_manifest",
        # the least version stating it: an object's double_sided came with version 3, its metallic,
        # roughness and pbr_from with version 4
        "version": max(
            [1]
            + [MANIFEST_VERSION_DOUBLE_SIDED for e in entries if "double_sided" in e]
            + [MANIFEST_VERSION_PBR for e in entries if "pbr_from" in e]
        ),
        "name": args.scene_name,
        "source": os.path.basename(args.input_usd),
        "unit_scale": unit_scale,
        "unit_scale_from": unit_from,
        "bounds_min": [round(v, 4) for v in lo],
        "bounds_max": [round(v, 4) for v in hi],
        "objects": entries,
        "hidden": hidden,
        "overlapping_subsets": overlapping,
        "point_instancers": instancers,
        "not_imported": dropped,
        "collapsed": collapsed_prims,
    }
    with open(os.path.join(args.out_dir, "scene.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)

    for _path, s in sorted(stand_ins.items()):
        print(
            f"  MDL material {s['name']!r} ({s['mdl']}) cannot be carried: {s['n']} object(s) drawn "
            f"rgba {s['rgba']} ({s['from']})"
            + (
                "".join(f", {k} {v}" for k, v in s["pbr"].items()) + f" ({s['pbr_from']})"
                if "pbr" in s
                else ""
            )
        )
    for path, info in sorted(table.items()):
        used = [e for e in entries if e.get("material_path") == path]
        if info["held"] and any(e.get("pbr_from") != "--material-pbr" for e in used):
            print(
                f"  material {info['name']!r} authors {', '.join(info['held'])}, outside 0..1: "
                "held to 0..1 as a renderer reads it"
            )
    sided = sum(1 for e in entries if e.get("double_sided"))
    print(
        f"  {sided} of {len(entries)} object(s) are double-sided (doubleSided): scene-to-mjcf draws "
        "their backs for MuJoCo"
    )
    for o in overlapping:
        print(
            f"  {o['prim']}: material subsets {', '.join(o['subsets'])} claim faces an earlier "
            "subset claims; those faces take the first (scene.json: 'overlapping_subsets')"
        )
    if dropped:
        print(
            f"  Blender {bpy.app.version_string} makes no mesh of {len(dropped)} gprim(s), not "
            "imported: "
            + ", ".join(f"{d['prim']} ({d['type']})" for d in dropped)
            + " (scene.json: 'not_imported')"
        )
    for pi in instancers:
        print(
            f"  {pi['prim']}: a point instancer of {pi['instances']} instance(s), not imported "
            "(scene.json: 'point_instancers')"
        )
    if collapsed_prims:
        print(
            f"  {len(collapsed_prims)} prim(s) whose transform collapses a dimension draw nothing "
            f"and were skipped: {', '.join(collapsed_prims)} (scene.json: 'collapsed')"
        )
    if hidden:
        print(
            f"  {len(hidden)} prim(s) the stage does not draw were skipped "
            f"({sum(h['triangles'] or 0 for h in hidden)} mesh triangles); scene.json lists them "
            "under 'hidden'"
        )
    print(
        f"SCENE_OK objects={len(entries)} triangles={sum(e['triangles'] for e in entries)} "
        f"unit_scale={unit_scale} ({unit_from}) bounds_min={manifest['bounds_min']} "
        f"bounds_max={manifest['bounds_max']}"
    )


if __name__ == "__main__":
    main()
