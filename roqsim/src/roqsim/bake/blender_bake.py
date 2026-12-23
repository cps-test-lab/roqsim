# Copyright (C) 2026 Frederik Pasch
#
# SPDX-License-Identifier: Apache-2.0

"""The bake's Blender side: run *inside* Blender by ``roqsim bake``, never imported by roqsim.

    blender -b --factory-startup --python blender_bake.py -- --work DIR --out DIR --entities a,b
        [--device CPU|CUDA|OPTIX|HIP|METAL] [--threads N] [--uv-from DIR]

Reads the work directory ``roqsim bake`` wrote (:func:`roqsim.bake.run.write_work`): ``manifest.json``
(entities, materials, light sources, settings), ``entities/<e>.npz`` (world triangles, normals, albedo
UVs with v up, material and geom per triangle), ``emitters.npz``, ``occluders.npz`` and the albedo
textures. Builds the scene once -- every entity a mesh with its normals and albedo, the occluders grey,
the emitters emissive (a face that looks at a surface within 2 cm emits nothing: the back of a ceiling
panel), the lights -- and, per entity of ``--entities``:

1. lays out the lightmap UVs (unless ``--uv-from`` has them): Smart UV Project without a margin, a
   shell face nothing in the world sees (a wall's outside) shrunk to a twentieth unless
   ``shrink_unseen`` is off, Pack Islands by the islands' outline with four texels between them,
   then every island under six texels across or
   three wide scaled up (at most 8 x) and packed again, five rounds at most. Where the faces then
   reach less than three quarters of the asked texels per metre (many small islands, whose least
   sizes and margins take more than their area), it is laid out again on a larger map, up to its
   class's cap (``prop_cap`` for a prop, ``map_cap`` else). At the cap it keeps the density it
   reached, and the bake says so, naming the map; under half of what it could hold (the asked
   density, or less where the cap holds less of its area) the bake fails instead, naming the
   density it holds and, under the largest cap, the cap to raise. Corners of one geom at one
   place are welded to 10 µm for the layout alone, so a prop's parts are islands, not its
   triangles, the layout carried back corner by corner; the scene itself, every entity, the
   occluders and the emitters, holds every corner at its exact position, welded only where corners
   coincide, so the light is baked, cast and bounced on the triangles where they are. Faces Smart UV
   Project laid on top of one another (the front of a hollow part and its inside, facing the same
   way) are detached from their islands and packed apart, as groups and then each on its own; faces
   a later packing leaves holding one texel centre (where Cycles bakes a texel) are laid out on their
   own again, and the bake fails if any texel centre still lies in two faces;
2. bakes, at the entity's size: Cycles' DIFFUSE pass with DIRECT and INDIRECT and without COLOR (the
   light alone); the DIRECT pass alone (no bounces: cheap), from which the indirect light is the
   difference; AO (1 m); NORMAL (world space). A two-sided entity (a prop) is baked again from the
   other side of every face. A texel whose sample point lies under a covering (a print, a part
   resting on a surface: a short AO pass of half a texel's reach, at least 0.5 mm, closed to within a
   tenth) takes its valid neighbours' light. Every light pass is then denoised by Open Image Denoise
   (Blender's own), guided by the normal pass, unless the manifest says not to;
3. writes ``OUT/<e>.<pass>.npy`` (float16, rows bottom first), ``OUT/<e>.uv2.npy`` (per triangle
   corner, in the export's order) and, last, ``OUT/<e>.done.json`` (its times, the device, Blender's
   version): an entity without it is not whole, whatever passes of it are there. An entity that
   cannot be baked (an error while laying it out or baking it) gets ``OUT/<e>.failed.json`` with the
   reason instead, and the process goes on with the next.

A GPU type that is not there exits 3 naming ``--device cpu``; OIDN not found exits 4 naming
``denoise: false``. ``roqsim bake`` runs it with ``--python-exit-code 2``: an uncaught exception
ends the process with 2 (Blender's own default is 0).
"""

import ctypes
import glob
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def _load_islands():
    """:mod:`roqsim.bake.islands`, by its path: Blender's Python cannot import roqsim."""
    import importlib.util  # noqa: PLC0415

    spec = importlib.util.spec_from_file_location(
        "roqsim_bake_islands", Path(__file__).with_name("islands.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


islands = _load_islands()

argv = sys.argv[sys.argv.index("--") + 1 :]
opts = dict(zip(argv[0::2], argv[1::2], strict=True))
WORK, OUT = Path(opts["--work"]), Path(opts["--out"])
ENTITIES = [e for e in opts["--entities"].split(",") if e]
DEVICE = opts.get("--device", "CPU").upper()
THREADS = int(opts.get("--threads", 0))
UV_FROM = Path(opts["--uv-from"]) if opts.get("--uv-from") else None
OUT.mkdir(parents=True, exist_ok=True)
man = json.loads((WORK / "manifest.json").read_text())
SET = man["settings"]
timing = {"device": DEVICE, "entities": {}}
t_start = time.time()

#: The least an island spans, and the least it is wide, in texels, once packed; how often small islands
#: are scaled up and the layout packed again, and the most an island grows in all rounds together.
MIN_ISLAND, MIN_WIDTH, ISLAND_ROUNDS, MAX_GROWTH = 6.0, 3.0, 5, 8.0
#: Rounds of laying the faces packing left overlapping out on their own, before the bake fails.
SETTLE_ROUNDS = 3
#: Smart UV Project's angle: a prop's islands are its separate parts more than its curvature.
ANGLE_DEG = 66.0
#: The distance ambient occlusion looks, in metres.
AO_DISTANCE = 1.0
#: A texel is buried where, within half a texel (at least this, in metres), no more than
#: BURIED_OPEN of its hemisphere is open: it lies under a covering (a print, a sticker, a part resting
#: on it), and its light is the darkness there, which none of the surface it stands for shows.
BURIED_MIN_REACH, BURIED_OPEN = 0.5e-3, 0.1
#: How many texels a buried texel may lie from a valid one to take its light.
BURIED_ROUNDS = 8
#: A face of an emitter whose normal meets a surface this near emits nothing.
EMITTER_BACKING = 0.02


def srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# -- scene ------------------------------------------------------------------------------------------
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
if DEVICE == "CPU":
    # Cycles' compute device types are the GPU back-ends only; the CPU is the scene's device.
    prefs.compute_device_type = "NONE"
    scene.cycles.device = "CPU"
else:
    try:
        prefs.compute_device_type = DEVICE
    except TypeError:
        print(
            f"roqsim-bake: this Blender knows no {DEVICE} device type; --device cpu bakes on the CPU"
        )
        sys.exit(3)
    prefs.get_devices()
    for dev in prefs.devices:
        dev.use = dev.type == DEVICE
    # Cycles renders on the CPU without a word when no device of the type is enabled.
    if not any(dev.use for dev in prefs.devices):
        print(f"roqsim-bake: no {DEVICE} device found; --device cpu bakes on the CPU")
        sys.exit(3)
    scene.cycles.device = "GPU"
if THREADS > 0:
    scene.render.threads_mode = "FIXED"
    scene.render.threads = THREADS
scene.cycles.samples = int(SET["samples"])
scene.cycles.use_denoising = False
scene.cycles.max_bounces = int(SET["bounces"]) + 2
scene.cycles.diffuse_bounces = int(SET["bounces"])
scene.cycles.glossy_bounces = 0
scene.cycles.transmission_bounces = 0
scene.cycles.caustics_reflective = False
scene.cycles.caustics_refractive = False
scene.view_settings.view_transform = "Standard"
world = bpy.data.worlds.new("sky")
world.use_nodes = True
# White, so the strength is the sky's radiance: Blender's new world is a 0.05 grey.
world.node_tree.nodes["Background"].inputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
world.node_tree.nodes["Background"].inputs[1].default_value = float(man["light"].get("sky", 0.0))
world.light_settings.distance = AO_DISTANCE
scene.world = world


def make_material(i, spec):
    mat = bpy.data.materials.new(f"mat{i}")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfDiffuse")
    bsdf.inputs["Roughness"].default_value = 0.0
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    rgb = list(srgb_to_linear(spec["rgba"][:3]))
    if spec.get("texture_file"):
        img = bpy.data.images.load(str(WORK / spec["texture_file"]))
        img.colorspace_settings.name = "sRGB"
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        tex.extension = "REPEAT"
        uvn = nt.nodes.new("ShaderNodeUVMap")
        uvn.uv_map = "albedo"
        nt.links.new(uvn.outputs[0], tex.inputs[0])
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        nt.links.new(tex.outputs[0], mix.inputs[6])
        mix.inputs[7].default_value = rgb + [1.0]
        nt.links.new(mix.outputs[2], bsdf.inputs["Color"])
    else:
        bsdf.inputs["Color"].default_value = rgb + [1.0]
    return mat


def emission_material(name, colour, strength):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = list(colour) + [1.0]
    em.inputs["Strength"].default_value = float(strength)
    nt.links.new(em.outputs[0], out.inputs[0])
    return mat


materials = [make_material(i, s) for i, s in enumerate(man["materials"])]


def build_mesh(name, pos, nrm=None, uv1=None, mat=None, part=None, mats=None, exact=False):
    """One mesh from per-corner arrays; corners of one part at one place are welded, normals and
    UVs stay per corner. The weld is to 10 µm, which a layout needs (a prop turned in the room carries
    float32 noise past a finer weld, and its parts would fall apart into triangles), or *exact*: only
    corners at the same position, so every corner keeps its own. The corners are in the arrays'
    order either way, so a per-corner layer of one fits the other."""
    mats = materials if mats is None else mats
    n = len(pos)
    me = bpy.data.meshes.new(name)
    corners = pos.reshape(-1, 3).astype(np.float64)
    tag = np.repeat(np.asarray(part if part is not None else np.zeros(n), float), 3)[:, None]
    key = corners if exact else np.round(corners, 5)
    _, inv = np.unique(np.concatenate([tag, key], 1), axis=0, return_inverse=True)
    inv = inv.reshape(n, 3)
    bad = (inv[:, 0] == inv[:, 1]) | (inv[:, 1] == inv[:, 2]) | (inv[:, 0] == inv[:, 2])
    nv = int(inv.max()) + 1 if n else 0
    extra = np.arange(nv, nv + 3 * int(bad.sum())).reshape(-1, 3)
    inv[bad] = extra
    index = inv.ravel()
    verts = np.zeros((nv + 3 * int(bad.sum()), 3))
    verts[index] = corners
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.ravel())
    me.loops.add(len(corners))
    me.loops.foreach_set("vertex_index", index)
    me.polygons.add(n)
    me.polygons.foreach_set("loop_start", np.arange(0, 3 * n, 3))
    me.update()
    if uv1 is not None:
        uv = me.uv_layers.new(name="albedo")
        uv.data.foreach_set("uv", uv1.reshape(-1, 2).ravel())
    if mat is not None:
        used = np.unique(mat)
        for m in used:
            me.materials.append(mats[int(m)])
        remap = {int(m): k for k, m in enumerate(used)}
        me.polygons.foreach_set("material_index", np.array([remap[int(m)] for m in mat]))
    if nrm is not None:
        if len(me.polygons) != n:
            sys.exit(f"roqsim-bake: {name}: {len(me.polygons)} faces of {n}")
        me.normals_split_custom_set(nrm.reshape(-1, 3).tolist())
    return me


def mesh_object(name, *args, **kw):
    """An object in the scene holding :func:`build_mesh`'s mesh."""
    ob = bpy.data.objects.new(name, build_mesh(name, *args, **kw))
    scene.collection.objects.link(ob)
    return ob


def entity_arrays(ename):
    z = np.load(WORK / "entities" / f"{ename}.npz")
    return z["pos"], z["nrm"], z["uv1"], z["mat"], z["geom"]


def laid_out_welded(ename, ob, lay):
    """Run *lay* (the layout of *ob*) on its entity's corners welded to 10 µm, which a layout needs,
    then give *ob* back its exact corners, carrying the lightmap layout over corner by corner; returns
    what *lay* returned and the layout. The scene keeps every corner where it is otherwise: the light
    is baked, cast and bounced on the triangles where they are."""
    exact = ob.data
    ob.data = build_mesh(f"{ename}.weld", *entity_arrays(ename))
    try:
        info = lay()
        uv = uv_array(ob.data.uv_layers["lightmap"]).astype(np.float32)
    finally:
        if ob.mode != "OBJECT":
            # A layout that failed in edit mode: Blender keeps an object's mesh there, so the swap
            # back would be ignored and the remove below would take the entity out of the scene.
            bpy.ops.object.mode_set(mode="OBJECT")
        welded, ob.data = ob.data, exact
        bpy.data.meshes.remove(welded)
    lightmap = exact.uv_layers.new(name="lightmap")
    lightmap.data.foreach_set("uv", uv.ravel())
    exact.uv_layers.active = lightmap  # the bake writes through the active map, as layout() left it
    return info, uv


objects = {}
for ename in man["entities"]:
    objects[ename] = mesh_object(ename, *entity_arrays(ename), exact=True)
occ = np.load(WORK / "occluders.npz")["pos"]
if len(occ):
    grey = make_material(len(materials), {"rgba": [0.6, 0.6, 0.6, 1]})
    mesh_object(
        "occluders",
        occ.reshape(-1, 3, 3),
        mat=np.zeros(len(occ) // 3, int),
        mats=[grey],
        exact=True,
    )

for i, L in enumerate(man["light"]["lights"]):
    t = L["type"]
    kind = {"area": "AREA", "point": "POINT", "spot": "SPOT", "sun": "SUN"}[t]
    ld = bpy.data.lights.new(f"light{i}", kind)
    ld.color = L.get("colour", [1, 1, 1])
    if t == "sun":
        ld.energy = float(L["strength"])
    else:
        ld.energy = float(L["power_w"])
    if t == "area":
        ld.shape = "RECTANGLE"
        ld.size, ld.size_y = L["size"]
    if t == "spot":
        ld.spot_size = math.radians(float(L["spot_deg"]))
    lo = bpy.data.objects.new(f"light{i}", ld)
    if "pos" in L:
        lo.location = L["pos"]
    if "dir" in L:
        # A light points down its -z: turn -z onto the light's direction.
        lo.rotation_mode = "QUATERNION"
        lo.rotation_quaternion = Vector((0, 0, -1)).rotation_difference(
            Vector(L["dir"]).normalized()
        )
    elif t == "area":
        lo.rotation_euler = (0.0, 0.0, math.radians(L.get("yaw_deg", 0.0)))
    scene.collection.objects.link(lo)


# Every surface a ray can meet, for the tests below: the entities, the occluders.
def bvh_of(obs):
    allv, allf = [], []
    for ob in obs:
        me = ob.data
        off = len(allv)
        allv += [v.co.copy() for v in me.vertices]
        allf += [tuple(i + off for i in p.vertices) for p in me.polygons]
    return BVHTree.FromPolygons(allv, allf) if allf else None


if man["emitters"]:
    z = np.load(WORK / "emitters.npz")
    src = z["source"]
    keys = sorted(set(int(s) for s in src))
    emats = [
        emission_material(
            f"emitter{k}", man["emitters"][k]["colour"], man["emitters"][k]["strength_w_m2"]
        )
        for k in keys
    ]
    dark = make_material(len(materials) + 1, {"rgba": [0.05, 0.05, 0.05, 1]})
    surfaces = bvh_of([o for o in scene.objects if o.type == "MESH"])
    pos = z["pos"].astype(np.float64)
    fn = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    centre = pos.mean(1)
    backed = np.zeros(len(pos), bool)
    if surfaces is not None:
        for i in range(len(pos)):
            hit = surfaces.ray_cast(
                Vector(centre[i] + fn[i] * 1e-4), Vector(fn[i]), EMITTER_BACKING
            )
            backed[i] = hit[0] is not None
    mat_index = np.array([keys.index(int(s)) for s in src])
    mat_index[backed] = len(keys)
    mesh_object(
        "emitters", z["pos"], z["nrm"], mat=mat_index, part=src, mats=emats + [dark], exact=True
    )
timing["scene_s"] = round(time.time() - t_start, 2)

BVH = bvh_of([o for o in scene.objects if o.type == "MESH"])


def unseen_faces(ob):
    """The faces a ray along whose normal meets nothing: a wall's outside, the ceiling's top."""
    out = []
    for p in ob.data.polygons:
        hit = BVH.ray_cast(p.center + p.normal * 1e-3, p.normal, 50.0)
        if hit[0] is None:
            out.append(p.index)
    return out


# -- OIDN, Blender's own --------------------------------------------------------------------------------
_OIDN = None


def oidn():
    global _OIDN
    if _OIDN is not None:
        return _OIDN
    here = Path(bpy.app.binary_path).resolve().parent
    names = []
    for base in (here, here / "lib", here.parent / "lib", here.parent / "Resources" / "lib"):
        names += glob.glob(str(base / "*OpenImageDenoise*"))
    names = [n for n in names if "core" not in n and "device" not in n]
    if not names:
        print(
            f"roqsim-bake: Open Image Denoise not found beside {bpy.app.binary_path}; `denoise: false` bakes without it"
        )
        sys.exit(4)
    lib = ctypes.CDLL(sorted(names, key=len)[0])
    lib.oidnNewDevice.restype = ctypes.c_void_p
    lib.oidnNewFilter.restype = ctypes.c_void_p
    lib.oidnNewFilter.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.oidnCommitDevice.argtypes = [ctypes.c_void_p]
    lib.oidnSetSharedFilterImage.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    lib.oidnSetFilterBool.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_bool]
    lib.oidnCommitFilter.argtypes = [ctypes.c_void_p]
    lib.oidnExecuteFilter.argtypes = [ctypes.c_void_p]
    lib.oidnReleaseFilter.argtypes = [ctypes.c_void_p]
    lib.oidnGetDeviceError.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p)]
    dev = lib.oidnNewDevice(1)  # the CPU
    lib.oidnCommitDevice(dev)
    _OIDN = (lib, dev)
    return _OIDN


def denoise(color, normal):
    """OIDN's RT filter over a light map (hdr), guided by the normal pass and a white albedo."""
    lib, dev = oidn()
    h, w, _ = color.shape
    color = np.ascontiguousarray(color, np.float32)
    nrm = np.ascontiguousarray(normal * 2.0 - 1.0, np.float32)
    alb = np.ones_like(color)
    res = np.empty_like(color)
    f = lib.oidnNewFilter(dev, b"RT")
    for name, a in ((b"color", color), (b"normal", nrm), (b"albedo", alb), (b"output", res)):
        lib.oidnSetSharedFilterImage(f, name, a.ctypes.data, 3, w, h, 0, 0, 0)
    lib.oidnSetFilterBool(f, b"hdr", True)
    lib.oidnCommitFilter(f)
    lib.oidnExecuteFilter(f)
    msg = ctypes.c_char_p()
    if lib.oidnGetDeviceError(dev, ctypes.byref(msg)):
        sys.exit(f"roqsim-bake: oidn: {msg.value}")
    lib.oidnReleaseFilter(f)
    return res


# -- per entity: lightmap UVs, passes -------------------------------------------------------------------
def uv_array(layer):
    a = np.empty(len(layer.data) * 2, np.float64)
    layer.data.foreach_get("uv", a)
    return a.reshape(-1, 3, 2)


class EntityError(Exception):
    """One entity cannot be baked; the others can."""


def check_uv(name, layer, step):
    a = uv_array(layer)
    if not (
        np.isfinite(a).all() and a.min() > -1e-4 and a.max() < 1 + 1e-4 and a.max() - a.min() > 0.05
    ):
        raise EntityError(f"the lightmap UVs after {step} span {a.min()}..{a.max()}")


def pack(margin):
    """Pack Islands by the islands' outline, *margin* (a fraction of the square) between them.

    Twice with the margin added as it is (``ADD``), not once as a fraction of the result
    (``FRACTION``): ``FRACTION`` searches for the scale and took 14 s for a layout ``ADD`` packs in 2.5;
    the first packing brings the islands to their final scale, so the second one's margin is the
    final margin, within the little the margins themselves shrink it."""
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    for _ in range(2):
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.pack_islands(
            udim_source="CLOSEST_UDIM",
            rotate=True,
            scale=True,
            merge_overlap=False,
            margin_method="ADD",
            margin=margin,
            shape_method="CONCAVE",
        )
    bpy.ops.object.mode_set(mode="OBJECT")


def overlapping_faces(ob) -> np.ndarray:
    """Per face, whether its lightmap UVs overlap another face's (Blender's Select Overlap)."""
    import bmesh  # noqa: PLC0415

    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.context.scene.tool_settings.use_uv_select_sync = False
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="DESELECT")
    bpy.ops.uv.select_overlap(extend=False)
    bm = bmesh.from_edit_mesh(ob.data)
    layer = bm.loops.layers.uv["lightmap"]
    sel = np.fromiter(
        (all(loop[layer].select for loop in f.loops) for f in bm.faces), bool, len(bm.faces)
    )
    bpy.ops.object.mode_set(mode="OBJECT")
    return sel


def _sharing(ob, size) -> np.ndarray:
    """Per face, whether it shares a light-map texel with another face at a map of *size*: Blender's
    Select Overlap finds the candidates, which include overlaps narrower than a texel along an edge,
    and :func:`islands.shares_texels` keeps those holding a texel centre twice, which Cycles would
    bake into one texel."""
    flagged = np.flatnonzero(overlapping_faces(ob))
    out = np.zeros(len(ob.data.polygons), bool)
    if len(flagged):
        uv = uv_array(ob.data.uv_layers["lightmap"])
        out[flagged] = islands.shares_texels(uv, size, flagged)
    return out


def separate_overlaps(name, ob, cap) -> np.ndarray:
    """Give every face texels of its own: no two faces may share a light-map texel, or one is baked
    with the other's light. Smart UV Project puts faces one behind another that face the same way
    into one island on top of each other (the front of a hollow part and its inside). The faces
    that overlap are detached from their islands and packed again; those that still overlap, each
    on its own. Returns, per face, whether it was laid out apart."""
    me = ob.data
    first = overlapping_faces(ob)
    if not first.any():
        return first
    for each in (False, True):
        sel = first if not each else overlapping_faces(ob)
        if not sel.any():
            break
        layer = me.uv_layers["lightmap"]
        uv = islands.detach(uv_array(layer), np.flatnonzero(sel), each)
        layer.data.foreach_set("uv", uv.astype(np.float32).ravel())
        # This packing only places the islands apart; the layout packs them for its map later. Its
        # margin is four texels of the largest map the layout may make (*cap*): the map's own (a
        # prop's starts small) taken by every island at once would shrink them below what
        # single-precision UVs hold.
        pack(4.0 / cap)
    return first


def _pack_and_grow(me, vid, size, skip, area, unseen_mask):
    """Pack the islands with four texels between them, then scale up those too small for their
    texels and pack again, five rounds at most; returns how many were scaled up, and the texels per
    metre the seen faces reach."""
    margin = 4.0 / size
    pack(margin)
    grown, enlarged = {}, 0
    for _ in range(ISLAND_ROUNDS):
        uv2 = me.uv_layers["lightmap"]
        a = uv_array(uv2)
        lab = islands.uv_islands(vid, a)
        small = islands.small_islands(lab, a, size, skip, MIN_ISLAND, MIN_WIDTH)
        small = {i: min(f, MAX_GROWTH / grown.get(i, 1.0)) for i, f in small.items()}
        small = {i: f for i, f in small.items() if f > 1.01}
        if not small:
            break
        a = islands.grow(lab, a, small)
        for isl, factor in small.items():
            grown[isl] = grown.get(isl, 1.0) * factor
        enlarged += len(small)
        uv2.data.foreach_set("uv", a.ravel())
        pack(margin)
    uv2 = me.uv_layers["lightmap"]
    a = uv_array(uv2)
    lo, hi = float(a.min()), float(a.max())
    if lo < 0 or hi > 1:
        # Pack Islands can spill past the square when the islands are many; scaled back into it.
        a = (a - min(lo, 0.0)) / (max(hi, 1.0) - min(lo, 0.0))
        uv2.data.foreach_set("uv", a.astype(np.float32).ravel())
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.object.mode_set(mode="OBJECT")
    return enlarged, islands.reached_density(
        uv_array(me.uv_layers["lightmap"]), area, size, ~unseen_mask
    )


#: The most a light map grows in one round of laying out again.
GROW_STEP = 1.5


def layout(name, ob, size, shrink_unseen, texels_per_m, cap):
    """Lay out *ob*'s lightmap UVs; returns what it did, with the map's ``size``: the export's, or
    larger where the islands need more at *texels_per_m*, up to *cap* texels across. At the cap it
    keeps the density it reaches, and says so: the density asked is then more than the cap holds."""
    me = ob.data
    uv2 = me.uv_layers.new(name="lightmap")
    me.uv_layers.active = uv2
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    info = {}
    if UV_FROM is not None and (UV_FROM / f"{name}.uv2.npy").exists():
        uv2.data.foreach_set("uv", np.load(UV_FROM / f"{name}.uv2.npy").astype(np.float32).ravel())
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.object.mode_set(mode="OBJECT")
        info["uv_reused"] = True
        made = UV_FROM / f"{name}.layout.json"  # its size, and the density and cap it reached
        carried = json.loads(made.read_text()) if made.exists() else {}
        info.update(carried)
        info["size"] = int(carried.get("size", size))
        return info
    unseen = set(unseen_faces(ob)) if shrink_unseen else set()
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    # No margin here: Smart UV Project spends it per island; Pack Islands keeps it.
    bpy.ops.uv.smart_project(
        angle_limit=math.radians(ANGLE_DEG),
        island_margin=0.0,
        area_weight=0.0,
        correct_aspect=True,
        scale_to_bounds=False,
    )
    bpy.ops.object.mode_set(mode="OBJECT")
    uv2 = me.uv_layers["lightmap"]  # leaving edit mode reallocates the layers
    check_uv(name, uv2, "smart project")
    shrunk = len(unseen) if unseen and len(unseen) < len(me.polygons) else 0
    if shrunk:
        data = uv2.data
        for p in me.polygons:
            if p.index in unseen:
                idx = list(p.loop_indices)
                c = sum((data[i].uv for i in idx), Vector((0, 0))) / len(idx)
                for i in idx:
                    data[i].uv = c + (data[i].uv - c) * 0.05
    vid = np.empty(len(me.loops), np.int64)
    me.loops.foreach_get("vertex_index", vid)
    vid = vid.reshape(-1, 3)
    separated = separate_overlaps(name, ob, max(int(cap), size))
    area = np.empty(len(me.polygons), np.float64)
    me.polygons.foreach_get("area", area)
    unseen_mask = np.zeros(len(me.polygons), bool)
    unseen_mask[list(unseen)] = True
    # The islands' margins and least sizes take texels of their own: many small islands need more
    # than their area, and packed into less, every island shrinks under the asked texels per metre.
    lab = islands.uv_islands(vid, uv_array(me.uv_layers["lightmap"]))
    shown = np.where(unseen_mask, area * 0.05**2, area)
    need = islands.needed_side(
        lab, shown, texels_per_m, MIN_ISLAND * 1.5, 4.0, islands.PACKING_LOSS
    )
    info["islands_before_packing"] = int(lab.max()) + 1 if len(lab) else 0
    cap = max(int(cap), size)  # the export never asks more than the cap
    size = min(cap, max(size, int(math.ceil(need / 64.0) * 64)))
    base = uv_array(me.uv_layers["lightmap"]).astype(np.float32)
    skip = unseen_mask | (area < 1e-6)
    target_tpm = islands.MIN_REACHED * texels_per_m
    while True:
        me.uv_layers["lightmap"].data.foreach_set("uv", base.ravel())
        enlarged, reached = _pack_and_grow(me, vid, size, skip, area, unseen_mask)
        apart = separated.copy()  # the faces laid out apart in the layout this size keeps
        # Packing islands into one another's hollows leaves a few overlapping: each of those faces
        # is laid out on its own and the islands packed again as the first time, the small ones
        # grown and the whole kept in the square.
        for _ in range(SETTLE_ROUNDS):
            sharing = _sharing(ob, size)
            if not sharing.any():
                break
            apart |= sharing
            layer = me.uv_layers["lightmap"]
            uv = islands.detach(uv_array(layer), np.flatnonzero(sharing), True)
            layer.data.foreach_set("uv", uv.astype(np.float32).ravel())
            more, reached = _pack_and_grow(me, vid, size, skip, area, unseen_mask)
            enlarged += more
        if reached >= target_tpm:
            break
        if size >= cap:
            info["capped"] = cap
            # What the cap holds of the map's seen area with no island's margin: under the density
            # asked for a large prop, whatever its islands.
            seen = float(area[~skip].sum())
            info["texels_per_m_at_cap"] = (
                round(cap / math.sqrt(seen * islands.PACKING_LOSS), 1) if seen > 0 else None
            )
            print(
                f"roqsim-bake: {name}: its {info['islands_before_packing']} UV islands reach "
                f"{reached:.0f} texels/m of the {texels_per_m:g} asked on its largest light map "
                f"({cap} px, its class's cap)",
                flush=True,
            )
            break
        # Packed into too small a square, every island shrank: lay out again on a larger one.
        # Density does not grow in step with the map (an island's least size is in texels), so a
        # step is at most GROW_STEP: a larger one overshoots to many times the map needed.
        want = size * target_tpm / max(reached, 1e-6) * 1.1
        grown_size = min(max(size * 1.25, want), size * GROW_STEP)
        size = min(cap, int(math.ceil(grown_size / 64) * 64))
    check_uv(name, me.uv_layers["lightmap"], "packing")
    left = int(_sharing(ob, size).sum())
    if left:
        raise EntityError(
            f"{left} faces still share a light-map texel with another face after "
            f"{SETTLE_ROUNDS} rounds of packing; each would be baked with another's light"
        )
    # A map with no face of area seen has no density to say (JSON has no infinity).
    info.update(
        {"size": size, "texels_per_m": round(reached, 1) if math.isfinite(reached) else None}
    )
    info.update(
        {
            "islands": int(islands.uv_islands(vid, uv_array(me.uv_layers["lightmap"])).max() + 1),
            "islands_enlarged": enlarged,
            "faces_overlapping": int(apart.sum()),
            "unseen_faces": len(unseen),
            "faces_shrunk": shrunk,
        }
    )
    return info


def target(ob, img):
    for mat in ob.data.materials:
        nt = mat.node_tree
        node = nt.nodes.get("lightmap_target") or nt.nodes.new("ShaderNodeTexImage")
        node.name = "lightmap_target"
        node.image = img
        uvn = nt.nodes.get("lightmap_uv") or nt.nodes.new("ShaderNodeUVMap")
        uvn.name = "lightmap_uv"
        uvn.uv_map = "lightmap"
        if not node.inputs[0].links:
            nt.links.new(uvn.outputs[0], node.inputs[0])
        nt.nodes.active = node
        node.select = True


def bake_pass(ob, size, kind, **kw):
    img = bpy.data.images.new(f"{ob.name}_{kind}", size, size, float_buffer=True, alpha=False)
    img.colorspace_settings.name = "Non-Color"
    target(ob, img)
    bpy.ops.object.bake(
        margin=16,
        margin_type="EXTEND",
        use_clear=True,
        target="IMAGE_TEXTURES",
        uv_layer="lightmap",
        **kw,
    )
    px = np.empty(size * size * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(size, size, 4)[..., :3].copy()  # rows bottom first, as Blender keeps them


def flip_normals(ob):
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.flip_normals()
    bpy.ops.object.mode_set(mode="OBJECT")


def passes(name, ob, size, suffix="", texels_per_m=0.0):
    """Bake *ob*'s passes into OUT; returns their times. The texels buried under a covering take
    their valid neighbours' light (:func:`islands.fill_buried`), before denoising so that their
    darkness does not spread; ``t["buried_filled"]`` says how many."""
    t = {}
    out = {}
    t0 = time.time()
    out["normal"] = bake_pass(ob, size, "normal", type="NORMAL", normal_space="OBJECT")
    t["normal" + suffix] = round(time.time() - t0, 2)
    t0 = time.time()
    out["light"] = bake_pass(ob, size, "light", type="DIFFUSE", pass_filter={"DIRECT", "INDIRECT"})
    t["light" + suffix] = round(time.time() - t0, 2)
    t0 = time.time()
    bounces = scene.cycles.diffuse_bounces
    scene.cycles.diffuse_bounces = 0
    try:
        out["direct"] = bake_pass(ob, size, "direct", type="DIFFUSE", pass_filter={"DIRECT"})
    finally:
        # Also when it raises: the entities this process bakes next need their bounced light.
        scene.cycles.diffuse_bounces = bounces
    t["direct" + suffix] = round(time.time() - t0, 2)
    t0 = time.time()
    out["ao"] = bake_pass(ob, size, "ao", type="AO")
    t["ao" + suffix] = round(time.time() - t0, 2)
    t0 = time.time()
    reach = max(BURIED_MIN_REACH, 0.5 / texels_per_m) if texels_per_m > 0 else BURIED_MIN_REACH
    world.light_settings.distance = reach
    try:
        near = bake_pass(ob, size, "ao_near", type="AO")
    finally:  # the next pass and entity look the full distance, whatever happened here
        world.light_settings.distance = AO_DISTANCE
    # A texel the bake wrote (its normal is never zero): the empty space between islands is not
    # buried, only unused.
    buried = (near.mean(2) < BURIED_OPEN) & (out["normal"].sum(2) > 0)
    t["buried_filled" + suffix] = islands.fill_buried(
        [out["light"], out["direct"], out["ao"]], buried, BURIED_ROUNDS, out["normal"]
    )
    t["buried" + suffix] = round(time.time() - t0, 2)
    if SET["denoise"]:
        t0 = time.time()
        for k in ("light", "direct", "ao"):
            out[k] = denoise(out[k], out["normal"])
        t["denoise" + suffix] = round(time.time() - t0, 2)
    for k in ("light", "direct", "ao", "normal"):
        np.save(OUT / f"{name}.{k}{suffix}.npy", out[k].astype(np.float16))
    return t


def mark(ename, state, record):
    """``OUT/<e>.<state>.json``, whole or not at all: a process stopped while writing it (the bake
    stops the others when one fails) leaves no half a file that reads as the entity's state."""
    tmp = OUT / f"{ename}.{state}.json.tmp"
    tmp.write_text(json.dumps(record, indent=1))
    tmp.replace(OUT / f"{ename}.{state}.json")


def bake_entity(ename):
    """Lay out and bake one entity; its ``done.json`` is written last, once every pass is on disk: the
    one proof that the entity is whole."""
    global flipped
    spec = man["entities"][ename]
    ob, size = objects[ename], int(spec["size"])
    t0 = time.time()
    cap_key = "prop_cap" if spec["class"] == "props" else "map_cap"
    cap = SET[cap_key]
    info, uv = laid_out_welded(
        ename,
        ob,
        lambda: layout(
            ename,
            ob,
            size,
            spec["class"] == "shell" and SET.get("shrink_unseen", True),
            float(SET["texels_per_m"][spec["class"]]),
            cap,
        ),
    )
    size = info["size"]
    asked = float(SET["texels_per_m"][spec["class"]])
    kept = info.get("texels_per_m")
    # A map at its cap is measured against what the cap holds of its area, where that is less than
    # asked (a large prop): it fails only for what its islands' margins and least sizes take.
    holdable = min(asked, info.get("texels_per_m_at_cap") or asked)
    if info.get("capped") and kept is not None and kept < islands.MIN_KEPT * holdable:
        holds = islands.density_held(kept)
        of = (
            f"{asked:g} asked"
            if holdable >= asked
            else f"{holdable:g} the cap holds of its area ({asked:g} asked)"
        )
        count = info.get("islands_before_packing")
        ask = f"ask texels_per_m.{spec['class']} for no more than {holds:g}"
        way_out = (
            f"it is the largest light map a bake composes: {ask}"
            if info["capped"] >= man["cap_max"]
            else f"raise baked_lighting's {cap_key}, or {ask}"
        )
        raise EntityError(
            f"its light map is at its cap ({cap_key} {info['capped']} px) and its "
            f"{f'{count} UV islands' if count is not None else 'faces'} reach "
            f"{kept:g} texels/m of the {of}, under {islands.MIN_KEPT:g} of it: {way_out}"
        )
    t_uv = round(time.time() - t0, 2)
    np.save(OUT / f"{ename}.uv2.npy", uv)
    tpm = info.get("texels_per_m") or float(SET["texels_per_m"][spec["class"]])
    t = passes(ename, ob, size, texels_per_m=tpm)
    if spec["two_sided"]:
        flip_normals(ob)
        flipped = ob
        t.update(passes(ename, ob, size, "_back", texels_per_m=tpm))
        flip_normals(ob)
        flipped = None
    info["texels_buried_filled"] = t.pop("buried_filled", 0) + t.pop("buried_filled_back", 0)
    timing["entities"][ename] = {
        "size": size,
        "uv_s": t_uv,
        "bake_s": t,
        "faces": len(ob.data.polygons),
        **info,
    }
    record = {"device": DEVICE, "blender": bpy.app.version_string, **timing["entities"][ename]}
    mark(ename, "done", record)
    print(f"roqsim-bake: baked {ename}: {size}px, uv {t_uv}s, passes {t}", flush=True)


def recover():
    """Leave the scene as the next entity expects it after one failed: object mode, normals as
    they were (an entity's faces light the others)."""
    global flipped
    try:
        if bpy.context.object is not None and bpy.context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        if flipped is not None:
            bpy.ops.object.select_all(action="DESELECT")
            flipped.select_set(True)
            bpy.context.view_layer.objects.active = flipped
            flip_normals(flipped)
    finally:
        flipped = None


# An entity that cannot be baked is said, with its reason, in ``<e>.failed.json`` and the log, and the
# process goes on with the rest. What concerns every entity (no such device, no OIDN) still ends the
# process: those are ``sys.exit``, which ``except Exception`` lets through.
flipped = None
for ename in ENTITIES:
    try:
        bake_entity(ename)
    except Exception as err:  # noqa: BLE001 - said per entity, the rest are baked
        reason = f"{type(err).__name__}: {err}".strip()
        mark(ename, "failed", {"reason": reason, "traceback": traceback.format_exc()})
        print(f"roqsim-bake: cannot bake {ename}: {reason}", flush=True)
        traceback.print_exc()
        sys.stdout.flush()
        recover()

os._exit(0)
