# Copyright (C) 2026 Frederik Pasch
#
# SPDX-License-Identifier: Apache-2.0

"""Geoms drawn from both sides: a mesh holding each of its faces a second time, wound the other way.

A surface meant to be seen from both sides (USD's and glTF's ``doubleSided``) shows its back to a
camera behind it. MuJoCo's renderer culls the faces that look away from the camera, and nothing in
a model says otherwise for one geom, so such a geom's mesh holds its faces twice: first as the
source has them, then each again reverse-wound with its normals turned round, the *twins*, in the
same order (:func:`twinned`). It stays one geom, so a segmentation camera labels it as one object and
a sensor's coverage counts it once; its convex hull, and so what it collides with, is unchanged.

The model text element :data:`TEXT` names the geoms whose meshes hold twins (a JSON list). Every
reader of a mesh's geometry asks this module and takes such a mesh's first half only, its front
(:func:`front_facenum`): the bake bakes it from both sides, the glTF export marks its material
``doubleSided``, and the mesh and URDF exports and the occupancy map take each face once.
"""

from __future__ import annotations

import json

import mujoco
import numpy as np

#: The model text element naming the geoms whose meshes hold their faces and then their twins.
TEXT = "roqsim:double_sided"


def twinned(faces: np.ndarray) -> np.ndarray:
    """*faces* (``(n, 3)`` corner indices), then each again reverse-wound."""
    faces = np.asarray(faces)
    return np.vstack([faces, faces[:, ::-1]])


def geoms(model: mujoco.MjModel) -> set[int]:
    """The ids of the geoms drawn from both sides; empty for a model that names none.

    A named geom the model no longer has (a plugin removed it) is left out. One that is not a mesh
    holding its faces and then their twins is refused, naming it."""
    tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, TEXT)
    if tid < 0:
        return set()
    adr, size = int(model.text_adr[tid]), int(model.text_size[tid])
    raw = bytes(model.text_data[adr : adr + size]).split(b"\0", 1)[0]
    out = set()
    for name in json.loads(raw.decode()):
        g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if g < 0:
            continue  # removed (a ceiling taken off): nothing left to draw from both sides
        if int(model.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH):
            raise ValueError(f"{TEXT}: {name!r} is named double-sided, but it is not a mesh")
        k = int(model.geom_dataid[g])
        fa, fn = int(model.mesh_faceadr[k]), int(model.mesh_facenum[k])
        faces = model.mesh_face[fa : fa + fn]
        half = fn // 2
        if fn % 2 or not np.array_equal(faces[half:], faces[:half, ::-1]):
            raise ValueError(
                f"{TEXT}: {name!r} is named double-sided, but its mesh does not hold its faces and "
                "then each again reverse-wound"
            )
        out.add(g)
    return out


def front_facenum(model: mujoco.MjModel, mesh: int, sided: set[int]) -> int:
    """How many of mesh *mesh*'s faces are its front, the faces a geometry reader takes: half for
    the mesh of a geom in *sided* (:func:`geoms`), the rest being their twins; else all of them."""
    n = int(model.mesh_facenum[mesh])
    return n // 2 if any(int(model.geom_dataid[g]) == mesh for g in sided) else n


def record(spec: mujoco.MjSpec, names) -> None:
    """Name the geoms *names* double-sided in *spec*, beside any it names already."""
    have: set[str] = set()
    for text in list(spec.texts):
        if text.name == TEXT:
            have = set(json.loads(text.data))
            spec.delete(text)
    have |= set(names)
    if have:
        spec.add_text(name=TEXT, data=json.dumps(sorted(have)))
