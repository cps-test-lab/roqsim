# Copyright (C) 2026 Frederik Pasch
#
# SPDX-License-Identifier: Apache-2.0

"""Geoms drawn from both sides: a mesh's back faces as a geom of their own, for MuJoCo's renderer.

A surface meant to be seen from both sides (USD's and glTF's ``doubleSided``) shows its back to a
camera behind it. MuJoCo's renderer culls the faces that look away from the camera, and nothing in
a model says otherwise for one geom, so such a surface is drawn by two geoms: the *front*, as the
source has it, and its *back*, the same triangles wound the other way with their normals turned
round. The model text element :data:`BACKS_TEXT` names each back and the front it is the back of
(``{back geom name: front geom name}``, JSON).

Two readers ask this module and leave the backs out, treating the front as double-sided as their
own renderer can: the bake bakes the front from both sides (a back baked as well would lie on the
front and share its light-map texels), and the glTF export marks the front's material
``doubleSided``. Every other reader sees a back as the geom it is: a segmentation camera labels it by
its own name (``<front>__back``), and a sensor's coverage or a mesh export counts it as a geom of its
own, lying on its front.
"""

from __future__ import annotations

import json

import mujoco

#: The model text element naming each back geom and the front geom it is the back of.
BACKS_TEXT = "roqsim:double_sided_backs"

#: The name a front geom's back is given.
BACK_SUFFIX = "__back"


def back_name(front: str) -> str:
    """The name of *front*'s back geom."""
    return f"{front}{BACK_SUFFIX}"


def backs(model: mujoco.MjModel) -> dict[int, int]:
    """``{back geom id: front geom id}``; empty for a model that draws nothing from both sides.

    A pair whose front and back are both gone (a plugin removed them) is left out; one with only one
    of them gone is refused."""
    tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, BACKS_TEXT)
    if tid < 0:
        return {}
    adr, size = int(model.text_adr[tid]), int(model.text_size[tid])
    raw = bytes(model.text_data[adr : adr + size]).split(b"\0", 1)[0]
    out = {}
    for back, front in json.loads(raw.decode()).items():
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, back)
        fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, front)
        if bid < 0 and fid < 0:
            continue  # both removed (a ceiling taken off): nothing left to draw from both sides
        if bid < 0 or fid < 0:
            gone = back if bid < 0 else front
            raise ValueError(
                f"{BACKS_TEXT}: {back!r} is named the back of {front!r}, but {gone!r} is not in "
                "the model: a front and its back are kept or removed together"
            )
        out[bid] = fid
    return out


def fronts(model: mujoco.MjModel) -> set[int]:
    """The ids of the geoms drawn from both sides (each the front of a back)."""
    return set(backs(model).values())


def record(spec: mujoco.MjSpec, pairs: dict[str, str]) -> None:
    """Name *pairs* (``{back: front}``) as backs in *spec*, beside any it names already."""
    have = {}
    for text in list(spec.texts):
        if text.name == BACKS_TEXT:
            have = json.loads(text.data)
            spec.delete(text)
    have.update(pairs)
    if have:
        spec.add_text(name=BACKS_TEXT, data=json.dumps(have, sort_keys=True))
