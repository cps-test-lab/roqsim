# Copyright (C) 2026 Frederik Pasch
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions
# and limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""A world's sky: the one number its renderers light and draw its surroundings with.

**The sky is the ambient.** MuJoCo has no sky light: what lights a face that no lamp reaches is the
ambient, the headlight's ``ambient`` and every light's own ``ambient``, and the headlight's
``diffuse``, a light from wherever the camera stands. Their sum, each the mean of its RGB, is the
world's sky :math:`s` (:func:`sky`, :func:`sky_of_spec`)::

    s = mean(headlight.ambient) + mean(headlight.diffuse)    # when the headlight is on
      + sum over the world's active lights of mean(light.ambient)

The world's lights are those fixed to it. A light on what moves (a robot's headlamp) is not part of
the sky, so a robot in a world changes neither its sky nor its bake.

No key of a world sets it: a world changes its sky by changing its ambient. The sky is neutral; a
coloured ambient still lights MuJoCo's surfaces in its colour, but the backdrop and the bake's sky are
grey.

**How each renderer takes it.**

* MuJoCo's classic renderer lights with the ambient as it is. The headlight's is not occluded: it
  brightens every face alike, the inside of a box as much as its outside. A light's own ambient goes
  where that light does: none outside its cone, and none in its shadow when it throws one.
* Its backdrop is a skybox of the sky's grey (:func:`backdrop_rgb`, :func:`add_backdrop`): a white
  face open to a uniform sky has the sky's own radiance, so the backdrop is as bright as a white card
  lit by the sky alone. The worlds roqsim makes carry it; one that wants another backdrop declares
  its own skybox (a black one for black). It is written with the world: a light with an ambient that
  a component adds after it counts in the sky and the bake, and leaves the backdrop as it is.
* The bake lights with a uniform white sky of radiance :data:`SKY_RADIANCE` per unit of the sky,
  occluded as daylight is (:mod:`roqsim.bake.lights`).
* A physically based renderer draws the sky as a dome light of :data:`DOME_NITS` per unit, which is
  also its backdrop; the exported glTF carries the sky in its scene's ``extras.sky``
  (:mod:`roqsim.export_gltf`).
* Filament (``sim.renderer: filament``) is the exception: it draws the backdrop, and lights with its
  own environment and fixed intensities, not by the ratio below.

**The ratio to a lamp** is the one number the others share: what a face fully open to the sky
receives from one unit of it, over what a face receives straight under a lamp of ``diffuse`` 1.
A physically based renderer gives roqsim's unit-less light the photometric scale :data:`LAMP_LUX`
(a lamp) and :data:`DOME_NITS` (the sky): a dome of radiance L gives an open face pi L, so the ratio
is :data:`SKY_TO_LAMP`, pi / 3. The bake keeps it: its lamp of ``diffuse`` 1 gives
:data:`~roqsim.bake.lights.SUN_PER_DIFFUSE` W/m², so its sky's radiance per unit is
``SKY_TO_LAMP * SUN_PER_DIFFUSE / pi`` = 1 W/(m² sr). MuJoCo's own ratio is 1 (an ambient of 1 adds
what a lamp of 1 straight above adds), within 5 % of pi / 3, so no renderer corrects it.
"""

from __future__ import annotations

import math
import re

import mujoco
import numpy as np

#: The illuminance (lx) a lamp of ``diffuse`` 1 gives a face straight under it in a physically
#: based renderer: the photometric scale of roqsim's unit-less lamps.
LAMP_LUX = 3000.0
#: The radiance (cd/m²) of the dome light one unit of the sky makes in a physically based renderer.
DOME_NITS = 1000.0
#: What a face fully open to the sky receives from one unit of it, over what a face straight under a
#: lamp of ``diffuse`` 1 receives: a uniform dome of radiance L gives an open face pi L.
SKY_TO_LAMP = math.pi * DOME_NITS / LAMP_LUX
#: The bake's lamp of ``diffuse`` 1, as the irradiance (W/m²) it gives a face straight under it
#: (a sun's strength in Cycles).
LAMP_W_M2 = 3.0
#: The radiance (W/(m² sr)) of the bake's uniform white sky per unit of the sky: an open face then
#: receives :data:`SKY_TO_LAMP` times what a lamp of ``diffuse`` 1 gives it.
SKY_RADIANCE = SKY_TO_LAMP * LAMP_W_M2 / math.pi
#: The name of the skybox texture :func:`add_backdrop` adds, numbered where the world has a texture
#: of that name. A name of roqsim's own, so that :func:`drop_backdrop` can tell it from a model's.
BACKDROP_TEXTURE = "roqsim_sky"
#: The custom numeric that holds a world's sky where its own lights are replaced (:func:`keep_sky`).
SKY_NUMERIC = "roqsim_sky"


def _sum(head_on: bool, head_ambient, head_diffuse, light_ambients) -> float:
    s = sum(float(np.mean(a)) for a in light_ambients)
    if head_on:
        s += float(np.mean(head_ambient)) + float(np.mean(head_diffuse))
    return s


def welded_to_world(body, spec: mujoco.MjSpec) -> bool:
    """Whether *body* (of *spec*) is welded to the world: no joint and no mocap body on its way there."""
    while body is not None and body.name != spec.worldbody.name:
        if len(body.joints) or body.mocap:
            return False
        body = body.parent
    return True


def sky(model: mujoco.MjModel) -> float:
    """The sky of a compiled *model*: its headlight's ambient and diffuse (when it is on) and the
    ambient of its active lights fixed to the world, each the mean of its RGB; of a world whose
    lights were replaced, the sky it had before (:func:`keep_sky`)."""
    kept = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, SKY_NUMERIC)
    if kept >= 0:
        return float(model.numeric_data[model.numeric_adr[kept]])
    h = model.vis.headlight
    lights = [
        model.light_ambient[i]
        for i in range(model.nlight)
        if bool(model.light_active[i]) and int(model.body_weldid[model.light_bodyid[i]]) == 0
    ]
    return _sum(int(h.active) != 0, h.ambient, h.diffuse, lights)


def sky_of_spec(spec: mujoco.MjSpec) -> float:
    """The sky of *spec*, uncompiled, as :func:`sky` gives it once compiled: for a generator that
    would rather not compile a large world to write its backdrop."""
    for numeric in spec.numerics:
        if numeric.name == SKY_NUMERIC:
            return float(numeric.data[0])
    h = spec.visual.headlight
    lights = [
        light.ambient
        for light in spec.lights
        if bool(light.active) and welded_to_world(light.parent, spec)
    ]
    return _sum(int(h.active) != 0, h.ambient, h.diffuse, lights)


def keep_sky(spec: mujoco.MjSpec) -> None:
    """Record *spec*'s sky in it, for :func:`sky` to read once its lights are replaced: a baked world
    is drawn with the light of a run-time rig, whose ambient is not the world's."""
    if not any(numeric.name == SKY_NUMERIC for numeric in spec.numerics):
        spec.add_numeric(name=SKY_NUMERIC, data=[sky_of_spec(spec)], size=1)


def backdrop_rgb(s: float) -> list[float]:
    """The backdrop's colour for a sky of *s*: the grey a white face lit by that sky alone draws as
    in MuJoCo, ``min(s, 1)`` in each channel."""
    g = float(min(max(s, 0.0), 1.0))
    return [g, g, g]


def has_skybox(spec: mujoco.MjSpec) -> bool:
    """Whether *spec* declares a skybox texture of its own."""
    return any(t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX for t in spec.textures)


def add_backdrop(spec: mujoco.MjSpec, s: float | None = None) -> bool:
    """Give *spec* the sky's backdrop: a flat skybox of :func:`backdrop_rgb`, of *s* or else the
    spec's own sky (:func:`sky_of_spec`). A spec that declares a skybox keeps it, and a backdrop
    written for an earlier ambient is written anew; returns whether one was added."""
    drop_backdrop(spec)
    if has_skybox(spec):
        return False
    rgb = backdrop_rgb(sky_of_spec(spec) if s is None else s)
    taken = {t.name for t in spec.textures}
    name, n = BACKDROP_TEXTURE, 2
    while name in taken:
        name, n = f"{BACKDROP_TEXTURE}_{n}", n + 1
    tex = spec.add_texture()
    tex.name = name
    tex.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_FLAT
    tex.width = tex.height = 8
    tex.rgb1 = rgb
    tex.rgb2 = rgb
    return True


def drop_backdrop(spec: mujoco.MjSpec) -> None:
    """Take the backdrop :func:`add_backdrop` wrote out of *spec*: for a scene about to be attached to
    a world as a model, behind which stands the world's. A skybox of the scene's own stays."""
    for tex in list(spec.textures):
        if tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX and (
            re.fullmatch(rf"{BACKDROP_TEXTURE}(_\d+)?", tex.name)
        ):
            spec.delete(tex)
