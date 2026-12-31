# Copyright (C) 2026 Frederik Pasch
#
# SPDX-License-Identifier: Apache-2.0

"""Where a bake's light comes from: what the world declares, by a fixed order of rules.

With ``lights: auto`` (the default) the first rule that finds anything gives the lights, and the bake
records which (``rule``):

1. **emitting fixtures** -- static drawn geoms whose material's emission is at least
   :data:`FIXTURE_EMISSION` (a ceiling panel, a lamp's diffuser drawn glowing). Each is an emissive
   mesh in the bake at :data:`FIXTURE_W_M2` and glows at run time. The world's MJCF ``<light>``\\ s are
   then taken for the fixtures' run-time stand-ins (a world without a bake needs *some* lamp where
   its panels are) and not baked a second time;
2. **the MJCF lights** -- each ``<light>``: a point light, a spot (its ``cutoff``; 90 degrees or more is
   a point), a directional one as a sun; its power in proportion to its ``diffuse``;
3. **the default**, for a world that declares neither: one area light the size of the static
   geometry's footprint, :data:`DEFAULT_BELOW_TOP` under its highest point, facing down.

**The sky is the world's, whatever the rule** (:mod:`roqsim.sky`): a uniform white sky of radiance
:data:`~roqsim.sky.SKY_RADIANCE` times the world's sky -- its headlight's ambient and diffuse and its
lights' ambient -- lights every face open to it, as daylight does. A face open to all of it receives
pi times its radiance (W/m²), so an open face gets :data:`~roqsim.sky.SKY_TO_LAMP` times what a lamp
of ``diffuse`` 1 gives a face straight under it, the ratio a physically based renderer draws.

**A lamp gives the face under it what a sun of its ``diffuse`` gives**, at the lamp's height above
the world's origin (at least 1 m, :data:`MIN_LAMP_HEIGHT`): a point or spot light of ``diffuse`` D
at height h is ``LAMP_W_M2 * D * 4 pi h²`` watts, which is :data:`~roqsim.sky.LAMP_W_M2` W/m² per
unit of D on the floor beneath it, as a physically based renderer scales it. The sky then stands to
every lamp at the same ratio, wherever it hangs.

``emitters`` adds light sources no material declares, by geom name (fnmatch): the world's own lamps
drawn without emission (a photographer's LED panel). An ``emitters`` entry also sets the strength of a
fixture it matches. ``lights`` as a list replaces rules 2 and 3 with the lights it states (fixtures
and emitters still apply).

Only the ratio between light sources matters: one exposure per world (:data:`roqsim.bake.settings.
SHELL_P95`) sets the brightness.
"""

from __future__ import annotations

import fnmatch
import math

import mujoco
import numpy as np

from ..schema import finite
from ..sky import LAMP_W_M2, SKY_RADIANCE
from ..sky import sky as world_sky
from .export import geom_key, is_static, resolved_rgba

#: A material at least this emissive is a light source (a ceiling panel drawn glowing is 1; a ceiling's
#: emission standing in for bounced light, 0.35, is not).
FIXTURE_EMISSION = 0.5
#: A fixture's radiant exitance in the bake (W/m²): a 60 W panel of 1.2 x 0.6 m.
FIXTURE_W_M2 = 83.0
#: A directional light of diffuse 1, as a sun's strength (W/m²): the lamp scale of roqsim.sky.
SUN_PER_DIFFUSE = LAMP_W_M2
#: The least height (m) a point or spot light is scaled at: one nearer the origin is as bright as at 1 m.
MIN_LAMP_HEIGHT = 1.0
#: The default light's distance under the top of the static geometry, in metres.
DEFAULT_BELOW_TOP = 0.1
#: The default light's radiant exitance (W/m²).
DEFAULT_W_M2 = 40.0

LIGHT_TYPES = ("area", "point", "spot", "sun")


def _srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def emitter_geoms(m: mujoco.MjModel, emitters: list[dict]) -> tuple[dict[int, int], list[dict]]:
    """The geoms that are light sources: ``{geom id: index into sources}`` and the sources.

    A source is ``{"geom", "strength_w_m2", "colour", "display_rgba", "from"}``: ``geom`` its key (its
    name, else ``<body>#<index among its body's geoms>``, as :mod:`.export` names it), ``from``
    ``"fixture"`` (its material glows) or ``"emitters"`` (the world named it).
    """
    out: dict[int, int] = {}
    sources: list[dict] = []
    for g in range(m.ngeom):
        if int(m.geom_group[g]) >= 3 or not is_static(m, g):
            continue
        rgba = resolved_rgba(m, g)
        if rgba[3] <= 0:
            continue
        name = m.geom(g).name
        entry = next((e for e in emitters if fnmatch.fnmatch(name, e["match"])), None)
        mat = int(m.geom_matid[g])
        fixture = mat >= 0 and float(m.mat_emission[mat]) >= FIXTURE_EMISSION
        if entry is None and not fixture:
            continue
        entry = entry or {}
        colour = entry.get("colour") or list(_srgb_to_linear(rgba[:3]))
        out[g] = len(sources)
        sources.append(
            {
                "geom": geom_key(m, g),
                "strength_w_m2": float(entry.get("strength_w_m2", FIXTURE_W_M2)),
                "colour": [float(c) for c in colour],
                "display_rgba": entry.get("display_rgba"),
                "from": "emitters" if entry else "fixture",
            }
        )
    unmatched = [
        e["match"]
        for e in emitters
        if not any(fnmatch.fnmatch(s["geom"], e["match"]) for s in sources)
    ]
    if unmatched:
        raise ValueError(f"emitters that match no drawn static geom: {unmatched}")
    return out, sources


def model_lights(m: mujoco.MjModel, d: mujoco.MjData) -> list[dict]:
    """The MJCF ``<light>``\\ s of the world as bake lights (rule 2): those welded to the world. A
    light on what moves (a robot's headlamp) is lit live, as what carries it is."""
    out = []
    T = mujoco.mjtLightType
    for i in range(m.nlight):
        if not bool(m.light_active[i]):
            continue
        body = int(m.light_bodyid[i])
        if int(m.body_weldid[body]) != 0 or int(m.body_mocapid[body]) >= 0:
            continue
        diffuse = float(np.mean(m.light_diffuse[i]))
        if diffuse <= 0:
            continue
        colour = (np.asarray(m.light_diffuse[i], float) / max(diffuse, 1e-9)).clip(0, None)
        colour = (colour / max(colour.max(), 1e-9)).tolist()
        pos, direction = d.light_xpos[i].tolist(), d.light_xdir[i].tolist()
        name = m.light(i).name or f"light{i}"
        ltype = int(m.light_type[i])
        if ltype == int(T.mjLIGHT_DIRECTIONAL):
            out.append(
                {
                    "type": "sun",
                    "name": name,
                    "dir": direction,
                    "strength": SUN_PER_DIFFUSE * diffuse,
                    "colour": colour,
                }
            )
            continue
        cutoff = float(m.light_cutoff[i])
        light = {
            "name": name,
            "pos": pos,
            "power_w": lamp_power_w(diffuse, pos[2]),
            "colour": colour,
        }
        if ltype == int(T.mjLIGHT_SPOT) and cutoff < 90.0:
            out.append({"type": "spot", "dir": direction, "spot_deg": 2.0 * cutoff, **light})
        else:
            out.append({"type": "point", **light})
    return out


def lamp_power_w(diffuse: float, height: float) -> float:
    """The power (W) of a point or spot light of *diffuse* at *height* m above the world's origin:
    what gives the face under it :data:`SUN_PER_DIFFUSE` W/m² per unit of *diffuse*."""
    h = max(float(height), MIN_LAMP_HEIGHT)
    return SUN_PER_DIFFUSE * float(diffuse) * 4.0 * math.pi * h * h


def default_lights(bounds) -> list[dict]:
    """Rule 3: the area light over the static footprint."""
    lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    size = np.maximum(hi[:2] - lo[:2], 0.5)
    centre = (lo[:2] + hi[:2]) / 2
    z = (
        float(hi[2] - DEFAULT_BELOW_TOP)
        if hi[2] - lo[2] > 2 * DEFAULT_BELOW_TOP
        else float(lo[2] + 3.0)
    )
    light = {
        "type": "area",
        "name": "default",
        "pos": [float(centre[0]), float(centre[1]), z],
        "size": [float(size[0]), float(size[1])],
        "yaw_deg": 0.0,
        "power_w": DEFAULT_W_M2 * float(size[0] * size[1]),
        "colour": [1.0, 1.0, 1.0],
    }
    return [light]


def check_lights(lights: list) -> list[str]:
    """Errors of a world's explicit ``lights`` list."""
    errors = []
    for i, light in enumerate(lights):
        if not isinstance(light, dict):
            errors.append(f"lights[{i}]: a mapping")
            continue
        t = light.get("type")
        if t not in LIGHT_TYPES:
            errors.append(f"lights[{i}].type: one of {LIGHT_TYPES}, not {t!r}")
            continue
        need = {
            "area": ("pos", "size", "power_w"),
            "point": ("pos", "power_w"),
            "spot": ("pos", "dir", "spot_deg", "power_w"),
            "sun": ("dir", "strength"),
        }[t]
        missing = [k for k in need if k not in light]
        if missing:
            errors.append(f"lights[{i}] ({t}): missing {missing}")
        unknown = sorted(k for k in light if k not in _LIGHT_SHAPES and k not in _LIGHT_OTHER_KEYS)
        if unknown:
            known = ", ".join((*_LIGHT_OTHER_KEYS, *_LIGHT_SHAPES))
            errors.append(f"lights[{i}] ({t}): unknown key(s) {unknown}; a light has {known}")
        foreign = sorted(k for k in light if k in _LIGHT_SHAPES and k not in _TYPE_KEYS[t])
        if foreign:
            has = ", ".join((*_LIGHT_OTHER_KEYS, *_TYPE_KEYS[t]))
            article = "an" if t == "area" else "a"
            errors.append(f"lights[{i}] ({t}): {article} {t} light has no {foreign}; it has {has}")
        if t == "area" and "dir" in light and "yaw_deg" in light:
            errors.append(
                f"lights[{i}] (area): yaw_deg turns an area light that faces down, and one given "
                "dir is aimed by it alone: give one of the two"
            )
        for key, shape in _LIGHT_SHAPES.items():
            if key in light and not shape[0](light[key]):
                errors.append(f"lights[{i}].{key}: {shape[1]}, not {light[key]!r}")
    return errors


def _number(v) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and finite(v)


def _numbers(n: int, positive: bool = False, negative: bool = True):
    def ok(v) -> bool:
        return (
            isinstance(v, list | tuple)
            and len(v) == n
            and all(_number(x) and (x > 0 or not positive) and (x >= 0 or negative) for x in v)
        )

    return ok


#: What each key of a light holds, checked when the world loads: Blender reads them a minute later.
_LIGHT_SHAPES = {
    "pos": (_numbers(3), "three numbers, metres"),
    "dir": (
        lambda v: _numbers(3)(v) and any(x != 0 for x in v),
        "three numbers, not all zero",
    ),
    "size": (_numbers(2, positive=True), "two positive numbers, metres (an area light's sides)"),
    # Blender clamps a negative component to 0 and a spot cone below 1 degree to 1: both are refused.
    "colour": (_numbers(3, negative=False), "three numbers of 0 or more, linear RGB"),
    "power_w": (lambda v: _number(v) and v > 0, "a positive number, watts"),
    "strength": (lambda v: _number(v) and v > 0, "a positive number"),
    "spot_deg": (lambda v: _number(v) and 1 <= v <= 180, "a number of degrees from 1 to 180"),
    "yaw_deg": (_number, "a number of degrees (an area light's turn about its axis)"),
}
#: The keys of :data:`_LIGHT_SHAPES` each type of light reads; another type's key is refused.
_TYPE_KEYS = {
    "area": ("pos", "size", "dir", "yaw_deg", "power_w", "colour"),
    "point": ("pos", "power_w", "colour"),
    "spot": ("pos", "dir", "spot_deg", "power_w", "colour"),
    "sun": ("dir", "strength", "colour"),
}
#: The keys a light may have besides what :data:`_LIGHT_SHAPES` checks.
_LIGHT_OTHER_KEYS = ("type", "name")


def resolve(m: mujoco.MjModel, d: mujoco.MjData, lights, sources: list[dict], bounds) -> dict:
    """The bake's light: ``{"rule", "lights", "sky", "ambient", "emitters", "stand_ins"}``.
    ``ambient`` is the world's sky (:func:`roqsim.sky.sky`) and ``sky`` the radiance in W/(m² sr)
    the bake's white sky has for it."""
    light = _by_rule(m, d, lights, sources, bounds)
    light["ambient"] = world_sky(m)
    light["sky"] = SKY_RADIANCE * light["ambient"]
    return light


def _by_rule(m, d, lights, sources, bounds) -> dict:
    fixtures = [s for s in sources if s["from"] == "fixture"]
    declared = model_lights(m, d)
    if isinstance(lights, list):
        return {
            "rule": "explicit",
            "lights": [dict(x) for x in lights],
            "emitters": sources,
            "stand_ins": [x["name"] for x in declared],
        }
    if fixtures:
        return {
            "rule": "fixtures",
            "lights": [],
            "emitters": sources,
            "stand_ins": [x["name"] for x in declared],
        }
    if declared:
        return {
            "rule": "mjcf_lights",
            "lights": declared,
            "emitters": sources,
            "stand_ins": [],
        }
    return {
        "rule": "default",
        "lights": default_lights(bounds),
        "emitters": sources,
        "stand_ins": [],
    }


def rounded(value, digits: int = 4):
    """*value* with every float rounded, so a fingerprint does not see float noise."""
    if isinstance(value, float):
        return round(value, digits) if math.isfinite(value) else value
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v, digits) for v in value]
    return value
