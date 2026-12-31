"""Scene plugin: open a world's roof by deleting its ceiling geometry at build time.

A generic, world-agnostic ``with_ceiling`` switch. When disabled it removes every geom whose geometry
lies **entirely above** a height cut (``above_z``) -- the roof, ceiling fans, hung fixtures and
clerestory windows -- while walls, pillars and floor-standing clutter (which span *down* into the
room) stay.

Deletion, and not hiding, because hiding cannot separate the two things that have to come apart.
Contact ignores appearance entirely. And ``mj_ray``/``mj_multiRay`` skip a geom exactly when its
*resolved* alpha is 0 -- independently of any ``geomgroup`` mask -- so making a roof transparent to
open the view also removes it from every lidar, which is not "opening the world" but deleting the roof
by a slower route. Deleting it outright is the honest version, and it leaves every other geom's physics
and sensing untouched.

Height is the whole definition -- no per-object name list -- so the same plugin opens any baked scene.

Its two keys are declared in :attr:`CeilingPlugin.CONFIG_SCHEMA`, which is what ``roqsim plugins
describe ceiling`` and the plugin catalog publish. ``keep`` defaults to true, a no-op, so adding this
plugin never deletes geometry by surprise. Set ``keep: false`` in the world YAML (or via ``--set`` / an ``extends`` override / a campaign
factor) to open the roof.

The key is ``keep`` rather than ``enabled`` because this plugin is SUBTRACTIVE: it does its work by
removing geometry, so it is the entry running that opens the roof. ``enabled:`` is the reserved
sibling meaning "run this component at all", so ``ceiling: {enabled: false}`` leaves the ceiling
standing -- the opposite of what someone writing it wants. It is refused by name rather than obeyed.

Removal happens in ``build`` (pre-compile) and is shared. A plugin listed before this one is told the
cut while it builds (:meth:`removes_above`, ``ctx.cut_above``) and may leave out what lies above it
before it attaches its geometry (:func:`roqsim.cut.trim_above_cut`), each delete a pass over its own
small spec; this plugin then removes the rest, one ``spec.delete`` per geom and per mesh nothing else
uses, each a pass over the whole world. The materials and textures the removed geoms used stay in the
model. A plugin listed after this one keeps its geometry: build order is list order.
"""

from __future__ import annotations

import logging

import mujoco
import numpy as np

from ..context import SimContext
from ..cut import geoms_above
from ..plugin import Plugin
from ..schema import Field

_log = logging.getLogger(__name__)


class CeilingPlugin(Plugin):
    parallel_safe = True  # build-only; no per-step work

    #: Two keys, both with defaults, and nothing else -- so any other key is refused: a misspelt
    #: `above_Z` would otherwise leave the ceiling standing and look like the plugin not working.
    CONFIG_SCHEMA = {
        # Default true: a bare `- ceiling: {}` keeps the ceiling, so dropping this plugin into a
        # world never deletes geometry unless the world explicitly asks (keep: false).
        "keep": Field(bool, default=True, doc="false removes the ceiling; true is a no-op"),
        "above_z": Field(
            float,
            default=2.5,
            unit="m",
            doc="a geom is 'ceiling' iff its whole world-space AABB is above this height",
        ),
    }

    def validate_config(self, config: dict) -> list[str]:
        errors: list[str] = []
        if "enabled" in config:
            errors.append(
                "'enabled' is the reserved sibling meaning 'run this component at all', and this "
                "plugin works by REMOVING geometry -- so `enabled: false` leaves the ceiling "
                "standing, the opposite of what you are asking for. Use `keep:` instead."
            )
        above_z = self.settings_for(config).above_z
        if isinstance(above_z, float) and not np.isfinite(above_z):
            # The schema has no "finite" rule and should not grow one for a single caller: an
            # infinite cut is legal as a float and means "remove nothing", which is not what anyone
            # writing it meant.
            errors.append("'above_z' must be finite")
        return errors

    def removes_above(self) -> float | None:
        """The cut, while the ceiling is to come off: the plugins listed before this one are told it
        as they build, and leave out what this one would delete (:func:`roqsim.cut.trim_above_cut`)."""
        return None if self.settings.keep else float(self.settings.above_z)

    def build(self, spec: mujoco.MjSpec, ctx: SimContext) -> None:
        above_z = self.settings.above_z
        if self.settings.keep:
            return  # keep the ceiling: no-op

        # Measure world-space geom heights on a throwaway compile of a copy (the only reliable source
        # of mesh bounds before the real compile). A copy, as every plugin that measures mid-build
        # compiles one: compiling the spec itself freezes its name lookup, so `spec.body` and
        # `spec.site` would miss what later plugins add. Its identical meshes and textures are
        # merged first: this runs before the engine merges the world's, and a copy per attached prop
        # would be parsed, decoded and held here, which is most of a furnished world's peak memory.
        # Which of two identical meshes a geom points to does not change its bounds.
        measure = spec.copy()
        measure.dedup_assets()
        model = measure.compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        ceiling_names: set[str] = set()
        for g in geoms_above(model, data, above_z):
            nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)
            if nm:  # unnamed geoms can't be addressed on the spec; scene geoms are all named
                ceiling_names.add(nm)

        if not ceiling_names:
            _log.info("ceiling: nothing above z=%.2f m is left to remove", above_z)
            return

        # Delete the ceiling geoms, remembering their meshes so we can drop the ones nothing else uses.
        orphan_meshes: set[str] = set()
        for geom in list(spec.geoms):
            if geom.name in ceiling_names:
                if geom.meshname:
                    orphan_meshes.add(geom.meshname)
                spec.delete(geom)
        still_used = {geom.meshname for geom in spec.geoms if geom.meshname}
        meshes_removed = 0
        for mesh in list(spec.meshes):
            if mesh.name in orphan_meshes and mesh.name not in still_used:
                spec.delete(mesh)
                meshes_removed += 1

        _log.info(
            "ceiling: removed %d geoms above z=%.2f m (+%d meshes); world is open",
            len(ceiling_names),
            above_z,
            meshes_removed,
        )
