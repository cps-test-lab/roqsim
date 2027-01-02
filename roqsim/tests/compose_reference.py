# Copyright (C) 2026 Frederik Pasch
#
# SPDX-License-Identifier: Apache-2.0

"""The composition of a bake as it was first written, one entity per task and every entity read before
the pool starts: the oracle the tests hold :mod:`roqsim.bake.compose` to, texel for texel. Its emission is quantised as
:mod:`roqsim.bake.compose` quantises it, so entities can share an atlas material."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

from roqsim import presence
from roqsim.bake.analysis import Analysis
from roqsim.bake.compose import (
    COMPOSE_THREADS,
    DRAWN_FOR_TEXT,
    ComposeError,
    _material_tables,
    _mesh_arrays,
    _rig,
    _spec_geom,
    _visual_name,
    affine_uv,
    barycentric,
    detail_upscale,
    quantise_emission,
    rasterize,
    resize,
    sample,
    to_srgb,
)
from roqsim.bake.settings import RIG, rig_light
from roqsim.bake.store import BakeError, EntityMaps, read_entity
from roqsim.sky import welded_to_world


def compose_entity(
    maps: EntityMaps, pos, nrm, uv1, mat, materials, textures, exposure: float
) -> tuple[np.ndarray, float, dict]:
    """The composed texture of one entity (``(C, C, 3)`` uint8, rows bottom first), its material's
    emission and what it cost. *pos*, *nrm*, *uv1*, *mat* are aligned to ``maps.uv``'s triangles.

    What varies slowly is computed at the light map's resolution: the light times the exposure and
    the rig's light for each texel's normal (whose 99.5th percentile sets the material's emission, so
    a surface facing down does not clip). At the composed resolution, finer where the entity is
    textured, each texel takes the two by bilinear interpolation and its own surface colour: its
    material's, times its texture read through the geom's own UVs where it has one."""
    t0 = time.perf_counter()
    S = maps.light.shape[0]
    rgb_table, textured_table = _material_tables(materials)
    # -- at the light map's resolution: the light and the rig's light for the normal.
    ids = rasterize(maps.uv, S)
    yy, xx = np.nonzero(ids >= 0)
    tri = ids[yy, xx]
    p = np.stack([(xx + 0.5) / S, (yy + 0.5) / S], 1)
    w = barycentric(maps.uv[tri].astype(np.float64), p).astype(np.float32)
    n = (nrm[tri].astype(np.float32) * w[..., None]).sum(1)
    n = np.where(maps.flip[tri][:, None], -n, n)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    lit = rig_light(n)
    emission = quantise_emission(float(1.0 - np.percentile(lit, 99.5)) if len(lit) else 0.0)
    rig_map = np.ones((S, S), np.float32)
    rig_map[yy, xx] = rig_light(n, emission)
    q = (exposure * maps.light).astype(np.float32)
    # -- at the composed resolution.
    k = detail_upscale(pos, uv1, mat, materials, textures, S)
    C = S * k
    if k == 1:
        idc = ids
        q_c, rig_c = q, rig_map
    else:
        idc = rasterize(maps.uv, C, pad=0)
        empty = idc < 0
        # The space between islands takes the padded ids of the light map's resolution.
        coarse = np.repeat(np.repeat(ids, k, 0), k, 1)
        idc[empty] = coarse[empty]
        del coarse
        q_c, rig_c = resize(q, C), resize(rig_map, C)
    covered = idc >= 0
    albedo = np.zeros((C, C, 3), np.float32)
    tri_c = np.where(covered, idc, 0)
    mats = mat[tri_c]
    albedo[covered] = rgb_table[mats[covered]]
    tex_sel = covered & textured_table[mats]
    if tex_sel.any():
        flat_idx = np.flatnonzero(tex_sel)
        ty, tx = np.divmod(flat_idx, C)
        tt = idc.ravel()[flat_idx]
        # Each triangle's albedo UVs are an affine function of its lightmap UVs.
        M = affine_uv(maps.uv.astype(np.float64), uv1.astype(np.float64)).astype(np.float32)
        Mt = M[tt]
        u2x = (tx.astype(np.float32) + 0.5) / C
        u2y = (ty.astype(np.float32) + 0.5) / C
        uv = np.stack(
            [
                Mt[:, 0, 0] * u2x + Mt[:, 0, 1] * u2y + Mt[:, 0, 2],
                Mt[:, 1, 0] * u2x + Mt[:, 1, 1] * u2y + Mt[:, 1, 2],
            ],
            1,
        )
        del Mt, u2x, u2y, ty, tx
        tm = mat[tt]
        values = np.empty((len(flat_idx), 3), np.float32)
        for mi in np.unique(tm):
            sel = tm == mi
            values[sel] = sample(textures[materials[int(mi)]["texture"]], uv[sel])
        flat_albedo = albedo.reshape(-1, 3)
        flat_albedo[flat_idx] *= values
    albedo *= q_c if q_c.ndim == 3 else q_c[..., None]
    display = to_srgb(albedo)
    del albedo
    display /= np.maximum(rig_c, 1e-3)[..., None]
    clipped = float((display.max(-1)[covered] > 1.0).mean()) if covered.any() else 0.0
    np.clip(display, 0.0, 1.0, out=display)
    display *= 255.0
    display += 0.5
    out = display.astype(np.uint8)
    out[~covered] = 0
    return (
        out,
        emission,
        {
            "size": C,
            "upscale": k,
            "clipped_share": round(clipped, 4),
            "seconds": round(time.perf_counter() - t0, 3),
        },
    )


def compose(
    spec: mujoco.MjSpec,
    analysis: Analysis,
    d: mujoco.MjData,
    root: Path,
    meta: dict,
    *,
    moving_shadows: bool = True,
    prefix: str = "baked",
) -> dict:
    """Draw the bake at *root* (its ``bake.json`` *meta*) into *spec*. *analysis* is the world as it
    loads (:func:`roqsim.bake.analysis.analyse_spec`), *d* its data at the pose analysed. Returns what
    was composed and what it cost."""
    t0 = time.perf_counter()
    export = analysis.export
    by_key = {g.key: g for g in export.geoms}
    position = {g.key: i for i, g in enumerate(export.geoms)}
    stored = meta["geoms"]
    exposure = float(meta["exposure"])
    stats = {"entities": {}, "geoms": 0, "missing": []}
    drawn_for: dict[str, list] = {}
    replaced: dict[str, mujoco.MjsGeom] = {}
    # What each entity draws, matched to the world as it loads.
    jobs = []
    for ename, entry in meta["entities"].items():
        try:
            maps = read_entity(root, ename, entry)
        except (BakeError, OSError) as err:
            raise ComposeError(f"{ename}'s maps cannot be read: {err}") from None
        cur = export.entities.get(ename)
        n = len(maps.uv)
        idx = np.full(n, -1, np.int64)
        present_geoms = []
        for gi in np.unique(maps.geom):
            key = stored[int(gi)]["key"]
            rec = by_key.get(key)
            mine = np.nonzero(maps.geom == gi)[0]
            if rec is None or cur is None or rec.kind != "baked":
                stats["missing"].append(key)
                continue
            cur_tris = np.nonzero(cur.geom == position[key])[0]
            if len(cur_tris) != len(mine):
                raise ComposeError(
                    f"{key}: the bake has {len(mine)} triangles in {ename}, the world "
                    f"{len(cur_tris)}; the world changed since the bake"
                )
            idx[mine] = cur_tris
            present_geoms.append((int(gi), rec, mine))
        if not present_geoms:
            continue
        keep = idx >= 0
        sub = EntityMaps(
            maps.light, maps.indirect, maps.ao, maps.uv[keep], maps.geom[keep], maps.flip[keep]
        )
        jobs.append((ename, cur, sub, idx[keep], keep, present_geoms))
    # Every geom it changes, found before the spec is changed: a bake that does not fit fails here,
    # with the world as it was, never half composed.
    # Every name it adds, checked before the spec is changed: a world that already has one would
    # fail to compile.
    taken = {
        "geom": {g.name for g in spec.geoms if g.name},
        "mesh": {m.name for m in spec.meshes if m.name},
        "texture": {t.name for t in spec.textures if t.name},
        "material": {m.name for m in spec.materials if m.name},
        # The lights the rig keeps: those on what moves.
        "light": {
            light.name
            for light in spec.lights
            if light.name and not welded_to_world(light.parent, spec)
        },
    }
    adds = []
    for ename, *_, present_geoms in jobs:
        adds += [("texture", f"{prefix}_{ename}"), ("material", f"{prefix}_{ename}")]
        for _gi, rec, _mine in present_geoms:
            gname = _visual_name(rec, ename)
            adds += [("geom", gname), ("mesh", f"{prefix}_{gname}")]
    adds += [
        ("material", f"{prefix}_emitter_{i}")
        for i in range(len(meta.get("light", {}).get("emitters", [])))
    ]
    adds += [("light", f"{prefix}_key")] + [
        ("light", f"{prefix}_fill{i}") for i in range(len(RIG["fills"]))
    ]
    for kind, name in adds:
        if name in taken[kind]:
            raise ComposeError(
                f"the {kind} name {name!r} the bake adds is taken in the world: rename that {kind}"
            )
        taken[kind].add(name)
    for *_, present_geoms in jobs:
        for _gi, rec, _mine in present_geoms:
            if rec.key not in replaced:
                replaced[rec.key] = _spec_geom(spec, rec)
    emitters = []
    for i, src in enumerate(meta.get("light", {}).get("emitters", [])):
        rec = by_key.get(src["geom"])
        if rec is not None and rec.kind == "emitter":
            emitters.append((i, src, rec, _spec_geom(spec, rec)))

    # Composed side by side: the work is numpy's, which runs outside the interpreter's lock.
    def one(job):
        ename, cur, sub, ci, _, _ = job
        return compose_entity(
            sub,
            cur.pos[ci],
            cur.nrm[ci],
            cur.uv1[ci],
            cur.mat[ci],
            export.materials,
            export.textures,
            exposure,
        )

    order = sorted(range(len(jobs)), key=lambda i: -jobs[i][2].light.shape[0])
    with ThreadPoolExecutor(max_workers=max(1, min(COMPOSE_THREADS, os.cpu_count() or 1))) as pool:
        results = dict(zip(order, pool.map(one, [jobs[i] for i in order]), strict=True))
    for i, (ename, cur, sub, ci, keep, present_geoms) in enumerate(jobs):
        tex, emission, info = results[i]
        C = tex.shape[0]
        tname = f"{prefix}_{ename}"
        spec.add_texture(
            name=tname,
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            width=C,
            height=C,
            nchannel=3,
            colorspace=mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR,
        ).data = tex.tobytes()
        material = spec.add_material(
            name=tname,
            rgba=[1, 1, 1, 1],
            emission=emission,
            specular=0.0,
            shininess=0.0,
            reflectance=0.0,
        )
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tname
        stats["entities"][ename] = {**info, "emission": round(emission, 4)}
        # Per geom: its visual mesh in its body's frame.
        new_index = {int(j): i for i, j in enumerate(np.nonzero(keep)[0])}
        for _gi, rec, mine in present_geoms:
            rows = np.array([new_index[int(j)] for j in mine])
            body_id = int(analysis.model.geom_bodyid[rec.id])
            R, p = d.xmat[body_id].reshape(3, 3), d.xpos[body_id]
            pos = (cur.pos[ci[rows]] - p) @ R
            nrm = cur.nrm[ci[rows]] @ R
            pos, nrm, uv = _mesh_arrays(pos, nrm, sub.uv[rows].astype(np.float64), sub.flip[rows])
            gname = _visual_name(rec, ename)
            mesh = spec.add_mesh(name=f"{prefix}_{gname}")
            mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
            k = len(pos) * 3
            mesh.uservert = pos.reshape(-1).tolist()
            mesh.usernormal = nrm.reshape(-1).tolist()
            mesh.usertexcoord = uv.reshape(-1).tolist()
            mesh.userface = list(range(k))
            mesh.userfacenormal = list(range(k))
            mesh.userfacetexcoord = list(range(k))
            body = spec.worldbody if rec.body == "world" else spec.body(rec.body)
            visual = body.add_geom(
                name=gname,
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=mesh.name,
                material=tname,
                contype=0,
                conaffinity=0,
                group=presence.WINDOW_GEOM_GROUP,
                density=0.0,
                pos=[0, 0, 0],
                quat=[1, 0, 0, 0],
            )
            visual.castshadow = False
            drawn_for[gname] = [rec.body, rec.index_in_body]
            stats["geoms"] += 1
    for g in replaced.values():
        g.group = 3  # still collides, still met by every ray; drawn as its bake
    # The light sources glow, in their own colour or the one the world named.
    for i, src, rec, g in emitters:
        rgba = src.get("display_rgba") or export.materials[rec.material]["rgba"]
        m = spec.add_material(
            name=f"{prefix}_emitter_{i}",
            rgba=list(rgba),
            emission=1.0,
            specular=0.0,
            shininess=0.0,
            reflectance=0.0,
        )
        g.material = m.name
        g.castshadow = False
    _rig(spec, moving_shadows, prefix)
    for text in list(spec.texts):
        if text.name == DRAWN_FOR_TEXT:
            spec.delete(text)
    spec.add_text(name=DRAWN_FOR_TEXT, data=json.dumps(drawn_for, sort_keys=True))
    stats["seconds"] = round(time.perf_counter() - t0, 3)
    stats["textures_bytes_gpu"] = int(
        sum(v["size"] ** 2 * 3 * 4 / 3 for v in stats["entities"].values())
    )
    return stats
