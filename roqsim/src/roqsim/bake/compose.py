# Copyright (C) 2026 Frederik Pasch
#
# SPDX-License-Identifier: Apache-2.0

"""MuJoCo's classic renderer's part of a bake: what it draws, read from the bake where it holds it, else
composed in memory when the world loads.

The classic renderer applies one texture per material, and lights it again. So per baked entity the
light map (:mod:`.store`) is multiplied by the model's own surface colour (its material's colour times
its texture, read through the geom's own UVs) and divided by the run-time rig's light for each texel's
normal (:func:`roqsim.bake.settings.rig_light`): MuJoCo multiplies it back and draws the bake. Where an
entity's texture carries more detail than its light map, the composed texture is finer (up to
:data:`MAX_UPSCALE` and :data:`MAX_TEXTURE`), the light resampled to it.

A bake may hold each entity's composed texture (:mod:`.store`, written by ``roqsim bake`` where the
world sets ``store_composed``, :func:`compose_bake`); a load reads it
instead of composing it wherever it was composed by this :data:`COMPOSE_VERSION`, for this rig, from
what the world still is (:func:`from_store`), and composes the rest.

The composed textures are packed as tiles onto a few atlas pages (:func:`pack`), and the entities of
one page whose emission (quantised to :data:`EMISSION_STEP`) is the same share one material. MuJoCo's
classic renderer holds at most 998 materials and 1000 textures
(:data:`roqsim.rendering.MAX_MATERIALS`), so what a bake adds grows with the area it covers, not with
the number of entities.

What the spec gets, per baked geom:

* a visual mesh of the same surface carrying its tile's UVs on the atlas page, in geom group
  :data:`roqsim.presence.WINDOW_GEOM_GROUP` (drawn, passed by every ray, colliding with nothing);
* for a geom of a thing something can collide with, or of one that moves, that mesh is a geom of its
  own, named ``<geom>__baked`` and recorded as drawing it (:data:`DRAWN_FOR_TEXT`,
  :func:`baked_sources`), so what labels a geom by its name labels its drawn surface too;
* the visual meshes of the things that collide with nothing and are welded to the world (a ceiling,
  its lights, floor markings; :func:`_mergeable`) are merged, one geom per material on the body
  the thing's tree hangs from (``<prefix>_merged_<root body>_<page>_<step>``, recorded as drawing
  its geoms, :func:`merged_sources`), hidden with the thing: the renderer draws them in one call
  each;
* the geom itself moved to group 3: it still collides and every ray still meets it, and it is no
  longer drawn by default, so sensing and contacts are those of the unbaked world;
* the light sources glow (their material's emission 1); the world's lights are replaced by the rig;
* every baked geom and light source casts no shadow (``castshadow`` off): its shadows are in the
  bake already, and the rig's key throws only what moves.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .. import double_sided, presence
from ..sky import keep_sky
from . import compose_cache
from .analysis import Analysis
from .settings import MAX_TEXTURE, RIG, fill_direction, rig_light
from .store import (
    BakeError,
    EntityMaps,
    Layout,
    composed_digest,
    composed_file,
    encode_composed,
    linear_to_srgb,
    read_composed,
    read_layout,
    read_light,
    resize,
    srgb_to_linear,
)

log = logging.getLogger(__name__)

#: The version of what :func:`compose_entity` makes of its inputs, kept with a bake's composed
#: textures (:mod:`.store`). Raised by every change that changes a composed texel: a bake composed by
#: another version is composed again at load, not read. A test holds the composition of a fixed
#: entity to this version's.
COMPOSE_VERSION = 1
#: Entities composed at once, and bands of a large entity's texture composed at once.
COMPOSE_THREADS = 8
#: Texels in a band: an entity's texture larger than this is composed in bands of rows, side by side.
BAND_TEXELS = 1 << 20
#: The most a composed texture is finer than its light map (it is at most
#: :data:`~roqsim.bake.settings.MAX_TEXTURE`).
MAX_UPSCALE = 8
#: Texture detail beyond this (texels per metre) is not carried into a composed texture.
MAX_DETAIL_PER_M = 512.0
#: How far (texels) a composed texture's islands are extended into the space between them, so filtering
#: and mip levels read the island's own colour.
PAD_TEXELS = 8
#: The largest side of an atlas page (texels): as large as the largest composed texture, and within
#: the texture size every OpenGL 4 device draws.
ATLAS_PAGE = MAX_TEXTURE
#: Texels left empty between two tiles of a page, so filtering and mip levels read a tile's own texels.
ATLAS_GUTTER = PAD_TEXELS
#: An entity's emission is a multiple of this (rounded up): the entities of a page with the same one
#: share a material.
EMISSION_STEP = 1.0 / 32


class ComposeError(Exception):
    """A bake that does not fit the world it is drawn into."""


#: The model text element naming, for each visual mesh a bake is drawn by, the geom it draws (as
#: ``{visual name: [body name, index among the body's geoms]}``, JSON): what labels a geom by its name
#: (a segmentation camera's ``geoms:`` class) reads to label its drawn surface the same way.
DRAWN_FOR_TEXT = "roqsim:baked_drawn_for"


#: The geoms each merged mesh draws, ``{merged geom name: [[body, index in body], ...]}``.
MERGED_FROM_TEXT = "roqsim:baked_merged_from"


def _geom_at(model: mujoco.MjModel, text: str, body: str, index: int) -> int:
    bid = 0 if body == "world" else mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
    if bid < 0 or index >= int(model.body_geomnum[bid]):
        raise ValueError(f"{text}: names {body!r}'s geom {index}, not in the model")
    return int(model.body_geomadr[bid]) + int(index)


def _text(model: mujoco.MjModel, name: str):
    tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, name)
    if tid < 0:
        return None
    adr, size = int(model.text_adr[tid]), int(model.text_size[tid])
    return json.loads(bytes(model.text_data[adr : adr + size]).split(b"\0", 1)[0].decode())


def merged_sources(model: mujoco.MjModel) -> dict[int, list[int]]:
    """The geoms each merged mesh of a baked world draws, ``{merged geom id: [source geom ids]}``;
    empty for a world drawn unbaked or with nothing merged."""
    out = {}
    for mesh, sources in (_text(model, MERGED_FROM_TEXT) or {}).items():
        mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, mesh)
        if mid < 0:
            raise ValueError(f"{MERGED_FROM_TEXT}: no merged geom {mesh!r} in the model")
        out[mid] = [_geom_at(model, MERGED_FROM_TEXT, body, index) for body, index in sources]
    return out


def baked_sources(model: mujoco.MjModel) -> dict[int, int]:
    """The geom each visual mesh of a baked world draws, ``{visual geom id: source geom id}``; empty
    for a world drawn unbaked."""
    out = {}
    for visual, (body, index) in (_text(model, DRAWN_FOR_TEXT) or {}).items():
        vid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, visual)
        if vid < 0:
            raise ValueError(f"{DRAWN_FOR_TEXT}: no visual geom {visual!r} in the model")
        out[vid] = _geom_at(model, DRAWN_FOR_TEXT, body, index)
    return out


def _visual_name(rec, ename: str) -> str:
    """The name of the visual mesh geom that draws *rec*'s part in entity *ename*."""
    base = rec.name or f"{rec.body}_{rec.index_in_body}"
    return f"{base}__baked" if len(rec.entities) <= 1 else f"{base}__baked_{ename}"


def _spec_geom(spec: mujoco.MjSpec, rec) -> mujoco.MjsGeom:
    if rec.name:
        g = spec.geom(rec.name)
        if g is None:
            raise ComposeError(f"no geom {rec.name!r} in the world")
        return g
    body = spec.worldbody if rec.body == "world" else spec.body(rec.body)
    if body is None:
        raise ComposeError(f"no body {rec.body!r} in the world")
    geoms = list(body.geoms)
    if rec.index_in_body >= len(geoms):
        raise ComposeError(
            f"body {rec.body!r} has {len(geoms)} geoms, the bake names its {rec.index_in_body + 1}th"
        )
    return geoms[rec.index_in_body]


def rasterize(uv: np.ndarray, size: int, pad: int = PAD_TEXELS) -> np.ndarray:
    """Per texel of a ``size x size`` map (rows bottom first), the triangle covering it, -1 where none;
    then extended *pad* texels into the space between islands."""
    img = Image.new("I", (size, size), -1)
    draw = ImageDraw.Draw(img)
    pts = (uv * size).astype(np.float64)
    for i, t in enumerate(pts):
        draw.polygon([(t[0, 0], t[0, 1]), (t[1, 0], t[1, 1]), (t[2, 0], t[2, 1])], fill=i)
    ids = np.asarray(img, np.int32).copy()  # image row y is v = y / size: bottom first
    for _ in range(pad):
        empty = ids < 0
        if not empty.any():
            break
        for shifted in (
            np.roll(ids, 1, 0),
            np.roll(ids, -1, 0),
            np.roll(ids, 1, 1),
            np.roll(ids, -1, 1),
        ):
            take = empty & (shifted >= 0)
            ids[take] = shifted[take]
            empty &= ~take
    return ids


def barycentric(uv_tri: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Barycentric weights of points *p* ``(k, 2)`` in triangles ``(k, 3, 2)``, clamped into them."""
    a, b, c = uv_tri[:, 0], uv_tri[:, 1], uv_tri[:, 2]
    v0, v1, v2 = b - a, c - a, p - a
    d00 = (v0 * v0).sum(1)
    d01 = (v0 * v1).sum(1)
    d11 = (v1 * v1).sum(1)
    d20 = (v2 * v0).sum(1)
    d21 = (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    ok = np.abs(den) > 1e-20
    den = np.where(ok, den, 1.0)
    w1 = np.where(ok, (d11 * d20 - d01 * d21) / den, 1 / 3)
    w2 = np.where(ok, (d00 * d21 - d01 * d20) / den, 1 / 3)
    w = np.clip(np.stack([1 - w1 - w2, w1, w2], 1), 0, None)
    return w / np.maximum(w.sum(1, keepdims=True), 1e-12)


#: sRGB-encoded byte to linear, and linear (on a fine grid over [0, 1]) to an sRGB-encoded byte, built on first
#: use. One global holds both and is assigned once both are built: compose_entity runs in a thread pool, and a
#: thread arriving while they are built must find either none or both.
_TO_SRGB_STEPS = 16384
_LUTS = None


def _luts():
    global _LUTS
    luts = _LUTS
    if luts is None:
        to_linear = srgb_to_linear(np.arange(256, dtype=np.float32) / 255.0).astype(np.float32)
        x = np.arange(_TO_SRGB_STEPS + 1, dtype=np.float32) / _TO_SRGB_STEPS
        luts = (to_linear, linear_to_srgb(x).astype(np.float32))
        _LUTS = luts
    return luts


def to_srgb(x: np.ndarray) -> np.ndarray:
    """Linear values in [0, 1] (clipped) to sRGB-encoded ones, through a table."""
    lut = _luts()[1]
    i = np.clip(x, 0.0, 1.0)
    i *= _TO_SRGB_STEPS
    return lut[(i + 0.5).astype(np.int32)]


#: Encoded byte values (bilinearly blended, so fractional) to linear, on a grid of this many steps.
_BYTE_STEPS = 4096
_BYTE_TO_LINEAR = None


def sample(tex: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """*tex* ``(h, w, 3)`` uint8, sRGB-encoded (MuJoCo's rows: row 0 is v = 0), at *uv*: bilinear in
    the encoded values, as the renderer filters it, repeating; returned linear, float32."""
    global _BYTE_TO_LINEAR
    if _BYTE_TO_LINEAR is None:
        _BYTE_TO_LINEAR = srgb_to_linear(np.arange(_BYTE_STEPS + 1, dtype=np.float32) / _BYTE_STEPS)
    h, w = tex.shape[:2]
    flat = tex.reshape(-1, 3)
    x = uv[:, 0] * np.float32(w) - np.float32(0.5)
    y = uv[:, 1] * np.float32(h) - np.float32(0.5)
    x0f, y0f = np.floor(x), np.floor(y)
    fx, fy = (x - x0f)[:, None], (y - y0f)[:, None]
    x0 = np.mod(x0f.astype(np.int32), w)
    y0 = np.mod(y0f.astype(np.int32), h)
    x1 = x0 + 1
    x1[x1 == w] = 0
    y1 = y0 + 1
    y1[y1 == h] = 0
    r0, r1 = y0 * w, y1 * w
    top = np.take(flat, r0 + x0, axis=0) * (1 - fx) + np.take(flat, r0 + x1, axis=0) * fx
    bottom = np.take(flat, r1 + x0, axis=0) * (1 - fx) + np.take(flat, r1 + x1, axis=0) * fx
    v = top * (1 - fy) + bottom * fy
    v *= _BYTE_STEPS / 255.0
    v += 0.5
    return _BYTE_TO_LINEAR[v.astype(np.int32)]


def affine_uv(uv2: np.ndarray, uv1: np.ndarray) -> np.ndarray:
    """Per triangle, the affine map from its lightmap UVs to its albedo UVs: ``(n, 2, 3)``, so that
    ``uv1 = M[:, :, :2] @ uv2 + M[:, :, 2]``. A degenerate triangle maps everything to its first
    corner."""
    a, b, c = uv2[:, 0], uv2[:, 1], uv2[:, 2]
    e = np.stack([b - a, c - a], 2)  # (n, 2, 2): columns are the edges
    det = e[:, 0, 0] * e[:, 1, 1] - e[:, 0, 1] * e[:, 1, 0]
    ok = np.abs(det) > 1e-14
    inv = np.zeros_like(e)
    inv[ok, 0, 0] = e[ok, 1, 1] / det[ok]
    inv[ok, 0, 1] = -e[ok, 0, 1] / det[ok]
    inv[ok, 1, 0] = -e[ok, 1, 0] / det[ok]
    inv[ok, 1, 1] = e[ok, 0, 0] / det[ok]
    f = np.stack([uv1[:, 1] - uv1[:, 0], uv1[:, 2] - uv1[:, 0]], 2)  # (n, 2, 2)
    lin = f @ inv
    off = uv1[:, 0] - np.einsum("nij,nj->ni", lin, a)
    return np.concatenate([lin, off[..., None]], 2)


def detail_upscale(pos, uv1, mat, materials, textures, light_size: int) -> int:
    """How much finer than its light map an entity's composed texture is drawn: enough for its
    textures' own detail (at most :data:`MAX_DETAIL_PER_M`), 1 for an untextured one."""
    textured = np.array([materials[int(k)]["texture"] >= 0 for k in mat])
    if not textured.any():
        return 1
    tri, uvt = pos[textured], uv1[textured]
    world = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    e1, e2 = uvt[:, 1] - uvt[:, 0], uvt[:, 2] - uvt[:, 0]
    uv_area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    texels = np.array(
        [
            textures[materials[int(k)]["texture"]].shape[0]
            * textures[materials[int(k)]["texture"]].shape[1]
            for k in mat[textured]
        ],
        float,
    )
    ok = world > 1e-9
    if not ok.any():
        return 1
    density = np.sqrt(uv_area[ok] * texels[ok] / world[ok])
    order = np.argsort(density)
    cum = np.cumsum(world[ok][order])
    detail = float(min(density[order][np.searchsorted(cum, cum[-1] / 2)], MAX_DETAIL_PER_M))
    all_area = float(
        0.5 * np.linalg.norm(np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0]), axis=1).sum()
    )
    light_density = light_size / max(np.sqrt(all_area * 1.4), 1e-6)
    k = int(np.ceil(detail / max(light_density, 1e-6)))
    k = max(1, min(MAX_UPSCALE, k, MAX_TEXTURE // max(light_size, 1)))
    return k


def _material_tables(materials):
    rgb = np.array(
        [srgb_to_linear(np.asarray(m["rgba"][:3], np.float32)) for m in materials], np.float32
    )
    textured = np.array([m["texture"] >= 0 for m in materials])
    return rgb, textured


def quantise_emission(emission: float) -> float:
    """*emission* rounded up to a multiple of :data:`EMISSION_STEP`, at most 1."""
    steps = math.ceil(max(0.0, emission) / EMISSION_STEP - 1e-9)
    return min(1.0, steps * EMISSION_STEP)


def pack(sizes: dict[str, int], page: int = ATLAS_PAGE, gutter: int = ATLAS_GUTTER):
    """Square tiles of the given sides onto pages at most *page* wide and high, in shelves, the
    largest first (ties by name, so a packing is a function of its tiles).

    Returns ``(places, pages)``: ``{name: (page index, x, y)}`` and each page's ``(width, height)``,
    cut to the tiles it holds. A tile larger than *page* is refused."""
    order = sorted(sizes, key=lambda n: (-sizes[n], n))
    pages: list[dict] = []  # {"shelves": [[y, height, next x]], "top": next y}
    places = {}
    for name in order:
        s = int(sizes[name])
        if s > page:
            raise ComposeError(f"{name}'s composed texture ({s} texels) exceeds a page ({page})")
        placed = None
        for pi, pg in enumerate(pages):
            for shelf in pg["shelves"]:
                if s <= shelf[1] and shelf[2] + s <= page:
                    placed = (pi, shelf[2], shelf[0])
                    shelf[2] += s + gutter
                    break
            if placed is None and pg["top"] + s <= page:
                pg["shelves"].append([pg["top"], s, s + gutter])
                placed = (pi, 0, pg["top"])
                pg["top"] += s + gutter
            if placed is not None:
                break
        if placed is None:
            pages.append({"shelves": [[0, s, s + gutter]], "top": s + gutter})
            placed = (len(pages) - 1, 0, 0)
        places[name] = placed
    dims = [[0, 0] for _ in pages]
    for name, (pi, x, y) in places.items():
        s = int(sizes[name])
        dims[pi][0] = max(dims[pi][0], x + s)
        dims[pi][1] = max(dims[pi][1], y + s)
    return places, [tuple(d) for d in dims]


def _bands(rows: int, width: int) -> list[tuple[int, int]]:
    """The bands of rows a ``rows x width`` image is composed in: about :data:`BAND_TEXELS` each."""
    step = max(1, BAND_TEXELS // max(width, 1))
    return [(r, min(r + step, rows)) for r in range(0, rows, step)]


def compose_entity(
    maps: EntityMaps, pos, nrm, uv1, mat, materials, textures, exposure: float, map_bands=map
) -> tuple[np.ndarray, float, dict]:
    """The composed texture of one entity (``(C, C, 3)`` uint8, rows bottom first), its material's
    emission and what it cost. *pos*, *nrm*, *uv1*, *mat* are aligned to ``maps.uv``'s triangles.

    What varies slowly is computed at the light map's resolution: the light times the exposure and
    the rig's light for each texel's normal (whose 99.5th percentile sets the material's emission, so
    a surface facing down does not clip). At the composed resolution, finer where the entity is
    textured, each texel takes the two by bilinear interpolation and its own surface colour: its
    material's, times its texture read through the geom's own UVs where it has one.

    Every texel is computed on its own, so the image is composed in bands of rows (:func:`_bands`),
    each a call of *map_bands* (``map`` by default; an executor's ``map`` composes them side by side).
    The bands change nothing in the result."""
    t0 = time.perf_counter()
    S = maps.light.shape[0]
    rgb_table, textured_table = _material_tables(materials)
    # -- at the light map's resolution: each texel's normal and the rig's light for it.
    ids = rasterize(maps.uv, S)

    def normals(band):
        r0, r1 = band
        yy, xx = np.nonzero(ids[r0:r1] >= 0)
        yy += r0
        tri = ids[yy, xx]
        p = np.stack([(xx + 0.5) / S, (yy + 0.5) / S], 1)
        w = barycentric(maps.uv[tri].astype(np.float64), p).astype(np.float32)
        n = (nrm[tri].astype(np.float32) * w[..., None]).sum(1)
        n = np.where(maps.flip[tri][:, None], -n, n)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        return yy, xx, n, rig_light(n)

    parts = list(map_bands(normals, _bands(S, S)))
    lit = np.concatenate([part[3] for part in parts])
    emission = quantise_emission(float(1.0 - np.percentile(lit, 99.5)) if len(lit) else 0.0)
    del lit
    rig_map = np.ones((S, S), np.float32)

    def rig(part):
        yy, xx, n, _ = part
        rig_map[yy, xx] = rig_light(n, emission)

    list(map_bands(rig, parts))
    del parts
    q = (exposure * maps.light).astype(np.float32)
    # -- at the composed resolution.
    k = detail_upscale(pos, uv1, mat, materials, textures, S)
    C = S * k
    fine = rasterize(maps.uv, C, pad=0) if k > 1 else None
    M = None
    if textured_table[mat].any():
        # Each triangle's albedo UVs are an affine function of its lightmap UVs.
        M = affine_uv(maps.uv.astype(np.float64), uv1.astype(np.float64)).astype(np.float32)
    out = np.empty((C, C, 3), np.uint8)

    def composed(band):
        r0, r1 = band
        if k == 1:
            idc = ids[r0:r1]
            q_c, rig_c = q[r0:r1], rig_map[r0:r1]
        else:
            idc = fine[r0:r1].copy()
            empty = idc < 0
            # The space between islands takes the padded ids of the light map's resolution.
            coarse = np.repeat(ids[np.arange(r0, r1) // k], k, 1)
            idc[empty] = coarse[empty]
            del coarse
            q_c, rig_c = resize(q, C, rows=band), resize(rig_map, C, rows=band)
        covered = idc >= 0
        albedo = np.zeros((r1 - r0, C, 3), np.float32)
        tri_c = np.where(covered, idc, 0)
        mats = mat[tri_c]
        albedo[covered] = rgb_table[mats[covered]]
        tex_sel = covered & textured_table[mats]
        if tex_sel.any():
            flat_idx = np.flatnonzero(tex_sel)
            ty, tx = np.divmod(flat_idx, C)
            ty += r0
            tt = idc.ravel()[flat_idx]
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
        clipped = int((display.max(-1)[covered] > 1.0).sum())
        np.clip(display, 0.0, 1.0, out=display)
        display *= 255.0
        display += 0.5
        part = display.astype(np.uint8)
        part[~covered] = 0
        out[r0:r1] = part
        return clipped, int(covered.sum())

    counts = list(map_bands(composed, _bands(C, C)))
    covered = sum(c for _, c in counts)
    clipped = sum(c for c, _ in counts) / covered if covered else 0.0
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


def _mesh_arrays(pos, nrm, uv, flip):
    """Per-corner arrays of a mesh in its body's frame, the flipped faces turned round."""
    pos, nrm, uv = pos.copy(), nrm.copy(), uv.copy()
    pos[flip] = pos[flip][:, ::-1]
    nrm[flip] = -nrm[flip][:, ::-1]
    uv[flip] = uv[flip][:, ::-1]
    if len(pos) < 2:  # MuJoCo wants four vertices at least
        pos, nrm, uv = (np.concatenate([a, a]) for a in (pos, nrm, uv))
    return pos, nrm, uv


def match(analysis: Analysis, root: Path, meta: dict, missing: list | None = None) -> list:
    """What each entity of the bake at *root* (its ``bake.json`` *meta*) draws, matched to the world as
    it loads (*analysis*): per entity with a geom in the world, ``(name, its export entity, its layout
    cut to the triangles of the geoms there, those triangles' indices in the export entity, which of
    the layout's triangles are kept, [(geom index, record, its layout triangles)])``. The keys of the
    baked geoms the world does not have are appended to *missing*.

    Only the layouts are read; a bake whose triangles do not fit the world raises
    :class:`ComposeError`."""
    export = analysis.export
    by_key = {g.key: g for g in export.geoms}
    position = {g.key: i for i, g in enumerate(export.geoms)}
    stored = meta["geoms"]
    missing = [] if missing is None else missing
    jobs = []
    # Only the layout is read here; the light maps of an entity are decoded with its composition,
    # and not at all for an entity none of whose geoms is in the world.
    for ename in meta["entities"]:
        try:
            layout = read_layout(root, ename)
        except (BakeError, OSError) as err:
            raise ComposeError(f"{ename}'s maps cannot be read: {err}") from None
        cur = export.entities.get(ename)
        n = len(layout.uv)
        idx = np.full(n, -1, np.int64)
        present_geoms = []
        for gi in np.unique(layout.geom):
            key = stored[int(gi)]["key"]
            rec = by_key.get(key)
            mine = np.nonzero(layout.geom == gi)[0]
            if rec is None or cur is None or rec.kind != "baked":
                missing.append(key)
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
        sub = Layout(layout.uv[keep], layout.geom[keep], layout.flip[keep])
        jobs.append((ename, cur, sub, idx[keep], keep, present_geoms))
    return jobs


def compose_tiles(jobs: list, root: Path, meta: dict, export, progress=None) -> dict:
    """The composed texture of each of *jobs* (:func:`match`), from the bake at *root*:
    ``{name: (texture, emission, what it cost)}`` (:func:`compose_entity`). *progress*, when given, is
    called with the number composed and their total as each one is done."""
    exposure = float(meta["exposure"])
    # Composed side by side: the work is numpy's, which runs outside the interpreter's lock. The
    # entities share one pool and the bands of a large entity another, so an entity waiting for its
    # bands never holds a thread a band needs.
    threads = max(1, min(COMPOSE_THREADS, os.cpu_count() or 1))
    with (
        ThreadPoolExecutor(max_workers=threads) as pool,
        ThreadPoolExecutor(max_workers=threads) as band_pool,
    ):

        def one(job):
            ename, cur, sub, ci, _, _ = job
            try:
                light = read_light(root, ename, meta["entities"][ename])
            except (BakeError, OSError) as err:
                raise ComposeError(f"{ename}'s maps cannot be read: {err}") from None
            return compose_entity(
                EntityMaps(*light, sub.uv, sub.geom, sub.flip),
                cur.pos[ci],
                cur.nrm[ci],
                cur.uv1[ci],
                cur.mat[ci],
                export.materials,
                export.textures,
                exposure,
                map_bands=band_pool.map,
            )

        order = sorted(range(len(jobs)), key=lambda i: -int(meta["entities"][jobs[i][0]]["size"]))
        results = {}
        for i, result in zip(order, pool.map(one, [jobs[i] for i in order]), strict=True):
            results[i] = result
            if progress is not None:
                progress(len(results), len(jobs))
    return {jobs[i][0]: results[i] for i in range(len(jobs))}


def _atlas(tiles: dict):
    """*tiles* (``{name: (texture, emission, info)}``) as tiles of the atlas pages: ``(places, page
    sizes, pages)``, as :func:`pack` places them."""
    places, page_dims = pack({e: int(t[0].shape[0]) for e, t in tiles.items()})
    atlases = [np.zeros((h, w, 3), np.uint8) for w, h in page_dims]
    for ename, (img, _, _) in tiles.items():
        pi, x, y = places[ename]
        C = img.shape[0]
        atlases[pi][y : y + C, x : x + C] = img
    return places, page_dims, atlases


def composed_constants() -> dict:
    """What shapes a composition beyond its inputs (the run-time rig among them), as ``bake.json``
    keeps it with the composed textures."""
    return json.loads(json.dumps(_constants()))


def _inputs_digest(job, root: Path, meta: dict, export, texture_digest) -> str:
    """The digest of what the composition of *job* (:func:`match`) reads
    (:func:`.compose_cache.entity_digest`)."""
    ename, cur, _sub, ci, _keep, _present = job
    size = int(meta["entities"][ename]["size"])
    k = detail_upscale(
        cur.pos[ci], cur.uv1[ci], cur.mat[ci], export.materials, export.textures, size
    )
    return compose_cache.entity_digest(job, root, meta, export.materials, texture_digest, k)


def from_store(jobs: list, root: Path, meta: dict, export) -> tuple[dict, dict]:
    """Which of *jobs* (:func:`match`) draw the composed texture the bake at *root* holds:
    ``({name: its composed record}, {name: why not})``. One does where the bake's textures were composed
    by this :data:`COMPOSE_VERSION` for this rig and these constants, the entity is in the world whole,
    and what its composition reads is what it read then (:func:`.compose_cache.entity_digest`). Only
    the light maps' files are read, none is decoded."""
    record = meta.get("composed")
    names = [job[0] for job in jobs]
    if not isinstance(record, dict):
        return {}, dict.fromkeys(names, "the bake holds no composed textures")
    if record.get("version") != COMPOSE_VERSION:
        why = (
            f"its textures were composed by version {record.get('version')}, this roqsim composes "
            f"version {COMPOSE_VERSION}"
        )
        return {}, dict.fromkeys(names, why)
    if record.get("constants") != composed_constants():
        return {}, dict.fromkeys(names, "its textures were composed for another rig or composition")
    digest = compose_cache.texture_digests(export.textures)

    def check(job):
        ename, *_, keep, _present = job
        entry = meta["entities"][ename].get("composed")
        if not isinstance(entry, dict):
            return "it holds no composed texture for the light map"
        if not keep.all():
            return "some geoms of the light map are not in the world"
        try:
            inputs = _inputs_digest(job, root, meta, export, digest)
        except OSError as err:
            return f"a light map cannot be read ({err})"
        if inputs != entry.get("inputs"):
            return "what a light map is composed from changed since the bake"
        return None

    use, why = {}, {}
    threads = max(1, min(COMPOSE_THREADS, os.cpu_count() or 1))
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for job, reason in zip(jobs, pool.map(check, jobs), strict=True):
            if reason is None:
                use[job[0]] = meta["entities"][job[0]]["composed"]
            else:
                why[job[0]] = reason
    return use, why


def _read_stored(root: Path, use: dict) -> tuple[dict, dict]:
    """The composed textures *use* names (:func:`from_store`), decoded side by side: ``({name:
    (texture, emission, info)}, {name: why it is composed instead})``. One that cannot be read is
    said with a warning and composed."""

    def read(item):
        ename, entry = item
        t0 = time.perf_counter()
        try:
            img = read_composed(root, ename, entry)
            info = {k: entry[k] for k in ("size", "upscale", "clipped_share")}
            emission = float(entry["emission"])
        except BakeError as err:
            return ename, None, str(err)
        except (KeyError, TypeError, ValueError) as err:
            return ename, None, f"{ename}'s composed record in bake.json is damaged ({err!r})"
        info["seconds"] = round(time.perf_counter() - t0, 3)
        return ename, (img, emission, info), None

    tiles, why = {}, {}
    threads = max(1, min(COMPOSE_THREADS, os.cpu_count() or 1))
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for ename, tile, err in pool.map(read, use.items()):
            if tile is None:
                log.warning("%s: composing it instead", err)
                why[ename] = "a composed texture cannot be read"
            else:
                tiles[ename] = tile
    return tiles, why


def compose_bake(analysis: Analysis, root: Path, meta: dict, progress=None) -> tuple[dict, dict]:
    """Every entity of the bake at *root* (its ``bake.json`` *meta*) composed from the world it was
    baked from (*analysis*), as a bake keeps it (``store_composed``): ``(files, records)``, each
    entity's ``<entity>.composed.webp`` and its ``composed`` record (:mod:`.store`). The record of the
    whole is ``{"version": COMPOSE_VERSION, "constants": composed_constants()}``. A world that lacks
    any of the bake's geoms raises :class:`ComposeError`: what is composed for the bake is composed
    whole."""
    missing: list = []
    jobs = match(analysis, root, meta, missing)
    absent = sorted(set(meta["entities"]) - {job[0] for job in jobs})
    if missing or absent or not all(job[4].all() for job in jobs):
        raise ComposeError(
            f"{len(missing)} baked geom(s) are not in the world ({', '.join(missing[:4])}): the "
            "composed textures are made with the whole world the bake was made from"
        )
    export = analysis.export
    tiles = compose_tiles(jobs, root, meta, export, progress)
    digest = compose_cache.texture_digests(export.textures)

    def one(job):
        ename = job[0]
        img, emission, info = tiles[ename]
        record = {
            "file": composed_file(ename),
            "size": int(img.shape[0]),
            "upscale": int(info["upscale"]),
            "emission": float(emission),
            "clipped_share": float(info["clipped_share"]),
            "inputs": _inputs_digest(job, root, meta, export, digest),
        }
        data = encode_composed(img)
        record["digest"] = composed_digest(data)
        return ename, data, record

    files, records = {}, {}
    threads = max(1, min(COMPOSE_THREADS, os.cpu_count() or 1))
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for ename, data, record in pool.map(one, jobs):
            files[record["file"]] = data
            records[ename] = record
    return files, records


def compose_record() -> dict:
    """``bake.json``'s ``composed``: what the composed textures were composed by and for."""
    return {"version": COMPOSE_VERSION, "constants": composed_constants()}


def compose(
    spec: mujoco.MjSpec,
    analysis: Analysis,
    d: mujoco.MjData,
    root: Path,
    meta: dict,
    *,
    moving_shadows: bool = True,
    prefix: str = "baked",
    cache_dir: Path | None = None,
    progress=None,
) -> dict:
    """Draw the bake at *root* (its ``bake.json`` *meta*) into *spec*. *analysis* is the world as it
    loads (:func:`roqsim.bake.analysis.analyse_spec`), *d* its data at the pose analysed. Returns what
    was composed and what it cost. An entity whose composed texture the bake holds and may draw
    (:func:`from_store`) reads it; ``composed`` in what is returned counts those ``stored`` and those
    ``composed`` (neither on a cache ``hit``, whose pages hold every entity), and says ``why`` the
    others were (each reason and how many). With *cache_dir*, when
    any is to be composed, the atlas pages are loaded from the entry of the same inputs there, else
    composed and kept there (:mod:`.compose_cache`); ``cache`` in what is returned says which (``hit``,
    ``miss``, ``off``, or ``unused`` when every texture was read from the bake). *progress*, when
    given, is called with the number of entities composed and their total as each one is done."""
    t0 = time.perf_counter()
    export = analysis.export
    by_key = {g.key: g for g in export.geoms}
    stats = {"entities": {}, "geoms": 0, "missing": []}
    drawn_for: dict[str, list] = {}
    merged_from: dict[str, list] = {}
    replaced: dict[str, mujoco.MjsGeom] = {}
    jobs = match(analysis, root, meta, stats["missing"])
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
            if light.name and not _welded_to_world(light.parent, spec)
        },
    }
    # The atlas pages and the merged meshes are counted once the textures are composed: every name
    # under their prefixes is the bake's.
    for kind, stem in (
        ("texture", f"{prefix}_atlas"),
        ("material", f"{prefix}_atlas"),
        ("material", f"{prefix}_emitter_"),
        ("geom", f"{prefix}_merged_"),
        ("mesh", f"{prefix}_merged_"),
    ):
        for name in sorted(taken[kind]):
            if name.startswith(stem):
                raise ComposeError(
                    f"the {kind} name {name!r} is in the bake's names ({stem}...): rename that {kind}"
                )
    mergeable = _mergeable(analysis.model)
    merged = set()  # the keys of the geoms drawn in a merged mesh
    for *_, present_geoms in jobs:
        for _gi, rec, _mine in present_geoms:
            # A double-sided geom keeps a visual of its own, named so (roqsim.double_sided), that
            # every reader takes each of its faces once from.
            if mergeable[rec.id] and not rec.double_sided:
                merged.add(rec.key)
    adds = []
    for ename, *_, present_geoms in jobs:
        for _gi, rec, _mine in present_geoms:
            if rec.key in merged:
                continue
            gname = _visual_name(rec, ename)
            adds += [("geom", gname), ("mesh", f"{prefix}_{gname}")]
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

    # An entity whose composed texture the bake holds, composed from what the world still is, reads
    # it; the others are composed, or their pages loaded from the user's cache, where they are a
    # function of the same exact inputs (:mod:`.compose_cache`).
    use, why = from_store(jobs, root, meta, export)
    entry_key = cached = None

    def from_cache():
        if cache_dir is None:
            return None, None
        k = compose_cache.key(root, _constants(), jobs, export.materials, export.textures)
        return k, compose_cache.load(cache_dir, k)

    if why:  # some are composed whatever the files hold: the cache's pages spare decoding the rest
        entry_key, cached = from_cache()
    tiles = {}
    if use and cached is None:
        tiles, unread = _read_stored(root, use)
        if unread and not why:
            entry_key, cached = from_cache()
        why.update(unread)
    todo = [job for job in jobs if job[0] not in tiles]
    if cached is not None:
        del tiles
        atlases, saved = cached
        page_dims = [tuple(dims) for dims in saved["pages"]]
        places = {e: tuple(v["tile"]) for e, v in saved["entities"].items()}
        composed = {e: (v["size"], v["emission"], v["info"]) for e, v in saved["entities"].items()}
        stats["cache"] = "hit"
        stored = 0
    else:
        stored = len(tiles)
        if todo:
            tiles.update(compose_tiles(todo, root, meta, export, progress))
        tiles = {job[0]: tiles[job[0]] for job in jobs}
        composed = {e: (int(t[0].shape[0]), t[1], t[2]) for e, t in tiles.items()}
        # The composed textures as tiles of the atlas pages.
        places, page_dims, atlases = _atlas(tiles)
        del tiles
        if cache_dir is None:
            stats["cache"] = "off"
        elif not todo:
            stats["cache"] = "unused"  # nothing composed: nothing to keep
        else:
            stats["cache"] = "miss"
            compose_cache.save(
                cache_dir,
                entry_key,
                atlases,
                {
                    "pages": [list(dims) for dims in page_dims],
                    "entities": {
                        e: {"tile": list(places[e]), "size": c, "emission": em, "info": info}
                        for e, (c, em, info) in composed.items()
                    },
                },
            )
    made = 0 if cached is not None else len(jobs) - stored
    reasons: dict[str, int] = {}
    for reason in why.values() if made else ():
        reasons[reason] = reasons.get(reason, 0) + 1
    stats["composed"] = {"stored": stored, "composed": made, "why": reasons}
    for ename, (_, emission, info) in composed.items():
        stats["entities"][ename] = {
            **info,
            "emission": round(emission, 4),
            "tile": list(places[ename]),
        }
    # A material per page and emission.
    for pi, atlas in enumerate(atlases):
        h, w = atlas.shape[:2]
        spec.add_texture(
            name=f"{prefix}_atlas{pi}",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            width=w,
            height=h,
            nchannel=3,
            colorspace=mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR,
        ).data = atlas.tobytes()
    del atlases
    materials: dict[tuple[int, int], str] = {}

    def material_for(pi: int, emission: float) -> str:
        step = round(emission / EMISSION_STEP)
        if (pi, step) not in materials:
            name = f"{prefix}_atlas{pi}_e{step}"
            m = spec.add_material(
                name=name,
                rgba=[1, 1, 1, 1],
                emission=step * EMISSION_STEP,
                specular=0.0,
                shininess=0.0,
                reflectance=0.0,
            )
            m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"{prefix}_atlas{pi}"
            materials[(pi, step)] = name
        return materials[(pi, step)]

    # What merges, by the tree it belongs to and material: its triangles in the world's frame. A
    # tree's merged meshes hang on its root body, so hiding the thing (presence) hides them too.
    pooled: dict[tuple[int, str], list] = {}
    sided: list[str] = []  # the visuals drawn from both sides
    for ename, cur, sub, ci, keep, present_geoms in jobs:
        C, emission, _ = composed[ename]
        pi, x, y = places[ename]
        w, h = page_dims[pi]
        tname = material_for(pi, emission)
        # A tile's UVs: its texel square on the page.
        offset = np.array([x / w, y / h])
        scale = np.array([C / w, C / h])
        new_index = {int(j): i for i, j in enumerate(np.nonzero(keep)[0])}
        for _gi, rec, mine in present_geoms:
            rows = np.array([new_index[int(j)] for j in mine])
            uv = offset + sub.uv[rows].astype(np.float64) * scale
            stats["geoms"] += 1
            if rec.key in merged:
                root_id = int(analysis.model.body_rootid[analysis.model.geom_bodyid[rec.id]])
                pool = pooled.setdefault((root_id, tname), [])
                pool.append((cur.pos[ci[rows]], cur.nrm[ci[rows]], uv, sub.flip[rows], rec))
                continue
            # Its visual mesh in its body's frame.
            body_id = int(analysis.model.geom_bodyid[rec.id])
            R, p = d.xmat[body_id].reshape(3, 3), d.xpos[body_id]
            pos = (cur.pos[ci[rows]] - p) @ R
            nrm = cur.nrm[ci[rows]] @ R
            gname = _visual_name(rec, ename)
            body = spec.worldbody if rec.body == "world" else spec.body(rec.body)
            _add_visual(
                spec,
                body,
                gname,
                f"{prefix}_{gname}",
                tname,
                *_mesh_arrays(pos, nrm, uv, sub.flip[rows]),
                twins=rec.double_sided,
            )
            if rec.double_sided:
                sided.append(gname)
            drawn_for[gname] = [rec.body, rec.index_in_body]
    for (root_id, tname), parts in sorted(pooled.items()):
        root_name = "world" if root_id == 0 else analysis.model.body(root_id).name
        name = f"{prefix}_merged_{root_name}_{tname[len(prefix) + len('_atlas') :]}"
        pos, nrm, uv, flip = (np.concatenate([part[k] for part in parts]) for k in range(4))
        merged_from[name] = sorted({(part[4].body, part[4].index_in_body) for part in parts})
        if root_id == 0:
            body = spec.worldbody
        else:
            # Welded, so its pose at the analysed state is its pose for good.
            R, p = d.xmat[root_id].reshape(3, 3), d.xpos[root_id]
            pos, nrm = (pos - p) @ R, nrm @ R
            body = spec.body(analysis.model.body(root_id).name)
        _add_visual(spec, body, name, name, tname, *_mesh_arrays(pos, nrm, uv, flip))
    double_sided.record(spec, sided)
    stats["merged"] = {"geoms": len(merged), "meshes": len(pooled)}
    stats["atlas"] = {"pages": [list(dims) for dims in page_dims], "materials": len(materials)}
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
    for text in list(spec.texts):
        if text.name == MERGED_FROM_TEXT:
            spec.delete(text)
    spec.add_text(name=MERGED_FROM_TEXT, data=json.dumps(merged_from, sort_keys=True))
    stats["seconds"] = round(time.perf_counter() - t0, 3)
    stats["textures_bytes_gpu"] = int(sum(w * h * 3 * 4 / 3 for w, h in page_dims))
    return stats


def _mergeable(model: mujoco.MjModel) -> np.ndarray:
    """Per geom of *model*, whether its drawn surface goes into a merged mesh: the thing it belongs
    to collides with nothing, so no contact and no drawn surface needs to name it, and it is welded
    to the world, so it never moves. The thing is the tree of the body below the world it hangs from
    (a prop whose drawn meshes collide with nothing and whose collision shapes are geoms of their
    own collides), or, for a geom on the world body, the geom alone. A thing's merged meshes hang
    on the body its tree hangs from, so hiding the thing hides them."""
    collides = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    root = model.body_rootid[model.geom_bodyid]
    root_collides = np.zeros(model.nbody, bool)
    root_collides[root[collides]] = True
    # Welded: no joint and no mocap body on the way to the world (a parent precedes its children).
    welded = np.zeros(model.nbody, bool)
    welded[0] = True
    for b in range(1, model.nbody):
        welded[b] = (
            welded[model.body_parentid[b]]
            and model.body_jntnum[b] == 0
            and model.body_mocapid[b] < 0
        )
    loose = np.where(root == 0, ~collides, ~root_collides[root])
    # A thing's merged meshes hang on its root body, found again by name.
    named = np.array([b == 0 or bool(model.body(b).name) for b in range(model.nbody)])
    return welded[model.geom_bodyid] & loose & named[root]


def _add_visual(
    spec, body, gname: str, mname: str, material: str, pos, nrm, uv, twins: bool = False
) -> None:
    """A visual mesh geom on *body*: per-corner arrays, drawn in the window group, colliding with
    nothing, throwing no shadow. With *twins*, its faces and then each again reverse-wound on the
    same corners and texels, normals turned round, as MuJoCo's renderer shows a face from its front
    only (:func:`roqsim.double_sided.twinned`)."""
    mesh = spec.add_mesh(name=mname)
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    k = len(pos) * 3
    faces = np.arange(k).reshape(-1, 3)
    corners = pos.reshape(-1, 3)
    if twins and k < 4:  # MuJoCo wants four vertices at least: one more, used by no face
        corners = np.concatenate([corners, corners[:1]])
    mesh.uservert = corners.reshape(-1).tolist()
    mesh.usertexcoord = uv.reshape(-1).tolist()
    if twins:
        mesh.usernormal = np.concatenate([nrm.reshape(-1), -nrm.reshape(-1)]).tolist()
        mesh.userface = double_sided.twinned(faces).reshape(-1).tolist()
        mesh.userfacenormal = np.concatenate([faces, faces[:, ::-1] + k]).reshape(-1).tolist()
        mesh.userfacetexcoord = double_sided.twinned(faces).reshape(-1).tolist()
    else:
        mesh.usernormal = nrm.reshape(-1).tolist()
        mesh.userface = list(range(k))
        mesh.userfacenormal = list(range(k))
        mesh.userfacetexcoord = list(range(k))
    visual = body.add_geom(
        name=gname,
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=mname,
        material=material,
        contype=0,
        conaffinity=0,
        group=presence.WINDOW_GEOM_GROUP,
        density=0.0,
        pos=[0, 0, 0],
        quat=[1, 0, 0, 0],
    )
    visual.castshadow = False


def _constants() -> dict:
    """What shapes a composition beyond its inputs: part of its cache key."""
    return {
        "max_upscale": MAX_UPSCALE,
        "max_texture": MAX_TEXTURE,
        "max_detail_per_m": MAX_DETAIL_PER_M,
        "pad_texels": PAD_TEXELS,
        "atlas_page": ATLAS_PAGE,
        "atlas_gutter": ATLAS_GUTTER,
        "emission_step": EMISSION_STEP,
        "rig": RIG,
    }


def _welded_to_world(body, spec: mujoco.MjSpec) -> bool:
    """Whether *body* (of *spec*) is welded to the world: no joint and no mocap body on its way there."""
    while body is not None and body.name != spec.worldbody.name:
        if len(body.joints) or body.mocap:
            return False
        body = body.parent
    return True


def _rig(spec: mujoco.MjSpec, moving_shadows: bool, prefix: str) -> None:
    """Replace the world's lights by :data:`roqsim.bake.settings.RIG`. A light on what moves (a
    robot's headlamp) is not the world's and stays. The world's sky is kept for what reads it from
    the drawn model (:func:`roqsim.sky.sky`)."""
    keep_sky(spec)
    for light in list(spec.lights):
        if _welded_to_world(light.parent, spec):
            spec.delete(light)
    hl = spec.visual.headlight
    hl.active = 0
    hl.ambient = [0, 0, 0]
    hl.diffuse = [0, 0, 0]
    hl.specular = [0, 0, 0]
    spec.visual.quality.shadowsize = int(RIG["shadowsize"])
    k = RIG["key"]
    key = spec.worldbody.add_light(
        name=f"{prefix}_key",
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[0, 0, 3.0],
        dir=list(k["dir"]),
        castshadow=bool(moving_shadows),
    )
    key.ambient = [k["ambient"]] * 3
    key.diffuse = [k["diffuse"]] * 3
    key.specular = [0, 0, 0]
    for i, f in enumerate(RIG["fills"]):
        fill = spec.worldbody.add_light(
            name=f"{prefix}_fill{i}",
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            pos=[0, 0, 3.0],
            dir=fill_direction(f).tolist(),
            castshadow=False,
        )
        fill.ambient = [f["ambient"]] * 3
        fill.diffuse = [f["diffuse"]] * 3
        fill.specular = [0, 0, 0]
