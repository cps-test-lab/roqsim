"""De-duplicate identical assets in an ``MjSpec`` before compilation.

A world that attaches many copies of the same model (e.g. ``spawn_model`` placing 240 storage
trays) ends up with one mesh, one texture, and one material *per copy* in the merged spec:
``spec.attach`` deep-copies the child's assets under a unique prefix, with no sharing. MuJoCo then
parses every OBJ, decodes every PNG, and computes a convex hull for every copy — 240× the work and
240× the RAM for byte-identical geometry, and the viewer uploads each duplicate to the GPU.

This pass runs once every plugin's ``build`` has run, before ``build_late`` (see
:class:`roqsim.engine.Engine`). It works in two parts, both linear in the size of the world:

* **Meshes and textures** are merged by MuJoCo itself (``MjSpec.dedup_assets``): the assets which
  would compile to the same asset -- the same resolved file or buffers and the same parameters --
  collapse onto the first of each group, and every reference to the others, a material's texture
  slots included, is rewritten to it. Identical builtin textures (a checker per attached copy)
  collapse too.
* **Materials** that are then identical -- the same visual parameters and the same textures -- are
  merged by rewriting every reference (``.material`` on geoms, sites, meshes and skins) to the first
  of each group. The others stay in the spec, referenced by nothing: MuJoCo has no way to remove many
  elements at once, and removing one (``spec.delete``) copies the whole model, so removing each
  duplicate would cost their number times the world's size. A material nothing uses draws nothing,
  and the exporters write only the materials geoms use.

Builtin textures and cube maps are keyed by name when materials are compared, so a material that
uses one is merged only with materials using that same texture.
"""

from __future__ import annotations

from pathlib import Path

import mujoco


def _texture_content(tex):
    """Content identity of a texture, used when keying the materials that reference it.

    File-backed 2D textures collapse by file + decode attributes. Anything else (builtin/procedural,
    cube maps, skyboxes) is keyed by its unique name, so materials referencing distinct such textures
    never merge.
    """
    if tex.file and tex.type == mujoco.mjtTexture.mjTEXTURE_2D:
        return (
            "file",
            str(Path(tex.file).resolve()),
            int(tex.colorspace),
            int(tex.nchannel),
            bool(tex.hflip),
            bool(tex.vflip),
            str(tex.content_type),
        )
    return ("named", tex.name)


def _material_key(mat, tex_content):
    """Content key for a material: its visual parameters plus the *content* of each texture role it
    references (resolved through ``tex_content``)."""
    roles = tuple(
        (i, tex_content.get(name, ("missing", name))) for i, name in enumerate(mat.textures) if name
    )
    return (
        tuple(mat.rgba),
        float(mat.specular),
        float(mat.shininess),
        float(mat.reflectance),
        float(mat.metallic),
        float(mat.roughness),
        tuple(mat.emission) if hasattr(mat.emission, "__len__") else float(mat.emission),
        tuple(mat.texrepeat),
        int(mat.texuniform),
        roles,
    )


def _dedup(elements, key_fn):
    """Group ``elements`` by ``key_fn``; return (rename map old_name->survivor, list of duplicates)."""
    survivors: dict = {}
    rename: dict[str, str] = {}
    duplicates = []
    for el in elements:
        key = key_fn(el)
        keep = survivors.get(key)
        if keep is None:
            survivors[key] = el
        else:
            rename[el.name] = keep.name
            duplicates.append(el)
    return rename, duplicates


def _retarget(elements, attr, rename):
    for el in elements:
        new = rename.get(getattr(el, attr))
        if new is not None:
            setattr(el, attr, new)


def deduplicate_assets(spec: mujoco.MjSpec) -> dict:
    """Merge identical meshes, textures and materials in ``spec`` in place.

    Returns ``{"meshes_removed", "textures_removed", "materials_merged"}`` for the load report and
    the log: the meshes and textures merged away, and the materials no element uses any more. Safe on
    a spec with no duplicates (returns zeros). Must run before ``spec.compile()``: it changes the
    asset tables and reference strings that compilation reads. Deletes no element one by one, so its
    cost grows with the world's size, not with its square.
    """
    meshes, textures = len(spec.meshes), len(spec.textures)
    spec.dedup_assets()
    tex_content = {t.name: _texture_content(t) for t in spec.textures}
    rename, duplicates = _dedup(list(spec.materials), lambda m: _material_key(m, tex_content))
    if rename:
        for referrers in (spec.geoms, spec.sites, spec.meshes, spec.skins):
            _retarget(list(referrers), "material", rename)
    return {
        "meshes_removed": meshes - len(spec.meshes),
        "textures_removed": textures - len(spec.textures),
        "materials_merged": len(duplicates),
    }
