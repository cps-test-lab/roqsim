"""The scene manifest's stamp: what a ``scene.json`` from an importer says it is.

Every stage-1 importer writes a ``scene.json`` (a name, bounds and the world-space meshes) with
:func:`stamp`, and every reader checks it with :func:`check`. The stamp names the format as well as
its version because ``scene.json`` is a common file name, and another tool's file of that name is
refused by what it says it is rather than read for the keys that happen to overlap.
An unstamped manifest is version 1. Version 2 added ``floor``: ``outline`` says the scene's own floor
follows its outline, and the bake draws no ground plane round it. A writer stamps the least version
that states its manifest, so one without ``floor`` stays readable by a bake that predates it.
"""

from __future__ import annotations

from roqsim.document import check_version

FORMAT = "roqsim_scenes.scene_manifest"
FORMAT_VERSION = 2

#: The top-level keys each version added, so a manifest is stamped at the least version stating it.
_ADDED_IN = {2: ("floor",)}


def stamp(manifest: dict) -> dict:
    """*manifest* with ``format`` and ``version`` first, as every writer emits it: the least version
    whose keys it uses."""
    rest = {k: v for k, v in manifest.items() if k not in ("format", "version")}
    version = max([v for v, keys in _ADDED_IN.items() if any(k in rest for k in keys)] + [1])
    return {"format": FORMAT, "version": version, **rest}


def check(manifest: dict, where: str) -> int:
    """Return the manifest's version, refusing another format or a newer version by name."""
    fmt = manifest.get("format")
    if fmt is not None and fmt != FORMAT:
        raise ValueError(
            f"{where} is a {fmt!r} document, not a scene manifest ({FORMAT!r}). A scene directory "
            f"holds the scene.json an importer wrote; another tool's file of that name is not one."
        )
    return check_version(
        manifest, "version", reads=FORMAT_VERSION, document="scene manifest", where=str(where)
    )
