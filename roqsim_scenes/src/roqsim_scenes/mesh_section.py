# SPDX-License-Identifier: Apache-2.0
"""A scene's meshes, read once, and cut by a horizontal plane.

What reads a baked scene as a plan reads it the same way: every object of ``scene.json`` as one
world-space triangle mesh, and a horizontal section of it as the 2D segments where the plane cuts its
triangles. The plan view draws such a section under a floorplan (``--underlay``) and the mesh
converter measures walls, holes and columns from them, so both see the same building.

Pure numpy over :mod:`roqsim_scenes.scene_mesh_io`; no MuJoCo, no plotting.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from roqsim_scenes import scene_manifest
from roqsim_scenes import scene_mesh_io as mio


@dataclass
class SceneObject:
    """One object of a scene: its manifest entry and its triangles, world-space metres, z up."""

    name: str
    verts: np.ndarray  # (N, 3)
    faces: np.ndarray  # (M, 3)
    entry: dict = field(default_factory=dict)

    @property
    def lo(self) -> np.ndarray:
        return self.verts.min(axis=0)

    @property
    def hi(self) -> np.ndarray:
        return self.verts.max(axis=0)


def read_scene(scene_dir: Path) -> tuple[dict, list[SceneObject]]:
    """``(manifest, objects)`` of the scene in ``scene_dir``: its ``scene.json``, checked, and every
    object's mesh, all submeshes of one file as one mesh. A missing file is a ``ValueError`` naming it;
    an object without a mesh is refused rather than skipped."""
    path = Path(scene_dir) / "scene.json"
    if not path.is_file():
        raise ValueError(f"{scene_dir} has no scene.json; it is not a scene directory")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    scene_manifest.check(manifest, str(path))
    objects = []
    for i, entry in enumerate(manifest.get("objects") or []):
        name = entry.get("name") or f"object {i}"
        mesh = entry.get("mesh")
        if not mesh:
            raise ValueError(f"{path}: object {name!r} names no mesh")
        mesh_path = Path(scene_dir) / mesh
        if not mesh_path.is_file():
            raise ValueError(f"{path}: object {name!r}: mesh {mesh_path} does not exist")
        parts = mio.read_mesh(mesh_path)
        verts, faces, base = [], [], 0
        for part in parts:
            verts.append(np.asarray(part.verts, dtype=np.float64))
            faces.append(np.asarray(part.faces, dtype=np.int64) + base)
            base += len(part.verts)
        if not verts or base == 0:
            raise ValueError(f"{path}: object {name!r}: mesh {mesh_path} has no triangles")
        objects.append(SceneObject(name, np.vstack(verts), np.vstack(faces), dict(entry)))
    return manifest, objects


def section(verts: np.ndarray, faces: np.ndarray, z: float) -> np.ndarray:
    """The segments ``(K, 2, 2)`` where the plane at height ``z`` cuts the triangles.

    A triangle with corners on both sides of the plane gives one segment; one lying in the plane, or
    touching it at a corner or an edge only, gives none, so a cut through a face's own plane is not
    counted twice. Choose ``z`` off the heights the mesh is built at.
    """
    tri = verts[faces]  # (M, 3, 3)
    d = tri[:, :, 2] - z
    above = d > 0
    cut = above.any(axis=1) & ~above.all(axis=1) & (d < 0).any(axis=1)
    tri, d = tri[cut], d[cut]
    out = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        da, db = d[:, a], d[:, b]
        crosses = (da > 0) != (db > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.where(crosses, da / (da - db), np.nan)
        p = tri[:, a, :2] + f[:, None] * (tri[:, b, :2] - tri[:, a, :2])
        out.append(p)
    pts = np.stack(out, axis=1)  # (M, 3, 2), NaN where an edge does not cross
    segs = []
    for row in pts:
        ok = row[~np.isnan(row[:, 0])]
        if len(ok) >= 2:
            segs.append(ok[:2])
    return np.array(segs, dtype=np.float64).reshape(-1, 2, 2)
