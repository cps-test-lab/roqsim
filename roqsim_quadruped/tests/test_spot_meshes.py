"""Spot's visual meshes are whole surfaces, and its lidar mount is not drawn as part of the robot.

A decimated mesh whose triangles do not share their edges renders with holes through it: each open
edge is a seam the eye sees through. The share of open edges -- edges of one triangle only, once
coincident vertices are welded -- is pinned per visual mesh. The upstream meshes this set is reduced
from (MuJoCo Menagerie ``boston_dynamics_spot/assets``) have 0.006-0.28; a set decimated without
welding first has 0.47-0.72.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

MODELS = Path(__import__("roqsim_quadruped").__file__).parent / "models"

#: The most a visual mesh may have of open edges: above the upstream body plate's 0.28, below the
#: 0.47 of the least torn mesh decimated unwelded.
MAX_OPEN_EDGE_SHARE = 0.4


def _visual_meshes() -> list[Path]:
    return sorted(p for p in (MODELS / "meshes").glob("*.obj") if "collision" not in p.name)


def _open_edge_share(path: Path) -> float:
    vertices, faces = [], []
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            vertices.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:]]
            faces.extend([idx[0], idx[i], idx[i + 1]] for i in range(1, len(idx) - 1))
    # Weld at a micrometre: coincident vertices become one, so neighbouring triangles share an edge.
    _, weld = np.unique(np.round(np.array(vertices), 6), axis=0, return_inverse=True)
    tris = weld.reshape(-1)[np.array(faces)]
    edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return float((counts == 1).sum() / len(counts))


@pytest.mark.parametrize("mesh", _visual_meshes(), ids=lambda p: p.stem)
def test_a_visual_mesh_is_not_torn_open(mesh):
    assert _open_edge_share(mesh) <= MAX_OPEN_EDGE_SHARE


def test_the_lidar_mount_is_hidden_in_the_viewer():
    model = mujoco.MjModel.from_xml_path(str(MODELS / "spot.xml"))
    group = model.site_group[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "lidar")]
    assert not mujoco.MjvOption().sitegroup[group]
