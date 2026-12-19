# Copyright (C) 2026 Frederik Pasch
#
# SPDX-License-Identifier: Apache-2.0
"""scene-to-mjcf draws a double-sided object from both sides: a back geom, named as its back."""

from __future__ import annotations

import json

import mujoco
import numpy as np

from roqsim import double_sided
from roqsim_scenes.cli import scene_to_mjcf

#: A tetrahedron with its normals, wound to face out.
_OBJ = """v 0 0 0
v 1 0 0
v 0 1 0
v 0 0 1
vn 0 0 -1
vn 0 -1 0
vn -1 0 0
vn 0.57735 0.57735 0.57735
f 1//1 3//1 2//1
f 1//2 2//2 4//2
f 1//3 4//3 3//3
f 2//4 3//4 4//4
"""


def _scene(tmp_path, **obj) -> str:
    (tmp_path / "meshes").mkdir()
    (tmp_path / "meshes" / "t.obj").write_text(_OBJ)
    manifest = {
        "name": "s",
        "bounds_min": [0.0, 0.0, 0.0],
        "bounds_max": [1.0, 1.0, 1.0],
        "objects": [{"name": "t", "mesh": "meshes/t.obj", "rgba": [1, 0, 0, 1], **obj}],
    }
    (tmp_path / "scene.json").write_text(json.dumps(manifest))
    return str(tmp_path / "scene.json")


def _volume(tri):
    return np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6


def test_a_double_sided_object_has_its_back_wound_the_other_way(tmp_path):
    spec = scene_to_mjcf.build_spec(
        _scene(tmp_path, double_sided=True),
        {},
        [],
        scene_to_mjcf.UVScaler(prefix="t_"),
        str(tmp_path),
    )
    m = spec.compile()
    front, back = "scene_t", double_sided.back_name("scene_t")
    ids = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in (front, back)}
    assert double_sided.backs(m) == {ids[back]: ids[front]}
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    world = {}
    for n, g in ids.items():
        k = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]].astype(float)
        f = m.mesh_face[m.mesh_faceadr[k] : m.mesh_faceadr[k] + m.mesh_facenum[k]]
        world[n] = v[f] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
    # the same corners, wound the other way: the front encloses its volume, the back the negative
    corners = {n: {tuple(c) for c in np.round(w.reshape(-1, 3), 6)} for n, w in world.items()}
    assert corners[front] == corners[back]
    assert _volume(world[front]) > 0 > _volume(world[back])
    assert m.geom_contype[ids[back]] == 0 and m.geom_conaffinity[ids[back]] == 0
    assert np.allclose(m.geom_rgba[ids[back]], m.geom_rgba[ids[front]])


def test_without_a_place_for_backs_or_a_double_sided_object_there_is_no_back(tmp_path):
    one = tmp_path / "one"
    one.mkdir()
    m = scene_to_mjcf.build_spec(
        _scene(one, double_sided=True), {}, [], scene_to_mjcf.UVScaler(prefix="t_"), None
    ).compile()
    assert double_sided.backs(m) == {}
    two = tmp_path / "two"
    two.mkdir()
    m = scene_to_mjcf.build_spec(
        _scene(two), {}, [], scene_to_mjcf.UVScaler(prefix="t_"), str(two)
    ).compile()
    assert double_sided.backs(m) == {} and m.ngeom == 2  # the object and the floor's collider


def test_the_back_obj_keeps_corners_and_turns_faces_and_normals(tmp_path):
    src, dst = tmp_path / "a.obj", tmp_path / "b.obj"
    src.write_text(_OBJ)
    scene_to_mjcf.back_obj(str(src), str(dst))
    lines = dst.read_text().splitlines()
    assert [ln for ln in lines if ln.startswith("v ")] == [
        ln for ln in _OBJ.splitlines() if ln.startswith("v ")
    ]
    assert "f 2//1 3//1 1//1" in lines and "vn -0.0 -0.0 1.0" in lines
