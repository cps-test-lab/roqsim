# Copyright (C) 2026 Frederik Pasch
#
# SPDX-License-Identifier: Apache-2.0
"""scene-to-mjcf draws a double-sided object from both sides: one geom, its faces twinned."""

from __future__ import annotations

import json

import mujoco
import numpy as np
import pytest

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


def _build(tmp_path, twins=True, **obj):
    return scene_to_mjcf.build_spec(
        _scene(tmp_path, **obj),
        {},
        [],
        scene_to_mjcf.UVScaler(prefix="t_"),
        str(tmp_path) if twins else None,
    ).compile()


def _world_faces(m, d, g):
    k = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]].astype(float)
    f = m.mesh_face[m.mesh_faceadr[k] : m.mesh_faceadr[k] + m.mesh_facenum[k]]
    return v[f] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]


def test_a_double_sided_object_is_one_geom_holding_its_faces_and_their_twins(tmp_path):
    """One object to a segmentation camera and to a coverage estimate: one geom, met by a ray
    from either side, its mesh holding each face and then the face reverse-wound."""
    m = _build(tmp_path, double_sided=True)
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "scene_t")
    assert m.ngeom == 2  # the object and the floor's collider: no geom of its own for the back
    assert double_sided.geoms(m) == {g}
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    tri = _world_faces(m, d, g)
    front, twins = tri[:4], tri[4:]
    assert _volume(front) > 0 and np.allclose(twins, front[:, ::-1])
    k = m.geom_dataid[g]
    fa = m.mesh_faceadr[k]
    n = m.mesh_normal[m.mesh_normaladr[k] + m.mesh_facenormal[fa : fa + 8]]
    assert np.allclose(n[4:], -n[:4, ::-1])  # each twin's normals turned round
    hit = np.zeros(1, np.int32)
    centre = tri[:4].reshape(-1, 3).mean(0)
    for start, direction in (([0.25, 0.25, -1.0], [0, 0, 1]), (centre, [0, 0, -1])):
        assert (
            mujoco.mj_ray(
                m, d, np.array(start, float), np.array(direction, float), None, 1, -1, hit
            )
            > 0
        )
        assert hit[0] == g


def test_a_double_sided_object_collides_as_it_would_from_one_side(tmp_path):
    one, two = tmp_path / "one", tmp_path / "two"
    one.mkdir(), two.mkdir()
    single = _build(one, double_sided=False)
    both = _build(two, double_sided=True)
    for k in ("geom_contype", "geom_conaffinity"):
        assert np.allclose(getattr(single, k), getattr(both, k))
    corners = []
    for m in (single, both):  # its hull is of the same corners where they are
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        w = _world_faces(m, d, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "scene_t"))
        corners.append({tuple(c) for c in np.round(w.reshape(-1, 3), 6)})
    assert corners[0] == corners[1]


def test_without_a_place_for_twins_or_a_double_sided_object_there_are_none(tmp_path):
    one, two = tmp_path / "one", tmp_path / "two"
    one.mkdir(), two.mkdir()
    for m in (_build(one, twins=False, double_sided=True), _build(two)):
        assert double_sided.geoms(m) == set() and int(m.mesh_facenum[0]) == 4


def test_the_twinned_obj_fans_polygons_and_reads_relative_indices(tmp_path):
    """A quad is fanned as MuJoCo fans it, so each twin is its triangle reverse-wound."""
    src, dst = tmp_path / "a.obj", tmp_path / "b.obj"
    src.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvn 0 0 1\nf -4//-1 -3//-1 -2//-1 -1//-1\n")
    assert scene_to_mjcf.twin_obj(str(src), str(dst)) == 4
    faces = [ln for ln in dst.read_text().splitlines() if ln.startswith("f ")]
    assert faces == [
        "f 1//1 2//1 3//1",
        "f 1//1 3//1 4//1",
        "f 3//2 2//2 1//2",
        "f 4//2 3//2 1//2",
    ]
    assert "vn -0.0 -0.0 -1.0" in dst.read_text().splitlines()


def test_a_twinned_obj_without_normals_is_refused_by_name(tmp_path):
    """Without normals MuJoCo would smooth each vertex over a face and its twin together."""
    src, dst = tmp_path / "a.obj", tmp_path / "b.obj"
    src.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nvn 0 0 1\nf 1//1 2//1 3//1\nf 1 3 2\n")
    with pytest.raises(SystemExit, match=r"needs a normal at every face corner.*a\.obj.*f 1 3 2"):
        scene_to_mjcf.twin_obj(str(src), str(dst))
    assert not dst.exists()


@pytest.mark.parametrize(
    "corners",
    [
        "v 0 0 0\nv 2 0 0\nv 0.5 0.5 0\nv 0 2 0\n",  # concave at its third corner
        "v 0 0 0\nv 1 0 0\nv 1 1 0.2\nv 0 1 0\n",  # not flat
    ],
)
def test_a_twinned_polygon_that_is_not_flat_and_convex_is_refused(tmp_path, corners):
    """MuJoCo splits such a polygon along another diagonal than a fan from its first corner."""
    src, dst = tmp_path / "a.obj", tmp_path / "b.obj"
    src.write_text(corners + "vn 0 0 1\nf 1//1 2//1 3//1 4//1\n")
    with pytest.raises(SystemExit, match=r"flat and convex.*a\.obj.*f 1//1 2//1 3//1 4//1"):
        scene_to_mjcf.twin_obj(str(src), str(dst))


def test_the_map_slices_each_face_once(tmp_path):
    from roqsim_scenes.cli import scene_to_map

    (tmp_path / "t.xml").write_text(
        """<mujoco>
  <asset>
    <mesh name="t" inertia="shell" vertex="0 0 0  1 0 0  0 1 0  0 0 1"
          face="0 2 1  0 1 3  0 3 2  1 2 3  1 2 0  3 1 0  2 3 0  3 2 1"/>
  </asset>
  <custom><text name="roqsim:double_sided" data='["t"]'/></custom>
  <worldbody><geom name="t" type="mesh" mesh="t"/></worldbody>
</mujoco>
"""
    )
    world = tmp_path / "world.yaml"
    world.write_text(f"sim:\n  world: {tmp_path / 't.xml'}\n")
    tris, _, _, _ = scene_to_map._load_world(str(world))
    assert sum(len(faces) for _, faces in tris) == 4
