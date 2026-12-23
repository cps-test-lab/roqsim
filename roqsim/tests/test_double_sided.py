# Copyright (C) 2026 Frederik Pasch
#
# SPDX-License-Identifier: Apache-2.0
"""A geom drawn from both sides is one mesh geom holding its faces and then their twins, named so in
the model and read back by id."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from roqsim import double_sided as ds

#: A tetrahedron, wound to face out.
_VERTS = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]
_FACES = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])


def _spec(faces=None, *, name="a", z=0.0):
    spec = mujoco.MjSpec()
    _add(spec, name, ds.twinned(_FACES) if faces is None else faces, z)
    spec.worldbody.add_geom(name="b", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1])
    return spec


def _add(spec, name, faces, z=0.0):
    mesh = spec.add_mesh(name=name, uservert=_VERTS, userface=np.asarray(faces).ravel().tolist())
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    spec.worldbody.add_geom(
        name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, pos=[0, 0, z]
    )


def test_twins_are_each_face_again_reverse_wound():
    t = ds.twinned(_FACES)
    assert len(t) == 2 * len(_FACES) and (t[len(_FACES) :] == _FACES[:, ::-1]).all()


def test_a_model_names_its_double_sided_geoms_and_their_fronts():
    spec = _spec()
    ds.record(spec, ["a"])
    m = spec.compile()
    a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "a")
    assert ds.geoms(m) == {a}


def test_recording_again_keeps_what_was_named():
    spec = _spec()
    ds.record(spec, ["a"])
    ds.record(spec, [])
    assert len(ds.geoms(spec.compile())) == 1


def test_a_model_naming_none_has_none():
    assert ds.geoms(_spec().compile()) == set()


@pytest.mark.parametrize(
    ("faces", "says"),
    [(_FACES, "does not hold its faces and then"), (np.vstack([_FACES, _FACES]), "does not hold")],
)
def test_a_geom_named_double_sided_without_its_twins_is_refused(faces, says):
    spec = _spec(faces)
    ds.record(spec, ["a"])
    with pytest.raises(ValueError, match=says):
        ds.geoms(spec.compile())


def test_a_primitive_named_double_sided_is_refused():
    spec = _spec()
    ds.record(spec, ["b"])
    with pytest.raises(ValueError, match="'b' is named double-sided, but it is not a mesh"):
        ds.geoms(spec.compile())


def test_a_double_sided_ceiling_taken_off_is_left_out():
    """The ceiling plugin removes a double-sided roof; the walls drawn from both sides stay named."""
    from roqsim.context import SimContext
    from roqsim.plugins.ceiling import CeilingPlugin

    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_BOX, size=[2.0, 2.0, 0.05])
    _add(spec, "roof", ds.twinned(_FACES), z=5.0)
    _add(spec, "wall", ds.twinned(_FACES), z=0.5)
    ds.record(spec, ["roof", "wall"])
    CeilingPlugin({"above_z": 2.5, "keep": False}).build(spec, SimContext(config={}))
    m = spec.compile()
    assert ds.geoms(m) == {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "wall")}


#: A static tetrahedron drawn from both sides: its four faces, then their twins, named so.
_TWINNED = """
<mujoco>
  <asset>
    <mesh name="t" inertia="shell" vertex="0 0 0  1 0 0  0 1 0  0 0 1"
          face="0 2 1  0 1 3  0 3 2  1 2 3  1 2 0  3 1 0  2 3 0  3 2 1"/>
  </asset>
  <custom><text name="roqsim:double_sided" data='["t"]'/></custom>
  <worldbody><geom name="t" type="mesh" mesh="t"/></worldbody>
</mujoco>
"""


def test_the_mesh_export_takes_each_face_once():
    from roqsim.export_mesh import MeshExporter

    exporter = MeshExporter(mujoco.MjModel.from_xml_string(_TWINNED))
    exporter.collect()
    assert len(exporter.merge(1.0)["faces"]) == 4


def test_the_urdf_export_writes_each_face_once(tmp_path):
    import struct

    from roqsim.export_urdf import _write_stl

    m = mujoco.MjModel.from_xml_string(_TWINNED)
    _write_stl(m, 0, tmp_path / "t.stl")
    (count,) = struct.unpack("<I", (tmp_path / "t.stl").read_bytes()[80:84])
    assert count == 4
