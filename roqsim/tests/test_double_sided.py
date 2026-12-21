# Copyright (C) 2026 Frederik Pasch
#
# SPDX-License-Identifier: Apache-2.0
"""A back geom is named with its front in the model, and read back by id."""

from __future__ import annotations

import mujoco
import pytest

from roqsim import double_sided as ds


def _spec():
    spec = mujoco.MjSpec()
    for name in ("a", "a__back", "b"):
        spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1])
    return spec


def test_a_model_names_its_backs_and_their_fronts():
    spec = _spec()
    ds.record(spec, {ds.back_name("a"): "a"})
    m = spec.compile()
    back, front = (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("a__back", "a"))
    assert ds.backs(m) == {back: front} and ds.fronts(m) == {front}


def test_recording_again_keeps_what_was_named():
    spec = _spec()
    ds.record(spec, {"a__back": "a"})
    ds.record(spec, {})
    assert len(ds.backs(spec.compile())) == 1


def test_a_model_without_backs_has_none():
    assert ds.backs(_spec().compile()) == {}


def test_a_back_naming_a_missing_geom_is_refused():
    spec = _spec()
    ds.record(spec, {"a__back": "missing"})
    with pytest.raises(ValueError, match="but 'missing' is not in the model"):
        ds.backs(spec.compile())


def test_a_double_sided_ceiling_taken_off_leaves_no_pair_behind():
    """The ceiling plugin removes a roof's front and back together; the world still loads."""
    from roqsim.context import SimContext
    from roqsim.plugins.ceiling import CeilingPlugin

    spec = mujoco.MjSpec()
    box = mujoco.mjtGeom.mjGEOM_BOX
    spec.worldbody.add_geom(name="floor", type=box, size=[2.0, 2.0, 0.05])
    for name in ("roof", "roof__back", "wall", "wall__back"):
        z = 3.0 if name.startswith("roof") else 1.0
        spec.worldbody.add_geom(name=name, type=box, size=[2.0, 2.0, 0.05], pos=[0, 0, z])
    ds.record(spec, {"roof__back": "roof", "wall__back": "wall"})
    CeilingPlugin({"above_z": 2.5, "keep": False}).build(spec, SimContext(config={}))
    m = spec.compile()
    wall, back = (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("wall", "wall__back"))
    assert ds.backs(m) == {back: wall}
