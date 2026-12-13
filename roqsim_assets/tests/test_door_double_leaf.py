"""A double door: two leaves meeting in one opening, hinged on both jambs, opening together to one
side. One machine drives both -- one openness, one open and close -- as a person uses one door."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from roqsim.config import load_config_from_dict
from roqsim.engine import Engine


def _built(tmp_path, extra=None):
    plugins = [{"door": {"leaves": 2, "width": 1.8, **(extra or {})}, "name": "door"}]
    engine = Engine(load_config_from_dict({"sim": {}, "components": plugins}, base_dir=tmp_path))
    engine.ctx.seed = 1
    engine.setup()
    engine.reset()
    return engine


def _id(engine, objtype, name):
    return mujoco.mj_name2id(engine.ctx.model, objtype, name)


def _angle(engine, joint):
    m, d = engine.ctx.model, engine.ctx.data
    return float(d.qpos[m.jnt_qposadr[_id(engine, mujoco.mjtObj.mjOBJ_JOINT, joint)]])


def _leaf_centre(engine, geom):
    return engine.ctx.data.geom_xpos[_id(engine, mujoco.mjtObj.mjOBJ_GEOM, geom)]


def test_two_leaves_of_half_the_width_meet_in_the_opening(tmp_path):
    engine = _built(tmp_path)
    for geom in ("leaf", "leaf_2"):
        gid = _id(engine, mujoco.mjtObj.mjOBJ_GEOM, geom)
        assert gid >= 0 and engine.ctx.model.geom_size[gid][0] == pytest.approx(0.45)
    a, b = _leaf_centre(engine, "leaf"), _leaf_centre(engine, "leaf_2")
    assert sorted([a[0], b[0]]) == [pytest.approx(-0.45, abs=1e-6), pytest.approx(0.45, abs=1e-6)]
    assert a[1] == pytest.approx(b[1])  # on the same face
    assert _id(engine, mujoco.mjtObj.mjOBJ_ACTUATOR, "hinge_pos") >= 0
    assert engine.ctx.entities.get("door").meta["leaves"] == 2


@pytest.mark.parametrize("swing", [1, -1])
def test_open_swings_both_leaves_to_the_same_side(tmp_path, swing):
    engine = _built(tmp_path, {"max_angle": 90, "swing": swing})
    engine.ctx.blackboard.require("machine:door").start("open")
    for _ in range(3000):
        engine.step()
    assert math.degrees(_angle(engine, "hinge")) == pytest.approx(90 * swing, abs=3)
    assert math.degrees(_angle(engine, "hinge_2")) == pytest.approx(-90 * swing, abs=3)
    a, b = _leaf_centre(engine, "leaf"), _leaf_centre(engine, "leaf_2")
    assert np.sign(a[1]) == np.sign(b[1]) == swing  # both stand out on the side it opens to
    reader = engine.ctx.blackboard.require("machine:door:openness")
    assert reader()[0] == pytest.approx(1.0, abs=0.03)


def test_a_door_homed_open_stands_with_both_leaves_open(tmp_path):
    engine = _built(tmp_path, {"max_angle": 90, "home": {"openness": 1.0}})
    for _ in range(500):
        engine.step()
    assert abs(math.degrees(_angle(engine, "hinge_2"))) == pytest.approx(90, abs=3)


@pytest.mark.parametrize(
    ("extra", "match"),
    [({"leaves": 3}, "'leaves' must be 1 or 2"), ({"leaf": False}, "no leaf to hang")],
)
def test_a_double_door_that_cannot_be_is_refused(tmp_path, extra, match):
    with pytest.raises(Exception, match=match):
        _built(tmp_path, extra)


def test_a_mesh_leaf_model_hangs_on_both_jambs(tmp_path):
    engine = _built(tmp_path, {"model": "door_glass"})
    names = [engine.ctx.model.body(b).name for b in range(engine.ctx.model.nbody)]
    assert "leaf_leaf" in names and "leaf_2_leaf" in names  # the model's own body, on each hinge


def _leaf_y_extent(engine, body_prefix):
    """The y extent, world frame, of the colliding geoms under the bodies named ``body_prefix``*."""
    m, d = engine.ctx.model, engine.ctx.data
    ys = []
    for g in range(m.ngeom):
        if not m.body(m.geom_bodyid[g]).name.startswith(body_prefix) or m.geom_contype[g] == 0:
            continue
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            v = m.mesh_vert[a : a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            ys += [v[:, 1].min(), v[:, 1].max()]
    return min(ys), max(ys)


@pytest.mark.parametrize("hinge_side", ["left", "right"])
def test_both_leaves_of_the_door_model_stand_in_one_plane(tmp_path, hinge_side):
    engine = _built(tmp_path, {"model": "door", "hinge_side": hinge_side})
    first = _leaf_y_extent(engine, "leaf_leaf")
    second = _leaf_y_extent(engine, "leaf_2_leaf")
    assert first == pytest.approx(second, abs=1e-4)


def test_leaves_of_the_door_model_open_past_each_other_and_keep_their_contacts(tmp_path):
    engine = _built(tmp_path, {"model": "door", "max_angle": 90})
    m = engine.ctx.model
    leaf_geoms = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("leaf")]
    assert any(m.geom_contype[g] == 1 and m.geom_conaffinity[g] == 1 for g in leaf_geoms)
    engine.ctx.blackboard.require("machine:door").start("open")
    for _ in range(3000):
        engine.step()
    assert math.degrees(_angle(engine, "hinge")) == pytest.approx(90, abs=3)


@pytest.mark.parametrize("model", ["door", "door_glass"])
@pytest.mark.parametrize("hinge_side", ["left", "right"])
def test_the_second_leaf_of_a_model_is_the_first_mirrored_whole(tmp_path, model, hinge_side):
    # every geom of a leaf, primitives (door_glass's hinge rail) as well as meshes, is mirrored
    # across the opening's centre into the second leaf
    engine = _built(tmp_path, {"model": model, "hinge_side": hinge_side})
    m, d = engine.ctx.model, engine.ctx.data

    def placed(prefix):
        return sorted(
            (
                round(float(d.geom_xpos[g][0]) * (-1 if prefix == "leaf_2_" else 1), 4),
                round(float(d.geom_xpos[g][1]), 4),
                round(float(d.geom_xpos[g][2]), 4),
                int(m.geom_type[g]),
            )
            for g in range(m.ngeom)
            if m.body(m.geom_bodyid[g]).name.startswith(prefix)
        )

    first, second = placed("leaf_leaf"), placed("leaf_2_")
    assert first and first == second


_PANEL = """<mujoco><worldbody>
  <body name="{root}"><geom type="box" size="0.45 0.02 1.0" pos="0.45 0 1.0"/>
    <body name="trim" pos="0.02 0 1.0"><geom type="box" size="0.02 0.03 0.9" {orient}/></body>
  </body>
</worldbody></mujoco>"""


def _panel(tmp_path, root="panel", orient=""):
    (tmp_path / "panel.xml").write_text(_PANEL.format(root=root, orient=orient))
    return str(tmp_path / "panel.xml")


def test_a_leaf_model_of_any_body_names_opens_as_a_double_door(tmp_path):
    # the leaves' bodies are kept from holding each other shut whatever the model names them
    engine = _built(tmp_path, {"model": _panel(tmp_path), "max_angle": 90})
    assert engine.ctx.model.nexclude == 9  # (hinge body, panel, trim) of one x those of the other
    engine.ctx.blackboard.require("machine:door").start("open")
    for _ in range(3000):
        engine.step()
    assert math.degrees(_angle(engine, "hinge")) == pytest.approx(90, abs=3)


@pytest.mark.parametrize(
    ("root", "orient", "match"),
    [("", "", "unnamed body"), ("panel", 'euler="0 0 30"', "oriented by mjORIENTATION_EULER")],
)
def test_a_leaf_model_that_cannot_be_mirrored_is_refused(tmp_path, root, orient, match):
    with pytest.raises(Exception, match=match):
        _built(tmp_path, {"model": _panel(tmp_path, root, orient)})


_LIT_PANEL = """<mujoco><worldbody>
  <body name="panel"><inertial pos="0.45 0 1.0" mass="20" diaginertia="2 2 0.5"/>
    <geom type="box" size="0.45 0.02 1.0" pos="0.45 0 1.0" mass="0"/>
    <light pos="0.8 0.1 1.9" dir="1 0 -1"/>
  </body>
</worldbody></mujoco>"""


def test_a_leaf_models_light_and_inertia_are_mirrored_with_it(tmp_path):
    (tmp_path / "lit.xml").write_text(_LIT_PANEL)
    engine = _built(tmp_path, {"model": str(tmp_path / "lit.xml")})
    m, d = engine.ctx.model, engine.ctx.data
    one, two = (_id(engine, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("leaf_panel", "leaf_2_panel"))
    assert d.xipos[two][0] == pytest.approx(-d.xipos[one][0], abs=1e-6)
    leaf_lights = [i for i in range(m.nlight) if m.light_bodyid[i] in (one, two)]
    lights = sorted(leaf_lights, key=lambda i: d.light_xpos[i][0])
    assert len(lights) == 2
    assert d.light_xpos[lights[0]][0] == pytest.approx(-d.light_xpos[lights[1]][0], abs=1e-6)
    assert d.light_xdir[lights[0]][0] == pytest.approx(-d.light_xdir[lights[1]][0], abs=1e-6)


_TILTED_PANEL = """<mujoco><worldbody>
  <body name="panel"><inertial pos="0.45 0 1.0" mass="20" fullinertia="2 2.5 1 0.3 0.2 0.1"/>
    <geom type="box" size="0.45 0.02 1.0" pos="0.45 0 1.0" mass="0"/>
    <site name="mark" type="capsule" size="0.01" fromto="0.1 0 0.5 0.8 0 1.5"/>
  </body>
</worldbody></mujoco>"""


def test_a_leaf_models_site_fromto_and_full_inertia_are_mirrored_with_it(tmp_path):
    (tmp_path / "tilted.xml").write_text(_TILTED_PANEL)
    engine = _built(tmp_path, {"model": str(tmp_path / "tilted.xml")})
    m, d = engine.ctx.model, engine.ctx.data
    one, two = (_id(engine, mujoco.mjtObj.mjOBJ_SITE, n) for n in ("leaf_mark", "leaf_2_mark"))
    assert d.site_xpos[two][0] == pytest.approx(-d.site_xpos[one][0], abs=1e-6)
    b1, b2 = (_id(engine, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("leaf_panel", "leaf_2_panel"))
    mirror = np.diag([-1.0, 1.0, 1.0])

    def world_inertia(b):
        r = d.ximat[b].reshape(3, 3)
        return r @ np.diag(m.body_inertia[b]) @ r.T

    np.testing.assert_allclose(world_inertia(b2), mirror @ world_inertia(b1) @ mirror, atol=1e-6)


def test_a_leaf_model_with_an_equality_or_actuator_is_refused(tmp_path):
    xml = _PANEL.format(root="panel", orient="").replace(
        "</worldbody>",
        '</worldbody><equality><connect body1="trim" body2="panel" anchor="0.1 0 0"/></equality>',
    )
    (tmp_path / "tied.xml").write_text(xml)
    with pytest.raises(Exception, match="holds equalities"):
        _built(tmp_path, {"model": str(tmp_path / "tied.xml")})


@pytest.mark.parametrize("model", [None, "door"])
def test_the_doors_entity_holds_both_leaves(tmp_path, model):
    from roqsim.presence import entity_geoms

    engine = _built(tmp_path, {"model": model} if model else {})
    m = engine.ctx.model
    entity = engine.ctx.entities.get("door")
    leaf_geoms = {g for g in range(m.ngeom) if "leaf" in m.body(m.geom_bodyid[g]).name}
    assert leaf_geoms and leaf_geoms <= set(entity_geoms(m, entity))
