"""link_tf: an entity's moving links as live transforms, each in its parent link.

Checked on a synthetic robot with a wheel (hinge), a suspension (slide), a gimbal (ball), a fixed
plate and a nested entity's arm: every jointed link of the robot and nothing else, each pose its
parent's view of it, names without the spawn prefix or as ``links`` renames them.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from roqsim.context import Entity, SimContext
from roqsim.plugins.link_tf import LinkTfPlugin
from roqsim.types import Transforms

SCENE = """
<mujoco model="link_tf_test">
  <worldbody>
    <body name="r_base_link" pos="0 0 0.5">
      <freejoint/>
      <geom type="box" size="0.2 0.2 0.1" mass="5"/>
      <body name="r_wheel" pos="0 0.25 0">
        <joint name="r_wheel_joint" type="hinge" axis="0 1 0"/>
        <geom type="cylinder" size="0.05 0.02" mass="0.2"/>
      </body>
      <body name="r_suspension" pos="0 -0.25 0">
        <joint name="r_drop_joint" type="slide" axis="0 0 1"/>
        <geom type="box" size="0.02 0.02 0.02" mass="1.0"/>
        <body name="r_gimbal" pos="0.3 0 0">
          <joint name="r_gimbal_joint" type="ball"/>
          <geom type="sphere" size="0.02" mass="0.01"/>
        </body>
      </body>
      <body name="r_plate" pos="0 0 0.12">
        <geom type="box" size="0.1 0.1 0.01" mass="0.1"/>
        <body name="r_mast" pos="0.05 0 0.03" euler="0 0 90">
          <geom type="box" size="0.01 0.01 0.01" mass="0.05"/>
          <body name="r_flag" pos="0 0 0.2">
            <joint name="r_flag_joint" type="hinge" axis="0 0 1"/>
            <geom type="box" size="0.05 0.005 0.03" mass="0.05"/>
          </body>
        </body>
      </body>
      <body name="a_base" pos="0.1 0 0.15">
        <geom type="box" size="0.05 0.05 0.05" mass="0.5"/>
        <body name="a_link1" pos="0 0 0.1">
          <joint name="a_joint1" type="hinge" axis="0 0 1"/>
          <geom type="capsule" size="0.02 0.05" mass="0.2"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def _plugin(**cfg):
    model = mujoco.MjModel.from_xml_string(SCENE)
    data = mujoco.MjData(model)
    data.qpos[model.jnt_qposadr[model.joint("r_wheel_joint").id]] = 0.7
    data.qpos[model.jnt_qposadr[model.joint("r_drop_joint").id]] = 0.02
    mujoco.mj_forward(model, data)
    ctx = SimContext(config={})
    ctx.model, ctx.data = model, data
    ctx.entities.add(Entity(name="robot", kind="robot", body="r_base_link", meta={"prefix": "r_"}))
    ctx.entities.add(Entity(name="arm", kind="robot", body="a_base", meta={"prefix": "a_"}))
    plugin = LinkTfPlugin(dict(cfg), entity="robot")
    assert plugin.validate_config(dict(cfg)) == []
    plugin.configure(ctx)
    plugin.register_endpoints(ctx)
    return ctx, plugin


def _links(ctx) -> dict:
    ep = next(e for e in ctx.interface.all() if e.name == "links")
    value = ep.read()
    assert isinstance(value, Transforms)
    return {(t.parent, t.child): t for t in value.transforms}


def test_every_jointed_link_of_the_robot_and_nothing_else():
    ctx, _ = _plugin()
    assert set(_links(ctx)) == {
        ("base_link", "wheel"),
        ("base_link", "suspension"),
        ("suspension", "gimbal"),
        ("base_link", "flag"),
    }


def test_each_link_is_its_parents_view_of_it():
    ctx, _ = _plugin()
    links = _links(ctx)
    wheel = links[("base_link", "wheel")]
    np.testing.assert_allclose(wheel.translation, [0.0, 0.25, 0.0], atol=1e-12)
    w, _x, y, _z = wheel.rotation
    assert 2 * math.atan2(y, w) == pytest.approx(0.7)  # turned 0.7 rad about its axle
    drop = links[("base_link", "suspension")]
    np.testing.assert_allclose(drop.translation, [0.0, -0.25, 0.02], atol=1e-12)


def test_the_robots_tilt_does_not_reach_a_links_pose():
    ctx, _ = _plugin()
    before = _links(ctx)[("base_link", "wheel")]
    m, d = ctx.model, ctx.data
    d.qpos[3:7] = [math.cos(0.2), math.sin(0.2), 0.0, 0.0]  # the base rolled 0.4 rad
    mujoco.mj_forward(m, d)
    after = _links(ctx)[("base_link", "wheel")]
    np.testing.assert_allclose(after.translation, before.translation, atol=1e-12)
    np.testing.assert_allclose(after.rotation, before.rotation, atol=1e-12)


def test_links_renames_a_link_and_its_parent():
    ctx, _ = _plugin(links={"base_link": "body", "wheel": "left_wheel"})
    assert ("body", "left_wheel") in _links(ctx)


def test_a_rename_of_nothing_is_refused():
    with pytest.raises(RuntimeError, match="'plate'"):
        _plugin(links={"plate": "deck"})


def test_two_links_under_one_name_are_refused():
    plugin = LinkTfPlugin({}, entity="robot")
    assert plugin.validate_config({"links": {"wheel": "x", "suspension": "x"}}) != []


def test_the_endpoint_goes_on_tf():
    ctx, _ = _plugin()
    ep = next(e for e in ctx.interface.all() if e.name == "links")
    assert ep.backend["ros2"] == {"tf": True}


def test_a_link_below_fixed_bodies_hangs_from_the_nearest_published_one():
    # flag's parents, mast and plate, carry no joint and are not published: flag is placed in
    # base_link, through both, so the chain still reaches the root.
    ctx, _ = _plugin()
    flag = _links(ctx)[("base_link", "flag")]
    # plate at z 0.12, mast 0.05 ahead and 0.03 up, turned 90 deg about z, flag 0.2 above the mast.
    np.testing.assert_allclose(flag.translation, [0.05, 0.0, 0.35], atol=1e-9)
    w, _x, _y, z = flag.rotation
    assert 2 * math.atan2(z, w) == pytest.approx(math.pi / 2)
