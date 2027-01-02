"""The sky of a world (roqsim.sky): one number from the ambient, the ratio to a lamp, the backdrop."""

from __future__ import annotations

import math

import mujoco
import pytest

from roqsim import sky as sky_mod
from roqsim.sky import (
    SKY_RADIANCE,
    SKY_TO_LAMP,
    add_backdrop,
    backdrop_rgb,
    has_skybox,
    sky,
    sky_of_spec,
)

WORLD = """
<mujoco>
  <visual><headlight ambient="0.2 0.3 0.4" diffuse="0.1 0.1 0.4"/></visual>
  <worldbody>
    <light name="a" pos="0 0 3" ambient="0.1 0.1 0.1" diffuse="0.5 0.5 0.5"/>
    <light name="b" pos="1 0 3" ambient="0.3 0 0"/>
    <light name="off" pos="2 0 3" ambient="1 1 1" active="false"/>
    <geom type="plane" size="1 1 0.1"/>
  </worldbody>
</mujoco>
"""


def test_the_sky_is_the_headlight_and_the_active_lights_ambient():
    spec = mujoco.MjSpec.from_string(WORLD)
    # headlight ambient 0.3 + headlight diffuse 0.2 + light a 0.1 + light b 0.1; the inactive light
    # counts nothing.
    assert sky(spec.compile()) == pytest.approx(0.7)
    assert sky_of_spec(spec) == pytest.approx(0.7)


def test_a_headlight_that_is_off_counts_nothing():
    spec = mujoco.MjSpec.from_string(WORLD.replace("<headlight ", '<headlight active="0" '))
    assert sky(spec.compile()) == pytest.approx(0.2)
    assert sky_of_spec(spec) == pytest.approx(0.2)


@pytest.mark.parametrize("held_by", ["<freejoint/>", "mocap"])
def test_a_light_on_what_moves_is_no_part_of_the_sky(held_by):
    mocap = ' mocap="true"' if held_by == "mocap" else ""
    joint = "" if mocap else held_by
    robot = (
        f'<body name="robot"{mocap}>{joint}<geom size="0.1"/><body name="head"><geom size="0.1"/>'
        '<light name="headlamp" ambient="0.4 0.4 0.4"/></body></body>'
    )
    spec = mujoco.MjSpec.from_string(WORLD.replace("</worldbody>", robot + "</worldbody>"))
    assert sky_of_spec(spec) == pytest.approx(0.7)
    assert sky(spec.compile()) == pytest.approx(0.7)


def test_mujocos_default_headlight_is_a_sky_of_one_half():
    spec = mujoco.MjSpec.from_string("<mujoco><worldbody/></mujoco>")
    assert sky(spec.compile()) == pytest.approx(0.5)
    assert sky_of_spec(spec) == pytest.approx(0.5)


def test_the_ratio_to_a_lamp_is_a_domes_pi_l_against_the_lamps_illuminance():
    # A dome of 1000 cd/m² per unit gives an open face pi x 1000 lx; a lamp of diffuse 1 gives 3000 lx.
    assert SKY_TO_LAMP == pytest.approx(math.pi * 1000.0 / 3000.0)
    # The bake keeps it: an open face under its sky gets pi x SKY_RADIANCE W/m² per unit, against the
    # lamp's 3 W/m².
    assert math.pi * SKY_RADIANCE / sky_mod.LAMP_W_M2 == pytest.approx(SKY_TO_LAMP)
    assert SKY_RADIANCE == pytest.approx(1.0)


@pytest.mark.parametrize(("s", "grey"), [(0.0, 0.0), (0.67, 0.67), (1.4, 1.0), (-0.1, 0.0)])
def test_the_backdrop_is_a_neutral_grey_of_the_sky(s, grey):
    assert backdrop_rgb(s) == pytest.approx([grey] * 3)


def test_a_backdrop_is_added_as_a_flat_skybox_of_the_specs_sky():
    spec = mujoco.MjSpec.from_string(WORLD)
    assert not has_skybox(spec)
    assert add_backdrop(spec)
    (tex,) = [t for t in spec.textures if t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX]
    assert tex.builtin == mujoco.mjtBuiltin.mjBUILTIN_FLAT
    assert list(tex.rgb1) == pytest.approx([0.7] * 3)
    assert list(tex.rgb2) == pytest.approx([0.7] * 3)
    spec.compile()


def test_a_backdrop_follows_an_ambient_changed_after_it():
    spec = mujoco.MjSpec.from_string(WORLD)
    add_backdrop(spec)
    spec.visual.headlight.ambient = [0.0, 0.0, 0.0]
    assert add_backdrop(spec)
    (tex,) = spec.textures
    assert list(tex.rgb1) == pytest.approx([0.4] * 3)


def test_a_texture_of_the_worlds_own_with_the_backdrops_name_does_not_stop_the_backdrop():
    spec = mujoco.MjSpec.from_string(
        WORLD.replace(
            "<worldbody>",
            '<asset><texture name="roqsim_sky" type="2d" builtin="flat" width="8" height="8"/></asset>'
            "<worldbody>",
        )
    )
    assert add_backdrop(spec)
    assert [t.name for t in spec.textures] == ["roqsim_sky", "roqsim_sky_2"]
    assert add_backdrop(spec)  # written anew, not kept as a skybox of the world's own
    assert [t.name for t in spec.textures] == ["roqsim_sky", "roqsim_sky_2"]
    spec.compile()


def test_a_skybox_of_the_worlds_own_is_kept():
    spec = mujoco.MjSpec.from_string(
        WORLD.replace(
            "<worldbody>",
            '<asset><texture name="night" type="skybox" builtin="flat" rgb1="0 0 0" rgb2="0 0 0"'
            ' width="8" height="8"/></asset><worldbody>',
        )
    )
    assert has_skybox(spec)
    assert not add_backdrop(spec)
    assert [t.name for t in spec.textures] == ["night"]
