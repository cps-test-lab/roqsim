# Copyright (C) 2026 Frederik Pasch
#
# SPDX-License-Identifier: Apache-2.0
"""scene-to-mjcf and mjcf-to-world give a world the backdrop of its sky (roqsim.sky), not black."""

from __future__ import annotations

import json

import mujoco
import pytest

from roqsim.sky import sky
from roqsim.world import ROOM_SKY
from roqsim_scenes.cli import mjcf_to_world, scene_to_mjcf

_OBJ = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"


def _skyboxes(model: mujoco.MjModel) -> list[int]:
    return [t for t in range(model.ntex) if model.tex_type[t] == mujoco.mjtTexture.mjTEXTURE_SKYBOX]


def _texel(model: mujoco.MjModel, t: int) -> list[float]:
    adr, n = int(model.tex_adr[t]), int(model.tex_nchannel[t])
    return [float(v) / 255 for v in model.tex_data[adr : adr + 3]] if n >= 3 else []


def _build(tmp_path, config: dict) -> mujoco.MjModel:
    (tmp_path / "meshes").mkdir()
    (tmp_path / "meshes" / "t.obj").write_text(_OBJ)
    manifest = {
        "name": "s",
        "bounds_min": [0.0, 0.0, 0.0],
        "bounds_max": [1.0, 1.0, 1.0],
        "objects": [{"name": "t", "mesh": "meshes/t.obj", "rgba": [1, 0, 0, 1]}],
    }
    (tmp_path / "scene.json").write_text(json.dumps(manifest))
    spec = scene_to_mjcf.build_spec(
        str(tmp_path / "scene.json"), config, [], scene_to_mjcf.UVScaler(prefix="t_"), None
    )
    return spec.compile()


def test_scene_to_mjcf_writes_the_backdrop_of_its_sky(tmp_path):
    model = _build(tmp_path, {})
    # The default fill (headlight ambient 0.3) and MuJoCo's default headlight diffuse (0.4).
    assert sky(model) == pytest.approx(0.7)
    (t,) = _skyboxes(model)
    assert _texel(model, t) == pytest.approx([0.7] * 3, abs=1 / 255)


def test_scene_to_mjcf_follows_the_fill_a_scene_gives(tmp_path):
    model = _build(tmp_path, {"light": {"fill": [0.1, 0.1, 0.1]}})
    (t,) = _skyboxes(model)
    assert _texel(model, t) == pytest.approx([0.5] * 3, abs=1 / 255)


_SOURCE = """<mujoco>
  {asset}
  <worldbody>
    <light name="sun" pos="0 0 5" dir="0 0 -1" ambient="0.1 0.1 0.1"/>
    <geom type="box" size="1 1 0.1" pos="0 0 0.1"/>
  </worldbody>
</mujoco>"""


def _world(tmp_path, asset: str = "") -> mujoco.MjModel:
    src = tmp_path / "src.xml"
    src.write_text(_SOURCE.format(asset=asset))
    out = tmp_path / "out" / "w.xml"
    mjcf_to_world.main(["--mjcf", str(src), "--out", str(out), "--headlight-ambient", "0.2"])
    return mujoco.MjModel.from_xml_path(str(out))


def test_mjcf_to_world_writes_the_backdrop_of_its_sky(tmp_path):
    model = _world(tmp_path)
    # Headlight ambient 0.2, its default diffuse 0.4, the source light's ambient 0.1.
    assert sky(model) == pytest.approx(0.7)
    (t,) = _skyboxes(model)
    assert _texel(model, t) == pytest.approx([0.7] * 3, abs=1 / 255)


def test_mjcf_to_world_keeps_a_skybox_of_the_sources_own(tmp_path):
    asset = (
        '<asset><texture name="night" type="skybox" builtin="flat" rgb1="0 0 0" rgb2="0 0 0"'
        ' width="8" height="48"/></asset>'
    )
    model = _world(tmp_path, asset)
    (t,) = _skyboxes(model)
    assert model.texture(t).name == "night"
    assert _texel(model, t) == pytest.approx([0.0] * 3)


def test_a_generated_scene_spawns_as_a_model_and_the_world_keeps_its_backdrop(tmp_path):
    from roqsim.config import load_config_from_dict
    from roqsim.engine import Engine

    src, out = tmp_path / "src.xml", tmp_path / "out" / "w.xml"
    src.write_text(_SOURCE.format(asset=""))
    mjcf_to_world.main(["--mjcf", str(src), "--out", str(out), "--no-ground-plane"])
    spawn = {"spawn_model": {"model": str(out), "motion": "static"}}
    engine = Engine(load_config_from_dict({"sim": {}, "components": [spawn]}))
    engine.setup()
    try:
        (t,) = _skyboxes(engine.ctx.model)
        assert _texel(engine.ctx.model, t) == pytest.approx([ROOM_SKY] * 3, abs=1 / 255)
    finally:
        engine.shutdown()
