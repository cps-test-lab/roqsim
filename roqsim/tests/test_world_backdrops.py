"""No world roqsim ships or builds draws MuJoCo's black void: each has the backdrop of its sky.

A world's sky is its ambient (:mod:`roqsim.sky`); the backdrop is a skybox of its grey. A world that
wants another backdrop declares its own skybox, so the check here is that every world has one.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml
from installed_requirements import ROOT, not_testable

from roqsim.config import load_config_from_dict
from roqsim.engine import Engine
from roqsim.rendering import FrameRenderer
from roqsim.sky import BACKDROP_TEXTURE, backdrop_rgb, sky, sky_of_spec
from roqsim.world import world_file


def _skybox_texel(model: mujoco.MjModel) -> np.ndarray:
    (t,) = [t for t in range(model.ntex) if model.tex_type[t] == mujoco.mjtTexture.mjTEXTURE_SKYBOX]
    adr = int(model.tex_adr[t])
    return np.asarray(model.tex_data[adr : adr + 3], float) / 255


def _engine(components: list) -> Engine:
    engine = Engine(load_config_from_dict({"sim": {}, "components": components}))
    engine.setup()
    return engine


def test_the_empty_room_draws_the_grey_of_its_sky_above_its_walls():
    engine = _engine([])
    model, data = engine.ctx.model, engine.ctx.data
    # Headlight ambient 0.25 and diffuse 0.3, the ceiling light's ambient 0.12.
    assert sky(model) == pytest.approx(0.67)
    assert _skybox_texel(model) == pytest.approx([0.67] * 3, abs=1 / 255)
    mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.0, 0.0, 5.0]
    cam.distance, cam.azimuth, cam.elevation = 4.0, 0.0, 60.0  # from 1.5 m up, looking up
    frame = FrameRenderer(model, 64, 48, camera=cam).render(data)
    sky_pixels = frame.reshape(-1, 3).astype(float)  # nothing but sky above the walls
    assert np.abs(sky_pixels - 0.67 * 255).max() <= 1.5
    engine.shutdown()


def test_a_heightfield_world_has_the_backdrop_of_its_sky():
    engine = _engine([{"heightfield": {"size": [10.0, 10.0], "height": 1.0, "resolution": 16}}])
    model = engine.ctx.model
    assert _skybox_texel(model) == pytest.approx([min(sky(model), 1.0)] * 3, abs=1 / 255)
    engine.shutdown()


def test_a_mesh_drawn_alone_has_the_backdrop_of_its_sky(tmp_path):
    from roqsim.mesh_preview import build_mesh_scene

    obj = tmp_path / "t.obj"
    obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n")
    model = build_mesh_scene(str(obj))
    assert _skybox_texel(model) == pytest.approx([sky(model)] * 3, abs=1 / 255)


def _shipped_mjcf_worlds() -> list[str]:
    worlds = set()
    for path in ROOT.glob("*/src/*/worlds/*.yaml"):
        if not (ROOT / path.relative_to(ROOT).parts[0] / "pyproject.toml").is_file():
            continue
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        name = (doc.get("sim") or {}).get("world")
        try:
            mjcf = world_file(name, path.parent)
        except (FileNotFoundError, KeyError):
            continue
        if mjcf:
            worlds.add(str(Path(mjcf).resolve().relative_to(ROOT.resolve())))
    return sorted(worlds)


@pytest.mark.parametrize("mjcf", _shipped_mjcf_worlds())
def test_every_shipped_world_mjcf_has_the_backdrop_of_its_sky(mjcf):
    if why := not_testable(Path(mjcf).parts[0]):
        pytest.skip(f"{mjcf}: {why}")
    spec = mujoco.MjSpec.from_file(str(ROOT / mjcf))
    boxes = [t for t in spec.textures if t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX]
    assert boxes, (
        f"{mjcf} declares no skybox and draws black: give it its sky's backdrop "
        "(roqsim.sky.add_backdrop, or a generator that writes it)"
    )
    if boxes[0].name == BACKDROP_TEXTURE:  # written by roqsim; a skybox of its own is as it likes
        assert list(boxes[0].rgb1) == pytest.approx(backdrop_rgb(sky_of_spec(spec)), abs=1e-4)
