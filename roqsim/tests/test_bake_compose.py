# Copyright (C) 2026 Frederik Pasch
#
# SPDX-License-Identifier: Apache-2.0
"""``baked_lighting`` at load, against a synthetic bake (no Blender): a missing or stale bake draws the
world unbaked and says so, ``require`` stops it, a fitting one is composed into the model -- the light
times the model's own colour divided by the rig -- with the geoms still colliding and met by rays."""

from __future__ import annotations

import json
import math
import tempfile
import textwrap
from pathlib import Path

import mujoco
import numpy as np
import pytest
from test_bake_export import room

from roqsim import conditions
from roqsim.bake.analysis import analyse_spec
from roqsim.bake.settings import PRESETS, rig_light
from roqsim.bake.store import EntityMaps, bake_meta, encode_entity, read_meta, write
from roqsim.config import load_config
from roqsim.engine import Engine
from roqsim.plugin import PluginError
from roqsim.presence import WINDOW_GEOM_GROUP


def grid_uv(n: int) -> np.ndarray:
    """A lightmap layout of *n* triangles, each in a cell of its own grid, a margin around it."""
    g = math.ceil(math.sqrt(n))
    cell = 1.0 / g
    base = np.array([[0.15, 0.15], [0.85, 0.15], [0.15, 0.85]]) * cell
    i = np.arange(n)
    off = np.stack([(i % g) * cell, (i // g) * cell], 1)
    return (off[:, None, :] + base[None]).astype(np.float32)


def write_world(tmp_path, xml=None, **component):
    (tmp_path / "room.xml").write_text(xml or room())
    comp = json.dumps(component or {})
    (tmp_path / "room.yaml").write_text(
        textwrap.dedent(
            f"""
            sim: {{world: room.xml}}
            components:
              - baked_lighting: {comp}
            """
        ).lstrip()
    )
    return tmp_path / "room.yaml"


def synthetic_bake(world, light=1.0, exposure=1.0):
    """A bake of *world* whose light is *light* everywhere, laid out on a grid, written where the
    world's component reads it."""
    cfg = load_config(str(world))
    spec = mujoco.MjSpec.from_file(str(world.parent / "room.xml"))
    analysis, _ = analyse_spec(spec, PRESETS["default"])
    files, entries = {}, {}
    for name, ent in analysis.export.entities.items():
        s = ent.size
        maps = EntityMaps(
            light=np.full((s, s, 3), light, np.float32),
            indirect=np.zeros((s // 4, s // 4), np.float32),
            ao=np.ones((s // 4, s // 4), np.float32),
            uv=grid_uv(len(ent.pos)),
            geom=ent.geom,
            flip=np.zeros(len(ent.pos), bool),
        )
        f, entry = encode_entity(name, maps)
        entry["class"] = ent.cls
        files.update(f)
        entries[name] = entry
    meta = bake_meta(analysis, entries, exposure, {"baked_at": "test", "device": "none"})
    root = world.parent / "room.bake"
    write(root, meta, files)
    assert cfg is not None
    return root


def loaded(world, **kw):
    engine = Engine(load_config(str(world), kw or None), preview=True)
    engine.setup()
    return engine


def codes(engine):
    return [c["code"] for c in engine.ctx.conditions]


def test_a_missing_bake_draws_the_world_unbaked_and_says_how_to_bake_it(tmp_path):
    world = write_world(tmp_path)
    engine = loaded(world)
    try:
        (c,) = engine.ctx.conditions
        assert c["code"] == "bake_missing" and c["level"] == "warning"
        assert c["fix"] == f"roqsim bake {world.resolve()}"
        assert str(tmp_path / "room.bake") in c["message"]
        m = engine.ctx.model
        assert not any(m.geom(i).name.endswith("__baked") for i in range(m.ngeom))
        assert conditions.of_model(m) == [c]  # and the model carries it to every record
    finally:
        engine.shutdown()


def test_require_stops_a_world_whose_bake_is_missing(tmp_path):
    world = write_world(tmp_path, require=True)
    with pytest.raises(PluginError, match="roqsim bake"):
        loaded(world)


def test_a_fitting_bake_is_composed(tmp_path):
    world = write_world(tmp_path)
    synthetic_bake(world, light=1.0, exposure=1.0)
    engine = loaded(world)
    try:
        assert codes(engine) == ["bake_used"]
        m = engine.ctx.model
        wall = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "wall_e")
        visual = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "wall_e__baked")
        # The geom itself still collides and is met by rays; it is no longer drawn by default.
        assert m.geom_group[wall] == 3 and m.geom_contype[wall] == 1
        # Its bake is drawn in the window group: drawn, passed by rays, colliding with nothing.
        assert m.geom_group[visual] == WINDOW_GEOM_GROUP and m.geom_contype[visual] == 0
        assert m.geom_conaffinity[visual] == 0
        # And it is recorded as drawing the geom, for what labels a geom by its name.
        from roqsim.bake.compose import baked_sources

        assert baked_sources(m)[visual] == wall
        # The run-time rig replaces the world's lights: a key and three fills, no headlight.
        assert m.nlight == 4 and m.vis.headlight.active == 0
        assert m.light_castshadow[0] and not any(m.light_castshadow[1:])
        # Every baked geom and the light source throw no shadow of their own.
        assert not m.geom_castshadow[visual]
        assert not m.geom_castshadow[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "light_panel")]
        assert m.geom_castshadow[wall]
    finally:
        engine.shutdown()


def _tile(engine, ename):
    """An entity's composed texture: its tile on its atlas page."""
    from roqsim.plugins.baked_lighting import BakedLightingPlugin

    (plugin,) = [p for p in engine.plugins if isinstance(p, BakedLightingPlugin)]
    entry = plugin.compose_stats["entities"][ename]
    pi, x, y = entry["tile"]
    m = engine.ctx.model
    t = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TEXTURE, f"baked_atlas{pi}")
    w, h, a = int(m.tex_width[t]), int(m.tex_height[t]), int(m.tex_adr[t])
    page = np.asarray(m.tex_data[a : a + w * h * 3]).reshape(h, w, 3)
    C = entry["size"]
    return page[y : y + C, x : x + C]


def test_the_composed_texture_is_the_bake_divided_by_the_rig(tmp_path):
    """Light 1 at exposure 1 on the floor (grey 0.8, facing up, where the rig's light is 1): MuJoCo
    multiplies the texel by 1 and must draw the floor's own grey."""
    world = write_world(tmp_path)
    synthetic_bake(world, light=1.0, exposure=1.0)
    engine = loaded(world)
    try:
        data = _tile(engine, "floor")
        texels = data[data.sum(-1) > 0]
        assert rig_light(np.array([0.0, 0.0, 1.0])) == pytest.approx(1.0)
        assert np.median(texels[:, 0]) == pytest.approx(round(0.8 * 255), abs=1)
        # A wall faces sideways, where the rig's light is about 0.75: its texels are divided by it.
        shell = _tile(engine, "shell")
        assert np.max(shell) > round(0.6 * 255) + 5  # grey 0.6 brightened by the division
    finally:
        engine.shutdown()


def test_a_stale_bake_draws_unbaked_and_says_what_changed(tmp_path):
    world = write_world(tmp_path)
    synthetic_bake(world)
    (tmp_path / "room.xml").write_text(room(wall_x=2.3))
    engine = loaded(world)
    try:
        (c,) = engine.ctx.conditions
        assert c["code"] == "bake_stale" and "wall_e" in c["message"]
        assert c["details"]["changed"] == ["wall_e"]
        m = engine.ctx.model
        assert not any(m.geom(i).name.endswith("__baked") for i in range(m.ngeom))
    finally:
        engine.shutdown()


def test_require_stops_a_world_whose_bake_is_stale(tmp_path):
    world = write_world(tmp_path, require=True)
    synthetic_bake(world)
    (tmp_path / "room.xml").write_text(room(wall_x=2.3))
    with pytest.raises(PluginError, match="stale"):
        loaded(world)


def test_other_settings_make_it_stale(tmp_path):
    world = write_world(tmp_path, samples=128)
    synthetic_bake(world)  # baked at the preset's 64
    engine = loaded(world)
    try:
        (c,) = engine.ctx.conditions
        assert c["code"] == "bake_stale" and "samples" in c["message"]
    finally:
        engine.shutdown()


def test_a_removed_ceiling_draws_the_rest_baked(tmp_path):
    world = write_world(tmp_path)
    synthetic_bake(world)
    # The ceiling plugin removes it in `build`, before baked_lighting sees the world.
    world.write_text(world.read_text() + "  - ceiling: {keep: false, above_z: 2.495}\n")
    engine = loaded(world)
    try:
        assert codes(engine) == ["bake_partial", "bake_used"]
        partial = engine.ctx.conditions[0]
        assert partial["level"] == "info" and partial["details"]["missing"] == ["ceiling"]
    finally:
        engine.shutdown()


def test_a_robot_in_the_world_keeps_its_bake(tmp_path):
    world = write_world(tmp_path)
    synthetic_bake(world)
    # Its headlamp's ambient is no part of the world's sky, so the bake's light is the same.
    robot = (
        '<body name="bot" pos="0 1 0.2"><freejoint/><geom name="bot" type="box" size="0.2 0.2 0.1"/>'
        '<light name="headlamp" ambient="0.4 0.4 0.4"/></body>'
    )
    (tmp_path / "room.xml").write_text(room(extra=robot))
    engine = loaded(world)
    try:
        assert codes(engine) == ["bake_used"]
    finally:
        engine.shutdown()


def test_the_bake_is_kept_beside_the_mjcf_and_reads_back(tmp_path):
    world = write_world(tmp_path)
    root = synthetic_bake(world)
    assert root == tmp_path / "room.bake"
    meta = read_meta(root)
    assert meta["format"] == 1 and set(meta["entities"]) == {"floor", "shell", "P"}
    for entry in meta["entities"].values():
        for f in entry["files"]:
            assert (root / f).is_file()


def test_a_world_that_sets_the_bakes_sky_is_refused_saying_what_to_set(tmp_path):
    """The bake's sky is the world's ambient (roqsim.sky); a ``sky`` key would light the bake alone."""
    with pytest.raises(PluginError, match="the bake's sky is the world's ambient"):
        loaded(write_world(tmp_path, sky=20))


def test_a_baked_worlds_sky_is_the_one_it_was_baked_with_not_its_rigs(tmp_path):
    from roqsim.sky import sky

    world = write_world(tmp_path)
    unbaked = loaded(world)
    had = sky(unbaked.ctx.model)
    unbaked.shutdown()
    synthetic_bake(world)
    engine = loaded(world)
    try:
        assert codes(engine) == ["bake_used"]
        m = engine.ctx.model
        # The rig's own ambient is another number: read from its lights, the sky would be that.
        assert sum(float(np.mean(a)) for a in m.light_ambient) != pytest.approx(had)
        assert sky(m) == pytest.approx(had)
    finally:
        engine.shutdown()


def test_a_composed_texture_reads_back_byte_for_byte(tmp_path):
    from roqsim.bake.store import composed_digest, composed_file, encode_composed, read_composed

    img = np.random.default_rng(3).integers(0, 256, (48, 48, 3), dtype=np.uint8)
    img[:5] = 0  # the empty texels between islands
    data = encode_composed(img)
    (tmp_path / composed_file("P")).write_bytes(data)
    entry = {"file": composed_file("P"), "size": 48, "digest": composed_digest(data)}
    back = read_composed(tmp_path, "P", entry)
    assert back.tobytes() == img.tobytes()


def test_a_composed_texture_of_another_size_or_none_is_said(tmp_path):
    from roqsim.bake.store import (
        BakeError,
        composed_digest,
        composed_file,
        encode_composed,
        read_composed,
    )

    small = encode_composed(np.zeros((16, 16, 3), np.uint8))
    entry = {"file": composed_file("P"), "size": 32, "digest": composed_digest(small)}
    with pytest.raises(BakeError, match="missing from the bake"):
        read_composed(tmp_path, "P", entry)
    (tmp_path / composed_file("P")).write_bytes(small)
    with pytest.raises(BakeError, match="16x16, not 32x32"):
        read_composed(tmp_path, "P", entry)
    (tmp_path / composed_file("P")).write_bytes(b"not an image")
    with pytest.raises(BakeError, match="not the file its bake.json was written with"):
        read_composed(tmp_path, "P", entry)
    with pytest.raises(BakeError, match="not an image"):
        read_composed(tmp_path, "P", {**entry, "digest": composed_digest(b"not an image")})


def test_a_rewritten_bake_keeps_only_the_composed_textures_it_lists(tmp_path):
    root = tmp_path / "w.bake"
    write(
        root, {"format": 1}, {"a.light.png": b"a", "a.composed.webp": b"x", "b.composed.webp": b"y"}
    )
    write(root, {"format": 1}, {"a.light.png": b"a", "a.composed.webp": b"x"})
    assert sorted(p.name for p in root.iterdir()) == ["a.composed.webp", "a.light.png", "bake.json"]
    write(root, {"format": 1}, {"a.light.png": b"a"})
    assert sorted(p.name for p in root.iterdir()) == ["a.light.png", "bake.json"]


def test_a_world_without_an_mjcf_must_name_the_path(tmp_path):
    (tmp_path / "w.yaml").write_text(
        "sim: {world: empty_room}\ncomponents:\n  - baked_lighting: {}\n"
    )
    with pytest.raises(PluginError, match="path:"):
        loaded(tmp_path / "w.yaml")


def test_moving_shadows_off_leaves_the_key_without_a_shadow(tmp_path):
    world = write_world(tmp_path, moving_shadows=False)
    synthetic_bake(world)
    engine = loaded(world)
    try:
        assert not any(engine.ctx.model.light_castshadow)
    finally:
        engine.shutdown()


def test_the_config_is_checked():
    from roqsim.plugins.baked_lighting import BakedLightingPlugin

    errors = BakedLightingPlugin({}).config_errors(
        {"quality": "ultra", "lights": "sun", "texels_per_m": {"walls": 3}, "emitters": [{"x": 1}]}
    )
    text = " ".join(errors)
    assert (
        "quality" in text
        and "lights" in text
        and "texels_per_m.walls" in text
        and "emitters[0]" in text
    )


def test_a_renderer_that_does_not_draw_the_bake_is_refused_at_load(tmp_path):
    """A world drawn baked holds its light in its textures, divided by the classic renderer's rig: a
    renderer that lights it itself (Filament) would light it twice, so a camera of one is refused."""
    from roqsim.rendering import RenderService

    world = write_world(tmp_path)
    synthetic_bake(world)
    engine = loaded(world)
    try:
        model = engine.ctx.model
        for name, refused in (("mujoco", False), ("filament", True)):
            service = RenderService(model, renderer=name)
            service.view("c", camera=-1, width=32, height=24)
            if refused:
                with pytest.raises(PluginError, match="does not draw baked lighting"):
                    service.check()
            else:
                service.check()
    finally:
        engine.shutdown()
    # Unbaked, the same world is any renderer's.
    (tmp_path / "unbaked").mkdir()
    engine = loaded(write_world(tmp_path / "unbaked"))
    try:
        service = RenderService(engine.ctx.model, renderer="filament")
        service.view("c", camera=-1, width=32, height=24)
        service.check()
    finally:
        engine.shutdown()


def test_a_bake_missing_a_map_draws_the_world_unbaked_and_whole(tmp_path):
    """A map that cannot be read leaves the world as it was, drawn unbaked with a warning; nothing of
    the bake is half composed into it."""
    world = write_world(tmp_path)
    root = synthetic_bake(world)
    next(root.glob("shell.light.png")).unlink()
    engine = loaded(world)
    try:
        assert codes(engine) == ["bake_stale"]
        assert "cannot be read" in engine.ctx.conditions[0]["message"]
        m = engine.ctx.model
        assert not any(m.geom(i).name.endswith("__baked") for i in range(m.ngeom))
        assert all(m.geom_group[i] != 3 or m.geom(i).name == "collider" for i in range(m.ngeom))
    finally:
        engine.shutdown()


def test_an_unnamed_fixture_is_a_light_source_of_its_own(tmp_path):
    """A source is named by its geom's key, as every baked geom is: two unnamed fixtures are two
    sources, and each glows and casts no shadow when the world is drawn baked."""
    unnamed = '<geom type="box" size="0.2 0.2 0.01" pos="{x} 1 2.48" material="glow"/>'
    xml = room(panel=False, extra=unnamed.format(x=-1) + unnamed.format(x=1))
    world = write_world(tmp_path, xml=xml)
    synthetic_bake(world)
    engine = loaded(world)
    try:
        assert codes(engine) == ["bake_used"]
        m = engine.ctx.model
        glow = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "glow")
        fixtures = [g for g in range(m.ngeom) if not m.geom(g).name and m.geom_size[g][0] == 0.2]
        assert len(fixtures) == 2
        for g in fixtures:
            assert not m.geom_castshadow[g] and m.geom_matid[g] != glow
    finally:
        engine.shutdown()
    spec = mujoco.MjSpec.from_file(str(tmp_path / "room.xml"))
    analysis, _ = analyse_spec(spec, PRESETS["default"])
    keys = [s["geom"] for s in analysis.light["emitters"]]
    assert len(keys) == 2 and len(set(keys)) == 2 and all("#" in k for k in keys)


def test_a_robot_s_lamp_stays_when_the_world_is_drawn_baked(tmp_path):
    world = write_world(tmp_path)
    synthetic_bake(world)
    robot = (
        '<body name="bot" pos="0 1 0.2"><freejoint/><geom name="bot" type="box" size="0.2 0.2 0.1"/>'
        '<light name="bot/headlamp" pos="0.2 0 0" dir="1 0 0"/></body>'
    )
    (tmp_path / "room.xml").write_text(room(extra=robot))
    engine = loaded(world)
    try:
        assert codes(engine) == ["bake_used"]
        m = engine.ctx.model
        assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_LIGHT, "bot/headlamp") >= 0
        assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_LIGHT, "lamp") < 0  # the world's, replaced
    finally:
        engine.shutdown()


@pytest.mark.parametrize(
    "extra, name",
    [
        (
            '<geom name="wall_e__baked" type="box" size=".05 .05 .05" pos="0 -1.5 0.05" group="3"/>',
            "wall_e__baked",
        ),
        ("", "baked_atlas0"),  # a material of the world named as an atlas page's
        (
            '<body name="bot" pos="0 1 0.2"><freejoint/><geom type="box" size=".1 .1 .1"/>'
            '<light name="baked_key"/></body>',
            "baked_key",
        ),
    ],
    ids=["geom", "material", "light"],
)
def test_a_name_the_bake_would_add_that_the_world_has_draws_it_unbaked(tmp_path, extra, name):
    """Every name compose adds is checked before the spec changes: a world that has one is drawn
    unbaked, the warning naming it, rather than failing to compile."""
    xml = room(extra=extra)
    if name == "baked_atlas0":
        xml = xml.replace("<asset>", '<asset><material name="baked_atlas0"/>', 1)
    world = write_world(tmp_path, xml=xml)
    synthetic_bake(world)
    engine = loaded(world)
    try:
        assert codes(engine) == ["bake_stale"]
        assert repr(name) in engine.ctx.conditions[0]["message"]
        m = engine.ctx.model
        assert m.geom_group[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "wall_e")] != 3
    finally:
        engine.shutdown()


def test_to_srgb_is_safe_when_a_second_thread_meets_the_tables_being_built(monkeypatch):
    """compose_entity runs in a thread pool, so two threads can meet in to_srgb's first use. One is held inside
    the tables' construction while another calls to_srgb: it must get a full table, not one still unbuilt."""
    import threading

    from roqsim.bake import compose

    monkeypatch.setattr(compose, "_LUTS", None)
    real = compose.linear_to_srgb
    calls, errors = [], []

    def other():
        try:
            compose.to_srgb(np.array([0.0, 0.5, 1.0], np.float32))
        except Exception as e:  # noqa: BLE001  (the failure under test)
            errors.append(e)

    def held(x):
        calls.append(1)
        if len(calls) == 1:
            t = threading.Thread(target=other)
            t.start()
            t.join()
        return real(x)

    monkeypatch.setattr(compose, "linear_to_srgb", held)
    out = compose.to_srgb(np.array([0.0, 0.5, 1.0], np.float32))
    assert not errors, errors
    assert out[0] == pytest.approx(0.0) and out[2] == pytest.approx(1.0) and 0.7 < out[1] < 0.8


def _room_with_duplicates(tmp_path, n=3):
    """The room, with ``n`` copies of a prop as attaching them leaves them: each with its own mesh,
    texture and material, read from the same files."""
    from test_assets import _prop

    _prop(tmp_path)  # box.obj, tex.png
    assets, bodies = [], []
    for i in range(n):
        assets += [
            f'<mesh name="m{i}" file="{tmp_path / "box.obj"}" scale="0.3 0.3 0.3"/>',
            f'<texture name="t{i}" type="2d" file="{tmp_path / "tex.png"}"/>',
            f'<material name="mat{i}" texture="t{i}" rgba="0.9 0.8 0.7 1"/>',
        ]
        bodies.append(
            f'<body name="prop{i}" pos="{-1.2 + 0.8 * i} 1.2 0">'
            f'<geom name="prop{i}_mesh" type="mesh" mesh="m{i}" material="mat{i}"/>'
            f'<geom name="prop{i}_box" type="box" size="0.15 0.15 0.15" pos="0 0 0.6" material="mat{i}"/>'
            "</body>"
        )
    return room(extra="".join(bodies)).replace("<asset>", "<asset>" + "".join(assets), 1)


def _frame(engine):
    from roqsim.rendering import FrameRenderer

    m, d = engine.ctx.model, engine.ctx.data
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 1.2, 0.4]  # inside the room, the props ahead
    cam.distance, cam.elevation, cam.azimuth = 2.0, -20.0, 90.0
    mujoco.mj_forward(m, d)
    return FrameRenderer(m, 160, 120, camera=cam).render(d)


def test_a_baked_world_draws_the_same_frame_with_its_duplicates_merged(tmp_path):
    """Merging a world's duplicate assets changes nothing drawn, baked: the frame is byte for byte
    the one drawn with every duplicate kept."""
    world = write_world(tmp_path, xml=_room_with_duplicates(tmp_path))
    synthetic_bake(world, light=0.8)
    frames, counts = [], []
    for dedup in (False, True):
        engine = loaded(world, sim={"dedup_assets": dedup})
        try:
            assert codes(engine) == ["bake_used"]
            counts.append(engine.ctx.model.nmesh)
            frames.append(_frame(engine))
        finally:
            engine.shutdown()
    assert counts[1] < counts[0]  # the duplicates were merged
    assert np.array_equal(frames[0], frames[1])


def _uneven_bake(world, seed=7):
    """A bake of *world* whose light varies texel by texel (seeded), so every step of the composition
    shows in its bytes."""
    rng = np.random.default_rng(seed)
    spec = mujoco.MjSpec.from_file(str(world.parent / "room.xml"))
    analysis, _ = analyse_spec(spec, PRESETS["default"])
    files, entries = {}, {}
    for name, ent in analysis.export.entities.items():
        s = ent.size
        maps = EntityMaps(
            light=rng.uniform(0.05, 1.5, (s, s, 3)).astype(np.float32),
            indirect=rng.uniform(0.0, 0.5, (s // 4, s // 4)).astype(np.float32),
            ao=np.ones((s // 4, s // 4), np.float32),
            uv=grid_uv(len(ent.pos)),
            geom=ent.geom,
            flip=np.arange(len(ent.pos)) % 5 == 0,
        )
        f, entry = encode_entity(name, maps)
        entry["class"] = ent.cls
        files.update(f)
        entries[name] = entry
    meta = bake_meta(analysis, entries, 1.3, {"baked_at": "test", "device": "none"})
    write(world.parent / "room.bake", meta, files)
    return world.parent / "room.bake"


def _composed_with(compose_fn, world, root):
    spec = mujoco.MjSpec.from_file(str(world.parent / "room.xml"))
    analysis, m = analyse_spec(spec, PRESETS["default"])
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    stats = compose_fn(spec, analysis, d, root, read_meta(root))
    model = spec.compile()
    textures = {}
    for t in range(model.ntex):
        a = int(model.tex_adr[t])
        n = int(model.tex_width[t] * model.tex_height[t] * model.tex_nchannel[t])
        textures[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TEXTURE, t)] = bytes(
            model.tex_data[a : a + n]
        )
    entities = {
        k: {x: v[x] for x in ("size", "upscale", "clipped_share", "emission")}
        for k, v in stats["entities"].items()
    }
    return model, textures, entities, stats["geoms"]


def _mesh(model, name):
    """A mesh's vertices and texture coordinates, by its name."""
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, name)
    v0, nv = int(model.mesh_vertadr[i]), int(model.mesh_vertnum[i])
    t0, nt = int(model.mesh_texcoordadr[i]), int(model.mesh_texcoordnum[i])
    return model.mesh_vert[v0 : v0 + nv].copy(), model.mesh_texcoord[t0 : t0 + nt].copy()


def _baked_faces(model, prefix):
    return sum(
        int(model.mesh_facenum[i])
        for i in range(model.nmesh)
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, i).startswith(prefix)
    )


@pytest.mark.parametrize("band_texels", [None, 1000])
def test_composition_is_unchanged(tmp_path, monkeypatch, band_texels):
    """Every entity's tile on its atlas page is, texel for texel, the texture the composition as first
    written makes of the same bake; every visual mesh of its own is that one's, its UVs moved onto
    the tile; and the merged meshes draw the triangles the rest drew. Also with every entity in many
    bands."""
    from compose_reference import compose as reference

    from roqsim.bake import compose as compose_module
    from roqsim.bake.compose import compose

    if band_texels:
        monkeypatch.setattr(compose_module, "BAND_TEXELS", band_texels)

    world = write_world(tmp_path, xml=_room_with_duplicates(tmp_path))
    root = _uneven_bake(world)
    want_model, want_tex, want_ent, want_geoms = _composed_with(reference, world, root)
    spec = mujoco.MjSpec.from_file(str(world.parent / "room.xml"))
    analysis, m = analyse_spec(spec, PRESETS["default"])
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    stats = compose(spec, analysis, d, root, read_meta(root))
    got = spec.compile()
    assert len(want_ent) >= 3 and stats["entities"].keys() == want_ent.keys()
    assert stats["geoms"] == want_geoms
    pages = {}
    for ename, entry in stats["entities"].items():
        assert {k: entry[k] for k in want_ent[ename]} == want_ent[ename], ename
        pi, x, y = entry["tile"]
        if pi not in pages:
            t = mujoco.mj_name2id(got, mujoco.mjtObj.mjOBJ_TEXTURE, f"baked_atlas{pi}")
            w, h, a = int(got.tex_width[t]), int(got.tex_height[t]), int(got.tex_adr[t])
            pages[pi] = np.asarray(got.tex_data[a : a + w * h * 3]).reshape(h, w, 3)
        C = entry["size"]
        tile = np.ascontiguousarray(pages[pi][y : y + C, x : x + C])
        assert tile.tobytes() == want_tex[f"baked_{ename}"], ename
    # A visual mesh of its own: the same vertices, its UVs on its tile.
    own = 0
    for i in range(want_model.nmesh):
        name = mujoco.mj_id2name(want_model, mujoco.mjtObj.mjOBJ_MESH, i)
        if (
            not name.startswith("baked_")
            or mujoco.mj_name2id(got, mujoco.mjtObj.mjOBJ_MESH, name) < 0
        ):
            continue
        own += 1
        gname = name[len("baked_") :]
        ename = (
            next(e for e in want_ent if gname.endswith(f"__baked_{e}"))
            if "__baked_" in gname
            else None
        )
        wv, wt = _mesh(want_model, name)
        gv, gt = _mesh(got, name)
        np.testing.assert_array_equal(gv, wv)
        if ename is None:
            geom = mujoco.mj_name2id(got, mujoco.mjtObj.mjOBJ_GEOM, gname)
            mat = int(got.geom_matid[geom])
            assert mujoco.mj_id2name(got, mujoco.mjtObj.mjOBJ_MATERIAL, mat).startswith(
                "baked_atlas"
            )
        assert gt.shape == wt.shape
    assert own > 0
    assert _baked_faces(got, "baked_") == _baked_faces(want_model, "baked_")


def test_a_bake_adds_a_texture_per_page_and_a_material_per_page_and_emission(tmp_path):
    """However many entities a bake has, it adds one texture per atlas page and one material per
    page and emission step: the world stays inside the renderer's limits."""
    from compose_reference import compose as reference

    world = write_world(tmp_path, xml=_room_with_duplicates(tmp_path))
    root = _uneven_bake(world)
    engine = loaded(world)
    try:
        assert codes(engine) == ["bake_used"]
        m = engine.ctx.model
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_TEXTURE, t) for t in range(m.ntex)]
        baked = [n for n in names if n.startswith("baked_")]
        assert baked == ["baked_atlas0"]
        mats = [
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MATERIAL, i)
            for i in range(m.nmat)
            if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MATERIAL, i).startswith("baked_atlas")
        ]
        entities = read_meta(root)["entities"]
        assert 1 <= len(mats) < len(entities)
    finally:
        engine.shutdown()
    want, *_ = _composed_with(reference, world, root)
    assert sum(
        mujoco.mj_id2name(want, mujoco.mjtObj.mjOBJ_TEXTURE, t).startswith("baked_")
        for t in range(want.ntex)
    ) == len(entities)


def test_what_collides_keeps_its_own_drawn_geom_and_the_rest_is_merged(tmp_path):
    """A geom of a thing something collides with -- the prop's drawn mesh too, when its collision
    shape is a geom of its own -- is drawn by a geom of its own, named for it; the things that collide
    with nothing and are welded to the world are drawn by one merged geom per material and thing, on
    the body the thing hangs from, and hidden with it."""
    panel_free = room(
        extra='<geom name="marking" type="box" size="0.3 0.05 0.002" pos="0 0.5 0.002" '
        'contype="0" conaffinity="0" rgba="1 1 0 1"/>'
        '<body name="strip"><geom name="strip_a" type="box" size="0.5 0.02 0.01" pos="0 -1 2.4" '
        'contype="0" conaffinity="0" rgba="0.9 0.9 0.9 1"/></body>'
        # A prop drawn by a mesh that collides with nothing, collided with through a shape of its own.
        '<body name="Q/desk" pos="-1 1 0"><geom name="Q/desk_visual" type="box" size="0.3 0.2 0.3" '
        'pos="0 0 0.3" contype="0" conaffinity="0" rgba="0.4 0.4 0.4 1"/>'
        '<body name="Q/desk_shape"><geom name="Q/desk_collision" type="box" size="0.3 0.2 0.3" '
        'pos="0 0 0.3" group="3"/></body></body>'
    )
    world = write_world(tmp_path, xml=panel_free)
    synthetic_bake(world, light=0.8)
    engine = loaded(world)
    try:
        assert codes(engine) == ["bake_used"]
        m = engine.ctx.model
        from roqsim.bake.compose import baked_sources

        def gid(name):
            return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)

        for name in ("wall_e", "floor_visual", "P/top", "Q/desk_visual"):
            assert gid(f"{name}__baked") >= 0, name
            assert baked_sources(m)[gid(f"{name}__baked")] == gid(name)
        for name in ("marking", "strip_a"):
            assert gid(f"{name}__baked") < 0, name
            assert m.geom_group[gid(name)] == 3  # drawn by the merged geom
        merged = [
            g
            for g in range(m.ngeom)
            if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("baked_merged_")
        ]
        from roqsim.bake.compose import merged_sources

        drawn = sorted(g for sources in merged_sources(m).values() for g in sources)
        assert drawn == sorted([gid("marking"), gid("strip_a")])
        strip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "strip")
        assert sorted({int(m.geom_bodyid[g]) for g in merged}) == [0, strip]
        assert all(m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0 for g in merged)
        assert all(m.geom_group[g] == WINDOW_GEOM_GROUP for g in merged)
        from roqsim.context import Entity
        from roqsim.presence import set_present

        engine.ctx.entities.add(Entity(name="strip", kind="prop", body="strip"))
        set_present(engine.ctx, engine.ctx.entities.get("strip"), False)
        on_strip = [g for g in merged if m.geom_bodyid[g] == strip]
        assert all(m.geom_group[g] != WINDOW_GEOM_GROUP for g in on_strip)  # hidden with the strip
        assert all(m.geom_group[g] == WINDOW_GEOM_GROUP for g in merged if g not in on_strip)
    finally:
        engine.shutdown()


def test_tiles_are_packed_apart_on_pages_no_larger_than_a_page():
    from roqsim.bake.compose import ComposeError, pack

    sizes = {"a": 64, "b": 32, "c": 32, "d": 100, "e": 8}
    places, pages = pack(sizes, page=128, gutter=4)
    boxes = {n: (pi, x, y, sizes[n]) for n, (pi, x, y) in places.items()}
    for n, (pi, x, y, s) in boxes.items():
        w, h = pages[pi]
        assert x + s <= w <= 128 and y + s <= h <= 128, n
        for o, (pj, ox, oy, os_) in boxes.items():
            if o == n or pj != pi:
                continue
            apart = x + s + 4 <= ox or ox + os_ + 4 <= x or y + s + 4 <= oy or oy + os_ + 4 <= y
            assert apart, (n, o)
    assert pack(sizes, page=128, gutter=4) == (places, pages)  # a function of its tiles
    with pytest.raises(ComposeError):
        pack({"huge": 200}, page=128)


def test_emission_is_rounded_up_to_its_step():
    from roqsim.bake.compose import EMISSION_STEP, quantise_emission

    assert quantise_emission(0.0) == 0.0
    assert quantise_emission(-0.2) == 0.0
    assert quantise_emission(EMISSION_STEP) == EMISSION_STEP
    assert quantise_emission(EMISSION_STEP * 1.01) == 2 * EMISSION_STEP
    assert quantise_emission(1.5) == 1.0


def test_duplicates_are_merged_before_build_late(tmp_path, monkeypatch):
    """The bake's analysis compiles a copy of the world: by ``build_late`` the duplicates are gone, and
    the textures the bake composes are its own, never merged."""
    from roqsim.plugins.baked_lighting import BakedLightingPlugin

    world = write_world(tmp_path, xml=_room_with_duplicates(tmp_path))
    synthetic_bake(world, light=0.8)
    seen = []
    build_late = BakedLightingPlugin.build_late

    def recording(self, spec, ctx):
        seen.append((len(spec.meshes), len(spec.textures)))
        return build_late(self, spec, ctx)

    monkeypatch.setattr(BakedLightingPlugin, "build_late", recording)
    from roqsim import engine as engine_module

    passes = []
    dedup = engine_module.deduplicate_assets
    monkeypatch.setattr(
        engine_module, "deduplicate_assets", lambda spec: passes.append(1) or dedup(spec)
    )
    engine = loaded(world)
    try:
        assert codes(engine) == ["bake_used"]
        assert seen == [(1, 1)]  # three meshes and three textures, one of each left
        m = engine.ctx.model
        baked = [
            t
            for t in range(m.ntex)
            if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_TEXTURE, t).startswith("baked_")
        ]
        assert len(baked) == 1  # every entity a tile of one page
        assert len(passes) == 1  # the bake's own textures need no second pass
    finally:
        engine.shutdown()


def test_an_entity_not_in_the_world_is_not_decoded(tmp_path, monkeypatch):
    """Only the layout of every entity is read; the light maps of one none of whose geoms is in the
    world (the table, here) are never decoded."""
    from roqsim.bake import compose as compose_module

    world = write_world(tmp_path)
    synthetic_bake(world)
    xml = room()
    table = xml[xml.index('<body name="P/table"') : xml.index('<body name="door"')]
    (tmp_path / "room.xml").write_text(xml.replace(table, ""))
    decoded = []
    read_light = compose_module.read_light
    monkeypatch.setattr(
        compose_module,
        "read_light",
        lambda root, name, entry: decoded.append(name) or read_light(root, name, entry),
    )
    engine = loaded(world)
    try:
        assert codes(engine) == ["bake_partial", "bake_used"]
        assert sorted(decoded) == ["floor", "shell"]
    finally:
        engine.shutdown()


def test_a_drawn_world_lets_go_of_the_analysis(tmp_path):
    """The compiled copy of the world and its export, what a bake is made from, are released once the
    world is drawn; its fingerprint is kept."""
    from roqsim.plugins.baked_lighting import BakedLightingPlugin

    world = write_world(tmp_path)
    synthetic_bake(world)
    engine = loaded(world)
    try:
        (plugin,) = [p for p in engine.plugins if isinstance(p, BakedLightingPlugin)]
        assert plugin.analysis.model is None and plugin.analysis.export is None
        assert plugin.analysis.fingerprint["geoms"]
    finally:
        engine.shutdown()


def _bake_stats(engine):
    from roqsim.plugins.baked_lighting import BakedLightingPlugin

    (plugin,) = [p for p in engine.plugins if isinstance(p, BakedLightingPlugin)]
    return plugin.compose_stats


def _drawn(world, **kw):
    from test_assets import model_signature

    engine = loaded(world, **kw)
    try:
        assert codes(engine)[-1] == "bake_used"
        return model_signature(engine.ctx.model), _bake_stats(engine)["cache"]
    finally:
        engine.shutdown()


def test_a_second_load_draws_the_composed_bake_from_the_cache(tmp_path, monkeypatch):
    """The first load composes the bake and keeps it; the second composes nothing and draws the same
    model, texture for texture and mesh for mesh."""
    from roqsim.bake import compose as compose_module

    world = write_world(tmp_path, xml=_room_with_duplicates(tmp_path))
    _uneven_bake(world)
    first, cache = _drawn(world)
    assert cache == "miss"

    def composing(*args, **kwargs):
        raise AssertionError("composed although the cache holds it")

    monkeypatch.setattr(compose_module, "compose_entity", composing)
    second, cache = _drawn(world)
    assert cache == "hit"
    assert second == first


@pytest.mark.parametrize("change", ["light map", "geometry", "code"])
def test_a_changed_input_composes_again(tmp_path, monkeypatch, change):
    """Any input the composition reads is in the cache's key: a light map's bytes, a prop moved by
    less than makes the bake stale, and the code that composes it."""
    from roqsim.bake import compose_cache

    world = write_world(tmp_path)
    root = synthetic_bake(world, light=0.8)
    assert _drawn(world)[1] == "miss"
    assert _drawn(world)[1] == "hit"
    if change == "light map":
        light = sorted(root.glob("*.light.png"))[0]
        from PIL import Image

        img = Image.open(light)
        pixel = img.getpixel((0, 0))
        img.putpixel((0, 0), tuple(v ^ 1 for v in pixel) if isinstance(pixel, tuple) else pixel ^ 1)
        img.save(light)
    elif change == "code":
        monkeypatch.setattr(compose_cache, "code_digest", lambda: "another roqsim")
    else:
        # Below what makes the bake stale, and a different triangle to compose.
        xml = (tmp_path / "room.xml").read_text()
        moved = xml.replace(
            '<body name="P/table" pos="0.5 0.5 0">', '<body name="P/table" pos="0.500001 0.5 0">'
        )
        assert moved != xml
        (tmp_path / "room.xml").write_text(moved)
    assert _drawn(world)[1] == "miss"


def test_an_unreadable_entry_is_composed_again_with_a_warning(tmp_path, caplog):
    from roqsim.bake import compose_cache

    world = write_world(tmp_path)
    synthetic_bake(world, light=0.8)
    want, _ = _drawn(world)
    (entry,) = [p for p in compose_cache.default_dir().iterdir() if p.is_dir()]
    (entry / "page0.png").write_bytes(b"not a png")
    with caplog.at_level("WARNING", logger="roqsim.bake.compose_cache"):
        got, cache = _drawn(world)
    assert cache == "miss" and got == want
    assert "cannot be read" in caplog.text


def test_cache_off_composes_and_keeps_nothing(tmp_path):
    from roqsim.bake import compose_cache

    world = write_world(tmp_path, cache=False)
    synthetic_bake(world, light=0.8)
    assert _drawn(world)[1] == "off"
    assert _drawn(world)[1] == "off"
    assert not compose_cache.default_dir().exists()


def test_the_cache_keeps_the_most_recently_used_entries(tmp_path):
    import os

    from roqsim.bake import compose_cache

    d = tmp_path / "composed"
    for i in range(5):
        (d / f"k{i}").mkdir(parents=True)
        os.utime(d / f"k{i}", (1000 + i, 1000 + i))
    compose_cache.prune(d, keep=2)
    assert sorted(p.name for p in d.iterdir()) == ["k3", "k4"]


def test_another_process_pruning_the_cache_fails_no_load(tmp_path, monkeypatch):
    """Runs on one machine share the cache: an entry another one removes while this one prunes, or
    after this one read it, is not counted and not touched, and the load goes on."""
    import os
    from pathlib import Path

    from roqsim.bake import compose_cache

    d = tmp_path / "composed"
    for i in range(3):
        (d / f"k{i}").mkdir(parents=True)
    listed = list(d.iterdir()) + [d / "gone"]  # listed, then removed by another process
    monkeypatch.setattr(Path, "iterdir", lambda self: iter(listed))
    compose_cache.prune(d, keep=1)
    monkeypatch.undo()
    assert len(list(d.iterdir())) == 1

    page = np.zeros((4, 8, 3), np.uint8)
    compose_cache.save(d, "entry", [page], {"pages": [[8, 4]]})

    def pruned_meanwhile(path, *args, **kwargs):
        raise FileNotFoundError(path)

    monkeypatch.setattr(os, "utime", pruned_meanwhile)
    pages, meta = compose_cache.load(d, "entry")
    assert pages[0].shape == (4, 8, 3) and meta["pages"] == [[8, 4]]


#: A static sheet drawn from both sides: one mesh holding its two faces and then their twins, named
#: double-sided in the model, as scene-to-mjcf writes it (roqsim.double_sided).
_SHEET = """
  <asset>
    <mesh name="sheet" inertia="shell" vertex="0 0 0  0.4 0 0  0.4 0 0.4  0 0 0.4"
          face="0 1 2  0 2 3  2 1 0  3 2 0"/>
  </asset>
  <custom><text name="roqsim:double_sided" data='["sheet"]'/></custom>
"""


def _sheet_world(tmp_path, collides=False):
    """The room with the sheet on the world body, or (*collides*) on a body of its own beside a box
    that collides, so the sheet's thing collides and it is not drawn by a merged mesh."""
    sheet = '<geom name="sheet" type="mesh" mesh="sheet" contype="0" conaffinity="0"'
    if collides:
        sheet = (
            f'<body name="panel" pos="-1 0 0.5">{sheet}/>'
            '<geom name="panel_hull" type="box" size="0.2 0.01 0.2" pos="0.2 -0.1 0.2"/></body>'
        )
    else:
        sheet += ' pos="-1 0 0.5"/>'
    xml = (
        room()
        .replace("<mujoco>", "<mujoco>" + _SHEET, 1)
        .replace("<worldbody>", "<worldbody>" + sheet, 1)
    )
    return write_world(tmp_path, xml=xml)


def test_a_double_sided_geom_is_baked_from_both_sides_each_face_once(tmp_path):
    world = _sheet_world(tmp_path)
    spec = mujoco.MjSpec.from_file(str(world.parent / "room.xml"))
    analysis, _ = analyse_spec(spec, PRESETS["default"])
    export = analysis.export
    names = [g.name for g in export.geoms]
    sheet = names.index("sheet")
    assert export.geoms[sheet].double_sided
    holder = next(e for e in export.entities.values() if sheet in e.geom)
    assert holder.two_sided
    assert int((holder.geom == sheet).sum()) == 2  # its two faces, not their twins
    assert analysis.fingerprint["geoms"]["sheet"]["double_sided"] is True
    assert analysis.fingerprint["geoms"]["wall_e"]["double_sided"] is False


@pytest.mark.parametrize("collides", [False, True], ids=["mergeable", "colliding"])
def test_a_double_sided_geom_is_drawn_baked_from_both_sides(tmp_path, collides):
    """A sheet is drawn by a visual of its own whether or not it would be merged: the visual holds
    its faces both ways round, and is named double-sided, as the sheet is."""
    from roqsim import double_sided
    from roqsim.bake.compose import MERGED_FROM_TEXT, _text

    world = _sheet_world(tmp_path, collides=collides)
    synthetic_bake(world)
    engine = loaded(world)
    try:
        assert codes(engine) == ["bake_used"]
        m = engine.ctx.model
        sheet = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "sheet")
        visual = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "sheet__baked")
        assert visual >= 0 and m.geom_group[sheet] == 3
        at = ["world", sheet - int(m.body_geomadr[0])]
        assert not any(at in drawn for drawn in (_text(m, MERGED_FROM_TEXT) or {}).values())
        faces = int(m.mesh_facenum[m.geom_dataid[visual]])
        assert faces == int(m.mesh_facenum[m.geom_dataid[sheet]]) == 4
        assert visual in double_sided.geoms(m)  # its faces, then their twins
    finally:
        engine.shutdown()


def test_a_baked_double_sided_sheet_exports_each_face_once(tmp_path):
    """The glTF and mesh exports of a baked world read the sheet's visual, not the sheet (group 3):
    its two faces once each, the glTF material double-sided."""
    from test_export_gltf import _export

    from roqsim.export_mesh import MeshExporter

    world = _sheet_world(tmp_path)
    synthetic_bake(world)
    engine = loaded(world)
    try:
        m, d = engine.ctx.model, engine.ctx.data
        mujoco.mj_forward(m, d)
        glb = _export(m, d, tmp_path)
        nodes = {glb.nodes[n]["extras"]["geom"]: n for n in glb.geom_nodes()}
        prim = glb.primitive(nodes["sheet__baked"])
        assert len(glb.accessor(prim["indices"])) // 3 == 2
        assert glb.json["materials"][prim["material"]].get("doubleSided") is True
        exporter = MeshExporter(m)
        exporter.collect()
        visual = next(g for g in exporter.geoms if g["name"] == "sheet__baked")
        assert len(visual["faces"]) == 2
    finally:
        engine.shutdown()


def test_the_plugin_docstring_lists_every_key_of_its_schema():
    import re

    from roqsim.plugins import baked_lighting

    listed = re.findall(r"^      (\w+):", baked_lighting.__doc__, re.M)
    assert sorted(listed) == sorted(baked_lighting.BakedLightingPlugin.CONFIG_SCHEMA)


def test_on_a_shell_map_only_the_double_sided_geom_may_take_its_back(tmp_path):
    """A mesh plate sharing the shell's light map with a double-sided sheet stays single-sided: with
    every back brighter than its front, only the sheet's faces take theirs."""
    from roqsim.bake import run

    plate = (
        '<mesh name="plate" inertia="shell" vertex="0 0 0  0.4 0 0  0.4 0.4 0  0 0.4 0" '
        'face="0 1 2  0 2 3"/>'
    )
    world = _sheet_world(tmp_path)
    xml = (world.parent / "room.xml").read_text()
    xml = xml.replace("<asset>", "<asset>" + plate, 1).replace(
        "<worldbody>",
        '<worldbody><geom name="plate" type="mesh" mesh="plate" pos="1 0 1.5" contype="0" '
        'conaffinity="0"/>',
        1,
    )
    spec = mujoco.MjSpec.from_string(xml)
    analysis, _ = analyse_spec(spec, PRESETS["default"])
    names = [g.name for g in analysis.export.geoms]
    sheet, plate_id = names.index("sheet"), names.index("plate")
    ent = next(e for e in analysis.export.entities.values() if sheet in e.geom)
    assert ent.cls != "props" and plate_id in ent.geom
    n, size = len(ent.geom), 64
    g = int(np.ceil(np.sqrt(n)))
    i = np.arange(n)
    corner = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]]) / g
    uv = np.stack([(i % g) / g, (i // g) / g], 1)[:, None] + corner[None]
    front = np.zeros((size, size, 3), np.float32)
    back = np.ones((size, size, 3), np.float32)
    flip, _ = run.choose_sides(front, back, uv, size, run.keeps_front(analysis, ent))
    assert flip[ent.geom == sheet].all() and not flip[ent.geom != sheet].any()


def _fixed_entity():
    """One entity of fixed inputs: a 32-texel light map over 18 triangles, every second one textured
    with a smooth 16-texel texture, so its composed texture is finer than its light map."""
    n, s = 18, 32
    rng = np.random.default_rng(11)
    uv = grid_uv(n)
    corner = np.array([[0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [0.0, 0.4, 0.0]], np.float32)
    pos = (corner[None] + rng.uniform(-1, 1, (n, 1, 3))).astype(np.float32)
    nrm = np.repeat(rng.normal(size=(n, 1, 3)), 3, 1).astype(np.float32)
    uv1 = (uv * 16.0).astype(np.float32)
    mat = (np.arange(n) % 2).astype(np.int32)
    y, x = np.mgrid[0:16, 0:16] / 16.0
    tex = (np.stack([x, y, 0.5 + 0.5 * x * y], -1) * 255).astype(np.uint8)
    materials = [
        {"rgba": [0.8, 0.6, 0.4, 1.0], "texture": -1},
        {"rgba": [1.0, 1.0, 1.0, 1.0], "texture": 0},
    ]
    y, x = (np.mgrid[0:s, 0:s] + 0.5) / s
    light = np.stack([0.3 + 0.6 * x, 0.4 + 0.5 * y, 0.5 + 0.4 * x * y], -1).astype(np.float32)
    maps = EntityMaps(
        light=light,
        indirect=np.zeros((s // 4, s // 4), np.float32),
        ao=np.ones((s // 4, s // 4), np.float32),
        uv=uv,
        geom=np.zeros(n, np.int32),
        flip=np.arange(n) % 7 == 0,
    )
    return maps, pos, nrm, uv1, mat, materials, [tex]


#: The composition of :func:`_fixed_entity` by :data:`roqsim.bake.compose.COMPOSE_VERSION`: textured,
#: so finer than its light map, and plain, at its light map's size. A page each in one picture, the
#: plain one below.
COMPOSED_REFERENCE = Path(__file__).parent / "data" / "composed_reference.png"
#: How the reference is composed again, from ``roqsim/tests``.
WRITE_REFERENCE = 'python -c "from test_bake_compose import write_composed_reference as w; w()"'


def _compose_fixed():
    """:func:`_fixed_entity` composed textured and plain, each from its light maps as a bake holds
    them, encoded: ``(the two composed textures in one picture, their emissions, their upscales)``."""
    from roqsim.bake.compose import compose_entity
    from roqsim.bake.store import read_entity

    maps, pos, nrm, uv1, mat, materials, textures = _fixed_entity()
    files, entry = encode_entity("P", maps)
    with tempfile.TemporaryDirectory() as root:
        for name, data in files.items():
            (Path(root) / name).write_bytes(data)
        maps = read_entity(Path(root), "P", entry)
    made = [
        compose_entity(maps, pos, nrm, uv1, m, materials, textures, 1.3)
        for m in (mat, np.zeros_like(mat))
    ]
    width = max(img.shape[1] for img, _, _ in made)
    picture = np.zeros((sum(img.shape[0] for img, _, _ in made), width, 3), np.uint8)
    row = 0
    for img, _, _ in made:
        picture[row : row + img.shape[0], : img.shape[1]] = img
        row += img.shape[0]
    return picture, [e for _, e, _ in made], [info["upscale"] for _, _, info in made]


def write_composed_reference() -> None:
    """Keep :func:`_compose_fixed` as the reference of this ``COMPOSE_VERSION``."""
    from PIL import Image

    from roqsim.bake.compose import COMPOSE_VERSION

    img, emissions, _ = _compose_fixed()
    Image.fromarray(img).save(COMPOSED_REFERENCE, optimize=True)
    COMPOSED_REFERENCE.with_suffix(".json").write_text(
        json.dumps({"version": COMPOSE_VERSION, "emissions": emissions}) + "\n"
    )


def test_the_composition_is_its_version_s():
    """A bake's composed textures are read only where this version composed them: the composition of
    a fixed entity, from encoded light maps on, textured and plain, is the one recorded with this
    version, so a change that moves a texel fails here until
    :data:`~roqsim.bake.compose.COMPOSE_VERSION` is raised and the reference composed again
    (:data:`WRITE_REFERENCE`). Another CPU's float rounding may move a texel by one level; at most
    0.1 % of them may."""
    from PIL import Image

    from roqsim.bake.compose import COMPOSE_VERSION

    img, emissions, upscales = _compose_fixed()
    assert upscales[0] > 1 and upscales[1] == 1  # with a texture's detail, and without
    want = json.loads(COMPOSED_REFERENCE.with_suffix(".json").read_text())
    assert want["version"] == COMPOSE_VERSION, (
        f"COMPOSE_VERSION was raised: compose the reference again ({WRITE_REFERENCE})"
    )
    ref = np.asarray(Image.open(COMPOSED_REFERENCE))
    assert img.shape == ref.shape and emissions == want["emissions"], (
        f"the composition changed: raise COMPOSE_VERSION and compose the reference again "
        f"({WRITE_REFERENCE})"
    )
    off = np.abs(img.astype(int) - ref.astype(int)).max(-1)
    assert off.max() <= 1 and (off > 0).mean() <= 0.001, (
        f"the composition changed ({(off > 0).mean():.2%} of texels, by up to {off.max()} levels): "
        f"raise COMPOSE_VERSION and compose the reference again ({WRITE_REFERENCE})"
    )


def test_an_entity_s_digest_changes_with_every_input_of_its_composition(tmp_path):
    """The digest a composed texture is kept with covers every input its composition reads -- the
    light map's files and scale, its layout, the world's albedo UVs and normals (which the fingerprint
    does not see), its materials' colours and their textures' texels, and how fine these make it on
    the world's triangles -- and nothing else."""
    from roqsim.bake.compose import _inputs_digest, match
    from roqsim.bake.compose_cache import texture_digests

    world = write_world(tmp_path)
    root = _uneven_bake(world)
    spec = mujoco.MjSpec.from_file(str(world.parent / "room.xml"))
    analysis, _ = analyse_spec(spec, PRESETS["default"])
    meta = read_meta(root)
    export = analysis.export

    def digests(meta=meta, layout=None):
        jobs = match(analysis, root, meta)
        for job in jobs:
            if layout is not None and job[0] == "P":
                layout(job[2])
        tex = texture_digests(export.textures)
        return {j[0]: _inputs_digest(j, root, meta, export, tex) for j in jobs}

    def only_p(changed):
        others = {k: v for k, v in base.items() if k != "P"}
        return (
            changed["P"] != base["P"] and {k: v for k, v in changed.items() if k != "P"} == others
        )

    base = digests()
    assert digests() == base
    assert len(set(base.values())) == len(base)
    # Each of its light map's files the composition decodes, and the light's scale.
    for kind in ("light", "chroma"):
        path = root / f"P.{kind}.png"
        data = path.read_bytes()
        path.write_bytes(data + b"\0")
        assert only_p(digests())
        path.write_bytes(data)
    assert digests() == base
    scaled = json.loads(json.dumps(meta))
    scaled["entities"]["P"]["light_scale"] = float(scaled["entities"]["P"]["light_scale"]) * 1.01
    assert only_p(digests(scaled))
    # Its layout, as read from the bake; each turned triangle.
    assert only_p(digests(layout=lambda sub: sub.uv.__setitem__(0, sub.uv[0] * 0.5)))
    assert only_p(digests(layout=lambda sub: sub.flip.__setitem__(0, ~sub.flip[0])))
    # The world's albedo UVs and normals.
    ent = export.entities["P"]
    kept = ent.uv1[0].copy()
    ent.uv1[0] = kept + 0.25
    assert only_p(digests())
    ent.uv1[0] = kept
    assert digests() == base
    ent.nrm[0] = -ent.nrm[0]
    assert only_p(digests())
    ent.nrm[0] = -ent.nrm[0]
    assert digests() == base
    brighter = digests({**meta, "exposure": 1.31})
    assert all(brighter[k] != base[k] for k in base)
    # The world numbering its materials otherwise -- one more before them all -- composes the same.
    export.materials.insert(0, {"rgba": [0.1, 0.2, 0.3, 1.0], "texture": -1})
    for e in export.entities.values():
        e.mat += 1
    assert digests() == base
    # A material of other values does not.
    export.materials[export.entities["P"].mat[0]] = {
        **export.materials[export.entities["P"].mat[0]],
        "rgba": [0.5, 0.5, 0.5, 1.0],
    }
    assert digests()["P"] != base["P"]
    # A texture on it, and then each of that texture's texels.
    first = export.materials[export.entities["P"].mat[0]]
    untextured = digests()
    export.textures[99] = np.zeros((4, 4, 3), np.uint8)
    export.materials[export.entities["P"].mat[0]] = {**first, "texture": 99}
    textured = digests()
    assert textured["P"] != untextured["P"]
    # The world's triangles, by how fine a texture is on them: on an entity this small its detail is
    # more than a composed texture carries.
    export.textures[99] = np.zeros((512, 512, 3), np.uint8)
    ent.uv1[:] = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    fine = digests()
    ent.pos *= 0.01
    assert digests()["P"] != fine["P"]
    ent.pos /= 0.01
    export.textures[99] = np.zeros((4, 4, 3), np.uint8)
    textured = digests()
    export.textures[99][3, 2, 1] = 1
    assert digests()["P"] != textured["P"]


def test_a_digest_s_normals_keep_their_step_under_float_noise():
    """What a turned mesh's normals often are -- zero, a half, a single-precision value, and halfway
    between two of them, where rounding to single precision turns on the last bit -- digests the same
    with the last bits changed; a change single precision sees does not."""
    from roqsim.bake.compose_cache import _normals

    single = np.random.default_rng(7).uniform(-1, 1, 500).astype(np.float32)
    after = np.nextafter(single, np.float32(2))
    halfway = (single.astype(np.float64) + after) / 2
    values = np.concatenate([[0.0, 0.5, -0.5, 1.0, -1.0], single, halfway])
    want = _normals(values)
    for noise in (-2.3e-16, 2.3e-16):
        assert np.array_equal(_normals(values + noise), want)
    assert (_normals(values + 1.2e-7) != want).all()


def test_another_cpu_s_float_noise_still_reads_the_stored_textures(tmp_path, monkeypatch):
    """The last bits of a turned geom's triangles and normals depend on the CPU that turned them. A
    bake made on one machine is read on another: noise in every position and normal, around zero too,
    composes nothing."""
    from roqsim.bake import compose as compose_module

    world = write_world(tmp_path)
    root = _uneven_bake(world)
    _store_composed(world, root)
    real = compose_module.match
    rng = np.random.default_rng(5)

    def noisy(analysis, *args, **kwargs):
        for ent in analysis.export.entities.values():
            for name in ("pos", "nrm"):
                values = np.asarray(getattr(ent, name), np.float64)
                setattr(ent, name, values + rng.choice([-1e-16, 1e-16], values.shape))
        return real(analysis, *args, **kwargs)

    monkeypatch.setattr(compose_module, "match", noisy)
    _, stats = _loaded_stats(world, cache=False)
    assert stats["composed"]["composed"] == 0 and stats["composed"]["stored"] > 0


def _store_composed(world, root):
    """Keep every entity's composed texture in the bake at *root*, as ``roqsim bake`` does with
    ``store_composed``: composed from the world as it loads to be baked."""
    from roqsim.bake.compose import compose_bake, compose_record
    from roqsim.plugins.baked_lighting import BAKING, BakedLightingPlugin

    engine = Engine(load_config(str(world)), preview=True)
    engine.ctx.blackboard.set(BAKING, True)
    try:
        engine.setup()
        (plugin,) = [p for p in engine.plugins if isinstance(p, BakedLightingPlugin)]
        meta = read_meta(root)
        files, records = compose_bake(plugin.analysis, root, meta)
    finally:
        engine.shutdown()
    for name, data in files.items():
        (root / name).write_bytes(data)
    for name, record in records.items():
        meta["entities"][name]["composed"] = record
    meta["composed"] = compose_record()
    (root / "bake.json").write_text(json.dumps(meta))
    return meta


def _loaded_stats(world, cache=True):
    from test_assets import model_signature

    engine = loaded(world, components={"baked_lighting": {"cache": cache}})
    try:
        assert codes(engine)[-1] == "bake_used"
        stats = _bake_stats(engine)
        assert engine.ctx.conditions[-1]["details"]["composed"] == stats["composed"]
        return model_signature(engine.ctx.model), stats
    finally:
        engine.shutdown()


def _not_composing(monkeypatch):
    from roqsim.bake import compose as compose_module

    def composing(*args, **kwargs):
        raise AssertionError("composed although the bake holds it")

    monkeypatch.setattr(compose_module, "compose_entity", composing)
    monkeypatch.setattr(compose_module, "read_light", composing)


def test_a_stored_bake_draws_the_model_composing_draws(tmp_path, monkeypatch):
    """A bake that holds its composed textures draws, texture for texture and mesh for mesh, the
    model composing it draws, and decodes no light map."""
    world = write_world(tmp_path, xml=_room_with_duplicates(tmp_path))
    root = _uneven_bake(world)
    want, stats = _loaded_stats(world, cache=False)
    assert stats["composed"] == {
        "stored": 0,
        "composed": len(stats["entities"]),
        "why": {"the bake holds no composed textures": len(stats["entities"])},
    }
    _store_composed(world, root)
    _not_composing(monkeypatch)
    got, stats = _loaded_stats(world, cache=False)
    assert got == want
    assert stats["composed"] == {"stored": len(stats["entities"]), "composed": 0, "why": {}}


def test_a_stored_bake_neither_reads_nor_writes_the_cache(tmp_path, monkeypatch):
    from roqsim.bake import compose_cache

    world = write_world(tmp_path)
    _store_composed(world, synthetic_bake(world, light=0.8))

    def keying(*args, **kwargs):
        raise AssertionError("keyed the cache with nothing to compose")

    monkeypatch.setattr(compose_cache, "key", keying)
    _not_composing(monkeypatch)
    assert _loaded_stats(world)[1]["cache"] == "unused"
    assert not compose_cache.default_dir().exists()


@pytest.mark.parametrize("change", ["version", "rig"])
def test_a_bake_composed_by_another_version_or_for_another_rig_composes_and_says_so_once(
    tmp_path, monkeypatch, caplog, change
):
    from roqsim.bake import compose as compose_module

    world = write_world(tmp_path)
    root = synthetic_bake(world, light=0.8)
    want, _ = _loaded_stats(world, cache=False)
    meta = _store_composed(world, root)
    if change == "version":
        version = compose_module.COMPOSE_VERSION
        monkeypatch.setattr(compose_module, "COMPOSE_VERSION", version + 1)
        why = f"composed by version {version}, this roqsim composes version {version + 1}"
    else:
        meta["composed"]["constants"]["rig"]["key"]["diffuse"] += 0.1
        (root / "bake.json").write_text(json.dumps(meta))
        why = "composed for another rig or composition"
    with caplog.at_level("INFO", logger="roqsim.plugins.baked_lighting"):
        got, stats = _loaded_stats(world, cache=False)
    assert got == want
    n = len(stats["entities"])
    assert stats["composed"]["stored"] == 0 and stats["composed"]["composed"] == n
    ((reason, count),) = stats["composed"]["why"].items()
    assert why in reason and count == n
    said = [r.getMessage() for r in caplog.records if "light maps (" in r.getMessage()]
    assert len(said) == 1 and why in said[0] and f"composed {n} of {n}" in said[0]


def test_an_entity_whose_light_map_changed_since_it_was_composed_composes_alone(
    tmp_path, monkeypatch
):
    """A composed texture is read only where what it was composed from is still there: a light map
    changed after it (as a bake edited by hand leaves it) composes that entity, and only it."""
    from PIL import Image

    from roqsim.bake import compose as compose_module

    world = write_world(tmp_path)
    root = synthetic_bake(world, light=0.8)
    _store_composed(world, root)
    light = root / "P.light.png"
    img = Image.open(light)
    img.putpixel((0, 0), img.getpixel((0, 0)) ^ 1)
    img.save(light)
    composed = []
    real = compose_module.compose_entity

    def counting(*args, **kwargs):
        composed.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(compose_module, "compose_entity", counting)
    _, stats = _loaded_stats(world, cache=False)
    assert stats["composed"]["composed"] == 1 == len(composed)
    assert stats["composed"]["why"] == {
        "what a light map is composed from changed since the bake": 1
    }


def test_a_warm_cache_spares_decoding_the_stored_textures(tmp_path, monkeypatch):
    """Where one light map is always composed, a second load takes every page from the user's cache
    and decodes none of the textures the bake holds."""
    from roqsim.bake import compose as compose_module

    world = write_world(tmp_path)
    root = synthetic_bake(world, light=0.8)
    meta = _store_composed(world, root)
    meta["entities"]["P"]["composed"] = "not a record"
    (root / "bake.json").write_text(json.dumps(meta))
    first, stats = _loaded_stats(world)
    assert stats["cache"] == "miss" and stats["composed"]["composed"] == 1

    def decoding(*args, **kwargs):
        raise AssertionError("decoded a texture the cache holds")

    monkeypatch.setattr(compose_module, "read_composed", decoding)
    _not_composing(monkeypatch)
    second, stats = _loaded_stats(world)
    assert stats["cache"] == "hit" and second == first


def test_an_entity_missing_some_geoms_composes_and_the_rest_are_read(tmp_path):
    """A world drawn with its ceiling removed: the light map the ceiling shares with the walls is
    composed (its emission and padding are those of what is left), the others are read, and the
    model is the one composing it all draws."""
    world = write_world(tmp_path)
    root = synthetic_bake(world, light=0.8)
    whole = world.read_text()
    without_ceiling = whole + "  - ceiling: {keep: false, above_z: 2.495}\n"
    world.write_text(without_ceiling)
    want, _ = _loaded_stats(world, cache=False)
    world.write_text(whole)
    _store_composed(world, root)
    world.write_text(without_ceiling)
    got, stats = _loaded_stats(world, cache=False)
    assert got == want
    assert stats["composed"]["stored"] >= 1 and stats["composed"]["composed"] == 1
    assert stats["composed"]["why"] == {"some geoms of the light map are not in the world": 1}


@pytest.mark.parametrize("damage", ["file", "a flipped bit", "another bake's file", "record"])
def test_an_unreadable_composed_texture_composes_with_a_warning(tmp_path, caplog, damage):
    """A texture that is no image, one with a single bit flipped (which may still decode, to other
    texels), one another bake made (a merge that took the file without its record) and a record that
    lacks a value each compose that light map, and only it."""
    from roqsim.bake.store import encode_composed

    world = write_world(tmp_path)
    root = synthetic_bake(world, light=0.8)
    want, _ = _loaded_stats(world, cache=False)
    meta = _store_composed(world, root)
    record = meta["entities"]["P"]["composed"]
    says = "P.composed.webp"
    if damage == "file":
        (root / record["file"]).write_bytes(b"not an image")
    elif damage == "a flipped bit":
        path = root / record["file"]
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 0x10
        path.write_bytes(bytes(data))
    elif damage == "record":
        del record["emission"]
        (root / "bake.json").write_text(json.dumps(meta))
        says = "P's composed record in bake.json is damaged"
    else:
        other = np.full((record["size"], record["size"], 3), 90, np.uint8)
        (root / record["file"]).write_bytes(encode_composed(other))
    with caplog.at_level("WARNING", logger="roqsim.bake.compose"):
        got, stats = _loaded_stats(world, cache=False)
    assert got == want
    assert stats["composed"]["composed"] == 1
    assert stats["composed"]["why"] == {"a composed texture cannot be read": 1}
    assert says in caplog.text


def test_a_bake_made_before_loads_as_today(tmp_path, caplog):
    """A bake without composed textures composes every light map, saying so, and keeps the pages in
    the user's cache; a load from there composes none and says nothing of composing."""
    caplog.set_level("INFO", logger="roqsim.plugins.baked_lighting")
    world = write_world(tmp_path)
    root = synthetic_bake(world, light=0.8)
    assert "composed" not in read_meta(root)
    first, stats = _loaded_stats(world)
    assert stats["cache"] == "miss" and stats["composed"]["stored"] == 0
    assert "the bake holds no composed textures" in caplog.text
    caplog.clear()
    second, stats = _loaded_stats(world)
    assert stats["cache"] == "hit" and second == first
    assert stats["composed"] == {"stored": 0, "composed": 0, "why": {}}
    assert "light maps (" not in caplog.text
