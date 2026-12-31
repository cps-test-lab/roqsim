"""Asset de-duplication: identical file-backed meshes/materials attached per instance collapse to
one, references retarget onto the survivor, and the compiled model draws and simulates as before."""

from __future__ import annotations

import mujoco
import numpy as np

from roqsim.assets import deduplicate_assets
from roqsim.plugin import Plugin


def _prop(tmp_path):
    """A one-body prop MJCF referencing a mesh + a textured material from files on disk."""
    obj = tmp_path / "box.obj"
    obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\n")
    png = tmp_path / "tex.png"
    # a trivial valid PNG (1x1) so MuJoCo has a file to key on and load
    import struct
    import zlib

    raw = b"\x00\xff\x00\x00\xff"  # one scanline: filter byte 0x00 + one RGBA pixel
    idat = zlib.compress(raw)

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))

    png.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", idat)
        + chunk(b"IEND", b"")
    )
    return (
        f"<mujoco><asset>"
        f'<mesh name="m" file="{obj}"/>'
        f'<texture name="t" type="2d" file="{png}"/>'
        f'<material name="mat" texture="t"/>'
        f'</asset><worldbody><body name="b">'
        f'<geom type="mesh" mesh="m" material="mat"/>'
        f"</body></worldbody></mujoco>"
    )


def _world_of(n, tmp_path):
    """A parent spec with ``n`` attached copies of the same prop under distinct prefixes."""
    parent = mujoco.MjSpec.from_string("<mujoco/>")
    for i in range(n):
        child = mujoco.MjSpec.from_string(_prop(tmp_path))
        parent.attach(child, prefix=f"p{i}_", frame=parent.worldbody.add_frame())
    return parent


def test_dedup_collapses_identical_attached_assets(tmp_path):
    spec = _world_of(5, tmp_path)
    assert spec.compile().nmesh == 5  # baseline: one copy per attach, no sharing
    spec = _world_of(5, tmp_path)

    removed = deduplicate_assets(spec)
    assert removed["meshes_removed"] == 4
    assert removed["materials_merged"] == 4
    assert removed["textures_removed"] == 4

    model = spec.compile()
    assert model.nmesh == 1
    assert model.ntex == 1
    # Every instance's geom draws with one material; the other four stay, used by nothing.
    assert len(set(model.geom_matid.tolist())) == 1
    assert model.ngeom == 5  # every instance's geom survives, now sharing the one mesh/material


def test_dedup_preserves_geometry(tmp_path):
    ref = _world_of(4, tmp_path).compile()
    deduped = _world_of(4, tmp_path)
    deduplicate_assets(deduped)
    got = deduped.compile()
    assert got.nbody == ref.nbody and got.ngeom == ref.ngeom
    # geom world positions unchanged by the merge.
    d_ref, d_got = mujoco.MjData(ref), mujoco.MjData(got)
    mujoco.mj_forward(ref, d_ref)
    mujoco.mj_forward(got, d_got)
    np.testing.assert_allclose(d_got.geom_xpos, d_ref.geom_xpos, atol=1e-9)


def test_dedup_noop_when_unique(tmp_path):
    # Two props with different geometry (different scale) must not merge.
    parent = mujoco.MjSpec.from_string("<mujoco/>")
    for i, scale in enumerate((1.0, 2.0)):
        child = mujoco.MjSpec.from_string(_prop(tmp_path))
        child.meshes[0].scale = [scale, scale, scale]
        parent.attach(child, prefix=f"p{i}_", frame=parent.worldbody.add_frame())
    removed = deduplicate_assets(parent)
    assert removed["meshes_removed"] == 0
    assert parent.compile().nmesh == 2


# -- the model a world compiles to, against the pass as it was first written --------------------------


def _reference_dedup(spec):
    """De-duplication as it was first written, one ``spec.delete`` per duplicate: the oracle for what
    the model compiles to."""
    from pathlib import Path

    from roqsim.assets import _dedup, _material_key, _retarget, _texture_content

    def _mesh_key(mesh):
        return (
            str(Path(mesh.file).resolve()),
            tuple(mesh.scale),
            tuple(mesh.refpos),
            tuple(mesh.refquat),
            int(mesh.smoothnormal),
            int(mesh.maxhullvert),
            int(mesh.inertia),
            bool(mesh.needsdf),
        )

    geoms, sites, meshes = list(spec.geoms), list(spec.sites), list(spec.meshes)
    referrers = (geoms, sites, meshes, list(spec.skins))
    mesh_rename, mesh_drops = _dedup([m for m in meshes if m.file], _mesh_key)
    _retarget(geoms, "meshname", mesh_rename)
    for mesh in mesh_drops:
        spec.delete(mesh)
    tex_content = {t.name: _texture_content(t) for t in spec.textures}
    mat_rename, mat_drops = _dedup(list(spec.materials), lambda m: _material_key(m, tex_content))
    for refs in referrers:
        _retarget(refs, "material", mat_rename)
    for mat in mat_drops:
        spec.delete(mat)
    referenced = {name for mat in spec.materials for name in mat.textures if name}
    for tex in [
        t
        for t in spec.textures
        if t.file and t.type == mujoco.mjtTexture.mjTEXTURE_2D and t.name not in referenced
    ]:
        spec.delete(tex)


def _name(model, kind, i):
    return mujoco.mj_id2name(model, kind, int(i)) if i >= 0 else None


def model_signature(model):
    """What a model draws and simulates with, by name and value: every geom (in order) with its mesh's
    vertices and its material's values and texture bytes, every mesh and texture by name, and the
    materials some geom uses. Materials nothing uses are left out: they draw nothing."""
    T = mujoco.mjtObj

    def texture(t):
        if t < 0:
            return None
        a, n = (
            int(model.tex_adr[t]),
            int(model.tex_width[t] * model.tex_height[t] * model.tex_nchannel[t]),
        )
        return (_name(model, T.mjOBJ_TEXTURE, t), bytes(model.tex_data[a : a + n]))

    def material(m):
        if m < 0:
            return None
        values = [
            model.mat_rgba[m],
            model.mat_specular[m],
            model.mat_shininess[m],
            model.mat_reflectance[m],
            model.mat_emission[m],
            model.mat_texrepeat[m],
            model.mat_texuniform[m],
        ]
        textures = tuple(texture(int(t)) for t in model.mat_texid[m])
        return (
            _name(model, T.mjOBJ_MATERIAL, m),
            tuple(np.ravel(v).tolist() for v in values),
            textures,
        )

    def mesh(g):
        i = int(model.geom_dataid[g])
        if i < 0 or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            return None
        a, n = int(model.mesh_vertadr[i]), int(model.mesh_vertnum[i])
        return (_name(model, T.mjOBJ_MESH, i), model.mesh_vert[a : a + n].round(9).tobytes())

    geoms = []
    for g in range(model.ngeom):
        geoms.append(
            (
                _name(model, T.mjOBJ_GEOM, g),
                int(model.geom_type[g]),
                model.geom_size[g].round(9).tolist(),
                model.geom_pos[g].round(9).tolist(),
                model.geom_quat[g].round(9).tolist(),
                mesh(g),
                material(int(model.geom_matid[g])),
            )
        )
    used = sorted({int(m) for m in model.geom_matid if m >= 0})
    return {
        "geoms": geoms,
        "meshes": sorted(_name(model, T.mjOBJ_MESH, i) for i in range(model.nmesh)),
        "textures": sorted(texture(t) for t in range(model.ntex)),
        "materials_used": sorted(material(m) for m in used),
    }


def _png(path, rgba):
    import struct
    import zlib

    raw = b"\x00" + bytes(rgba)

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))

    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return path


def _mixed_world(n, tmp_path, kinds=("a", "b")):
    """``n`` copies of each kind of prop attached under distinct prefixes, beside a skybox: ``a`` the
    textured mesh prop, ``b`` the same scaled and with a texture of its own, ``c`` a box on a builtin
    checker texture."""
    _prop(tmp_path)  # writes box.obj and tex.png
    other = _png(tmp_path / "other.png", (0, 0, 255, 255))
    checker = (
        "<mujoco><asset>"
        '<texture name="chk" type="2d" builtin="checker" width="8" height="8" rgb1="1 1 1" rgb2="0 0 0"/>'
        '<material name="cm" texture="chk"/></asset><worldbody><body name="b">'
        '<geom type="box" size="0.1 0.1 0.1" material="cm"/></body></worldbody></mujoco>'
    )
    parent = mujoco.MjSpec.from_string(
        '<mujoco><asset><texture name="sky" type="skybox" builtin="gradient" width="8" height="8" '
        'rgb1="1 1 1" rgb2="0 0 0"/></asset></mujoco>'
    )
    for i in range(n):
        for kind in kinds:
            if kind == "c":
                child = mujoco.MjSpec.from_string(checker)
            else:
                child = mujoco.MjSpec.from_string(_prop(tmp_path))
                if kind == "b":
                    child.meshes[0].scale = [2.0, 2.0, 2.0]
                    child.textures[0].file = str(other)
            parent.attach(
                child, prefix=f"{kind}{i}_", frame=parent.worldbody.add_frame(pos=[i, 0, 0])
            )
    return parent


def test_dedup_compiles_the_same_model(tmp_path):
    want = _mixed_world(4, tmp_path)
    _reference_dedup(want)
    got = _mixed_world(4, tmp_path)
    deduplicate_assets(got)
    assert model_signature(got.compile()) == model_signature(want.compile())


def _count_deletes(monkeypatch):
    calls = []
    original = mujoco.MjSpec.delete

    def counting(self, element):
        calls.append(type(element).__name__)
        return original(self, element)

    monkeypatch.setattr(mujoco.MjSpec, "delete", counting)
    return calls


def test_dedup_deletes_nothing_one_by_one(tmp_path, monkeypatch):
    """Every ``spec.delete`` copies the whole model, so a pass that deletes duplicates one at a time
    costs their number times the world's size. The pass deletes none of them that way, at any size."""
    for n in (3, 12):
        spec = _world_of(n, tmp_path)
        calls = _count_deletes(monkeypatch)
        deduplicate_assets(spec)
        assert calls == []
        assert spec.compile().nmesh == 1


def test_identical_builtin_textures_merge_too(tmp_path):
    """A builtin texture repeated per attached copy (a checker each) is one texture once merged, its
    materials one material, and every geom draws as it did."""
    spec = _mixed_world(3, tmp_path, kinds=("c",))
    before = spec.compile()
    spec = _mixed_world(3, tmp_path, kinds=("c",))
    deduplicate_assets(spec)
    model = spec.compile()
    assert before.ntex == 4 and model.ntex == 2  # three checkers -> one, beside the skybox
    assert len({int(m) for m in model.geom_matid}) == 1
    a, b = model_signature(before), model_signature(model)
    for (_, *geom_a, mat_a), (_, *geom_b, mat_b) in zip(a["geoms"], b["geoms"], strict=True):
        assert geom_a == geom_b
        # The same values and texture bytes, under the survivor's names.
        assert mat_a[1] == mat_b[1]
        assert [t and t[1] for t in mat_a[2]] == [t and t[1] for t in mat_b[2]]



class LateAttacher(Plugin):
    """Attaches two copies of the prop in ``build`` and two more in ``build_late``."""

    dir = None

    def build(self, spec, ctx):
        self._attach(spec, "early")

    def build_late(self, spec, ctx):
        self._attach(spec, "late")

    def _attach(self, spec, when):
        for i in range(2):
            child = mujoco.MjSpec.from_string(_prop(LateAttacher.dir))
            spec.attach(child, prefix=f"{when}{i}_", frame=spec.worldbody.add_frame())


def test_what_build_late_attaches_is_merged_too(tmp_path, monkeypatch):
    """Copies attached in ``build_late`` meet a second pass, so they share the first one's assets."""
    from roqsim import engine as engine_module
    from roqsim.config import load_config_from_dict
    from roqsim.engine import Engine

    monkeypatch.setattr(LateAttacher, "dir", tmp_path)
    passes = []
    dedup = engine_module.deduplicate_assets
    monkeypatch.setattr(
        engine_module, "deduplicate_assets", lambda spec: passes.append(1) or dedup(spec)
    )
    engine = Engine(load_config_from_dict({"components": [{f"{__name__}:LateAttacher": {}}]}))
    engine.ctx.seed = 1
    engine.setup()
    try:
        m = engine.ctx.model
        assert len(passes) == 2
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_TEXTURE, t) for t in range(m.ntex)]
        assert m.nmesh == 1 and [n for n in names if n.endswith("_t")] == ["early0_t"]
    finally:
        engine.shutdown()
