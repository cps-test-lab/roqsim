"""Opening a roof: what the ``ceiling`` plugin removes, what it leaves, and what that costs.

The removal is held to a plain one, :class:`ReferenceCeiling` below, one delete per geom: the same
geoms, bodies, materials, textures and meshes by name and in order, every entity on its body at the
same pose. A world here is a room whose roof is a box and a mesh, lamps attached per copy with their own
mesh and texture (the duplicates the engine merges), and fields of ceiling geometry: plugins that
place a body under the soffit, register an entity by it, and leave it empty once the roof is gone.
"""

from __future__ import annotations

import itertools
import math
import struct
import zlib

import mujoco
import numpy as np
import pytest

from roqsim import cut
from roqsim.config import load_config_from_dict
from roqsim.context import Entity, SimContext
from roqsim.cut import trim_above_cut
from roqsim.engine import Engine
from roqsim.plugin import Plugin
from roqsim.plugins.ceiling import CeilingPlugin

T = mujoco.mjtObj
CUT = 2.5


def test_names_added_after_the_ceiling_is_built_are_found():
    spec = mujoco.MjSpec()
    room = spec.worldbody.add_body(name="room")
    room.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_BOX, size=[2.0, 2.0, 0.05])
    room.add_geom(
        name="roof", type=mujoco.mjtGeom.mjGEOM_BOX, size=[2.0, 2.0, 0.05], pos=[0.0, 0.0, 3.0]
    )
    CeilingPlugin({"above_z": 2.5, "keep": False}).build(spec, SimContext(config={}))
    box = spec.worldbody.add_body(name="box")
    box.add_freejoint()
    box.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1])
    box.add_site(name="box/grip")
    assert spec.body("box") is not None
    assert spec.site("box/grip") is not None and spec.site("box/grip").parent.name == "box"
    assert {g.name for g in spec.geoms} >= {"floor"} and "roof" not in {g.name for g in spec.geoms}


# --- the world --------------------------------------------------------------------------------


def _files(tmp_path):
    """A tetrahedron mesh and a 1x1 PNG on disk, for the roof, the lamps and the fields' shades."""
    obj = tmp_path / "shape.obj"
    obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\n")
    png = tmp_path / "tex.png"

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))

    png.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00\xff"))
        + chunk(b"IEND", b"")
    )
    return str(obj), str(png)


class Room(Plugin):
    """Floor, walls, a roof of a box and a mesh, and ``lamps`` attached copies of a textured lamp:
    a mesh shade hung above the cut on a rod that reaches below it."""

    def build(self, spec, ctx):
        obj, png = self.config["obj"], self.config["png"]
        spec.add_mesh(name="roof_mesh", file=obj, scale=[4.0, 4.0, 0.1])
        room = spec.worldbody.add_body(name="room")
        box = mujoco.mjtGeom.mjGEOM_BOX
        room.add_geom(name="room_floor", type=box, size=[5.0, 5.0, 0.05])
        room.add_geom(name="room_wall", type=box, size=[5.0, 0.1, 1.5], pos=[0.0, 5.0, 1.5])
        room.add_geom(name="roof", type=box, size=[5.0, 5.0, 0.05], pos=[0.0, 0.0, 3.05])
        room.add_geom(
            name="roof_shell",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="roof_mesh",
            pos=[0, 0, 3.2],
        )
        for i in range(self.config.get("lamps", 0)):
            lamp = mujoco.MjSpec.from_string(
                "<mujoco><asset>"
                f'<mesh name="shade" file="{obj}" scale="0.2 0.2 0.2"/>'
                f'<texture name="t" type="2d" file="{png}"/>'
                '<material name="m" texture="t"/>'
                '</asset><worldbody><body name="lamp">'
                '<geom name="shade" type="mesh" mesh="shade" material="m" pos="0 0 2.7"/>'
                '<geom name="rod" type="cylinder" size="0.01 0.4" pos="0 0 2.6"/>'
                "</body></worldbody></mujoco>"
            )
            spec.attach(lamp, prefix=f"lamp{i}/", frame=spec.worldbody.add_frame(pos=[i, 1, 0]))


class Field(Plugin):
    """Ceiling geometry as a fitting places it: a child spec with one root body, attached on a frame
    on the worldbody, and an entity registered by that body.

    ``panels`` boxes hang just under the soffit at ``z``, with a mesh shade among them; ``drop``
    adds a pendant reaching below the cut, so the body is left with one geom. The frame is turned by
    ``yaw`` and ``roll`` (degrees, given as Euler angles with ``euler: true``): rolled a quarter
    turn, a geom that is long along the field's y hangs down through the cut.
    """

    provides_entity = True

    def build(self, spec, ctx):
        c = self.config
        child = mujoco.MjSpec()
        child.add_material(name="panel", rgba=[1, 1, 1, 1])
        child.add_mesh(name="shade", file=c["obj"], scale=[0.1, 0.1, 0.1])
        body = child.worldbody.add_body(name="field")
        box = mujoco.mjtGeom.mjGEOM_BOX
        for i in range(c.get("panels", 3)):
            body.add_geom(
                name=f"panel_{i:02d}",
                type=box,
                size=[0.2, 0.2, 0.02],
                pos=[0.5 * i, 0.0, -0.05],
                material="panel",
                contype=0,
                conaffinity=0,
            )
        body.add_geom(
            name="shade", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="shade", pos=[0, 0.4, -0.2]
        )
        body.add_geom(name="slat", type=box, size=[0.02, 0.6, 0.02], pos=[0, -0.8, -0.1])
        if c.get("drop"):
            body.add_geom(
                name="pendant",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[0.02, 0.5, 0],
                pos=[0, 0, -0.5],
            )
        frame = spec.worldbody.add_frame(pos=c["at"])
        yaw, roll = math.radians(c.get("yaw", 0.0)), math.radians(c.get("roll", 0.0))
        if c.get("euler"):
            frame.alt.type = mujoco.mjtOrientation.mjORIENTATION_EULER
            frame.alt.euler = [c.get("roll", 0.0), 0.0, c.get("yaw", 0.0)]
        else:
            qz = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
            qx = [math.cos(roll / 2), math.sin(roll / 2), 0, 0]
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, np.array(qz), np.array(qx))
            frame.quat = q
        self.place(child, frame, ctx)
        spec.attach(child, prefix=c["prefix"], frame=frame)

    def place(self, child, frame, ctx):
        """What a fitting does with its child before attaching it; nothing, for this one."""

    def configure(self, ctx):
        ctx.entities.add(
            Entity(name=self.address, kind="prop", body=self.config["prefix"] + "field")
        )


class ReferenceCeiling(Plugin):
    """The ceiling's removal in its plainest form: the oracle for what is removed.

    A copy of the world compiled, every geom whose posed AABB lies wholly above ``above_z`` deleted
    one ``spec.delete`` at a time, then every mesh only those geoms used.
    """

    def build(self, spec, ctx):
        above_z = self.config["above_z"]
        model = spec.copy().compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        corners = np.array(list(itertools.product((-1.0, 1.0), repeat=3)))
        names = set()
        for g in range(model.ngeom):
            local = model.geom_aabb[g][:3] + corners * model.geom_aabb[g][3:]
            world_z = data.geom_xpos[g][2] + local @ data.geom_xmat[g].reshape(3, 3)[2]
            if world_z.min() > above_z:
                nm = mujoco.mj_id2name(model, T.mjOBJ_GEOM, g)
                if nm:
                    names.add(nm)
        orphans = set()
        for geom in list(spec.geoms):
            if geom.name in names:
                if geom.meshname:
                    orphans.add(geom.meshname)
                spec.delete(geom)
        used = {geom.meshname for geom in spec.geoms if geom.meshname}
        for mesh in list(spec.meshes):
            if mesh.name in orphans and mesh.name not in used:
                spec.delete(mesh)


#: Fields as a fitting lays them out, each a different case of the cut.
FIELDS = [
    {"at": [0.0, 0.0, 3.0]},  # wholly above: the body is emptied
    {"at": [2.0, 0.0, 3.0], "yaw": 30.0, "drop": True},  # a pendant through the cut stays
    {"at": [0.0, 2.0, 3.0], "roll": 90.0},  # rolled: the slat hangs down through the cut
    {"at": [2.0, 2.0, 3.0], "roll": 90.0, "yaw": 45.0, "euler": True},  # the same, as Euler angles
    {"at": [4.0, 0.0, 2.4]},  # wholly below the cut: nothing goes
]


def _world(
    tmp_path, ceiling, fields=FIELDS, lamps=3, field_cls=Field, ceiling_first=False, before=None
):
    obj, png = _files(tmp_path)
    components = [{f"{__name__}:Room": {"obj": obj, "png": png, "lamps": lamps}, "name": "room"}]
    for i, f in enumerate(fields):
        cfg = {"obj": obj, "prefix": f"f{i}/", **f}
        components.append({f"{__name__}:{field_cls.__name__}": cfg, "name": f"field_{i}"})
    if ceiling is not None:
        components.insert(1 if ceiling_first else len(components), ceiling)
    engine = Engine(load_config_from_dict({"sim": {}, "components": components}, base_dir=tmp_path))
    engine.ctx.seed = 1
    if before is not None:
        before(engine)
    engine.setup()
    engine.reset()
    return engine


def _opened(tmp_path, **kw):
    return _world(tmp_path, {"ceiling": {"keep": False, "above_z": CUT}, "name": "ceiling"}, **kw)


def _reference(tmp_path, **kw):
    return _world(tmp_path, {f"{__name__}:ReferenceCeiling": {"above_z": CUT}, "name": "ref"}, **kw)


def _names(model, kind, n):
    return [mujoco.mj_id2name(model, kind, i) for i in range(n)]


def _contents(model):
    return {
        "geoms": _names(model, T.mjOBJ_GEOM, model.ngeom),
        "bodies": _names(model, T.mjOBJ_BODY, model.nbody),
        "materials": _names(model, T.mjOBJ_MATERIAL, model.nmat),
        "textures": _names(model, T.mjOBJ_TEXTURE, model.ntex),
        "meshes": _names(model, T.mjOBJ_MESH, model.nmesh),
    }


def _poses(engine):
    """Every entity's body, by id, with its world position and orientation after reset."""
    m, d = engine.ctx.model, engine.ctx.data
    out = {}
    for name in engine.ctx.entities.names():
        body = engine.ctx.entities.get(name).body
        if body is None:
            continue
        b = m.body(body).id
        out[name] = (body, b, np.round(d.xpos[b], 12).tolist(), np.round(d.xquat[b], 12).tolist())
    return out


# --- the same removal as the reference --------------------------------------------------------


def test_the_same_geoms_materials_textures_and_meshes_go_as_in_the_reference(tmp_path):
    opened, reference = _opened(tmp_path), _reference(tmp_path)
    try:
        got, want = _contents(opened.ctx.model), _contents(reference.ctx.model)
        assert got == want
        # The cases above are all there: some of every kind goes, and some stays.
        geoms = set(got["geoms"])
        assert {"roof", "roof_shell", "lamp0/shade", "f0/panel_00", "f2/panel_00"}.isdisjoint(geoms)
        assert {
            "room_floor",
            "room_wall",
            "lamp0/rod",
            "f1/pendant",
            "f2/slat",
            "f3/slat",
            "f4/panel_00",
        } <= geoms
        assert "roof_mesh" not in got["meshes"]
    finally:
        opened.shutdown()
        reference.shutdown()


def test_every_entity_resolves_at_its_pose_with_the_roof_open(tmp_path):
    """An entity registered by a body the removal empties still names that body, which sits where
    it sat with the roof on."""
    opened = _opened(tmp_path)
    kept = _world(tmp_path, None)
    reference = _reference(tmp_path)
    try:
        poses = _poses(opened)
        assert set(poses) >= {f"field_{i}" for i in range(len(FIELDS))}
        assert poses == _poses(reference)
        m = opened.ctx.model
        assert m.body_geomnum[m.body("f0/field").id] == 0  # emptied, still there
        k = {n: (p[0], p[2], p[3]) for n, p in _poses(kept).items()}
        assert {n: (p[0], p[2], p[3]) for n, p in poses.items()} == k
    finally:
        for e in (opened, kept, reference):
            e.shutdown()


def test_a_field_listed_after_the_ceiling_keeps_its_geometry(tmp_path):
    """Build order is list order: the ceiling removes only what was built before it."""
    opened = _opened(tmp_path, ceiling_first=True)
    try:
        geoms = set(_names(opened.ctx.model, T.mjOBJ_GEOM, opened.ctx.model.ngeom))
        assert "roof" not in geoms and "f0/panel_00" in geoms
    finally:
        opened.shutdown()


def test_keeping_the_ceiling_removes_nothing(tmp_path):
    opened = _world(tmp_path, {"ceiling": {"keep": True}, "name": "ceiling"})
    kept = _world(tmp_path, None)
    try:
        assert _contents(opened.ctx.model) == _contents(kept.ctx.model)
    finally:
        opened.shutdown()
        kept.shutdown()


def test_the_measuring_copy_compiles_one_of_each_identical_asset(tmp_path, monkeypatch):
    """The ceiling measures heights on a compiled copy of the world before the engine merges its
    duplicate assets; that copy compiles each identical mesh and texture once, however many props
    carry one."""
    seen = []
    compile_ = mujoco.MjSpec.compile
    build = CeilingPlugin.build
    measuring = []

    def recording(self, *args, **kwargs):
        model = compile_(self, *args, **kwargs)
        if measuring:
            seen.append((model.nmesh, model.ntex))
        return model

    def ceiling_build(self, spec, ctx):
        measuring.append(1)
        try:
            build(self, spec, ctx)
        finally:
            measuring.clear()

    monkeypatch.setattr(mujoco.MjSpec, "compile", recording)
    monkeypatch.setattr(CeilingPlugin, "build", ceiling_build)
    for lamps in (1, 6):
        _opened(tmp_path, lamps=lamps).shutdown()
    assert len(seen) == 2 and seen[0] == seen[1]


# --- trimmed at source ------------------------------------------------------------------------


class TrimField(Field):
    """A fitting that leaves out, before it attaches, what an opened ceiling would remove."""

    def place(self, child, frame, ctx):
        trim_above_cut(child, frame, ctx)


def test_fields_that_trim_themselves_leave_the_same_world(tmp_path):
    opened = _opened(tmp_path, field_cls=TrimField)
    reference = _reference(tmp_path, field_cls=TrimField)  # declares no cut: nothing is trimmed
    try:
        assert _contents(opened.ctx.model) == _contents(reference.ctx.model)
        assert _poses(opened) == _poses(reference)
        m, r = opened.ctx.model, reference.ctx.model
        assert m.body_geomnum[m.body("f0/field").id] == 0
        # An emptied body is added back as it was: every compiled body value is the same.
        for attr in (a for a in dir(m) if a.startswith("body_")):
            assert np.array_equal(getattr(m, attr), getattr(r, attr)), attr
    finally:
        opened.shutdown()
        reference.shutdown()


def _grid(n):
    """``n`` copies of :data:`FIELDS`' cases, laid side by side."""
    return [
        {**f, "at": [f["at"][0] + 10.0 * (i // len(FIELDS)), f["at"][1], f["at"][2]]}
        for i, f in ((i, FIELDS[i % len(FIELDS)]) for i in range(n))
    ]


def test_the_world_is_deleted_from_as_often_at_any_size(tmp_path, monkeypatch):
    """Every ``spec.delete`` is a pass over the spec it is made on. Deletes on the world stay as many
    whatever the number of fields (the roof, its mesh, the lamps' shades); the fields' own grow with
    their number, each a pass over one field."""
    delete = mujoco.MjSpec.delete

    def run(n):
        counts = {"world": 0, "child": 0}
        holder = []

        def counting(self, element):
            world = holder[0].ctx.spec if holder else None
            counts["world" if self is world else "child"] += 1
            return delete(self, element)

        monkeypatch.setattr(mujoco.MjSpec, "delete", counting)
        engine = _opened(
            tmp_path, fields=_grid(n), field_cls=TrimField, lamps=2, before=holder.append
        )
        engine.shutdown()
        monkeypatch.setattr(mujoco.MjSpec, "delete", delete)
        return counts

    small, large = run(len(FIELDS)), run(4 * len(FIELDS))
    assert small["world"] == large["world"] > 0
    assert large["child"] == 4 * small["child"] > 0


def test_a_field_listed_after_the_ceiling_is_told_no_cut(tmp_path):
    opened = _opened(tmp_path, field_cls=TrimField, ceiling_first=True)
    try:
        geoms = set(_names(opened.ctx.model, T.mjOBJ_GEOM, opened.ctx.model.ngeom))
        assert "roof" not in geoms and "f0/panel_00" in geoms
    finally:
        opened.shutdown()


class Probe(Plugin):
    """Records the cut it is told while it builds."""

    seen: dict = {}

    def build(self, spec, ctx):
        Probe.seen[self.config["at"]] = ctx.cut_above


def test_the_cut_is_the_lowest_of_the_ceilings_after_a_plugin(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(Probe, "seen", seen)
    components = [
        {f"{__name__}:Probe": {"at": "first"}, "name": "p1"},
        {"ceiling": {"keep": False, "above_z": 3.0}, "name": "high"},
        {f"{__name__}:Probe": {"at": "between"}, "name": "p2"},
        {"ceiling": {"keep": False, "above_z": 2.0}, "name": "low"},
        {"ceiling": {"keep": True, "above_z": 1.0}, "name": "kept"},
        {f"{__name__}:Probe": {"at": "last"}, "name": "p3"},
    ]
    engine = Engine(load_config_from_dict({"sim": {}, "components": components}, base_dir=tmp_path))
    engine.ctx.seed = 1
    try:
        engine.setup()
        assert seen == {"first": 2.0, "between": 2.0, "last": None}
        assert engine.ctx.cut_above is None
    finally:
        engine.shutdown()


def test_trimming_without_a_cut_touches_nothing():
    spec = mujoco.MjSpec()
    child = mujoco.MjSpec()
    child.worldbody.add_body(name="b").add_geom(
        name="g", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1]
    )
    ctx = SimContext(config={})
    ctx.spec = spec
    frame = spec.worldbody.add_frame(pos=[0, 0, 10])
    assert trim_above_cut(child, frame, ctx) == 0 and len(child.geoms) == 1
    ctx.cut_above = 5.0
    assert trim_above_cut(child, frame, ctx) == 1 and len(child.geoms) == 0


def test_trimming_refuses_a_frame_whose_pose_is_not_known_yet():
    spec = mujoco.MjSpec()
    ctx = SimContext(config={})
    ctx.spec, ctx.cut_above = spec, 2.0
    child = mujoco.MjSpec()
    on_body = spec.worldbody.add_body(name="carrier", pos=[0, 0, 5]).add_frame()
    nested = spec.worldbody.add_frame().add_frame()
    for frame in (on_body, nested):
        with pytest.raises(ValueError, match="worldbody"):
            trim_above_cut(child, frame, ctx)


def test_a_large_field_is_emptied_in_one_delete(tmp_path, monkeypatch):
    """A field wholly above the cut is emptied in one delete however many panels it has, so a field
    of a whole hall costs no pass over itself per panel."""
    delete = mujoco.MjSpec.delete

    def run(panels):
        calls = []

        def counting(self, element):
            calls.append(type(element).__name__)
            return delete(self, element)

        monkeypatch.setattr(mujoco.MjSpec, "delete", counting)
        field = {"at": [0.0, 0.0, 3.0], "panels": panels}
        _opened(tmp_path, fields=[field], field_cls=TrimField, lamps=0).shutdown()
        monkeypatch.setattr(mujoco.MjSpec, "delete", delete)
        return calls

    assert run(10) == run(80)


@pytest.mark.parametrize(
    ("referring", "count"),
    [
        ('<contact><exclude name="r" body1="low" body2="high"/></contact>', "nexclude"),
        ('<sensor><framepos name="r" objtype="body" objname="high"/></sensor>', "nsensor"),
        ('<equality><weld name="r" body1="low" body2="high"/></equality>', "neq"),
        (
            '<custom><tuple name="r"><element objtype="body" objname="high"/></tuple></custom>',
            "ntuple",
        ),
    ],
)
def test_what_refers_to_an_emptied_body_stays(referring, count):
    """Deleting a body deletes what names it; a trim removes geoms only, as the ceiling does."""
    child = mujoco.MjSpec.from_string(
        f"<mujoco>{referring}<worldbody>"
        '<body name="low" pos="0 0 -5"><geom name="l" size="0.1"/></body>'
        '<body name="high"><geom name="h" size="0.1"/></body>'
        "</worldbody></mujoco>"
    )
    spec = mujoco.MjSpec()
    ctx = SimContext(config={})
    ctx.spec, ctx.cut_above = spec, 2.0
    frame = spec.worldbody.add_frame(pos=[0, 0, 3])
    assert trim_above_cut(child, frame, ctx) == 1
    spec.attach(child, prefix="c/", frame=frame)
    model = spec.compile()
    assert getattr(model, count) == 1
    assert model.body_geomnum[model.body("c/high").id] == 0


def _attached(child_xml, trim, at=(0.0, 0.0, 3.0), above=2.0):
    """The world of *child_xml* attached at *at*, its geoms above *above* trimmed before the attach or
    deleted one by one after it."""
    spec, child = mujoco.MjSpec(), mujoco.MjSpec.from_string(child_xml)
    ctx = SimContext(config={})
    ctx.spec, ctx.cut_above = spec, above
    frame = spec.worldbody.add_frame(pos=at)
    if trim:
        trim_above_cut(child, frame, ctx)
    spec.attach(child, prefix="c/", frame=frame)
    if not trim:
        CeilingPlugin({"above_z": above, "keep": False}).build(spec, ctx)
    return spec.compile()


@pytest.mark.parametrize(
    "child",
    [
        # Two unnamed bodies, the first emptied: it is not the last, whatever its name says.
        '<worldbody><body pos="1 0 0"><geom name="a" size="0.1"/></body>'
        '<body pos="2 0 -5"><geom name="b" size="0.1"/></body></worldbody>',
        '<worldbody><body name="a" simple="false"><geom name="a" size="0.1"/></body></worldbody>',
        '<worldbody><body name="a" mocap="true"><geom name="a" size="0.1"/></body></worldbody>'
        '<keyframe><key name="k" mpos="1 2 3"/></keyframe>',
    ],
    ids=["unnamed-siblings", "not-simple", "keyframe"],
)
def test_a_trimmed_child_compiles_to_what_the_ceiling_would_leave(child):
    child = f"<mujoco>{child}</mujoco>"
    trimmed, deleted = _attached(child, trim=True), _attached(child, trim=False)
    for attr in (a for a in dir(deleted) if a.startswith(("body_", "geom_", "key_"))):
        assert np.array_equal(getattr(trimmed, attr), getattr(deleted, attr)), attr


def test_every_body_attribute_and_element_kind_is_accounted_for():
    """An attribute or an element kind a MuJoCo release adds fails here, not in a trimmed world."""
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body()
    contents = {"bodies", "cameras", "frames", "geoms", "joints", "lights", "sites"}
    place = {"compiler", "frame", "id", "name", "parent", "plugin", "signature", "classname"}
    known = {*cut._BODY_ATTRS, "alt", "ialt"} | contents | place
    assert {
        a for a in dir(body) if not a.startswith("_") and not callable(getattr(body, a))
    } == known
    kinds = {
        a
        for a in dir(mujoco.MjSpec)
        if not a.startswith("_")
        and a != "copy_during_attach"  # write-only
        and isinstance(getattr(spec, a), type(spec.geoms))
    }
    # What a body holds, the assets, and the free-standing data name no body.
    harmless = contents | {"hfields", "materials", "meshes", "textures", "numerics", "texts"}
    assert kinds - harmless == set(cut._REFERRING)


def test_trimming_refuses_a_scaled_frame():
    spec = mujoco.MjSpec()
    ctx = SimContext(config={})
    ctx.spec, ctx.cut_above = spec, 2.0
    frame = spec.worldbody.add_frame(pos=[0, 0, 3])
    frame.scale = [2.0, 2.0, 2.0]
    with pytest.raises(ValueError, match="scale"):
        trim_above_cut(mujoco.MjSpec(), frame, ctx)
