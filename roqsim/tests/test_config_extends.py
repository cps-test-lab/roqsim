"""World inheritance: the ``extends`` / ``disable`` composition keys (see config._resolve_inheritance)."""

from __future__ import annotations

import textwrap

import pytest

from roqsim.config import instantiate_plugins, load_config
from roqsim.plugin import PluginError


def _write(dir_, name: str, text: str):
    path = dir_ / name
    path.write_text(textwrap.dedent(text))
    return path


def _parent(dir_, **sim):
    """A parent world with a relative ``sim.world`` and two named furniture plugins."""
    world = sim.pop("world", "scene/scene.xml")
    extra = "".join(f"  {k}: {v}\n" for k, v in sim.items())
    return _write(
        dir_,
        "parent.yaml",
        f"""
        sim:
          world: {world}
          pacing: realtime
        {extra}components:
          - spawn_model: {{model: industrial_table}}
            name: table_1
          - spawn_model: {{model: industrial_table}}
            name: table_2
          - dummy: {{}}
            name: greeter
        """,
    )


def test_child_plugins_appended_after_parent(tmp_path):
    from installed_requirements import not_testable

    if why := not_testable("roqsim_humanoid"):
        pytest.skip(f"the child spawns roqsim_humanoid's oli: {why}")
    _parent(tmp_path)
    child = _write(
        tmp_path,
        "child.yaml",
        """
        extends: parent.yaml
        components:
          - spawn_robot: {model: oli, prefix: oli_}
            name: oli
        """,
    )
    cfg = load_config(child)
    # `declared` is what the two documents said; `plugins` is that plus what their models' manifests
    # contribute, which is not what this test is about.
    refs = [s.ref for s in cfg.declared]
    assert refs == [
        "spawn_model",
        "spawn_model",
        "dummy",
        "spawn_robot",
    ]  # parent first, child last


def test_sim_block_deep_merged_child_wins(tmp_path):
    _parent(tmp_path)
    child = _write(
        tmp_path,
        "child.yaml",
        """
        extends: parent.yaml
        sim:
          timestep: 0.001
        components: []
        """,
    )
    cfg = load_config(child)
    assert cfg.timestep == 0.001  # child adds it
    assert cfg.pacing == "realtime"  # inherited from the parent


def test_parent_relative_world_is_absolutized(tmp_path):
    # Parent lives in a subdir; its relative sim.world must resolve against the PARENT dir, not the
    # child's, once inherited.
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "scene").mkdir()
    (sub / "scene" / "scene.xml").write_text("<mujoco/>")
    _parent(sub)
    child = _write(
        tmp_path,
        "child.yaml",
        """
        extends: sub/parent.yaml
        components: []
        """,
    )
    cfg = load_config(child)
    assert cfg.sim["world"] == str((sub / "scene" / "scene.xml").resolve())


def test_disable_drops_named_plugin(tmp_path):
    _parent(tmp_path)
    child = _write(
        tmp_path,
        "child.yaml",
        """
        extends: parent.yaml
        disable: [table_2, greeter]
        components: []
        """,
    )
    cfg = load_config(child)
    # Both matched by their LABEL -- one key, whether the entry named itself or fell back to its ref.
    # And turned OFF rather than deleted: the entry stays addressable, stays in the record, and a
    # later override can turn it back on. Nothing is constructed for a disabled entry.
    assert [(s.label, s.enabled) for s in cfg.declared] == [
        ("table_1", True),
        ("table_2", False),
        ("greeter", False),
    ]
    assert [type(p).__name__ for p in instantiate_plugins(cfg)] == ["SpawnModelPlugin"]


def test_disable_then_re_add_is_how_you_modify_an_inherited_plugin(tmp_path):
    """The override pattern this module's own docstring documents: "To *modify* an inherited plugin,
    ``disable`` it and re-add a tweaked copy in the child's ``components``."

    It has to survive the duplicate-label check, and only just does: `disable` turns the inherited
    entry OFF rather than removing it, so the document really does carry two entries under one
    label. A disabled one builds nothing and registers nothing, so it cannot be what another label
    silently stands in for -- which is the thing that check exists to catch.
    """
    _parent(tmp_path)
    child = _write(
        tmp_path,
        "child.yaml",
        """
        extends: parent.yaml
        disable: [table_2]
        components:
          - spawn_model: {model: industrial_table, pose: {position: {x: 1.0, y: 0.0, z: 0.0}}}
            name: table_2
        """,
    )
    cfg = load_config(child)
    labels = [(s.label, s.enabled) for s in cfg.declared]
    assert labels == [("table_1", True), ("table_2", False), ("greeter", True), ("table_2", True)]
    # ...and exactly one table_2 is built: the tweaked copy, not the inherited one.
    assert [type(p).__name__ for p in instantiate_plugins(cfg)] == [
        "SpawnModelPlugin",
        "DummyPlugin",
        "SpawnModelPlugin",
    ]


def test_two_live_entries_under_one_label_still_raise(tmp_path):
    """The guard the test above must not have loosened: two ENABLED entries sharing a label are
    still one instance standing in for the other, and are still refused."""
    _parent(tmp_path)
    child = _write(
        tmp_path,
        "child.yaml",
        """
        extends: parent.yaml
        components:
          - spawn_model: {model: industrial_table}
            name: table_1
        """,
    )
    with pytest.raises(PluginError, match="two components labelled"):
        load_config(child)


def test_disable_unknown_selector_raises(tmp_path):
    _parent(tmp_path)
    child = _write(
        tmp_path,
        "child.yaml",
        """
        extends: parent.yaml
        disable: [does_not_exist]
        components: []
        """,
    )
    with pytest.raises(PluginError, match="matched no inherited entry"):
        load_config(child)


def test_disable_without_extends_raises(tmp_path):
    child = _write(
        tmp_path,
        "child.yaml",
        """
        disable: [foo]
        components: []
        """,
    )
    with pytest.raises(PluginError, match="'disable' requires 'extends'"):
        load_config(child)


def test_extends_cycle_raises(tmp_path):
    _write(tmp_path, "a.yaml", "extends: b.yaml\ncomponents: []\n")
    _write(tmp_path, "b.yaml", "extends: a.yaml\ncomponents: []\n")
    with pytest.raises(PluginError, match="cycle detected"):
        load_config(tmp_path / "a.yaml")


def test_extends_missing_target_raises(tmp_path):
    child = _write(tmp_path, "child.yaml", "extends: nope.yaml\ncomponents: []\n")
    with pytest.raises(PluginError, match="world YAML not found"):
        load_config(child)


def test_extends_package_ref_resolves(tmp_path):
    # A real installed world resolves through its `<package>:<world>` ref and brings its own plugin
    # stack; the child appends a robot on top. Uses a shipped world on purpose: the point is that the
    # entry-point lookup works, which a tmp_path fixture cannot exercise.
    child = _write(
        tmp_path,
        "child.yaml",
        """
        extends: roqsim_scenes:depot
        sim:
          timestep: 0.001
        components:
          - spawn_robot: {model: turtlebot4, prefix: robot_, pose: {position: {x: -8.0, y: 0.0}}}
            name: robot
        """,
    )
    cfg = load_config(child)
    assert cfg.timestep == 0.001
    assert cfg.declared[-1].ref == "spawn_robot"
    # Named by package, as the parent was reached: a path into this interpreter's install would be
    # recorded into the run's provenance and rebuild nowhere else.
    assert cfg.sim["world"] == "roqsim_scenes:depot/depot.xml"
    assert len(cfg.plugins) > 1  # the parent's own plugins are inherited


def test_a_package_parents_world_is_inherited_by_reference_and_resolves(tmp_path, monkeypatch):
    """The provenance of a run made from a world that extends a package's world names the MJCF as
    `<package>:<path>`; resolving that ref finds the file wherever the package is installed."""
    from roqsim.config import SimConfig
    from roqsim.world import world_file

    site = tmp_path / "site"
    (site / "fake_scenes" / "worlds" / "hall").mkdir(parents=True)
    (site / "fake_scenes" / "__init__.py").write_text(
        "from pathlib import Path\nWORLDS_DIR = Path(__file__).parent / 'worlds'\n"
    )
    mjcf = site / "fake_scenes" / "worlds" / "hall" / "hall.xml"
    mjcf.write_text("<mujoco/>")
    (site / "fake_scenes" / "worlds" / "hall.yaml").write_text(
        "sim: {world: hall/hall.xml}\ncomponents: []\n"
    )
    monkeypatch.syspath_prepend(str(site))
    child = _write(tmp_path, "child.yaml", "extends: fake_scenes:hall\ncomponents: []\n")
    cfg = load_config(child)
    assert cfg.sim["world"] == "fake_scenes:hall/hall.xml"
    assert world_file(cfg.sim["world"], tmp_path) == str(mjcf)
    # A record of this run carries the ref, and rebuilding from it needs no path of this machine.
    assert SimConfig.from_record(cfg.as_record()).sim["world"] == "fake_scenes:hall/hall.xml"


_BOX = """<mujoco model="{name}">
  <worldbody><body name="{name}"><geom type="box" size="0.1 0.1 0.1"/></body></worldbody>
</mujoco>
"""


def _model(dir_, name):
    (dir_ / "props").mkdir(parents=True, exist_ok=True)
    (dir_ / "props" / f"{name}.xml").write_text(_BOX.format(name=name))


def _paths_parent(dir_):
    """A parent world naming a model and a plugin file by paths relative to itself."""
    _model(dir_, "crate")
    (dir_ / "plugins").mkdir(exist_ok=True)
    (dir_ / "plugins" / "marker.py").write_text(
        "from roqsim.plugin import Plugin\n\n\nclass Marker(Plugin):\n    pass\n"
    )
    return _write(
        dir_,
        "parent.yaml",
        """
        components:
          - spawn_model: {model: props/crate.xml, prefix: crate/}
            name: crate
          - plugins/marker.py:Marker: {}
            name: marker
        """,
    )


def test_an_inherited_entry_resolves_its_paths_against_the_document_that_declared_it(tmp_path):
    parent_dir, child_dir = tmp_path / "lib" / "base", tmp_path / "worlds"
    parent_dir.mkdir(parents=True)
    child_dir.mkdir()
    _paths_parent(parent_dir)
    _model(child_dir, "cone")  # the child's own entry stays relative to the child
    child = _write(
        child_dir,
        "child.yaml",
        """
        extends: ../lib/base/parent.yaml
        components:
          - spawn_model: {model: props/cone.xml, prefix: cone/}
            name: cone
        """,
    )
    cfg = load_config(child)
    # refused before: props/crate.xml and plugins/marker.py were looked up beside child.yaml
    plugins = instantiate_plugins(cfg)
    dirs = {p.label: p.base_dir for p in plugins}
    assert dirs["crate"] == dirs["marker"] == parent_dir.resolve()
    assert dirs["cone"] == child_dir.resolve() == cfg.base_dir


def test_an_entry_two_documents_up_resolves_against_its_own(tmp_path):
    base, middle, leaf = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    for d in (base, middle, leaf):
        d.mkdir()
    _paths_parent(base)
    _write(middle, "middle.yaml", "extends: ../a/parent.yaml\n")
    child = _write(leaf, "leaf.yaml", "extends: ../b/middle.yaml\n")
    plugins = instantiate_plugins(load_config(child))
    assert {p.label: p.base_dir for p in plugins}["crate"] == base.resolve()


def test_where_an_inherited_entry_resolves_is_kept_in_the_record(tmp_path):
    from roqsim.config import SimConfig

    parent_dir = tmp_path / "base"
    parent_dir.mkdir()
    _paths_parent(parent_dir)
    child = _write(tmp_path, "child.yaml", "extends: base/parent.yaml\n")
    record = load_config(child).as_record()
    crate = next(c for c in record["components"] if c["name"] == "crate")
    assert crate["base_dir"] == str(parent_dir.resolve())
    again = SimConfig.from_record(record)
    dirs = {p.label: p.base_dir for p in instantiate_plugins(again)}
    assert dirs["crate"] == parent_dir.resolve()


def test_a_relative_base_dir_a_document_states_resolves_against_that_document(
    tmp_path, monkeypatch
):
    parent_dir, child_dir = tmp_path / "lib" / "base", tmp_path / "worlds"
    parent_dir.mkdir(parents=True)
    child_dir.mkdir()
    _model(parent_dir / "shared", "crate")
    _model(child_dir / "own", "cone")
    _write(
        parent_dir,
        "parent.yaml",
        """
        components:
          - spawn_model: {model: props/crate.xml, prefix: crate/}
            name: crate
            base_dir: shared
        """,
    )
    child = _write(
        child_dir,
        "child.yaml",
        """
        extends: ../lib/base/parent.yaml
        components:
          - spawn_model: {model: props/cone.xml, prefix: cone/}
            name: cone
            base_dir: own
        """,
    )
    monkeypatch.chdir(tmp_path)  # neither document's directory
    dirs = {p.label: p.base_dir for p in instantiate_plugins(load_config(child))}
    assert dirs["crate"] == (parent_dir / "shared").resolve()
    assert dirs["cone"] == (child_dir / "own").resolve()


def test_a_relative_base_dir_an_override_adds_resolves_against_the_world(tmp_path, monkeypatch):
    parent_dir, child_dir = tmp_path / "lib" / "base", tmp_path / "worlds"
    parent_dir.mkdir(parents=True)
    _paths_parent(parent_dir)
    _model(child_dir / "own", "cone")
    child = _write(child_dir, "child.yaml", "extends: ../lib/base/parent.yaml\n")
    added = {"spawn_model": {"model": "props/cone.xml", "prefix": "cone/"}, "name": "cone"}
    monkeypatch.chdir(tmp_path)  # not the world's directory
    cfg = load_config(
        child, {"components": {"crate": {"components": [{**added, "base_dir": "own"}]}}}
    )
    dirs = {p.label: p.base_dir for p in instantiate_plugins(cfg)}
    assert dirs["cone"] == (child_dir / "own").resolve()


@pytest.mark.parametrize("how", ["set", "override_file"])
def test_an_override_on_an_inherited_entry_names_a_file_beside_the_world_being_run(tmp_path, how):
    parent_dir, child_dir = tmp_path / "lib" / "base", tmp_path / "worlds"
    parent_dir.mkdir(parents=True)
    child_dir.mkdir()
    _paths_parent(parent_dir)
    _model(child_dir, "other")  # beside the child only, as on a run that swaps the model
    child = _write(child_dir, "child.yaml", "extends: ../lib/base/parent.yaml\n")
    if how == "set":
        overrides = {"components": {"crate": {"model": "props/other.xml"}}}
    else:
        from roqsim.config import overrides_from_files

        doc = _write(tmp_path, "run.yaml", "components:\n  crate:\n    model: props/other.xml\n")
        overrides = overrides_from_files([doc])
    cfg = load_config(child, overrides)
    plugins = {
        p.label: p for p in instantiate_plugins(cfg)
    }  # refused before: looked up in lib/base
    assert plugins["crate"].config["model"] == str((child_dir / "props" / "other.xml").resolve())
    assert plugins["marker"].base_dir == parent_dir.resolve()  # the rest still resolves there


def test_an_override_naming_nothing_beside_the_world_resolves_as_the_entry_does(tmp_path):
    parent_dir = tmp_path / "base"
    parent_dir.mkdir()
    _paths_parent(parent_dir)
    _model(parent_dir, "spare")  # beside the parent only
    child = _write(tmp_path, "child.yaml", "extends: base/parent.yaml\n")
    cfg = load_config(child, {"components": {"crate": {"model": "props/spare.xml"}}})
    plugins = {p.label: p for p in instantiate_plugins(cfg)}
    assert plugins["crate"].config["model"] == "props/spare.xml"


@pytest.mark.parametrize("value", ["crate", "."])
def test_an_override_naming_a_directory_beside_the_world_is_kept_as_written(tmp_path, value):
    # a prefix or a name is no path, though a directory beside the world may share it
    parent_dir, child_dir = tmp_path / "lib" / "base", tmp_path / "worlds"
    parent_dir.mkdir(parents=True)
    (child_dir / "crate").mkdir(parents=True)
    _paths_parent(parent_dir)
    child = _write(child_dir, "child.yaml", "extends: ../lib/base/parent.yaml\n")
    cfg = load_config(child, {"components": {"crate": {"prefix": value}}})
    assert next(s for s in cfg.plugins if s.label == "crate").config["prefix"] == value


def test_a_base_dir_inside_a_config_is_refused_as_a_sibling(tmp_path):
    _model(tmp_path, "crate")
    world = _write(
        tmp_path,
        "w.yaml",
        """
        components:
          - spawn_model: {model: props/crate.xml, base_dir: elsewhere}
            name: crate
        """,
    )
    with pytest.raises(PluginError, match="'base_dir' is a reserved sibling key"):
        load_config(world)


def test_a_manifest_entry_stating_a_base_dir_is_refused(tmp_path):
    from roqsim.config import PluginSpec
    from roqsim.manifest import expand_manifest

    _model(tmp_path, "robo")
    (tmp_path / "props" / "robo.manifest.yaml").write_text(
        "components:\n  - dummy: {}\n    name: helper\n    base_dir: elsewhere\n"
    )
    spawn = PluginSpec(ref="spawn_robot", name="robo", config={"model": "props/robo.xml"})
    # dropped before: merged into the injected entry without it
    with pytest.raises(
        PluginError, match="'helper' states 'base_dir:', which a manifest entry cannot"
    ):
        expand_manifest(spawn, [spawn], base_dir=tmp_path)


@pytest.mark.parametrize(
    "entry",
    [
        "  - dummy: {}\n    name: helper\n    base_dir: elsewhere\n",
        "  - dummy: {}\n    components:\n      - dummy: {}\n        name: helper\n"
        "        base_dir: elsewhere\n",
    ],
)
def test_every_reader_of_a_manifest_refuses_a_base_dir_in_it(tmp_path, entry):
    # an end-effector's manifest is read straight, not expanded through a spawn
    from roqsim.manifest import load_manifest

    _model(tmp_path, "tool")
    (tmp_path / "props" / "tool.manifest.yaml").write_text("components:\n" + entry)
    with pytest.raises(PluginError, match="'helper' states 'base_dir:'"):
        load_manifest(tmp_path / "props" / "tool.xml", base_dir=tmp_path)
