"""A scene manifest states its format and version, and the bake refuses one it cannot read.

``scene.json`` is the stage-1 output every importer writes and the bake reads. It is a common file
name, so a manifest that says what it is can be told from another tool's file of that name, and one
written to a later contract is refused by name rather than baked with the keys that happen to
overlap. Absent means version 1, the layout every manifest written before the stamp existed has.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from roqsim.textures import UVScaler
from roqsim_scenes import scene_manifest as sm
from roqsim_scenes.cli import floorplan_to_world as fw
from roqsim_scenes.cli import scene_to_floorplan, scene_to_map, scene_to_mjcf


def _scene(tmp_path, **stamp):
    manifest = {
        **stamp,
        "name": "s",
        "bounds_min": [0.0, 0.0, 0.0],
        "bounds_max": [1.0, 1.0, 1.0],
        "objects": [],
    }
    path = tmp_path / "scene.json"
    path.write_text(json.dumps(manifest))
    return str(path)


def _bake(scene_json):
    return scene_to_mjcf.build_spec(scene_json, {}, [], UVScaler(prefix="t_"))


def test_the_writer_stamps_format_and_the_least_version_that_states_it():
    manifest = fw.scene_manifest("r", (0.0, 0.0, 4.0, 3.0), 2.5, n_walls=1)
    assert (manifest["format"], manifest["version"]) == (sm.FORMAT, 1)
    outline = fw.scene_manifest("r", (0.0, 0.0, 4.0, 3.0), 2.5, n_walls=1, floor="outline")
    assert (outline["version"], outline["floor"]) == (2, "outline")


def test_a_bake_that_predates_the_floor_key_refuses_a_manifest_that_uses_it(tmp_path, monkeypatch):
    # an older bake reads up to version 1: it refuses the floor it would otherwise draw round
    monkeypatch.setattr(sm, "FORMAT_VERSION", 1)
    path = _scene(tmp_path, format=sm.FORMAT, version=2, floor="outline")
    with pytest.raises(ValueError, match="version 2"):
        _bake(path)


def test_an_unstamped_manifest_bakes(tmp_path):
    assert _bake(_scene(tmp_path)).modelname == "s"


def test_the_current_version_bakes(tmp_path):
    assert _bake(_scene(tmp_path, format=sm.FORMAT, version=sm.FORMAT_VERSION)).modelname == "s"


def test_a_newer_version_is_refused_naming_both(tmp_path):
    scene = _scene(tmp_path, format=sm.FORMAT, version=sm.FORMAT_VERSION + 1)
    with pytest.raises(
        ValueError, match=rf"version {sm.FORMAT_VERSION + 1}.*up to {sm.FORMAT_VERSION}"
    ):
        _bake(scene)


def test_another_format_is_refused_naming_it(tmp_path):
    """Another tool's scene.json shares the file name; baking it would fail far from the cause."""
    scene = _scene(tmp_path, format="example.other_scene", version=1)
    with pytest.raises(ValueError, match=r"'example\.other_scene'.*roqsim_scenes\.scene_manifest"):
        _bake(scene)


def test_the_blender_writer_stamps_the_same_pair():
    """usd_to_scene runs under Blender's Python, which cannot import this package, so it writes the
    pair literally; this keeps its literals equal to the shared constants."""
    src = (Path(scene_to_mjcf.__file__).with_name("usd_to_scene.py")).read_text()
    assert re.search(rf'"format": "{re.escape(sm.FORMAT)}"', src)
    # it writes no floor, and the least version stating its objects' keys
    assert '"floor"' not in src
    for const, key in (("DOUBLE_SIDED", "double_sided"), ("PBR", "pbr_from")):
        assert re.search(rf"\[MANIFEST_VERSION_{const} for e in entries if \"{key}\" in e\]", src)
        m = re.search(rf"^MANIFEST_VERSION_{const} = (\d+)$", src, re.M)
        assert m and int(m.group(1)) == min(
            v for v, k in sm._OBJECT_KEYS_ADDED_IN.items() if key in k
        )


def test_a_double_sided_object_stamps_version_3_and_an_older_bake_refuses_it(tmp_path, monkeypatch):
    """A bake that predates double_sided would draw the object from its front only, without a word."""
    manifest = sm.stamp({"name": "s", "objects": [{"name": "a", "double_sided": True}]})
    assert manifest["version"] == 3
    assert sm.stamp({"name": "s", "objects": [{"name": "a"}]})["version"] == 1
    monkeypatch.setattr(sm, "FORMAT_VERSION", 2)
    path = _scene(tmp_path, format=sm.FORMAT, version=3)
    with pytest.raises(ValueError, match="version 3"):
        _bake(path)


def test_every_reader_checks_the_stamp(tmp_path):
    """The map and floorplan readers refuse what the bake refuses, before reading a key."""
    _scene(tmp_path, format="example.other_scene", version=1)
    with pytest.raises(ValueError, match="not a scene manifest"):
        scene_to_floorplan.floorplan_of(tmp_path)
    _scene(tmp_path, format=sm.FORMAT, version=sm.FORMAT_VERSION + 1)
    with pytest.raises(ValueError, match=rf"version {sm.FORMAT_VERSION + 1}"):
        scene_to_map._load_scene(tmp_path)
