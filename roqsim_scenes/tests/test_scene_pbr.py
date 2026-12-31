# Copyright (C) 2026 Frederik Pasch
#
# SPDX-License-Identifier: Apache-2.0
"""scene-to-mjcf puts an object's metallic and roughness on its material."""

from __future__ import annotations

import json

import pytest

from roqsim_scenes import scene_manifest
from roqsim_scenes.cli import scene_to_mjcf

_OBJ = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"


def _build(tmp_path, objects, config=None):
    (tmp_path / "meshes").mkdir()
    (tmp_path / "meshes" / "t.obj").write_text(_OBJ)
    manifest = scene_manifest.stamp(
        {
            "name": "s",
            "bounds_min": [0.0, 0.0, 0.0],
            "bounds_max": [1.0, 1.0, 1.0],
            "objects": [{"mesh": "meshes/t.obj", **o} for o in objects],
        }
    )
    (tmp_path / "scene.json").write_text(json.dumps(manifest))
    spec = scene_to_mjcf.build_spec(
        str(tmp_path / "scene.json"), config or {}, [], scene_to_mjcf.UVScaler(prefix="t_"), None
    )
    return manifest, spec.compile()


def _material(model, geom):
    return model.geom_matid[model.geom(f"scene_{geom}").id]


def test_an_objects_metallic_and_roughness_go_on_its_material(tmp_path):
    """Two objects of one look share a material; one without them keeps its plain colour, and
    MuJoCo's unset (-1) stands where the importer gave nothing."""
    look = {"rgba": [0.55, 0.556, 0.554, 1.0], "metallic": 1.0, "roughness": 0.25}
    manifest, model = _build(
        tmp_path,
        [
            {"name": "a", **look, "pbr_from": "preview"},
            {"name": "b", **look, "pbr_from": "preview"},
            {"name": "c", "rgba": [1.0, 0.0, 0.0, 1.0], "roughness": 0.8, "pbr_from": "preview"},
            {"name": "d", "rgba": [0.2, 0.2, 0.2, 1.0]},
        ],
    )
    assert manifest["version"] == 4
    a, b, c, d = (_material(model, n) for n in "abcd")
    assert a == b >= 0 and c >= 0 and c != a and d == -1
    assert model.mat_metallic[a] == 1.0 and model.mat_roughness[a] == pytest.approx(0.25)
    assert model.mat_rgba[a] == pytest.approx([0.55, 0.556, 0.554, 1.0])
    assert model.mat_metallic[c] == -1.0 and model.mat_roughness[c] == pytest.approx(0.8)


def test_a_scene_yaml_material_sets_metallic_and_roughness_and_wins(tmp_path):
    config = {
        "materials": [{"match": "a", "rgba": [0, 0, 1, 1], "metallic": 0.5, "roughness": 0.1}]
    }
    _, model = _build(
        tmp_path,
        [{"name": "a", "rgba": [1, 0, 0, 1], "metallic": 1.0, "pbr_from": "preview"}],
        config,
    )
    mat = _material(model, "a")
    assert model.mat_metallic[mat] == 0.5 and model.mat_roughness[mat] == pytest.approx(0.1)


def test_a_scene_yaml_metallic_outside_0_to_1_is_refused():
    with pytest.raises(ValueError, match=r"materials\[0\]: metallic must be a number from 0 to 1"):
        scene_to_mjcf.check_config({"materials": [{"match": "*", "metallic": 2}]}, "scene.yaml")
