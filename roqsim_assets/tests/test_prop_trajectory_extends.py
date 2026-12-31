"""A ``prop_trajectory`` inherited through ``extends`` reads its path where it was written: beside
the document that declared it, or beside the world being run where an override set it."""

from __future__ import annotations

from roqsim.config import instantiate_plugins, load_config


def _worlds(tmp_path):
    parent_dir, child_dir = tmp_path / "lib", tmp_path / "worlds"
    parent_dir.mkdir()
    child_dir.mkdir()
    (parent_dir / "parent.yaml").write_text(
        "components:\n  - prop_trajectory: {path: square.csv}\n    name: stage\n"
    )
    child = child_dir / "child.yaml"
    child.write_text("extends: ../lib/parent.yaml\n")
    return parent_dir, child_dir, child


def _stage(child, overrides=None):
    return next(p for p in instantiate_plugins(load_config(child, overrides)) if p.label == "stage")


def test_an_inherited_path_resolves_beside_its_document(tmp_path):
    parent_dir, _, child = _worlds(tmp_path)
    assert _stage(child).sources() == [str((parent_dir / "square.csv").resolve())]


def test_an_overridden_path_resolves_beside_the_world_being_run(tmp_path):
    _, child_dir, child = _worlds(tmp_path)
    stage = _stage(child, {"components": {"stage": {"path": "mine.csv"}}})
    assert stage.sources() == [str((child_dir / "mine.csv").resolve())]
