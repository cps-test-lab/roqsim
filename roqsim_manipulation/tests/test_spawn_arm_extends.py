"""An arm inherited through ``extends`` takes an end effector an override names from beside the
world being run, as an arm the world declares itself does."""

from __future__ import annotations

from roqsim.config import instantiate_plugins, load_config

TOOL = """<mujoco><worldbody><body name="probe">
  <geom type="box" size=".02 .02 .02" pos="0 0 .02" mass="0.2"/>
</body></worldbody></mujoco>"""


def test_an_overridden_end_effector_of_an_inherited_arm_resolves_beside_the_world(tmp_path):
    parent_dir, child_dir = tmp_path / "lib", tmp_path / "worlds"
    parent_dir.mkdir()
    child_dir.mkdir()
    (parent_dir / "parent.yaml").write_text(
        "components:\n  - spawn_arm: {model: ur5e, prefix: ur5e_}\n    name: ur5e\n"
    )
    child = child_dir / "child.yaml"
    child.write_text("extends: ../lib/parent.yaml\n")
    (child_dir / "probe.xml").write_text(TOOL)  # beside the child only
    overrides = {"components": {"ur5e": {"end_effector": {"model": "probe.xml"}}}}
    arm = next(p for p in instantiate_plugins(load_config(child, overrides)) if p.label == "ur5e")
    assert arm.dir_for("end_effector.model") == child_dir.resolve()
