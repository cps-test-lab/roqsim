"""A navigator inherited through ``extends`` resolves a file an override names beside the world
being run, as an entry the world declares itself does."""

from __future__ import annotations

import shutil
from pathlib import Path

from roqsim.config import instantiate_plugins, load_config

HERE = Path(__file__).parent
MOCAP_BOX = """<mujoco model="box">
  <worldbody><body name="box"><geom type="box" size=".2 .2 .2"/></body></worldbody>
</mujoco>"""


def test_an_overridden_steer_of_an_inherited_navigator_resolves_beside_the_world(tmp_path):
    parent_dir, child_dir = tmp_path / "lib", tmp_path / "worlds"
    parent_dir.mkdir()
    child_dir.mkdir()
    (parent_dir / "box.xml").write_text(MOCAP_BOX)
    (parent_dir / "parent.yaml").write_text(
        "components:\n"
        "  - spawn_model: {model: box.xml, motion: driven}\n"
        "    name: cart\n"
        "    components:\n"
        "      - navigator: {speed: 0.5, goals: [[1.0, 0.0]]}\n"
        "        name: nav\n"
    )
    child = child_dir / "child.yaml"
    child.write_text("extends: ../lib/parent.yaml\n")
    shutil.copy(HERE / "stub_avoidance.py", child_dir / "steer.py")  # beside the child only
    overrides = {
        "components": {"cart": {"nav": {"avoidance": {"steer": "./steer.py:RecordingModel"}}}}
    }
    plugins = instantiate_plugins(load_config(child, overrides))
    nav = next(p for p in plugins if p.label == "nav")
    assert nav.config["avoidance"]["steer"] == "./steer.py:RecordingModel"
