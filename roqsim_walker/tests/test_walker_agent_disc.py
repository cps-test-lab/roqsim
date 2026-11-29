"""A walker is a person's disc to the others' avoidance model, whatever navigator it has, unless the
world writes another (``avoidance.agent_radius``)."""

from __future__ import annotations

import math

import pytest

from roqsim.config import instantiate_plugins, load_config_from_dict
from roqsim.engine import Engine
from roqsim.plugin import PluginError
from roqsim_nav.avoidance import SERVICE_KEY

MOCAP_BOX = """<mujoco model="box">
  <worldbody><body name="box"><geom type="box" size=".2 .2 .2"/></body></worldbody>
</mujoco>"""


def test_a_walker_with_the_default_navigator_is_a_persons_disc_to_the_others(tmp_path):
    """A walker the world nests no navigator under gets the default one, which plans with the
    walker's 0.26 m disc; to the others' avoidance model it is a person's half width, as a walker
    with a navigator of its own is."""
    mover = {
        "walker": {"walker": "MaleVisitorWalk", "pose": {"position": {"x": -3.0, "y": 0.0}}},
        "name": "m",
        "components": [
            {
                "navigator": {
                    "output": "walker",
                    "speed": 1.0,
                    "goals": [[3.0, 0.0]],
                    "avoidance": {"steer": "give_way", "stop": False},
                }
            }
        ],
    }
    standing = {
        "walker": {"walker": "MaleVisitorWalk", "pose": {"position": {"x": 2.0, "y": 1.0}}},
        "name": "s",
    }
    engine = Engine(
        load_config_from_dict(
            {"sim": {"pacing": "asap"}, "components": [mover, standing]}, base_dir=tmp_path
        )
    )
    engine.setup()
    engine.reset()
    try:
        for _ in range(int(0.2 / engine.ctx.dt)):  # past the first solve
            engine.step()
        model = engine.ctx.blackboard.get(SERVICE_KEY).model
        radius = {a["key"]: a["radius"] for a in model._agents.values()}
        assert radius["s"] == pytest.approx(0.23)
        assert radius["m"] == pytest.approx(0.23)
    finally:
        engine.shutdown()


def _walker(name, x, **navigator):
    nav = {
        "output": "walker",
        "speed": 1.0,
        "goals": [[x + 3.0, 0.0]],
        "avoidance": {"steer": "give_way", "stop": False},
        **navigator,
    }
    return {
        "walker": {"walker": "MaleVisitorWalk", "pose": {"position": {"x": x, "y": 0.0}}},
        "name": name,
        "components": [{"navigator": nav}],
    }


def _cart(tmp_path, name, y, **navigator):
    (tmp_path / "box.xml").write_text(MOCAP_BOX)
    nav = {
        "speed": 0.5,
        "goals": [[1.0, y]],
        "avoidance": {"steer": "give_way", "stop": False},
        **navigator,
    }
    return {
        "spawn_model": {
            "model": str(tmp_path / "box.xml"),
            "prefix": f"{name}_",
            "motion": "driven",
            "pose": {"position": {"x": -1.0, "y": y, "z": 0.2}},
        },
        "name": name,
        "components": [{"navigator": nav}],
    }


def _discs(tmp_path, *components) -> dict[str, float]:
    """Each agent's disc in the avoidance model, after the first solve."""
    world = {"sim": {"pacing": "asap"}, "components": list(components)}
    engine = Engine(load_config_from_dict(world, base_dir=tmp_path))
    engine.ctx.seed = 1
    engine.setup()
    engine.reset()
    try:
        for _ in range(int(0.2 / engine.ctx.dt)):
            engine.step()
        model = engine.ctx.blackboard.get(SERVICE_KEY).model
        return {a["key"]: a["radius"] for a in model._agents.values()}
    finally:
        engine.shutdown()


def test_the_world_s_agent_radius_is_a_walker_s_disc(tmp_path):
    """``avoidance.agent_radius`` wins over the person's disc the walker output declares."""
    avoidance = {"steer": "give_way", "stop": False, "agent_radius": 0.4}
    discs = _discs(
        tmp_path,
        _walker("w", -3.0, avoidance=avoidance),
        _cart(tmp_path, "c", 3.0, avoidance=avoidance),
    )
    assert discs["w"] == pytest.approx(0.4)
    assert discs["c"] == pytest.approx(0.4)


def test_without_it_a_walker_is_a_person_and_another_mover_its_radius(tmp_path):
    discs = _discs(tmp_path, _walker("w", -3.0), _cart(tmp_path, "c", 3.0, radius=0.35))
    assert discs["w"] == pytest.approx(0.23)
    assert discs["c"] == pytest.approx(0.35)


def test_radius_alone_does_not_change_a_walker_s_disc(tmp_path):
    """``radius`` is the width it plans with; the disc a walker declares is not it."""
    discs = _discs(tmp_path, _walker("w", -3.0, radius=0.5))
    assert discs["w"] == pytest.approx(0.23)


@pytest.mark.parametrize("value", [0, 0.0, -0.2, "wide", True, math.inf, math.nan])
def test_an_agent_radius_that_is_no_positive_number_is_refused_at_load(tmp_path, value):
    avoidance = {"steer": "give_way", "stop": False, "agent_radius": value}
    world = {"sim": {}, "components": [_walker("w", -3.0, avoidance=avoidance)]}
    with pytest.raises(PluginError, match=r"'avoidance\.agent_radius' must be"):
        instantiate_plugins(load_config_from_dict(world, base_dir=tmp_path))
