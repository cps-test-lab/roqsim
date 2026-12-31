"""``roqsim.instants`` and ``roqsim check``'s ``instants``: which outputs read the step's end.

Every output of a step describes the state the step started from (architecture §2, "One instant per
step"). The check finds an output that reads ``data.qpos``/``qvel``/``act`` after ``mj_step`` by
behaviour, on any plugin, and ``roqsim check`` reports it as a warning: a world that loads still
exits 0, and the check builds no second engine, so a caller that asks ``roqsim check --json`` of
every configuration of a campaign pays a few steps, not another load.
"""

from __future__ import annotations

import json
import textwrap
import time

import pytest

from roqsim import exit_status
from roqsim.check import check_world, main
from roqsim.config import load_config
from roqsim.engine import Engine
from roqsim.instants import end_reads, start_reads

PLUGINS = """
import mujoco

from roqsim import endpoint
from roqsim.plugin import Plugin


class _Box(Plugin):
    def build(self, spec, ctx):
        body = spec.worldbody.add_body(name=f"{self.name}_box", pos=[0, 0, 0.5])
        body.add_freejoint()
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1])

    def configure(self, ctx):
        self._x = 0.0


class EndReader(_Box):
    def post_step(self, ctx):
        self._x = float(ctx.data.qpos[0])

    @endpoint.out(rate=50.0)
    def position(self) -> float:
        return self._x


class StartReader(_Box):
    def post_step(self, ctx):
        self._x = float(ctx.step_start.qpos[0])

    @endpoint.out(rate=50.0)
    def position(self) -> float:
        return self._x


class LazyEndReader(_Box):
    @endpoint.out(rate=50.0)
    def speed(self) -> float:
        return float(self._ctx.data.qvel[2])

    def configure(self, ctx):
        self._ctx = ctx


class PoseReader(_Box):
    @endpoint.out(rate=50.0)
    def height(self) -> float:
        return float(self._ctx.data.xpos[-1][2])

    def configure(self, ctx):
        self._ctx = ctx


class SensorReader(_Box):
    def build(self, spec, ctx):
        super().build(spec, ctx)
        site = spec.body(f"{self.name}_box").add_site(name=f"{self.name}_site")
        sensor = spec.add_sensor(name=f"{self.name}_pos", type=mujoco.mjtSensor.mjSENS_FRAMEPOS)
        sensor.objtype = mujoco.mjtObj.mjOBJ_SITE
        sensor.objname = site.name

    def configure(self, ctx):
        self._ctx = ctx

    @endpoint.out(rate=50.0)
    def sensed(self) -> float:
        return float(self._ctx.data.sensordata[-1])


class Status(_Box):
    @endpoint.out(rate=50.0)
    def mode(self) -> str:
        return "idle"


class Writer(_Box):
    def post_step(self, ctx):
        ctx.data.qpos[0] = 0.0
"""


def _world(tmp_path, *components: str, sim: str = "{}"):
    (tmp_path / "fixture_plugins.py").write_text(PLUGINS, encoding="utf-8")
    lines = [f"sim: {sim}", "components:"]
    for i, name in enumerate(components):
        lines.append(f"  - fixture_plugins.py:{name}: {{}}")
        lines.append(f"    name: p{i}")
    path = tmp_path / "world.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _engine(path):
    engine = Engine(load_config(str(path)), preview=True)
    return engine


def test_an_output_read_from_the_steps_end_is_found_and_one_from_its_start_is_not(tmp_path):
    with _engine(_world(tmp_path, "EndReader", "StartReader", "LazyEndReader")) as engine:
        engine.reset()
        found = end_reads(engine)
    assert set(found.end_reads) == {"p0/position", "p2/speed"}
    assert found.end_reads["p0/position"] == 1
    assert found.producers == {"p0/position": "p0", "p2/speed": "p2"}
    assert not found.writes and not found.unreplayable and found.diverged_at is None
    assert "ctx.step_start" in found.messages()[0]


def test_under_rk4_the_probe_follows_the_poses_and_sets_sensor_data_apart(tmp_path):
    """RK4 leaves the poses at the step's end and sensor data at its start: a pose and a joint read
    from ctx.step_start follow the outputs' instant, and the sensor data does not."""
    world = _world(tmp_path, "PoseReader", "StartReader", "SensorReader", sim="{integrator: rk4}")
    with _engine(world) as engine:
        engine.reset()
        assert end_reads(engine).ok
        assert start_reads(engine) == {
            "p0/height": "follows",
            "p1/position": "follows",
            "p2/sensed": "unaffected",
        }


def test_a_post_step_writing_the_state_is_a_finding(tmp_path):
    with _engine(_world(tmp_path, "Writer")) as engine:
        engine.reset()
        found = end_reads(engine)
    assert list(found.writes) == ["qpos[0]"]  # the box's free joint, which has no name
    assert not found.ok


def test_the_start_probe_tells_a_pose_and_a_joint_from_a_status(tmp_path):
    with _engine(_world(tmp_path, "PoseReader", "StartReader", "Status")) as engine:
        engine.reset()
        assert start_reads(engine) == {
            "p0/height": "follows",
            "p1/position": "follows",
            "p2/mode": "unaffected",
        }


def test_check_reports_a_finding_as_a_warning_and_still_exits_0(tmp_path, capsys):
    world = _world(tmp_path, "EndReader", "StartReader")
    status = main([str(world), "--json"])
    report = json.loads(capsys.readouterr().out)
    assert status == exit_status.OK and report["ok"] is True and report["problems"] == []
    found = [w for w in report["warnings"] if w["check"] == "instants"]
    assert len(found) == 1
    assert found[0]["message"].startswith("p0/position (p0) reads the step's end")
    assert report["instants"]["judged"] is True
    assert report["instants"]["end_reads"] == ["p0/position"]


def test_check_builds_one_engine_and_no_instants_skips_the_replay(tmp_path, monkeypatch, capsys):
    built = []
    init = Engine.__init__

    def counting(self, *args, **kwargs):
        built.append(1)
        init(self, *args, **kwargs)

    monkeypatch.setattr(Engine, "__init__", counting)
    world = _world(tmp_path, "EndReader")
    report = check_world(str(world))
    assert len(built) == 1, "the replay runs on the engine the load set up"
    assert report["instants"]["steps"] > 0

    built.clear()
    assert main([str(world), "--json", "--no-instants"]) == exit_status.OK
    report = json.loads(capsys.readouterr().out)
    assert report["instants"] == {"skipped": True}
    assert not [w for w in report["warnings"] if w["check"] == "instants"]
    assert len(built) == 1


def test_the_replay_costs_a_fraction_of_the_load(tmp_path):
    """The cost a campaign's per-configuration ``roqsim check --json`` pays: steps, not a load."""
    pytest.importorskip("roqsim_mobile", reason="the turtlebot4 model lives in roqsim_mobile")
    world = tmp_path / "world.yaml"
    world.write_text(
        textwrap.dedent(
            """
            sim: {}
            components:
              - spawn_robot: {model: turtlebot4}
                name: robot
            """
        ),
        encoding="utf-8",
    )
    t0 = time.perf_counter()
    without = check_world(str(world), instants=False)
    load = time.perf_counter() - t0
    report = check_world(str(world))
    assert without["ok"] and report["ok"]
    assert report["instants"]["judged"] is True
    # The replay is a few dozen steps of an engine already built; loading builds it. Generous
    # enough for a loaded machine, tight enough to fail on a second engine or a long replay.
    assert report["instants"]["seconds"] < max(1.0, 2.0 * load)


def test_a_world_that_cannot_be_stepped_is_a_warning_not_a_failure(tmp_path):
    (tmp_path / "late.py").write_text(
        textwrap.dedent(
            """
            from roqsim.plugin import Plugin

            class Late(Plugin):
                def post_step(self, ctx):
                    raise RuntimeError("needs a peer")
            """
        ),
        encoding="utf-8",
    )
    world = tmp_path / "world.yaml"
    world.write_text("sim: {}\ncomponents:\n  - late.py:Late: {}\n", encoding="utf-8")
    report = check_world(str(world))
    assert report["ok"] is True
    assert report["instants"]["judged"] is False
    [warning] = [w for w in report["warnings"] if w["check"] == "instants"]
    assert "needs a peer" in warning["message"]
