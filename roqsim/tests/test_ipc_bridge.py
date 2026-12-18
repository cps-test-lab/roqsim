"""The ipc bridge: a running simulation's endpoints over ZeroMQ, served only when asked."""

from __future__ import annotations

import logging
import os
import threading
import time

import numpy as np
import pytest

zmq = pytest.importorskip("zmq")

from roqsim import conditions, endpoint, ipc, runner  # noqa: E402
from roqsim import control as ctl  # noqa: E402
from roqsim.bridge import BridgeBase  # noqa: E402
from roqsim.clock import Pacer  # noqa: E402
from roqsim.config import load_config_from_dict  # noqa: E402
from roqsim.context import Endpoint, SimContext  # noqa: E402
from roqsim.control_cli.call import main as call_main  # noqa: E402
from roqsim.control_client import Client, ControlError  # noqa: E402
from roqsim.engine import Engine  # noqa: E402
from roqsim.ipc.bridge import IpcBridge  # noqa: E402
from roqsim.plugin import Plugin  # noqa: E402
from roqsim.plugins.dummy import DummyPlugin  # noqa: E402
from roqsim.plugins.run_control import RunControlPlugin  # noqa: E402
from roqsim.types import AngularSpeed, Speed, Twist  # noqa: E402


class Tank(Plugin):
    """One endpoint of each kind, counting every read."""

    def __init__(self, config=None, **kw):
        super().__init__(config, **kw)
        self.reads = 0
        self.setpoints: list = []
        self.twists: list = []
        self.verdict = "none"
        self.pending = False
        self.level_rate_hz = 100.0
        self.steerable = True
        self.sample_lazily = True

    def configure(self, ctx: SimContext) -> None:
        self._ctx = ctx

    @endpoint.out(rate="level_rate_hz")
    def level(self) -> dict:
        """How full it is."""
        self.reads += 1
        return {"litres": 3.5, "profile": np.arange(6, dtype=np.float32).reshape(2, 3)}

    @endpoint.out(lazy="sample_lazily")
    def sample(self) -> float:
        """A reading taken only while someone listens."""
        return 1.0

    @endpoint.out
    def report(self) -> dict:
        return {"verdict": self.verdict}

    @endpoint.command(confirm="report")
    def drain(self, litres: float | None = None) -> dict:
        """Let some out."""
        if litres is not None and litres < 0:
            raise ValueError(f"cannot drain {litres} litres: a drain takes water out")
        self.pending = True
        return {"drained": litres}

    @endpoint.command
    def stall(self) -> None:
        return None

    @endpoint.stream(name="setpoint")
    def set_setpoint(self, value: list[float]) -> None:
        self.setpoints.append(value)

    @endpoint.stream(Twist, when="steerable")
    def stir(self, vx: Speed = 0.0, wz: AngularSpeed = 0.0) -> None:
        """Stir the water.

        Args:
            vx: paddle speed
            wz: paddle turn rate
        """
        self.twists.append((vx, wz))

    def post_step(self, ctx: SimContext) -> None:
        if self.pending:  # the verdict a step records after the command
            self.verdict, self.pending = "landed", False


class Sim:
    """A world driven like `roqsim sim` drives it, on a thread of its own."""

    def __init__(self, uri: str, *extra):
        cfg = load_config_from_dict({"sim": {}, "components": []})
        self.tank = Tank({}, entity="box", label="tank")
        self.engine = Engine(
            cfg,
            plugins=[
                RunControlPlugin({}, entity="sim", label="run_control"),
                DummyPlugin({}, name="box"),
                self.tank,
                *extra,
                IpcBridge({"uri": uri, "world": "test"}),
            ],
            preview=True,
        )
        self.uri = uri
        self._stop = threading.Event()
        self._ready = threading.Event()
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        try:
            with self.engine:
                self.engine.reset()
                pacer = Pacer(self.engine.dt, factor=1.0, realtime=True)
                self._ready.set()
                while not self._stop.is_set():
                    runner._tick(self.engine, pacer)
        except BaseException as err:  # noqa: BLE001 - reported by the test
            self.error = err
            self._ready.set()

    def __enter__(self):
        self.thread.start()
        assert self._ready.wait(20)
        if self.error:
            raise self.error
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self.thread.join(10)


@pytest.fixture
def uri(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    return "ipc://" + str(tmp_path / "c.sock")


def test_read_describe_and_array_frames_round_trip(uri):
    with Sim(uri), Client(uri) as sim:
        value = sim.read("box/tank/level")
        assert value["litres"] == 3.5
        assert value["profile"].dtype == np.float32 and value["profile"].shape == (2, 3)
        np.testing.assert_array_equal(value["profile"], np.arange(6).reshape(2, 3))
        assert sim.read("box/tank/level", field="litres") == 3.5
        pose = sim.read("sim/entities/box/pose")  # the core's, per entity
        assert pose["position"].shape == (3,) and pose["orientation"].shape == (4,)
        paths = {e["path"]: e for e in sim.endpoints()}
        assert paths["box/tank/level"]["kind"] == "out"
        assert paths["box/tank/drain"]["kind"] == "command"
        assert paths["box/tank/setpoint"]["kind"] == "stream"
        assert {"sim/run_control/pause", "sim/run_control/step"} <= set(paths)
        full = sim.describe("box/tank/drain")
        assert full["doc"] == "Let some out." and full["confirm"] == "box/tank/report"
        assert [p["name"] for p in full["params"]] == ["litres"]
        assert full["params"][0]["type"] == "float" and not full["params"][0]["required"]
        level = sim.describe("box/tank/level")
        assert (level["rate_hz"], level["rate_from"]) == (100.0, "level_rate_hz")


def test_a_forgotten_request_keeps_no_reply(uri):
    with Sim(uri), Client(uri) as sim:
        dropped = sim.send("read", path="box/tank/level")
        sim.forget(dropped)
        kept = sim.send("read", path="box/tank/level")
        deadline = time.monotonic() + 10
        while not sim.poll(kept)[0]:
            assert time.monotonic() < deadline
        sim.forget(dropped)  # forgetting twice, or after its reply came, is harmless
        assert dropped not in sim._replies and dropped not in sim._late


def test_describe_gives_the_payload_type_its_units_and_the_key_it_is_present_by(uri):
    with Sim(uri) as run, Client(uri) as sim:
        stir = sim.describe("box/tank/stir")
        assert stir["kind"] == "stream" and stir["when"] == "steerable"
        assert stir["payload"]["type"] == "Twist"
        assert {f["name"]: f.get("unit") for f in stir["payload"]["fields"]}["wz"] == "rad/s"
        assert [(p["name"], p["unit"]) for p in stir["params"]] == [("vx", "m/s"), ("wz", "rad/s")]
        assert sim.call("box/tank/stir", {"wz": 0.5}) == {"queued": True}
        deadline = time.monotonic() + 5
        while not run.tank.twists and time.monotonic() < deadline:
            time.sleep(0.01)
        assert run.tank.twists[-1] == (0.0, 0.5)
        assert stir["doc"] == "Stir the water.", "the Args: section is in params, not the doc"
        state = sim.describe("sim/run_control/state")
        assert state["result"]["type"] == "RunState"
        units = {f["name"]: f.get("unit") for f in state["result"]["fields"]}
        assert units["sim_time"] == "s"
        # A command answering later declares what its future resolves to.
        assert sim.describe("sim/run_control/step")["result"]["type"] == "Stepped"


def test_describe_names_the_key_an_endpoint_is_lazy_by(uri):
    with Sim(uri) as run, Client(uri) as sim:
        assert sim.describe("box/tank/sample")["lazy"] == {"from": "sample_lazily"}
        assert "lazy" not in sim.describe("box/tank/level")
        (sample,) = [ep for ep in run.engine.ctx.interface.all() if ep.name == "sample"]
        assert sample.lazy, "the attribute the option names decides it per instance"


def test_a_command_replies_with_its_confirmation_and_a_refusal_with_its_own_text(uri):
    with Sim(uri), Client(uri) as sim:
        reply = sim.call("box/tank/drain", {"litres": 2})
        assert reply["applied"] and reply["verified"]
        assert reply["result"] == {"drained": 2.0}
        assert reply["confirmation"] == {"verdict": "landed"}
        with pytest.raises(ControlError, match="cannot drain -1.0 litres") as err:
            sim.call("box/tank/drain", {"litres": -1})
        assert err.value.kind == "refused"
        with pytest.raises(ControlError, match="did you mean 'litres'") as err:
            sim.call("box/tank/drain", {"liters": 1})
        assert err.value.kind == "bad_request"
        with pytest.raises(ControlError, match="missing parameter 'value'"):
            sim.call("box/tank/setpoint", {})


def test_a_bare_value_is_the_only_parameter_on_the_client_and_the_cli(uri, capsys):
    with Sim(uri), Client(uri) as sim:
        assert sim.call("box/tank/drain", 2)["result"] == {"drained": 2.0}
        assert sim.call("box/tank/setpoint", [1.0, 2.0]) == {"queued": True}
        with pytest.raises(ControlError, match="pass a mapping of vx, wz") as err:
            sim.call("box/tank/stir", 0.5)
        assert err.value.kind == "bad_request"
        assert call_main(["box/tank/drain", "3", "--control", uri]) == 0
        assert '"drained": 3.0' in capsys.readouterr().out


def test_a_paused_run_applies_a_command_and_says_it_is_unverified(uri):
    with Sim(uri) as run, Client(uri) as sim:
        sim.pause()
        reply = sim.call("box/tank/drain", {"litres": 1})
        assert reply["applied"] and reply["verified"] is False
        assert "unverified" in reply["note"]
        assert run.tank.verdict == "none"  # no step ran to record one


def test_a_stream_keeps_the_latest_value(uri):
    with Sim(uri) as run, Client(uri) as sim:
        assert sim.call("box/tank/setpoint", {"value": [1.0, 2.0]}) == {"queued": True}
        deadline = time.monotonic() + 5
        while not run.tank.setpoints and time.monotonic() < deadline:
            time.sleep(0.01)
        assert run.tank.setpoints[-1] == [1.0, 2.0]


def test_a_command_the_physics_thread_never_runs_is_a_timeout_error(uri):
    with Sim(uri) as run, Client(uri) as sim:
        run._stop.set()  # the loop ends; nothing drains the queue any more
        run.thread.join(5)
        with pytest.raises(ControlError) as err:
            sim.call("box/tank/stall", timeout=0.3)
        assert err.value.kind in ("timeout", "unreachable")


def test_an_unknown_path_names_the_nearest_and_the_siblings(uri):
    with Sim(uri), Client(uri) as sim:
        with pytest.raises(ControlError) as err:
            sim.read("box/tank/levle")
        assert err.value.kind == "unknown_path"
        assert "Did you mean 'box/tank/level'?" in str(err.value)
        assert "box/tank/drain" in str(err.value)
        with pytest.raises(ControlError, match="use call"):
            sim.read("box/tank/drain")


def test_nothing_is_read_per_step_until_someone_subscribes(uri):
    with Sim(uri) as run, Client(uri) as sim:
        time.sleep(0.3)
        assert run.tank.reads == 0, "no client subscribed, yet the endpoint was read"
        with sim.subscribe("box/tank/lev") as sub:
            got = None
            deadline = time.monotonic() + 5
            while got is None and time.monotonic() < deadline:
                got = sub.get(timeout=0.5)
            assert got is not None
            path, t, value = got
            assert path == "box/tank/level" and value["litres"] == 3.5 and t >= 0.0
        reads = run.tank.reads
        time.sleep(0.3)
        assert run.tank.reads - reads <= 1, "still read after the subscriber left"


def test_a_subscription_claims_its_endpoint_while_it_lasts(uri):
    # A producer that works only when asked (an on_demand camera) asks for a claim or a transport
    # subscriber; with no other transport, the subscription must be that claim.
    with Sim(uri) as run, Client(uri) as sim:
        bridge = next(p for p in run.engine.plugins if isinstance(p, IpcBridge))
        level = bridge._paths["box/tank/level"]
        report = bridge._paths["box/tank/report"]
        assert level.claims == 0
        with sim.subscribe("box/tank/lev") as sub:
            deadline = time.monotonic() + 5
            while level.claims == 0 and time.monotonic() < deadline:
                sub.get(timeout=0.1)
            assert level.claims == 1 and report.claims == 0
        deadline = time.monotonic() + 5
        while level.claims and time.monotonic() < deadline:
            time.sleep(0.05)
        assert level.claims == 0, "still claimed after the subscriber left"


def test_pause_step_n_and_resume(uri):
    with Sim(uri) as run, Client(uri) as sim:
        paused = sim.pause()
        assert paused["state"] == "paused"
        t0 = sim.state()["sim_time"]
        assert paused["sim_time"] == t0, "the reply is the time the run stopped at"
        reached = sim.step(5)
        dt = run.engine.dt
        assert reached["completed"] and reached["sim_time"] == pytest.approx(t0 + 5 * dt)
        assert sim.state()["sim_time"] == pytest.approx(t0 + 5 * dt)
        assert sim.resume()["state"] == "playing"
        with pytest.raises(ControlError, match="pause it first"):
            sim.step(1)


def test_a_resumed_run_is_not_counted_as_falling_behind():
    cfg = load_config_from_dict({"sim": {}, "components": [{"dummy": {}, "name": "d0"}]})
    engine = Engine(cfg, preview=True)
    with engine:
        engine.reset()
        pacer = Pacer(engine.dt, factor=1.0, realtime=True)
        runner._tick(engine, pacer)
        engine.ctx.control.set_state(ctl.PAUSED)
        runner._tick(engine, pacer)
        time.sleep(0.2)  # a pause far longer than a step
        engine.ctx.control.set_state(ctl.PLAYING)
        runner._tick(engine, pacer)
        assert pacer.behind_steps == 0


def test_two_transports_writing_one_stream_warn_once_naming_both(caplog):
    cfg = load_config_from_dict({"sim": {}, "components": []})
    tank = Tank({}, entity="box", label="tank")
    with Engine(cfg, plugins=[DummyPlugin({}, name="box"), tank], preview=True) as engine:
        ep = engine.ctx.interface.find("box", "setpoint")
        with caplog.at_level(logging.WARNING, logger="roqsim.context"):
            ep.write({"value": [1.0]}, source="ros2")
            ep.write({"value": [2.0]}, source="ipc")
            ep.write({"value": [3.0]}, source="ros2")
        warnings = [r for r in caplog.records if "written by both" in r.getMessage()]
        assert len(warnings) == 1
        assert "ros2" in warnings[0].getMessage() and "ipc" in warnings[0].getMessage()
        engine.ctx.drain_commands()
        assert tank.setpoints == [[3.0]]


def test_two_endpoints_on_one_path_are_refused_naming_both(uri):
    class Twin(Plugin):
        def configure(self, ctx):
            for _ in range(2):
                ctx.interface.add(Endpoint(name="x", direction="out", read=lambda: 1))

    run = Sim(uri, Twin({}, entity="box", label="twin"))
    with pytest.raises(Exception, match="share the control path 'box/twin/x'"):
        with run:
            pass


def test_an_endpoint_opts_out_with_a_none_hint(uri):
    class Quiet(Plugin):
        @endpoint.out(ipc=None)
        def secret(self) -> int:
            return 1

    with Sim(uri, Quiet({}, entity="box", label="quiet")), Client(uri) as sim:
        assert "box/quiet/secret" not in {e["path"] for e in sim.endpoints()}


def test_roqsim_sim_serves_and_registers_the_control_socket(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.delenv(ipc.ENV, raising=False)
    world = tmp_path / "w.yaml"
    world.write_text("sim: {}\ncomponents:\n  - dummy: {}\n    name: d0\n")
    assert runner.main([str(world), "--headless", "--steps", "3", "--pacing", "asap"]) == 0
    socket = tmp_path / "roqsim" / f"{os.getpid()}.sock"
    assert f"control: ipc://{socket}" in capsys.readouterr().out
    assert ipc.running() == []  # unregistered at exit
    assert not socket.exists(), "the socket file outlived the run"


def test_the_default_socket_does_not_depend_on_a_runners_output_directory(
    tmp_path, monkeypatch, capsys
):
    # A runner's result directory may not exist yet, and is no place a client in another process
    # could be relied on to look: the default stays in the runtime directory whatever it says.
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setenv("RUN_OUTPUT_DIR", str(tmp_path / "out" / "config" / "0"))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.delenv(ipc.ENV, raising=False)
    world = tmp_path / "w.yaml"
    world.write_text("sim: {}\ncomponents:\n  - dummy: {}\n    name: d0\n")
    assert runner.main([str(world), "--headless", "--steps", "3", "--pacing", "asap"]) == 0
    assert (
        f"control: ipc://{tmp_path / 'roqsim' / f'{os.getpid()}.sock'}" in capsys.readouterr().out
    )
    # Nothing of the socket's is there; what the run writes there is the run's (its conditions).
    out = tmp_path / "out"
    assert not [p for p in out.rglob("*") if "sock" in p.name]
    assert (out / "config" / "0" / conditions.RUN_FILE).is_file()


def test_roqsim_control_names_the_address_for_the_simulator(tmp_path, monkeypatch, capsys):
    # How a runner puts a simulator and its clients in different places on one address.
    shared = tmp_path / "shared"
    shared.mkdir()
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setenv(ipc.ENV, f"ipc://{shared / 'roqsim-control.sock'}")
    world = tmp_path / "w.yaml"
    world.write_text("sim: {}\ncomponents:\n  - dummy: {}\n    name: d0\n")
    assert runner.main([str(world), "--headless", "--steps", "3", "--pacing", "asap"]) == 0
    assert f"control: ipc://{shared / 'roqsim-control.sock'}" in capsys.readouterr().out


def test_roqsim_sim_control_none_serves_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    world = tmp_path / "w.yaml"
    world.write_text("sim: {}\ncomponents:\n  - dummy: {}\n    name: d0\n")
    seen = []
    real = runner.run
    monkeypatch.setattr(runner, "run", lambda *a, **k: seen.append(k) or real(*a, **k))
    args = [str(world), "--headless", "--steps", "3", "--pacing", "asap", "--control", "none"]
    assert runner.main(args) == 0
    assert seen[0]["control"] is None
    assert "control:" not in capsys.readouterr().out
    assert not list(tmp_path.rglob("*.sock"))
    assert not list(tmp_path.rglob("*.json"))


def test_a_killed_simulators_registration_and_sockets_are_removed(tmp_path, monkeypatch):
    # A simulator killed outright runs no cleanup: its registration and default sockets stay behind.
    import json
    import subprocess
    import sys

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    child = subprocess.run(
        [sys.executable, "-c", "import os; print(os.getpid())"],
        check=True,
        capture_output=True,
        text=True,
    )
    dead = int(child.stdout)
    directory = ipc.runtime_dir()
    directory.mkdir(parents=True)
    left = [directory / f"{dead}.json", directory / f"{dead}.sock", directory / f"{dead}.sock.pub"]
    left[0].write_text(json.dumps({"pid": dead, "uri": f"ipc://{left[1]}"}))
    for path in left[1:]:
        path.touch()
    live = [directory / f"{os.getpid()}.sock", directory / f"{os.getpid()}.sock.pub"]
    for path in live:
        path.touch()
    assert ipc.running() == []
    assert [p for p in left if p.exists()] == []
    assert all(p.exists() for p in live), "a live process's sockets are not the cleanup's"


def test_discovery_finds_the_only_running_simulator(uri):
    with Sim(uri):
        assert ipc.discover() == uri
        assert [e["uri"] for e in ipc.running()] == [uri]


def test_describe_names_the_endpoint_on_the_other_transports(uri):
    class Wire(BridgeBase):
        BACKEND = "wire"

        def _hints_for(self, ep):
            return ep.backend.get(self.BACKEND)  # only what names this transport

        def _make_output(self, ep, hints):
            self._names[id(ep)] = {"topic": "/resolved/" + hints["topic"]}

        def _publish(self, handle, payload, stamp):
            pass

    class Hinted(Plugin):
        @endpoint.out(wire={"topic": "odom"})
        def odom(self) -> float:
            return 0.0

    with Sim(uri, Hinted({}, entity="box", label="base"), Wire({})), Client(uri) as sim:
        entry = sim.describe("box/base/odom")
        assert entry["bridges"] == {"wire": {"topic": "/resolved/odom"}}


def test_a_reset_names_the_run_it_starts_and_the_state_says_which(uri):
    with Sim(uri) as run, Client(uri) as sim:
        assert sim.state()["run"] == "#0"
        assert sim.reset(run="cfg-a/4")["run"] == "cfg-a/4"
        assert run.engine.ctx.run == "cfg-a/4" and sim.state()["run"] == "cfg-a/4"
        assert sim.reset()["run"] == "cfg-a/4#1", (
            "an unnamed reset continues the named run's series"
        )


def test_ctl_names_a_run_only_for_reset(capsys):
    from roqsim.control_cli.ctl import main as ctl_main

    with pytest.raises(SystemExit) as exc:
        ctl_main(["pause", "--run", "x", "--control", "ipc:///nonexistent.sock"])
    assert exc.value.code == 2
    assert "pause names no run" in capsys.readouterr().err


def test_ctl_refuses_a_count_only_step_takes(capsys):
    from roqsim.control_cli.ctl import main as ctl_main

    with pytest.raises(SystemExit) as exc:
        ctl_main(["pause", "5", "--control", "ipc:///nonexistent.sock"])
    assert exc.value.code == 2
    assert "pause takes no count" in capsys.readouterr().err


def test_an_interrupted_command_does_not_exit_as_a_success(monkeypatch):
    import roqsim.control_client as control_client
    from roqsim import exit_status

    class _Interrupted:
        def __init__(self, *a, **k):
            raise KeyboardInterrupt

    monkeypatch.setattr(control_client, "Client", _Interrupted)
    assert call_main(["box/tank/drain", "3"]) == exit_status.INTERRUPTED == 130
