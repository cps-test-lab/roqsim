"""A recording holds what crossed the simulator's boundary: stored outputs at their own rates, and
every input where it applied (roqsim.endpoint_record, roqsim.inputs)."""

from __future__ import annotations

import numpy as np
import pytest

from roqsim import endpoint
from roqsim import types as T
from roqsim.bridge import BridgeBase
from roqsim.capture import StateRecorder, snap_fps
from roqsim.config import load_config_from_dict
from roqsim.endpoint_record import STORE_BUDGET_BYTES_PER_S
from roqsim.engine import Engine
from roqsim.entity_control import set_presence
from roqsim.mcap_format import FORMAT_VERSION
from roqsim.plugin import Plugin
from roqsim.plugins.dummy import DummyPlugin
from roqsim.recording import open_recording


class Producer(Plugin):
    """Outputs at 50, 25 and 10 Hz side by side, a static one, one on request, one kept out."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.applied: list[tuple[float, float]] = []
        self.wanted_while_recording = None
        self._ctx = None

    def configure(self, ctx) -> None:
        self._ctx = ctx

    @endpoint.out(rate=50.0)
    def fast(self) -> T.Odometry:
        """An integral of every step: stored."""
        t = self._ctx.sim_time
        return T.Odometry.planar(t, 0.0, 0.0, 1.0)

    @endpoint.out(rate=25.0, lazy=True)
    def mid(self) -> T.LaserScan:
        """Lazy: read for the recording whether or not anyone subscribes."""
        return T.LaserScan(np.array([1.0, np.inf], np.float32), -1.0, 1.0, 2.0, 0.1, 10.0)

    @endpoint.out(rate=10.0)
    def slow(self) -> T.JointState:
        """Ten times a second."""
        return T.JointState(["j"], np.array([self._ctx.sim_time]), np.array([0.0]))

    @endpoint.out(test={"static": True})
    def mount(self) -> T.Transforms:
        """A static value: once."""
        return T.Transforms([T.Transform("base", "sensor")])

    @endpoint.out()
    def on_request(self) -> bool:
        """Rate 0: recorded only where a transport publishes it every step."""
        return True

    @endpoint.out(rate=50.0, record=False, record_reason="a debugging view, not a measurement")
    def debug(self) -> float:
        """Kept out by its endpoint."""
        return 1.0

    @endpoint.stream(T.Twist)
    def cmd_vel(self, vx: float = 0.0, wz: float = 0.0) -> None:
        """A velocity command."""
        self.applied.append((self._ctx.sim_time, vx))

    @endpoint.command
    def tare(self) -> str:
        """Succeeds."""
        return "tared"

    @endpoint.command
    def fail(self) -> None:
        """Raises."""
        raise RuntimeError("cannot")


class Bridge(BridgeBase):
    BACKEND = "test"

    def _make_output(self, ep, hints):
        return object()

    def _make_input(self, ep, hints, on_payload):
        pass

    def _publish(self, handle, payload, stamp):
        pass


def _engine(*extra):
    cfg = load_config_from_dict({"sim": {"timestep": 0.01}, "components": []})
    engine = Engine(
        cfg, plugins=[DummyPlugin({}, name="box"), Producer({}, name="producer"), *extra]
    )
    engine.ctx.seed = 1
    return engine


def _ep(engine, name):
    return next(ep for ep in engine.ctx.interface.all() if ep.name == name)


def _run(tmp_path, engine, steps=100, before=None):
    engine.reset()
    rec = StateRecorder(engine.ctx, tmp_path / "run.mcap", snap_fps(25, 0.01), world="w")
    producer = next(p for p in engine.plugins if isinstance(p, Producer))
    producer.wanted_while_recording = _ep(engine, "mid").wanted()
    for k in range(steps):
        if before is not None:
            before(k)
        engine.step()
        rec.sample(engine.ctx)
    rec.close()
    return open_recording(tmp_path / "run.mcap"), producer


def test_each_output_is_stored_at_its_own_rate_side_by_side(tmp_path):
    with _engine() as engine:
        rec, producer = _run(tmp_path, engine)
    outputs = rec.outputs()
    assert set(outputs) == {"producer/fast", "producer/mid", "producer/slow", "producer/mount"}
    fast, mid, slow = (rec.output(f"producer/{n}") for n in ("fast", "mid", "slow"))
    assert [len(fast), len(mid), len(slow)] == [50, 25, 10]
    # Each at the step that produced it, counted from the reset as a bridge counts: the first
    # step, then every 2, 4 and 10 steps.
    assert fast[0][0] == pytest.approx(0.01) and fast[1][0] == pytest.approx(0.03)
    assert slow[1][0] == pytest.approx(0.11)
    t, odom = fast[3]
    assert isinstance(odom, T.Odometry) and odom.position[0] == pytest.approx(t)
    t, js = slow[2]
    assert isinstance(js, T.JointState) and js.positions[0] == pytest.approx(t)
    assert mid[0][1].ranges.dtype == np.float32 and np.isinf(mid[0][1].ranges[1])
    assert len(rec.output("producer/mount")) == 1
    assert outputs["producer/fast"]["every_steps"] == "2"
    assert outputs["producer/fast"]["payload"] == "roqsim.types.Odometry"
    assert producer.wanted_while_recording is True  # the recorder claimed the lazy one


@pytest.mark.parametrize("late", [1, 2, 3, 7])
def test_a_recording_begun_mid_run_keeps_each_output_on_the_steps_counted_from_the_reset(
    tmp_path, late
):
    """A transport's gate counts from the reset, and an export selects by that count: a recording
    begun some steps into the run holds its outputs on those steps, not on a grid of its own."""
    with _engine() as engine:
        engine.reset()
        for _ in range(late):
            engine.step()
        rec = StateRecorder(engine.ctx, tmp_path / "run.mcap", snap_fps(25, 0.01), world="w")
        for _ in range(40):
            engine.step()
            rec.sample(engine.ctx)
        rec.close()
    rec = open_recording(tmp_path / "run.mcap")
    for name, every in (("fast", 2), ("mid", 4), ("slow", 10)):
        steps = [round(t / 0.01) for t, _ in rec.output(f"producer/{name}")]
        assert steps, name
        assert all((step - 1) % every == 0 for step in steps), (name, steps)


def _two_runs(tmp_path, *, told: bool):
    """37 steps, a reset, 20 steps, in one file; ``told`` as the scenario adapter tells the
    recorder, else as a reset the recorder only meets in the times."""
    with _engine() as engine:
        engine.reset()
        rec = StateRecorder(engine.ctx, tmp_path / "run.mcap", snap_fps(25, 0.01), world="w")
        for _ in range(37):
            engine.step()
            rec.sample(engine.ctx)
        engine.reset()
        if told:
            rec.on_reset()
        for _ in range(20):
            engine.step()
            rec.sample(engine.ctx)
        rec.close()
    return tmp_path / "run.mcap"


@pytest.mark.parametrize("told", [True, False])
def test_opened_until_the_reset_a_recording_is_its_first_run_alone(tmp_path, told):
    path = _two_runs(tmp_path, told=told)
    whole = open_recording(path)
    assert whole.resets == 1
    assert len(whole.output("producer/fast")) == 19 + 10

    first = open_recording(path, until_reset=True)
    assert first.resets == 1
    for name, every in (("fast", 2), ("mid", 4), ("slow", 10)):
        steps = [round(t / 0.01) for t, _ in first.output(f"producer/{name}")]
        assert steps == list(range(1, 38, every)), name
    assert len(first.output("producer/mount")) == 1
    assert float(first.times[-1]) <= 0.37 + 1e-9 and np.all(np.diff(first.times) > 0)
    last = first.meta["stepped"][1]
    # Told of the reset, the recorder noted the run's last step; otherwise it is the last message.
    assert last == pytest.approx(0.37)


def test_a_recording_without_a_reset_says_none_and_opens_whole_either_way(tmp_path):
    with _engine() as engine:
        _run(tmp_path, engine, steps=30)
    assert open_recording(tmp_path / "run.mcap").resets == 0
    first = open_recording(tmp_path / "run.mcap", until_reset=True)
    assert first.resets == 0 and len(first.output("producer/fast")) == 15


def test_every_endpoint_says_how_it_is_kept_and_why(tmp_path):
    with _engine() as engine:
        rec, _ = _run(tmp_path, engine, steps=10)
    rows = {r["path"]: r for r in rec.endpoints}
    assert rows["producer/fast"]["record"] == "stored"
    assert rows["producer/debug"] == {
        **rows["producer/debug"],
        "record": "not_recorded",
        "reason": "a debugging view, not a measurement",
    }
    assert rows["producer/on_request"]["record"] == "not_recorded"
    assert "no transport" in rows["producer/on_request"]["reason"]
    assert rows["producer/cmd_vel"]["record"] == "input"
    assert rec.meta["format_version"] == FORMAT_VERSION
    assert rec.meta["store_budget_bytes_per_s"] == STORE_BUDGET_BYTES_PER_S


def test_a_transport_publishing_faster_or_every_step_sets_the_grid(tmp_path):
    bridge = Bridge({"rates": {"fast": 100.0}}, name="bridge")
    with _engine(bridge) as engine:
        rec, _ = _run(tmp_path, engine)
    assert len(rec.output("producer/fast")) == 100  # the bridge's 100 Hz, not the endpoint's 50
    assert len(rec.output("producer/on_request")) == 100  # every step, as the bridge reads it


def test_a_stream_is_recorded_where_it_applied_and_a_superseded_value_is_not(tmp_path):
    def drive(k):
        if k == 3:
            ep = _ep(engine, "cmd_vel")
            ep.write({"vx": 0.1}, source="test")
            ep.write({"vx": 0.2}, source="test")  # supersedes 0.1 within the step

    with _engine() as engine:
        rec, producer = _run(tmp_path, engine, before=drive)
    inputs = rec.input("producer/cmd_vel")
    assert len(inputs) == 1
    (record,) = inputs
    assert isinstance(record["value"], T.Twist) and record["value"].vx == 0.2
    assert record["source"] == "test"
    # Applied in the drain at the start of the 4th step: at the time the 3rd step left.
    assert record["t"] == pytest.approx(producer.applied[0][0]) == pytest.approx(0.03)
    assert rec.inputs()["producer/cmd_vel"]["kind"] == "stream"


def test_a_command_is_recorded_with_its_outcome_or_its_error(tmp_path):
    def call(k):
        if k == 2:
            _ep(engine, "tare").write()
            _ep(engine, "fail").write()

    with _engine() as engine:
        rec, _ = _run(tmp_path, engine, before=call)
    (ok,) = rec.input("producer/tare")
    (bad,) = rec.input("producer/fail")
    assert ok["outcome"] == "tared"
    assert bad["error"] == "RuntimeError: cannot"


def test_a_world_change_asked_from_outside_is_recorded(tmp_path):
    def place(k):
        if k == 5:
            engine.ctx.post(lambda ctx: set_presence(ctx, "box", False))

    with _engine() as engine:
        rec, _ = _run(tmp_path, engine, before=place)
    (record,) = rec.input("sim/entities/set_presence")
    assert record["value"] == {"entity": "box", "present": False, "position": None, "orientation": None}
    assert record["outcome"] == "absent"
    assert record["t"] == pytest.approx(0.05)


def test_nothing_is_kept_while_nobody_records():
    with _engine() as engine:
        engine.reset()
        _ep(engine, "cmd_vel").write({"vx": 0.1})
        engine.step()
        assert len(engine.ctx.inputs) == 0


def test_the_control_socket_publishing_on_request_sets_no_recording_grid():
    """It reads an endpoint only for a client that subscribed, so an output published on request
    (rate 0) is not kept every step for it."""
    from roqsim.ipc.bridge import IpcBridge

    with _engine() as engine:
        ep = _ep(engine, "on_request")
        assert IpcBridge({}, name="ipc").published_every(ep) is None
def test_each_bound_transport_says_what_it_made_of_the_endpoints(tmp_path):
    bridge = Bridge({"rates": {"fast": 100.0}, "namespace": "sim1"}, name="bridge")
    with _engine(bridge) as engine:
        rec, _ = _run(tmp_path, engine, steps=5)
    (record,) = rec.transports
    assert record["backend"] == "test" and record["plugin"] == "bridge"
    assert record["config"]["namespace"] == "sim1"
    assert record["bindings"]["producer/fast"]["every_steps"] == 1
    assert record["bindings"]["producer/slow"]["every_steps"] == 10
    assert record["bindings"]["producer/cmd_vel"]["direction"] == "in"


class Camera(Plugin):
    """Rebuilt (it costs a render), with ticks at its own rate."""

    rebuild_cost = "render"

    def __init__(self, config=None, **k):
        super().__init__(config, **k)
        self.rate_hz = float((config or {}).get("rate_hz", 25.0))

    def capture(self, ctx) -> None:
        pass

    def capture_due(self, ctx) -> bool:
        from roqsim.rates import on_tick

        return on_tick(ctx.sim_time, ctx.dt, self.rate_hz)

    @endpoint.out(rate="rate_hz", lazy=True)
    def image(self) -> T.Image:
        """Rendered."""
        return T.Image(np.zeros((2, 2, 3), np.uint8))


def _tick_run(tmp_path, ticks=True):
    import mujoco

    from roqsim.capture import STATE_SPEC

    cams = [Camera({"rate_hz": 25.0}, name="a"), Camera({"rate_hz": 50.0}, name="b")]
    with _engine(*cams) as engine:
        engine.reset()
        ctx = engine.ctx
        rec = StateRecorder(ctx, tmp_path / "run.mcap", snap_fps(25, 0.01), world="w", ticks=ticks)
        before = {}
        size = mujoco.mj_stateSize(ctx.model, STATE_SPEC)
        for _ in range(20):
            ctx.data.qvel[0] = 0.123456789  # a value float32 cannot hold
            buf = np.empty(size)
            mujoco.mj_getState(ctx.model, ctx.data, buf, STATE_SPEC)
            before[round(ctx.sim_time + 0.01, 9)] = buf
            engine.step()
            rec.sample(ctx)
        rec.close()
    return open_recording(tmp_path / "run.mcap"), before


def test_the_state_at_each_tick_is_the_one_the_step_received_in_float64(tmp_path):
    rec, before = _tick_run(tmp_path)
    ticks = rec.tick_samples
    # 50 Hz ticks every other step from the first; the 25 Hz ones fall on them: one sample each.
    assert len(ticks) == 10
    for row in ticks:
        stamp = round(float(row["t"]) + 0.01, 9)
        assert row["s"].tobytes() == before[stamp].tobytes()
    assert rec.meta["record_ticks"] is True
    assert [s["plugin"] for s in rec.meta["tick_sensors"]] == ["a", "b"]
    merged = rec.all_samples
    assert len(merged) == len(rec.samples) + 10 and (np.diff(merged["t"]) >= 0).all()


def test_no_record_ticks_keeps_none_and_says_so(tmp_path):
    rec, _ = _tick_run(tmp_path, ticks=False)
    assert len(rec.tick_samples) == 0
    assert rec.meta["record_ticks"] is False and rec.meta["ticks_asked"] is False
