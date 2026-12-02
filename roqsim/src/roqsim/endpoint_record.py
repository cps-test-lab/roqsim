"""What a recording keeps of the endpoints: each output stored as given or rebuilt, and every input.

A run's recording (:mod:`roqsim.capture`) holds everything that crossed the simulator's boundary,
both ways. This module decides, endpoint by endpoint, how, and does the reading and writing. It names
no plugin, sensor or topic: it reads what the endpoint registry, the producing plugin and the bound
transports declare.

**Stored or rebuilt** (:func:`decide`). An output is

1. **stored** when its producer declares no cost for it (:meth:`~roqsim.plugin.Plugin.output_cost`
   is ``None``): odometry integrated every step, an IMU, a joint state, a ``camera_info``. Such an
   output may depend on more than the state at one moment, so only the value given is exact;
2. **rebuilt** when it costs a render. Storing it would make the camera render every tick live,
   which its lazy gate avoids;
3. any other cost (a ray cast): **stored** while its bytes times its rate stay within
   :data:`STORE_BUDGET_BYTES_PER_S`, **rebuilt** above (a 3D lidar's cloud). The bytes are
   :meth:`~roqsim.plugin.Plugin.output_bytes`; an output that does not state them is rebuilt.

An endpoint overrides the rule with ``@endpoint.out(record=...)``. An output without a payload type,
or without a rate of its own that no transport publishes, is not recorded, and says why.

**When a stored output is read.** On every step its own rate or a bound transport's rate for it
(a bridge's ``rates:`` may differ) publishes on -- the greatest common divisor of their step counts,
counted from each reset as a bridge counts -- so a reader can take each transport's own messages out of it exactly. A lazy output is read
whether or not anyone subscribes: the recorder claims it (:meth:`~roqsim.context.Endpoint.claim`), so
a producer gated on its consumers produces for it. A ``static`` output is read once.

**Channels.** ``outputs/<path>`` for each stored output and ``inputs/<path>`` for each input, ``path``
being :func:`roqsim.endpoint.path_of`. A message is CBOR (:mod:`roqsim.payload`): an output's message
is its payload; an input's is ``{"t", "value", "source"}`` and a command's ``"outcome"`` or
``"error"``. Its log time is the simulated time of the step that produced (an output) or applied (an
input) it.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

from . import payload as P
from .endpoint import path_of
from .mcap_format import json_bytes, ns
from .rates import snap_rate

log = logging.getLogger(__name__)

#: The bytes per simulated second up to which an output costing a ray cast is stored, not rebuilt.
STORE_BUDGET_BYTES_PER_S = 64 * 1024

#: Channel prefixes.
OUTPUTS = "outputs/"
INPUTS = "inputs/"

STORED = "stored"
REBUILT = "rebuilt"
NOT_RECORDED = "not_recorded"


@dataclass
class Side:
    """How a recording keeps one output."""

    side: str
    reason: str
    every_steps: int | None = None
    static: bool = False


def plugins_by_address(ctx) -> dict[str, object]:
    engine = getattr(ctx, "engine", None)
    return {p.address: p for p in getattr(engine, "plugins", None) or []}


def is_static(ep) -> bool:
    """A transport sends this output's value once (a mount's transforms), not at a rate."""
    return any(isinstance(h, dict) and h.get("static") for h in ep.backend.values())


def transport_every(ctx, ep) -> list[int]:
    """How many steps apart each bound transport publishes *ep*."""
    out = []
    for bridge in getattr(ctx.interface, "bridges", []):
        every = bridge.published_every(ep) if hasattr(bridge, "published_every") else None
        if every is not None:
            out.append(int(every))
    return out


def decide(ctx, ep, plugin) -> Side:
    """The rule of the module docstring, for one output."""
    dt = float(ctx.model.opt.timestep)
    if ep.read is None:
        return Side(NOT_RECORDED, "it has no read()")
    if ep.payload_type is None:
        return Side(NOT_RECORDED, "it declares no payload type to store it as")
    if ep.record is False:
        return Side(NOT_RECORDED, ep.record_reason or "its endpoint says so")
    own = snap_rate(ep.rate_hz, dt).every if ep.rate_hz > 0 else None
    transports = transport_every(ctx, ep)
    # Every step any of them publishes on: their greatest common divisor, so each transport's own
    # messages can be taken out of the recording exactly.
    steps = [e for e in (own, *transports) if e is not None]
    grid = math.gcd(*steps) if steps else None
    if is_static(ep):
        return Side(STORED, "a static value, recorded once", None, static=True)
    cost = plugin.output_cost(ep) if plugin is not None else None
    if ep.record == STORED:
        side = Side(STORED, "its endpoint says so")
    elif ep.record == REBUILT:
        side = Side(REBUILT, "its endpoint says so")
    elif cost is None:
        side = Side(STORED, "its producer declares no cost for it")
    elif cost == "render":
        side = Side(REBUILT, "it costs a render")
    else:
        size = plugin.output_bytes(ep) if plugin is not None else None
        rate = 1.0 / (dt * grid) if grid else 0.0
        if size is None:
            side = Side(REBUILT, f"it costs a {cost} and does not state its size")
        elif size * rate <= STORE_BUDGET_BYTES_PER_S:
            side = Side(
                STORED,
                f"a {cost} of {size} B at {rate:.4g} Hz, within "
                f"{STORE_BUDGET_BYTES_PER_S // 1024} KiB/s",
            )
        else:
            side = Side(
                REBUILT,
                f"a {cost} of {size} B at {rate:.4g} Hz, above "
                f"{STORE_BUDGET_BYTES_PER_S // 1024} KiB/s",
            )
    if side.side == STORED:
        if grid is None:
            return Side(
                NOT_RECORDED,
                "it has no rate of its own (published on request) and no transport publishes it",
            )
        side.every_steps = grid
    elif side.side == REBUILT:
        if plugin is None or getattr(plugin, "rebuild_cost", None) is None:
            return Side(NOT_RECORDED, "rebuilt is asked, but its producer cannot rebuild it")
        side.every_steps = own
    return side


def describe(ctx) -> list[dict]:
    """Every endpoint of the world and how a recording keeps it: the ``roqsim.endpoints`` metadata
    and ``roqsim check``'s ``record``."""
    plugins = plugins_by_address(ctx)
    rows = []
    for ep in ctx.interface.all():
        row = {
            "path": path_of(ep),
            "direction": ep.direction,
            "kind": ep.kind or ("out" if ep.direction == "out" else ""),
            "payload": P.type_name(ep.payload_type.cls) if ep.payload_type else None,
            "producer": ep.producer,
        }
        if ep.direction == "out":
            plugin = plugins.get(ep.producer)
            side = decide(ctx, ep, plugin)
            row.update(
                cost=plugin.output_cost(ep) if plugin is not None else None,
                record=side.side,
                reason=side.reason,
                every_steps=side.every_steps,
                static=side.static,
                rate_hz=ep.rate_hz,
            )
        else:
            recorded = ep.kind in ("stream", "command")
            row.update(
                record="input" if recorded else NOT_RECORDED,
                reason=(
                    "recorded where it applies"
                    if recorded
                    else "a hand-built input; what it applies is not seen"
                ),
            )
        rows.append(row)
    return rows


@dataclass
class _Tap:
    ep: object
    path: str
    every: int
    static: bool
    channel: int = -1
    sent: bool = False
    claimed: bool = False


@dataclass
class EndpointTaps:
    """The stored outputs and the inputs of one recording, read and written as the run goes."""

    ctx: object
    taps: list[_Tap] = field(default_factory=list)
    rows: list[dict] = field(default_factory=list)
    _inputs_from: int = 0
    _input_channels: dict[str, int] = field(default_factory=dict)
    _schemas: dict[str, int] = field(default_factory=dict)
    _writer: object = None
    _wall_origin: float = 0.0
    _failed: set = field(default_factory=set)
    #: The plugins whose outputs are rebuilt and that say which steps are their ticks
    #: (:meth:`~roqsim.plugin.Plugin.capture_due`): whose moments a recording keeps the state at.
    tick_plugins: list = field(default_factory=list)

    @classmethod
    def of(cls, ctx) -> EndpointTaps:
        taps = cls(ctx)
        plugins = plugins_by_address(ctx)
        for ep in ctx.interface.all():
            if ep.direction != "out":
                continue
            plugin = plugins.get(ep.producer)
            side = decide(ctx, ep, plugin)
            if side.side == REBUILT and plugin is not None and plugin not in taps.tick_plugins:
                if plugin.capture_due(ctx) is not None:
                    taps.tick_plugins.append(plugin)
            if side.side != STORED:
                continue
            taps.taps.append(_Tap(ep, path_of(ep), side.every_steps or 1, side.static))
        taps.rows = describe(ctx)
        taps._inputs_from = ctx.inputs.enable()
        for tap in taps.taps:
            if tap.ep.lazy:
                tap.ep.claim()
                tap.claimed = True
        return taps

    def release(self) -> None:
        for tap in self.taps:
            if tap.claimed:
                tap.ep.release()
                tap.claimed = False

    def _schema(self, cls) -> int:
        name = P.type_name(cls)
        if name not in self._schemas:
            self._schemas[name] = self._writer.register_schema(
                name, P.SCHEMA_ENCODING, json_bytes(P.schema(cls))
            )
        return self._schemas[name]

    def open(self, writer) -> None:
        """Register a channel per stored output. On the file's first sample."""
        self._writer = writer
        for tap in self.taps:
            cls = tap.ep.payload_type.cls
            meta = {
                "endpoint": tap.path,
                "direction": "out",
                "payload": P.type_name(cls),
                "every_steps": str(tap.every),
                "rate_hz": repr(float(tap.ep.rate_hz)),
                "static": "true" if tap.static else "false",
                "lazy": "true" if tap.ep.lazy else "false",
            }
            tap.channel = writer.register_channel(
                OUTPUTS + tap.path, P.MESSAGE_ENCODING, self._schema(cls), metadata=meta
            )

    def step(self, ctx, wall_epoch: float) -> int:
        """Read every due output and write it, then the inputs applied since; returns messages
        written. Called after every physics step, after every plugin's ``post_step``."""
        writer = self._writer
        if writer is None:
            return 0
        written = 0
        t = ns(ctx.sim_time)
        wall = ns(wall_epoch)
        # The step counted from the reset, as a bridge's gate counts it: a function of the time
        # alone, so an output lands on the steps its transport published it on wherever in the
        # run the recording began.
        step = round(ctx.sim_time / ctx.dt)
        for tap in self.taps:
            if tap.static:
                if tap.sent:
                    continue
            elif step < 1 or (step - 1) % tap.every:
                continue
            try:
                value = tap.ep.read()
            except Exception as exc:  # a producer that cannot answer is the run's, not ours
                if tap.path not in self._failed:
                    self._failed.add(tap.path)
                    log.warning("recording: %s raised on read (%s); not written", tap.path, exc)
                continue
            if value is None:
                continue
            writer.add_message(tap.channel, t, P.encode(value), wall)
            tap.sent = True
            written += 1
        return written + self.write_inputs(wall_epoch)

    def write_inputs(self, wall_epoch: float) -> int:
        log_ = self.ctx.inputs
        if self._writer is None or len(log_) == self._inputs_from:
            return 0
        wall = ns(wall_epoch)
        written = 0
        for record in log_.since(self._inputs_from):
            path = record["path"]
            channel = self._input_channels.get(path)
            if channel is None:
                value = record["value"]
                cls = type(value) if not isinstance(value, dict) else None
                channel = self._writer.register_channel(
                    INPUTS + path,
                    P.MESSAGE_ENCODING,
                    self._schema(cls),
                    metadata={
                        "endpoint": path,
                        "direction": "in",
                        "kind": record["kind"],
                        "payload": P.type_name(cls),
                    },
                )
                self._input_channels[path] = channel
            body = {k: v for k, v in record.items() if k not in ("path", "kind")}
            try:
                data = P.encode(body)
            except P.PayloadError:
                outcome = body.pop("outcome", None)
                body["outcome_repr"] = f"{type(outcome).__name__}: {outcome!r}"
                data = P.encode(body)
            self._writer.add_message(channel, ns(record["t"]), data, wall)
            written += 1
        self._inputs_from = len(log_)
        return written
