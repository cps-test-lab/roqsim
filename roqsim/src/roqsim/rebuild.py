"""Rebuild a world's sensor streams from a recording, on demand: camera, depth, point cloud, scan.

    roqsim rebuild --state run.mcap --list                      # what can be rebuilt, as JSON
    roqsim rebuild --state run.mcap --sensor 'robot/oakd*' --at 12.5 13.0
    roqsim rebuild --state run.mcap --from 8 --to 20 --rate 5 --output sensors.mcap
    roqsim rebuild --state run.mcap --format rosbag --output run_rosbag

**Formats.** ``--format roqsim``, the default, writes frames as roqsim's own types. Any other format
is a package's: it registers a ``main(argv)`` under the ``roqsim.rebuild_formats`` entry-point group,
and ``roqsim rebuild --format <name>`` hands it the command line without ``--format``, its options
its own (``roqsim rebuild --format rosbag --help``). ``rosbag`` is ``roqsim_ros_messages``'.

A run recorded with ``roqsim sim --record`` keeps the full MuJoCo state per sample, so a stream that
is a function of that state -- a rendered frame, a ray cast -- need not be produced or stored while
the run happens. This produces it afterwards, **as the sensor itself would have**: each sample is
restored and the sensor plugin's own :meth:`~roqsim.plugin.Plugin.capture` runs on it, with its
intrinsics, resolution, frame ids, depth encoding, point-cloud layout and its noise, which is keyed on
the run's seed, its name and sim time (:meth:`roqsim.context.SimContext.rng_for`) and so is the noise
the live run drew. A sensor declares that it can be rebuilt (:attr:`roqsim.plugin.Plugin.rebuild_cost`);
nothing here names one.

**The interface is an iterator, and nothing is persisted.** :func:`open_streams` builds the recorded
world once; :meth:`Streams.frames` then yields the frames asked for and renders only those, each
moment restored directly from its sample -- random access, no replay from the start, one renderer per
sensor kept for the whole session, memory bounded by one frame per stream. A service holds one
:class:`Streams` open and answers each request from it::

    from roqsim.rebuild import open_streams

    with open_streams("run.mcap") as streams:
        chosen = streams.select(["robot/oakd_camera"])          # None: every rebuildable sensor
        for frame in streams.frames(chosen, at=[12.5, 13.0]):   # or start=, stop=, rate=
            frame.sim_time, frame.stream.path, frame.payload    # the sensor's own payload

A frame's ``payload`` holds until the iterator advances: the next capture may reuse the sensor's
buffers, as :meth:`roqsim.recording.Recording.range` re-poses one ``MjData``.

**A frame is the sensor's payload**, in roqsim's own types (:mod:`roqsim.types`), stamped with the
sim time it was drawn at. The ROS 2 message of a frame, the topic and frame id the run's bridge gave
it and a ROS 2 bag of a whole recording are ``--format rosbag``'s (``roqsim_ros_messages``), which
needs no ROS installed.

**Which moments.** ``at`` takes sim times, each served by the sample nearest it (never interpolated:
a blend of two states is a pose the simulation never had; the frame says which sample it is).
``start``/``stop`` take a range; its rate is the recording's rate divided by a whole number, since a
frame can only exist where a state was recorded. A ``rate`` above the recording's is refused with the
highest it supports, and one that does not divide it is refused with its two neighbours -- never
served by repeating samples. Without ``rate`` each sensor runs at the highest such rate not above its
own (a 10 Hz camera in a 25 fps recording: 8.33 Hz), which a recording at a multiple of the sensor
rate avoids.

**Which streams by default.** Every stream of every rebuildable sensor: an output carrying a sensor's
payload (:data:`SENSOR_PAYLOADS`). A selection by stream path takes exactly that stream.
Only the chosen streams report a consumer, so a sensor draws only what they need: a depth camera's
depth alone costs no colour pass where its depth renders through the colour camera.

**What a recording cannot hold**, and a rebuild therefore cannot reproduce: a sensor fault written
while the run was in progress (a rebuild casts nominal), and a model change at run time that is not
presence (``model_override``'s values).

:func:`write_mcap` is one sink over the iterator, for a caller that wants the frames as a file: one
mcap whose ``outputs/<path>`` channels hold the payloads as a recording stores an output (CBOR,
:mod:`roqsim.payload`), zstd-compressed chunks with the time and channel index, and the manifest
(:meth:`Streams.manifest`) as its ``roqsim.rebuild`` metadata.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import logging
import math
import sys
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from . import exit_status, logging_setup
from . import payload as P
from . import types as T
from .endpoint import path_of
from .endpoint_record import OUTPUTS
from .mcap_format import RecordingError, json_bytes, ns
from .recording import Recording, open_recording

log = logging.getLogger(__name__)

#: The version of the manifest's shape.
MANIFEST_VERSION = 3

#: What a rendered or ray-cast stream carries: the payload types a rebuild produces.
SENSOR_PAYLOADS = (T.Image, T.CameraInfo, T.PointCloud, T.LaserScan)

#: The metadata record a written mcap carries its manifest under.
META_REBUILD = "roqsim.rebuild"


class RebuildError(RecordingError):
    """A rebuild cannot produce what was asked (see the message): a wrong request."""

    exit_status = exit_status.BAD_INPUT


@dataclass(frozen=True)
class Stream:
    """One stream a recording can rebuild: an output endpoint of a rebuildable sensor."""

    #: ``<sensor>/<endpoint>``, the path ``roqsim endpoints`` shows for it in a running simulation.
    path: str
    #: The producing sensor's path (its address, dots as slashes).
    sensor: str
    #: The endpoint's name.
    name: str
    #: The payload type's qualified name (``roqsim.types.Image``).
    payload: str
    #: The sensor's own rate.
    rate_hz: float
    #: What producing it costs (:meth:`roqsim.plugin.Plugin.output_cost`), ``None`` when cheap.
    cost: str | None
    #: The endpoint itself, for a writer that needs its hints (``--format rosbag``).
    endpoint: object = field(repr=False, compare=False, hash=False, default=None)

    def describe(self) -> dict:
        return {
            "path": self.path,
            "sensor": self.sensor,
            "payload": self.payload,
            "rate_hz": self.rate_hz,
            "cost": self.cost,
        }


@dataclass
class Frame:
    """One stream's output at one restored sample."""

    stream: Stream
    sim_time: float
    sample_index: int
    #: The sensor's own payload (:mod:`roqsim.types`), as its endpoint returns it.
    payload: object


def rebuildable_streams(ctx, plugins) -> tuple[list[Stream], dict[str, object]]:
    """Every stream the world in *ctx*, built with *plugins*, can rebuild, and ``{sensor path:
    plugin}``.

    A stream is an ``out`` endpoint of a plugin that declares
    :attr:`~roqsim.plugin.Plugin.rebuild_cost`, carrying a sensor's payload (:data:`SENSOR_PAYLOADS`).
    Endpoints of such a plugin that do not (a detection list, a fault report) or that a transport
    sends once (a static transform) are not streams.
    """
    plugins = {p.address: p for p in plugins if p.rebuild_cost is not None}
    streams: list[Stream] = []
    for ep in ctx.interface.all():
        plugin = plugins.get(ep.producer)
        if plugin is None or ep.direction != "out" or ep.read is None:
            continue
        cls = getattr(ep.payload_type, "cls", None)
        if cls not in SENSOR_PAYLOADS:
            continue
        if any(
            isinstance(h, dict) and (h.get("static") or h.get("field")) for h in ep.backend.values()
        ):
            continue
        streams.append(
            Stream(
                path=path_of(ep),
                sensor=ep.producer.replace(".", "/"),
                name=ep.name,
                payload=P.type_name(cls),
                rate_hz=float(ep.rate_hz),
                cost=plugin.output_cost(ep),
                endpoint=ep,
            )
        )
    return streams, {a.replace(".", "/"): p for a, p in plugins.items()}


class Streams:
    """A recording opened for rebuilding its sensor streams; see the module docstring."""

    def __init__(self, rec: Recording, target: str | None = None) -> None:
        self.recording = rec
        if rec.meta.get("seed") is None:
            raise RebuildError(
                f"{rec.path} records no seed, so a rebuilt sensor's noise would not be the noise "
                "the run drew. Re-record it with a seed."
            )
        t0 = time.perf_counter()
        _model, self._ctx = rec.build(target)
        self.build_seconds = time.perf_counter() - t0
        self.streams, self._plugins = rebuildable_streams(self._ctx, self._ctx.engine.plugins)

    def close(self) -> None:
        self.recording.close()

    def __enter__(self) -> Streams:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- selection --------------------------------------------------------------------------------

    def select(self, patterns: Iterable[str] | None = None) -> list[Stream]:
        """The streams *patterns* name: a sensor path takes its default streams, a stream path that
        stream; globs allowed. ``None``: the default streams of every rebuildable sensor. A pattern
        that matches nothing is an error naming what exists."""
        if patterns is None:
            return list(self.streams)
        chosen: list[Stream] = []
        for pattern in patterns:
            sensors = [s for s in self._plugins if fnmatch.fnmatchcase(s, pattern)]
            hits = [s for s in self.streams if fnmatch.fnmatchcase(s.path, pattern)]
            if sensors:
                hits += [s for s in self.streams if s.sensor in sensors]
            if not hits:
                have = ", ".join(
                    sorted({s.sensor for s in self.streams} | {s.path for s in self.streams})
                )
                raise RebuildError(
                    f"--sensor {pattern!r} names no rebuildable sensor or stream of this world. "
                    f"It has: {have or 'none'}."
                )
            chosen += [h for h in hits if h not in chosen]
        return chosen

    # -- moments ----------------------------------------------------------------------------------

    @property
    def fps(self) -> Fraction:
        return self.recording.fps

    def step_for(self, rate: float | None, sensor_rate: float) -> int:
        """Samples between two frames: for *rate*, which must divide the recording's rate, else the
        highest rate on the recording's grid that is not above *sensor_rate*."""
        fps = float(self.fps)
        if rate is None:
            return max(1, math.ceil(fps / sensor_rate - 1e-9)) if sensor_rate > 0 else 1
        if rate <= 0:
            raise RebuildError(f"--rate must be > 0, got {rate:g}")
        if rate > fps * (1 + 1e-9):
            raise RebuildError(
                f"--rate {rate:g} Hz is above this recording's {fps:g} fps: a frame exists only "
                f"where a state was recorded, so {fps:g} Hz is the most it can rebuild."
            )
        k = fps / rate
        if abs(k - round(k)) > 1e-6:
            lo, hi = math.floor(k), math.ceil(k)
            raise RebuildError(
                f"--rate {rate:g} Hz does not divide this recording's {fps:g} fps; the nearest it "
                f"holds are {fps / hi:g} and {fps / lo:g} Hz."
            )
        return int(round(k))

    def schedule(
        self,
        chosen: list[Stream],
        *,
        at: Iterable[float] | None = None,
        start: float | None = None,
        stop: float | None = None,
        rate: float | None = None,
    ) -> list[tuple[int, list[str]]]:
        """``[(sample index, [sensor path, ...])]`` in order: which sensors capture at which sample.

        A range without ``rate`` on a recording that kept the extra state samples is served at each
        sensor's own ticks (:meth:`tick_schedule`); the indices then name tick samples, and
        :attr:`uses_ticks` says so."""
        sensors = list(dict.fromkeys(s.sensor for s in chosen))
        if not sensors:
            raise RebuildError("no stream selected, so there is nothing to rebuild")
        rec = self.recording
        self.uses_ticks = False
        if at is None and rate is None and len(rec.tick_samples):
            plan = self.tick_schedule(sensors, start, stop)
            if plan is not None:
                self.uses_ticks = True
                return plan
        if at is not None:
            if start is not None or stop is not None or rate is not None:
                raise RebuildError("--at names moments; it takes no --from/--to/--rate")
            indices = list(dict.fromkeys(rec.index_at(float(t)) for t in at))
            return [(i, sensors) for i in indices]
        lo = 0 if start is None else rec.index_at(start)
        hi = len(rec) - 1 if stop is None else rec.index_at(stop)
        if hi < lo:
            lo, hi = hi, lo
        steps = {
            s: self.step_for(rate, max(x.rate_hz for x in chosen if x.sensor == s)) for s in sensors
        }
        plan = []
        for index in range(lo, hi + 1):
            due = [s for s in sensors if (index - lo) % steps[s] == 0]
            if due:
                plan.append((index, due))
        return plan

    def tick_schedule(self, sensors: list[str], start, stop) -> list[tuple[int, list[str]]] | None:
        """``[(tick sample index, [sensor, ...])]``: every tick each sensor had in the run, from the
        extra state samples, or ``None`` when one of *sensors* has no ticks recorded (its plugin
        does not say which steps are its ticks)."""
        from types import SimpleNamespace

        rec = self.recording
        recorded = {
            s.get("plugin", "").replace(".", "/") for s in rec.meta.get("tick_sensors") or []
        }
        if not set(sensors) <= recorded:
            return None
        dt = float(rec.meta["timestep"])
        plan = []
        for index, t in enumerate(rec.tick_samples["t"]):
            stamp = float(t) + dt
            if (start is not None and stamp < start - 1e-9) or (
                stop is not None and stamp > stop + 1e-9
            ):
                continue
            moment = SimpleNamespace(sim_time=stamp, dt=dt)
            due = [s for s in sensors if self._plugins[s].capture_due(moment)]
            if due:
                plan.append((index, due))
        return plan

    # -- frames -----------------------------------------------------------------------------------

    def frames(
        self,
        chosen: list[Stream] | None = None,
        *,
        at: Iterable[float] | None = None,
        start: float | None = None,
        stop: float | None = None,
        rate: float | None = None,
    ) -> Iterator[Frame]:
        """Yield the frames of *chosen* (default :meth:`select`'s) at the moments asked, in time order.

        Each moment restores its sample and runs each due sensor's ``capture`` once; its streams
        follow. A sensor that raises, or produces nothing, stops the iteration with the time and the
        sensor named -- a previous frame is never handed out as this one.
        """
        chosen = self.select() if chosen is None else chosen
        plan = self.schedule(chosen, at=at, start=start, stop=stop, rate=rate)
        self._ask_for(chosen)
        by_sensor: dict[str, list[Stream]] = {}
        for s in chosen:
            by_sensor.setdefault(s.sensor, []).append(s)
        endpoints = {
            path_of(ep): ep
            for ep in self._ctx.interface.all()
            if ep.direction == "out" and ep.producer
        }
        ticks = getattr(self, "uses_ticks", False)
        for index, sensors in plan:
            sample = self.recording.tick_sample(index) if ticks else self.recording.sample(index)
            for sensor in sensors:
                try:
                    self._plugins[sensor].capture(self._ctx)
                except Exception as err:
                    raise RebuildError(
                        f"{sensor} could not capture at t={sample.sim_time:.6f} s "
                        f"(sample {index}): {err}"
                    ) from err
                for stream in by_sensor[sensor]:
                    payload = endpoints[stream.path].read()
                    if payload is None:
                        raise RebuildError(
                            f"{stream.path} produced nothing at t={sample.sim_time:.6f} s "
                            f"(sample {index}) after its sensor captured."
                        )
                    yield Frame(stream, sample.sim_time, index, payload)

    def _ask_for(self, chosen: list[Stream]) -> None:
        """Make the chosen streams the only ones a consumer asks for.

        A rebuilt world has no transport, so every endpoint reads as wanted
        (:meth:`roqsim.context.Endpoint.wanted`) and a sensor would produce all its streams for any
        one of them. Each rebuildable stream now reports a subscriber exactly when it is chosen, so a
        sensor that skips what nobody asks for -- a depth camera's colour pass while only its depth
        is chosen -- does so here as it does in a run.
        """
        wanted = {s.path for s in chosen}
        for stream in self.streams:
            if stream.endpoint is not None:
                stream.endpoint.has_subscribers = lambda path=stream.path: path in wanted

    # -- metadata ---------------------------------------------------------------------------------

    def manifest(
        self,
        chosen: list[Stream],
        *,
        at: Iterable[float] | None = None,
        start: float | None = None,
        stop: float | None = None,
        rate: float | None = None,
    ) -> dict:
        """What :meth:`frames` would produce for these arguments, without rendering anything: the
        source recording, and per stream its topic, type, frame, rate, frame count and time span."""
        at = None if at is None else list(at)
        plan = self.schedule(chosen, at=at, start=start, stop=stop, rate=rate)
        if self.uses_ticks:
            dt = float(self.recording.meta["timestep"])
            times = self.recording.tick_samples["t"] + dt
        else:
            times = self.recording.times
        out_streams = []
        for s in chosen:
            idx = [i for i, sensors in plan if s.sensor in sensors]
            entry = s.describe()
            entry["frames"] = len(idx)
            entry["span"] = [float(times[idx[0]]), float(times[idx[-1]])] if idx else None
            entry["moments"] = "ticks" if self.uses_ticks else "samples"
            if at is None and len(idx) > 1:
                entry["rebuilt_rate_hz"] = (
                    1.0 / round(float(times[idx[1]] - times[idx[0]]), 9)
                    if self.uses_ticks
                    else float(self.fps) / (idx[1] - idx[0])
                )
            out_streams.append(entry)
        rec = self.recording
        return {
            "manifest_version": MANIFEST_VERSION,
            "source": {
                "path": str(rec.path),
                "sha256": _sha256(rec.path),
                "world": rec.world,
                "seed": rec.meta.get("seed"),
                "run": rec.meta.get("run"),
                "fps": float(self.fps),
                "samples": len(rec),
                "span": list(rec.span),
                "packages": rec.meta.get("packages"),
            },
            "message_encoding": P.MESSAGE_ENCODING,
            "frames": sum(e["frames"] for e in out_streams),
            "streams": out_streams,
        }


def gl_comparison(run: list[dict] | None, rebuild: list[dict]) -> dict:
    """Whether frames rebuilt on the GL contexts *rebuild* are drawn as the run drew its own.

    *run* is the recording's ``gl`` (:func:`roqsim.rendering.bound_gl_record` at the run's close;
    ``None`` for a recording that predates it), *rebuild* the same for this process. A camera drawn
    on another kind of device -- a GPU where the run had a CPU rasteriser -- gives other pixels for
    the same state, so a caller that hands rebuilt frames on says which they are.

    ``same_device`` is ``True`` when every context the rebuild bound is one the run bound, ``False``
    when both bound some and the rebuild bound another, and ``None`` when it cannot be told: the
    recording does not say (it predates the record, or its run was killed before close), the run
    drew nothing (a camera nobody subscribed to), the rebuild drew nothing, or a context's device
    could not be read.
    """
    same = None
    known = all(row.get("device") for row in [*(run or []), *(rebuild or [])])
    if run and rebuild and known:
        bound = {(row.get("backend"), row.get("device")) for row in run}
        same = all((row.get("backend"), row.get("device")) in bound for row in rebuild)
    return {"run": run, "rebuild": rebuild, "same_device": same}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def open_streams(state: str | Path, target: str | None = None) -> Streams:
    """Open the recording at *state* and rebuild its world (or *target*, as
    :meth:`roqsim.recording.Recording.build` takes it), ready to yield frames."""
    rec = open_recording(state)
    try:
        return Streams(rec, target)
    except BaseException:
        rec.close()
        raise


# -- the mcap sink ------------------------------------------------------------------------------------

#: Chunk size of a written file: large, since nothing is lost to a kill of an offline writer, and a
#: larger chunk compresses better.
CHUNK_BYTES = 4 * 1024 * 1024


def write_mcap(frames: Iterable[Frame], out: str | Path, manifest: dict | None = None) -> dict:
    """Write *frames* to one mcap file at *out*: each stream's payloads on an ``outputs/<path>``
    channel, as a recording stores an output (CBOR, :mod:`roqsim.payload`), the manifest as
    ``roqsim.rebuild`` metadata. Returns ``{stream path: frames written}``."""
    from mcap.writer import CompressionType, Writer

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    with open(out, "wb") as fh:
        writer = Writer(fh, chunk_size=CHUNK_BYTES, compression=CompressionType.ZSTD)
        writer.start(profile="", library="roqsim")
        schemas: dict[str, int] = {}
        channels: dict[str, int] = {}
        for frame in frames:
            s = frame.stream
            if s.path not in channels:
                cls = type(frame.payload)
                if s.payload not in schemas:
                    schemas[s.payload] = writer.register_schema(
                        s.payload, P.SCHEMA_ENCODING, json_bytes(P.schema(cls))
                    )
                channels[s.path] = writer.register_channel(
                    OUTPUTS + s.path,
                    P.MESSAGE_ENCODING,
                    schemas[s.payload],
                    metadata={"endpoint": s.path, "payload": s.payload, "rebuilt": "true"},
                )
            stamp = ns(frame.sim_time)
            writer.add_message(channels[s.path], stamp, P.encode(frame.payload), stamp)
            counts[s.path] = counts.get(s.path, 0) + 1
        if manifest is not None:
            writer.add_metadata(META_REBUILD, {"json": json_bytes(manifest).decode()})
        writer.finish()
    return counts


# -- the command --------------------------------------------------------------------------------------


def run_rebuild(
    state,
    target: str | None = None,
    *,
    sensors: list[str] | None = None,
    at: list[float] | None = None,
    start: float | None = None,
    stop: float | None = None,
    rate: float | None = None,
    output: str | Path | None = None,
    list_only: bool = False,
) -> dict:
    """What ``roqsim rebuild`` does; returns the JSON record it prints."""
    with open_streams(state, target) as streams:
        if list_only and not sensors:
            chosen = streams.streams
        else:
            chosen = streams.select(sensors)
        manifest = streams.manifest(chosen, at=at, start=start, stop=stop, rate=rate)
        if list_only:
            return manifest
        t0 = time.perf_counter()
        first: list[float] = []

        def timed(frames):
            for frame in frames:
                if not first:
                    first.append(time.perf_counter() - t0)
                yield frame

        frames = timed(streams.frames(chosen, at=at, start=start, stop=stop, rate=rate))
        if output is not None:
            counts = write_mcap(frames, output, manifest)
        else:
            counts = {}
            for frame in frames:
                P.encode(frame.payload)  # encoding is part of what is timed
                counts[frame.stream.path] = counts.get(frame.stream.path, 0) + 1
        seconds = time.perf_counter() - t0
        from .rendering import bound_gl_record

        gl = gl_comparison(streams.recording.meta.get("gl"), bound_gl_record())
        total = sum(counts.values())
        steady = seconds - first[0] if first else 0.0
        return {
            **manifest,
            "output": None if output is None else str(Path(output).resolve()),
            "written": counts,
            "gl": gl,
            "timing": {
                "build_s": round(streams.build_seconds, 3),
                "first_frame_s": round(first[0], 4) if first else None,
                "frames_s": round(seconds, 3),
                # After the first frame, which pays for the renderers' GL contexts.
                "steady_frames_per_s": round((total - 1) / steady, 1) if steady > 0 else None,
            },
        }


#: The entry-point group a package registers a ``--format`` in: a name and its ``main(argv)``.
FORMATS_GROUP = "roqsim.rebuild_formats"
#: The format this module writes itself.
OWN_FORMAT = "roqsim"


def formats() -> dict:
    """Every ``--format`` installed: ``{name: entry point}``, this module's own left out."""
    from .entry_points import entry_points

    return {ep.name: ep for ep in entry_points(FORMATS_GROUP)}


def _split_format(argv: list) -> tuple[str | None, list]:
    """``--format NAME`` (or ``--format=NAME``) taken out of *argv*: the name and the rest; the
    name ``None`` where ``--format`` ends the line without one."""
    rest, name, it = [], OWN_FORMAT, iter(argv)
    for arg in it:
        if arg == "--format":
            name = next(it, None)
        elif arg.startswith("--format="):
            name = arg.split("=", 1)[1]
        else:
            rest.append(arg)
    return name, rest


def main(argv: list | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    name, rest = _split_format(argv)
    if not name:
        print("roqsim rebuild: --format needs a name", file=sys.stderr)
        return exit_status.BAD_INPUT
    if name != OWN_FORMAT:
        installed = formats()
        if name not in installed:
            have = ", ".join([OWN_FORMAT, *sorted(installed)])
            print(
                f"roqsim rebuild: no format {name!r} is installed (installed: {have}). A format is "
                f"a package's, registered under the {FORMATS_GROUP!r} entry-point group; "
                "`rosbag` is roqsim_ros_messages'.",
                file=sys.stderr,
            )
            return exit_status.BAD_INPUT
        return installed[name].load()(rest)
    return _main(rest)


def _main(argv: list) -> int:
    parser = argparse.ArgumentParser(
        prog="roqsim rebuild",
        description=__doc__.split("\n")[0],
        epilog=exit_status.epilog(
            exit_status.BAD_INPUT,
            exit_status.RECORDING,
            note="The JSON record goes to stdout; frames go to --output, if given.",
        ),
    )
    parser.add_argument(
        "target",
        nargs="?",
        help="the world, if the recording's own name cannot be resolved (normally omitted)",
    )
    parser.add_argument(
        "--state", required=True, metavar="PATH", help="a `roqsim sim --record` recording"
    )
    parser.add_argument(
        "--sensor",
        action="extend",
        nargs="+",
        metavar="PATH",
        help="a sensor (its streams) or one stream, by path; globs allowed (default: every "
        "rebuildable sensor; see --list)",
    )
    parser.add_argument(
        "--at", action="extend", nargs="+", type=float, metavar="T", help="moments (s of sim time)"
    )
    parser.add_argument("--from", dest="start", type=float, metavar="T", help="range start (s)")
    parser.add_argument("--to", dest="stop", type=float, metavar="T", help="range end (s)")
    parser.add_argument(
        "--rate",
        type=float,
        metavar="HZ",
        help="frames per second over a range: the recording's rate divided by a whole number "
        "(default: each sensor's own rate, on that grid)",
    )
    parser.add_argument(
        "--output",
        metavar="PATH",
        help="write the frames to this mcap file, as roqsim's own types (default: none kept); a "
        "ROS 2 bag of a recording is `--format rosbag`",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="print the streams and what would be rebuilt, rendering nothing",
    )
    parser.add_argument(
        "--format",
        metavar="NAME",
        help=f"what to write: {OWN_FORMAT} (default, these options) or an installed format with "
        f"options of its own, `--format NAME --help` (installed: "
        f"{', '.join(sorted(formats())) or 'none'}; {FORMATS_GROUP})",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    if args.format is not None:
        # Only a shortened spelling gets here: main() takes `--format` itself, so a format asked
        # for as `--form` would otherwise be dropped and this format written instead.
        parser.error(f"write --format in full (got the format {args.format!r} by a shortened name)")
    logging_setup.configure(verbose=args.verbose, stream=sys.stderr)
    try:
        record = run_rebuild(
            args.state,
            args.target,
            sensors=args.sensor,
            at=args.at,
            start=args.start,
            stop=args.stop,
            rate=args.rate,
            output=args.output,
            list_only=args.list,
        )
    except RecordingError as err:
        return exit_status.fail("roqsim rebuild", err)
    print(json.dumps(record))
    return exit_status.OK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
