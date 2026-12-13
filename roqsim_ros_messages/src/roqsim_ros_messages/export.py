"""Write a ROS 2 bag of what the simulator published in a run, from its recording; no ROS needed.

    roqsim rebuild --state run.mcap --format rosbag --output run_rosbag   # every stream it gives exactly
    roqsim rebuild --state run.mcap --format rosbag --list                # what it would write, and why not
    roqsim rebuild --state run.mcap --format rosbag --output scan_bag --stream /scan /odom
    roqsim rebuild --state run.mcap --format rosbag --output bag --no-rebuild   # stored only; no GL

A recording (format 5 or 6) holds what crossed the simulator's boundary: every stored output as its
endpoint gave it, the state at every tick of a rebuilt sensor, and what the run's ROS 2 bridge made
of each endpoint (``roqsim.transports``). This writes what that bridge published, as it published
it:

* each **stored** output the bridge bound, on its topic, at the bridge's own rate, filled by the
  bridge's own converter (:mod:`roqsim_ros_messages.typemap`) with the hints the run's bridge used --
  its namespace, ``frame_prefix``, a stripped namespace, a ``topics:`` rename;
* each **rebuilt** output the bridge bound (a camera's image, depth, compressed image), its sensor
  captured at every tick it had in the run (:mod:`roqsim.rebuild`), so each frame is the one the run
  drew, at its stamp;
* the transforms the bridge derived (``/tf`` from an odometry's ``emit_tf``, ``/tf_static`` from the
  mount transforms it sent) and ``/clock`` on the bridge's grid.

Every message is stamped as the bridge stamped it: the simulated time of the step that published
it. A bag's log time is that same stamp, so it differs from a bag recorded live, whose log time is
when the recorder received the message.

**A stream that cannot be given exactly is refused**, named with the reason, and never served from a
nearby sample: an output the recording did not keep, a rebuilt one without its tick states, a
message type this package has no definition of, a bridge rate the recording's grid does not hold.
The other streams are written, and the exit status says something was refused.

**A bag is one run.** A recording written over a reset (a scenario that resets the world it has)
holds several runs, each starting at time zero. The bag is the first, up to the first reset; the
record says how many resets the recording holds (``source.resets``) and that the bag ends at the
first (``source.until_reset``).

The output is a rosbag2 directory: ``metadata.yaml`` and one mcap file (``ros2`` profile, ``cdr``,
zstd-compressed chunks), the layout ``ros2 bag record -s mcap`` leaves.

**The messages without a file.** :meth:`Export.messages` yields what :meth:`Export.write` writes,
one :class:`Message` at a time in log-time order, for a caller that reads the run's ROS 2 messages
rather than storing them -- a table of a topic, a merge with a bag recorded live::

    from roqsim_ros_messages.export import Export

    with Export("run.mcap") as export:
        plans = export.select(export.plan(rebuild=False), ["/odom", "/scan"])
        for m in export.messages(plans, start=10.0, stop=20.0):
            m.log_time, m.topic, m.type, m.data          # ns, "/odom", "nav_msgs/msg/Odometry", CDR
"""

from __future__ import annotations

import argparse
import fnmatch
import heapq
import json
import logging
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from roqsim import exit_status, logging_setup
from roqsim.mcap_format import RecordingError, ns
from roqsim.recording import open_recording

from . import fills, typemap
from . import msg as M
from . import ros_messages as rm

log = logging.getLogger(__name__)

#: The bag's mcap chunk size: large, since an offline writer loses nothing to a kill.
CHUNK_BYTES = 4 * 1024 * 1024

#: The rosbag2 metadata version this writes, ROS 2 Jazzy's.
BAG_VERSION = 9

#: Within one step, the order the bridge publishes in: /clock first, then the outputs (each
#: followed by the transform it implies), then its own derived streams.
_CLOCK, _OUTPUT, _TF, _DERIVED = 0, 1, 2, 3


class ExportError(RecordingError):
    """The export cannot be made as asked (see the message): a wrong request."""

    exit_status = exit_status.BAD_INPUT


@dataclass
class Plan:
    """One topic of the bag: where its messages come from, or why it is refused."""

    topic: str
    type: str
    source: str  # "stored", "rebuilt", "derived"
    endpoints: list[str] = field(default_factory=list)
    qos: dict | None = None
    every_steps: int = 1
    refused: str = ""
    #: Left out because the caller asked (``--no-rebuild``): not written, and not a refusal.
    left_out: str = ""
    lazy: bool = False
    messages: int = 0

    def describe(self) -> dict:
        row = {
            "topic": self.topic,
            "type": self.type,
            "source": self.source,
            "endpoints": self.endpoints,
            "every_steps": self.every_steps,
        }
        if self.lazy:
            row["lazy"] = True
        if self.left_out:
            row["left_out"] = self.left_out
        elif self.refused:
            row["refused"] = self.refused
        else:
            row["messages"] = self.messages
        return row


@dataclass(frozen=True)
class Message:
    """One message of the bag, as :meth:`Export.messages` yields it and a bag holds it."""

    #: The bag's log time in nanoseconds: the stamp the bridge gave it, the sim time of its step.
    log_time: int
    topic: str
    #: The ROS 2 type name, ``nav_msgs/msg/Odometry``.
    type: str
    #: The message in CDR, as the bridge serialised it.
    data: bytes


def _ros_type(name: str) -> str:
    return M.canonical(name)


def _bag_qos(qos: dict | None) -> dict:
    """A roqsim QoS profile as rosbag2's ``offered_qos_profiles`` entry spells it."""
    qos = qos or {}
    never = {"sec": 9223372036, "nsec": 854775807}
    return {
        "history": qos.get("history", "keep_last"),
        "depth": int(qos.get("depth", 10)),
        "reliability": qos.get("reliability", "reliable"),
        "durability": qos.get("durability", "volatile"),
        "deadline": dict(never),
        "lifespan": dict(never),
        "liveliness": "automatic",
        "liveliness_lease_duration": dict(never),
        "avoid_ros_namespace_conventions": False,
    }


class Export:
    """A recording opened for export; see the module docstring."""

    def __init__(self, state: str | Path, *, transport: str | None = None) -> None:
        # The first run alone: a bag over a reset would hold two runs' messages at the same stamps.
        self.recording = open_recording(state, until_reset=True)
        self.state = Path(state)
        rec = self.recording
        bridges = [t for t in rec.transports if t.get("backend") == "ros2"]
        if transport is not None:
            bridges = [t for t in bridges if t.get("plugin") == transport]
        if not bridges:
            raise ExportError(
                f"{state} records no ROS 2 bridge"
                + (f" called {transport!r}" if transport else "")
                + ": nothing says which topics, frames and rates the run published, so a bag of "
                "it would be the defaults rather than the run's. Record a run whose world has a "
                "ros2_bridge."
            )
        if len(bridges) > 1:
            names = ", ".join(t.get("plugin", "?") for t in bridges)
            raise ExportError(
                f"{state} records several ROS 2 bridges ({names}); name one with --transport"
            )
        self.bridge = bridges[0]
        if "error" in self.bridge:
            raise ExportError(
                f"the run's bridge could not say what it bound: {self.bridge['error']}"
            )
        self.ros2 = self.bridge.get("ros2") or {}
        self.dt = float(rec.meta["timestep"])
        self.endpoints = {row["path"]: row for row in rec.endpoints}
        self.outputs = rec.outputs()
        self.tick_sensors = {
            s.get("plugin", "").replace(".", "/") for s in rec.meta.get("tick_sensors") or []
        }

    def close(self) -> None:
        self.recording.close()

    def __enter__(self) -> Export:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- planning ---------------------------------------------------------------------------------

    def plan(self, *, rebuild: bool = True) -> list[Plan]:
        """Every topic the run's bridge published, and how this export gives it (or why not)."""
        topics: dict[str, Plan] = {}
        bindings = self.bridge.get("bindings") or {}
        for path, b in bindings.items():
            if b.get("direction") != "out" or "topic" not in b:
                continue
            if b.get("static"):
                continue  # sent once on /tf_static (below)
            row = self.endpoints.get(path, {})
            side = row.get("record")
            topic, mtype = b["topic"], _ros_type(b["type"])
            plan = topics.get(topic)
            if plan is None:
                plan = topics[topic] = Plan(
                    topic,
                    mtype,
                    side or "",
                    qos=b.get("qos"),
                    every_steps=int(b.get("every_steps", 1)),
                )
            elif plan.source == "derived":
                # The TF topic, planned for an odometry's transform, carries an endpoint's own
                # transforms too (a robot's moving links): it is written from those as well.
                plan.source, plan.qos = side or "", b.get("qos")
            plan.endpoints.append(path)
            plan.lazy = plan.lazy or bool(
                row.get("lazy") or self.outputs.get(path, {}).get("lazy") == "true"
            )
            reason = self._refusal(path, b, side, rebuild)
            if side == "rebuilt" and not rebuild and not reason:
                plan.left_out = "rebuilt streams are left out (--no-rebuild)"
            elif reason and not plan.refused:
                plan.refused = reason
            if b.get("emit_tf") and not reason:
                tf = self.ros2.get("tf_topic", "/tf")
                tfplan = topics.setdefault(tf, Plan(tf, "tf2_msgs/msg/TFMessage", "derived"))
                tfplan.endpoints.append(path)
        clock = self.ros2.get("clock") or {}
        if clock.get("every_steps"):
            topics["/clock"] = Plan(
                "/clock",
                "rosgraph_msgs/msg/Clock",
                "derived",
                every_steps=int(clock["every_steps"]),
            )
        if self.ros2.get("publish_static_tf") and (
            self.ros2.get("static_tf") or self._static_outputs()
        ):
            topic = self.ros2.get("tf_static_topic", "/tf_static")
            topics[topic] = Plan(
                topic,
                "tf2_msgs/msg/TFMessage",
                "derived",
                endpoints=[p for p, _ in self._static_outputs()],
                qos={"reliability": "reliable", "durability": "transient_local", "depth": 1},
            )
        for group in self.ros2.get("merged_joint_states") or []:
            topics[group["topic"]] = Plan(
                group["topic"],
                "sensor_msgs/msg/JointState",
                "derived",
                endpoints=list(group["members"]),
                every_steps=int(group["every_steps"]),
                refused="a merged joint_states group is not exported yet",
            )
        return list(topics.values())

    def _static_outputs(self) -> list[tuple[str, dict]]:
        return [
            (p, b)
            for p, b in (self.bridge.get("bindings") or {}).items()
            if b.get("static") and b.get("direction") == "out"
        ]

    def _refusal(self, path: str, binding: dict, side: str | None, rebuild: bool) -> str:
        mtype = binding.get("type", "")
        if not M.known(mtype):
            return f"no ROS-free definition of {M.canonical(mtype)}"
        if side == "stored":
            channel = self.outputs.get(path)
            if channel is None:
                return "the recording kept no values of it"
            recorded = int(channel.get("every_steps", "1"))
            if int(binding.get("every_steps", 1)) % recorded:
                return (
                    f"the bridge published it every {binding.get('every_steps')} steps and the "
                    f"recording kept every {recorded}: not every message the bridge sent is there"
                )
            return ""
        if side == "rebuilt":
            if not rebuild:
                return ""
            sensor = path.rsplit("/", 1)[0]
            if sensor not in self.tick_sensors:
                return (
                    "the recording holds no tick states of its sensor (recorded with "
                    "--no-record-ticks, or its plugin names no ticks), so its frames exist only at "
                    "the evenly spaced samples, not at the moments the run drew them"
                )
            return ""
        reason = self.endpoints.get(path, {}).get("reason", "")
        return (
            f"the recording does not keep it ({reason})"
            if reason
            else "the recording does not keep it"
        )

    # -- messages ---------------------------------------------------------------------------------

    def _on_grid(self, t: float, every: int) -> bool:
        step = round(t / self.dt)
        return step >= 1 and (step - 1) % every == 0

    def _stored(self, plan: Plan, channel: int, tf_channel: int | None) -> Iterator[tuple]:
        """The bridge's messages of a stored topic, and the transforms they imply."""
        streams = []
        for path in plan.endpoints:
            b = self.bridge["bindings"][path]
            if b.get("topic") != plan.topic:
                continue  # an odometry whose transform this topic carries: written from its own
            values = self.recording.output(path)
            streams.append(self._fill_each(path, b, values, plan, channel, tf_channel))
        yield from heapq.merge(*streams, key=lambda m: (m[0], m[1]))

    def _fill_each(self, path, b, values, plan, channel, tf_channel):
        mtype = _ros_type(b["type"])
        hints = dict(b.get("hints") or {})
        every = int(b.get("every_steps", 1))
        wire = None
        for t, payload in values:
            if not self._on_grid(t, every):
                continue
            if wire is None:
                wire = self._wire(payload, b["type"], path)
            stamp = fills.to_time(t)
            message = M.new(mtype)
            wire.fill(message, payload, stamp, hints)
            yield (ns(t), _OUTPUT, channel, M.serialize(message, mtype))
            if b.get("emit_tf") and tf_channel is not None:
                tf = fills.make_tf(
                    payload,
                    stamp,
                    fills.frame(hints, "frame_id", "odom"),
                    fills.frame(hints, "child_frame_id", "base_link"),
                )
                yield (
                    ns(t),
                    _TF,
                    tf_channel,
                    M.serialize(M.new("tf2_msgs.msg.TFMessage", transforms=[tf])),
                )

    def _wire(self, payload, type_name: str, path: str):
        rostype = typemap.lookup(type(payload))
        wire = rostype.wire(type_name.replace("/", ".")) if rostype is not None else None
        if wire is None:
            raise ExportError(f"{path}: no converter from {type(payload).__name__} to {type_name}")
        return wire

    def _clock(self, plan: Plan, channel: int, start: float, stop: float) -> Iterator[tuple]:
        """One /clock per published step, the time summed step by step as mj_step sums it."""
        t, step = 0.0, 0
        while True:
            t += self.dt
            step += 1
            if t > stop + 0.5 * self.dt:
                return
            if t < start - 0.5 * self.dt or (step - 1) % plan.every_steps:
                continue
            message = M.new("rosgraph_msgs.msg.Clock", clock=fills.to_time(t))
            yield (ns(t), _CLOCK, channel, M.serialize(message))

    def _static(self, plan: Plan, channel: int, start: float) -> Iterator[tuple]:
        """The latched mount transforms, once, as the static broadcaster last sent them."""
        zero = fills.to_time(0.0)
        transforms = [
            fills.make_static_tf(zero, s["parent"], s["child"], s["translation"], s["rotation"])
            for s in self.ros2.get("static_tf") or []
        ]
        for path, b in self._static_outputs():
            values = self.recording.output(path) if path in self.outputs else []
            if not values:
                continue
            hints = b.get("hints") or {}
            prefix = hints.get("frame_prefix", "")
            for tf in typemap.transforms_of(values[0][1]):
                transforms.append(
                    fills.make_static_tf(
                        zero,
                        rm.namespaced(prefix, tf.parent or hints.get("frame_id", "map")),
                        rm.namespaced(prefix, tf.child),
                        tf.translation,
                        tf.rotation,
                    )
                )
        if transforms:
            yield (
                ns(start),
                _CLOCK,
                channel,
                M.serialize(M.new("tf2_msgs.msg.TFMessage", transforms=transforms)),
            )

    def _rebuilt(self, plans: list[Plan], channels: dict[str, int], start, stop) -> Iterator[tuple]:
        """Every rebuilt topic's frames, its sensors captured at each tick they had in the run."""
        from roqsim.rebuild import open_streams

        by_path = {}
        for plan in plans:
            for path in plan.endpoints:
                by_path[path] = plan
        if not by_path:
            return
        with open_streams(self.state) as streams:
            chosen = streams.select(sorted(by_path))
            for frame in streams.frames(chosen, start=start, stop=stop):
                if frame.stream.path not in by_path:
                    continue
                plan = by_path[frame.stream.path]
                b = self.bridge["bindings"][frame.stream.path]
                if not self._on_grid(frame.sim_time, int(b.get("every_steps", 1))):
                    continue
                mtype = _ros_type(b["type"])
                message = M.new(mtype)
                wire = self._wire(frame.payload, b["type"], frame.stream.path)
                wire.fill(
                    message,
                    frame.payload,
                    fills.to_time(frame.sim_time),
                    dict(b.get("hints") or {}),
                )
                yield (
                    ns(frame.sim_time),
                    _OUTPUT,
                    channels[plan.topic],
                    M.serialize(message, mtype),
                )

    # -- the bag's messages -----------------------------------------------------------------------

    def span(self, start: float | None = None, stop: float | None = None) -> tuple[float, float]:
        """The sim times a bag of this recording covers: its samples, outputs and steps, within
        *start* and *stop* where given."""
        rec = self.recording
        first = float(min(rec.times)) if len(rec.times) else 0.0
        last = float(max(rec.times)) if len(rec.times) else 0.0
        for path in self.outputs:
            times = rec.message_times("outputs/" + path)
            if times:
                first, last = min(first, times[0][0] / 1e9), max(last, times[-1][0] / 1e9)
        stepped = rec.meta.get("stepped")
        if stepped:
            first, last = min(first, float(stepped[0])), max(last, float(stepped[1]))
        lo = first if start is None else max(first, start)
        hi = last if stop is None else min(last, stop)
        return lo, hi

    def messages(
        self,
        plans: list[Plan],
        *,
        start: float | None = None,
        stop: float | None = None,
        seconds: dict[str, float] | None = None,
    ) -> Iterator[Message]:
        """The messages of *plans* (:meth:`plan`, :meth:`select`) in log-time order, as in a bag.

        What :meth:`write` writes, without a file: a caller that wants the run's ROS 2 messages --
        a table, a merge with another bag -- reads them here, each the bridge's own message in CDR
        at its stamp. A refused or left-out plan gives nothing. At one log time a stored topic's
        message comes before the transform derived from it, and both before ``/clock``'s.

        *seconds*, where given, gains the time each source spent producing its messages.
        """
        lo, hi = self.span(start, stop)
        live = [p for p in plans if not p.refused and not p.left_out]
        topics = {p.topic for p in live}
        tf_topic = self.ros2.get("tf_topic", "/tf")
        tf_channel = tf_topic if tf_topic in topics else None
        seconds = {} if seconds is None else seconds
        sources = []
        for plan in live:
            if plan.source == "stored":
                source = self._stored(plan, plan.topic, tf_channel)
            elif plan.topic == "/clock":
                source = self._clock(plan, plan.topic, lo, hi)
            elif plan.type == "tf2_msgs/msg/TFMessage" and plan.topic != tf_topic:
                source = self._static(plan, plan.topic, lo)
            else:
                continue
            sources.append(_timed(source, plan.topic, seconds))
        rebuilt = [p for p in live if p.source == "rebuilt"]
        if rebuilt:
            label = "rebuilt: " + ", ".join(p.topic for p in rebuilt)
            channels = {p.topic: p.topic for p in rebuilt}
            sources.append(_timed(self._rebuilt(rebuilt, channels, lo, hi), label, seconds))
        types = {p.topic: p.type for p in live}
        for t, _order, topic, data in heapq.merge(*sources, key=lambda m: (m[0], m[1])):
            if t < ns(lo) - 1 or t > ns(hi) + 1:
                continue
            yield Message(t, topic, types[topic], data)

    # -- writing ----------------------------------------------------------------------------------

    def write(
        self,
        out: str | Path,
        *,
        patterns: list[str] | None = None,
        start: float | None = None,
        stop: float | None = None,
        rebuild: bool = True,
    ) -> dict:
        """Write the bag to the directory *out*; returns the JSON record ``--format rosbag`` prints."""
        from mcap.writer import CompressionType, Writer

        plans = self.select(self.plan(rebuild=rebuild), patterns)
        rec = self.recording
        lo, hi = self.span(start, stop)
        out = Path(out)
        if out.exists() and any(out.iterdir()):
            raise ExportError(
                f"{out} exists and is not empty; a bag is written into a new directory"
            )
        out.mkdir(parents=True, exist_ok=True)
        mcap_path = out / f"{out.name}_0.mcap"
        live = [p for p in plans if not p.refused and not p.left_out]
        t0 = time.perf_counter()
        counts: dict[str, int] = {}
        bounds: list[int] = []
        seconds: dict[str, float] = {}
        with open(mcap_path, "wb") as fh:
            writer = Writer(fh, chunk_size=CHUNK_BYTES, compression=CompressionType.ZSTD)
            writer.start(profile="ros2", library="roqsim_ros_messages")
            schemas: dict[str, int] = {}
            channels: dict[str, int] = {}
            for plan in live:
                if plan.type not in schemas:
                    schemas[plan.type] = writer.register_schema(
                        plan.type, "ros2msg", M.schema(plan.type).encode()
                    )
                channels[plan.topic] = writer.register_channel(
                    plan.topic,
                    "cdr",
                    schemas[plan.type],
                    metadata={
                        "offered_qos_profiles": yaml.safe_dump(
                            [_bag_qos(plan.qos)], sort_keys=False
                        )
                    },
                )
            for m in self.messages(plans, start=lo, stop=hi, seconds=seconds):
                writer.add_message(channels[m.topic], m.log_time, m.data, m.log_time)
                counts[m.topic] = counts.get(m.topic, 0) + 1
                if not bounds:
                    bounds = [m.log_time, m.log_time]
                bounds[1] = max(bounds[1], m.log_time)
            writer.finish()
        rebuilt = [p for p in live if p.source == "rebuilt"]
        for plan in live:
            plan.messages = counts.get(plan.topic, 0)
        self._write_metadata(out, mcap_path, live, bounds)
        refused = [p for p in plans if p.refused]
        from roqsim.rebuild import gl_comparison
        from roqsim.rendering import bound_gl_record

        return {
            "source": {
                "path": str(self.state),
                "format_version": rec.meta.get("format_version"),
                "run": rec.meta.get("run"),
                "seed": rec.meta.get("seed"),
                "span": [lo, hi],
                "resets": rec.resets,
                "until_reset": bool(rec.resets),
            },
            "transport": {
                "backend": "ros2",
                "plugin": self.bridge.get("plugin"),
                "config": self.bridge.get("config"),
            },
            "output": str(out.resolve()),
            "topics": [p.describe() for p in plans],
            "refused": [
                {"topic": p.topic, "endpoints": p.endpoints, "why": p.refused} for p in refused
            ],
            # What the rebuilt streams were drawn on, against what the run drew on: their frames are
            # the run's only on the same kind of device (roqsim.rebuild.gl_comparison).
            "gl": gl_comparison(rec.meta.get("gl"), bound_gl_record() if rebuilt else []),
            "timing": {
                "total_s": round(time.perf_counter() - t0, 3),
                # Producing each source's messages (decoding, filling, serialising; for the rebuilt
                # streams, restoring the world and rendering too), not writing them.
                "sources_s": {k: round(v, 3) for k, v in sorted(seconds.items())},
            },
        }

    def select(self, plans: list[Plan], patterns: list[str] | None) -> list[Plan]:
        if not patterns:
            return plans
        chosen = []
        for pattern in patterns:
            hits = [
                p
                for p in plans
                if fnmatch.fnmatchcase(p.topic, pattern)
                or any(fnmatch.fnmatchcase(e, pattern) for e in p.endpoints)
            ]
            if not hits:
                have = ", ".join(sorted(p.topic for p in plans))
                raise ExportError(
                    f"--stream {pattern!r} names no topic or endpoint of this run; it has {have}"
                )
            chosen += [h for h in hits if h not in chosen]
        return chosen

    def _write_metadata(
        self, out: Path, mcap_path: Path, plans: list[Plan], bounds: list[int]
    ) -> None:
        start, end = (bounds or [0, 0])[0], (bounds or [0, 0])[1]
        total = sum(p.messages for p in plans)
        doc = {
            "rosbag2_bagfile_information": {
                "version": BAG_VERSION,
                "storage_identifier": "mcap",
                "duration": {"nanoseconds": end - start},
                "starting_time": {"nanoseconds_since_epoch": start},
                "message_count": total,
                "topics_with_message_count": [
                    {
                        "topic_metadata": {
                            "name": p.topic,
                            "type": p.type,
                            "serialization_format": "cdr",
                            "offered_qos_profiles": [_bag_qos(p.qos)],
                            "type_description_hash": "",
                        },
                        "message_count": p.messages,
                    }
                    for p in plans
                ],
                "compression_format": "",
                "compression_mode": "",
                "relative_file_paths": [mcap_path.name],
                "files": [
                    {
                        "path": mcap_path.name,
                        "starting_time": {"nanoseconds_since_epoch": start},
                        "duration": {"nanoseconds": end - start},
                        "message_count": total,
                    }
                ],
                "custom_data": {"roqsim.source": str(self.state)},
                "ros_distro": "jazzy",
            }
        }
        (out / "metadata.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))


def _timed(source: Iterator[tuple], label: str, seconds: dict[str, float]) -> Iterator[tuple]:
    """*source*, adding the time spent producing each of its items to ``seconds[label]``."""
    seconds.setdefault(label, 0.0)
    it = iter(source)
    while True:
        t0 = time.perf_counter()
        try:
            item = next(it)
        except StopIteration:
            seconds[label] += time.perf_counter() - t0
            return
        seconds[label] += time.perf_counter() - t0
        yield item


def run_export(
    state,
    output=None,
    *,
    patterns: list[str] | None = None,
    start: float | None = None,
    stop: float | None = None,
    rebuild: bool = True,
    transport: str | None = None,
    list_only: bool = False,
) -> dict:
    """What ``roqsim rebuild --format rosbag`` does; returns the JSON record it prints."""
    with Export(state, transport=transport) as export:
        if list_only:
            plans = export.select(export.plan(rebuild=rebuild), patterns)
            return {
                "source": str(state),
                "resets": export.recording.resets,
                "transport": export.bridge.get("plugin"),
                "topics": [
                    {k: v for k, v in p.describe().items() if k != "messages"} for p in plans
                ],
            }
        if output is None:
            raise ExportError("--output names the bag directory to write (or ask for --list)")
        return export.write(output, patterns=patterns, start=start, stop=stop, rebuild=rebuild)


#: How the command is typed: a format of ``roqsim rebuild`` (``roqsim.rebuild_formats``).
PROG = "roqsim rebuild --format rosbag"


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description=__doc__.split("\n")[0],
        epilog=exit_status.epilog(
            exit_status.BAD_INPUT,
            exit_status.RECORDING,
            note="The JSON record goes to stdout. A refused stream is named in it and makes the "
            "exit status 4; the bag holds every other one.",
        ),
    )
    parser.add_argument("--state", required=True, metavar="PATH", help="a format 5 or 6 recording")
    parser.add_argument("--output", metavar="DIR", help="the rosbag2 directory to write (new)")
    parser.add_argument(
        "--stream",
        action="extend",
        nargs="+",
        metavar="PATTERN",
        help="topics or endpoint paths to write, globs allowed (default: every one it can give)",
    )
    parser.add_argument("--from", dest="start", type=float, metavar="T", help="range start (s)")
    parser.add_argument("--to", dest="stop", type=float, metavar="T", help="range end (s)")
    parser.add_argument(
        "--no-rebuild",
        action="store_true",
        help="leave out the streams that are rebuilt (cameras); needs no GL and no world",
    )
    parser.add_argument(
        "--transport", metavar="ADDRESS", help="which recorded ROS 2 bridge, when there are several"
    )
    parser.add_argument(
        "--list", action="store_true", help="print what would be written and what is refused"
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging_setup.configure(verbose=args.verbose, stream=sys.stderr)
    try:
        record = run_export(
            args.state,
            args.output,
            patterns=args.stream,
            start=args.start,
            stop=args.stop,
            rebuild=not args.no_rebuild,
            transport=args.transport,
            list_only=args.list,
        )
    except RecordingError as err:
        return exit_status.fail(PROG, err)
    print(json.dumps(record))
    if record.get("refused") or any("refused" in t for t in record.get("topics", [])):
        for row in record.get("refused") or [t for t in record["topics"] if "refused" in t]:
            why = row.get("why") or row.get("refused")
            print(f"{PROG}: {row['topic']} refused: {why}", file=sys.stderr)
        return exit_status.RECORDING if not args.list else 0
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
