"""Write a recording by hand, for tests that need to state the motion they are testing.

A test of the onset detector wants "falls for one second, then drives", and a test of the health
checks wants "an hour at realtime, then the clock wedges" -- neither is something a simulated world
can be tuned to produce on demand. So these write the file directly through the same writer the
recorder uses (:class:`roqsim.mcap_format.ChunkedWriter`), with whatever rows the test dictates.

Both write the current format by default, and format 5 -- ``poses`` and ``joints`` as JSON -- when
asked, for the tests that check an older file still reads.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from roqsim.mcap_format import (
    CHANNEL_CLOCK,
    CHANNEL_EVENTS,
    CHANNEL_JOINTS,
    CHANNEL_POSES,
    CHANNEL_STATE,
    CLOCK_SCHEMA,
    EVENTS_SCHEMA,
    FORMAT_VERSION,
    META_ENTITIES,
    META_RECORDING,
    POSE_FIELDS,
    POSE_WIDTH,
    POSES_SCHEMA,
    PROFILE,
    SAMPLE_CHANNELS,
    TRACK_ENCODING,
    ChunkedWriter,
    encode_joints,
    encode_poses,
    json_bytes,
    micro_units,
    ns,
    register_channels,
    track_metadata,
)

#: The format whose ``poses`` and ``joints`` are JSON: ``{"bodies": {name: [13]}}``, ``{"q": {}}``.
JSON_TRACKS = 5

#: Format 5's schemas of its two JSON track channels, as format 5 wrote them.
_JSON_TRACK_SCHEMAS = {
    CHANNEL_POSES: {"title": "roqsim.poses", "type": "object", "required": ["t", "w", "bodies"]},
    CHANNEL_JOINTS: {"title": "roqsim.joints", "type": "object", "required": ["t", "w", "q"]},
}


def register(writer, version: int, bodies=(), joints=()) -> dict[str, int]:
    """The channels of a recording of format ``version``, with ``bodies`` and ``joints`` tracked."""
    if version != JSON_TRACKS:
        return register_channels(writer, list(bodies), list(joints))
    channels = {CHANNEL_STATE: writer.register_channel(CHANNEL_STATE, "roqsim.state", 0)}
    for topic, name, schema, _encoding in SAMPLE_CHANNELS:
        schema = _JSON_TRACK_SCHEMAS.get(topic, CLOCK_SCHEMA)
        sid = writer.register_schema(name, "jsonschema", json_bytes(schema))
        channels[topic] = writer.register_channel(topic, "json", sid)
    sid = writer.register_schema("roqsim.event", "jsonschema", json_bytes(EVENTS_SCHEMA))
    channels[CHANNEL_EVENTS] = writer.register_channel(CHANNEL_EVENTS, "json", sid)
    return channels


def poses_message(version: int, t: float, w: float, rows: dict[str, list[float]]) -> bytes:
    """A ``poses`` message of format ``version``: ``rows`` maps a body to its 13 values."""
    if version == JSON_TRACKS:
        return json_bytes({"t": t, "w": w, "bodies": rows})
    table = np.array(list(rows.values()), dtype=float).reshape(len(rows), POSE_WIDTH).T
    names = list(rows)
    return encode_poses(t, w, micro_units(table, lambda i: f"{names[i[1]]} {POSE_FIELDS[i[0]]}"))


def joints_message(version: int, t: float, w: float, q: dict[str, float]) -> bytes:
    """A ``joints`` message of format ``version``."""
    if version == JSON_TRACKS:
        return json_bytes({"t": t, "w": w, "q": q})
    names = list(q)
    return encode_joints(t, w, micro_units(np.array(list(q.values()), dtype=float),
                                           lambda i: names[i]))


def write_state_recording(
    path: Path, meta: dict, samples: np.ndarray, *, finish: bool = True
) -> Path:
    """A recording holding ``samples`` (a ``record_dtype`` array) on its ``state`` channel.

    ``meta`` is completed with the format version and a run; a ``format_version`` in it chooses
    the format. The sample channels carry one message per sample too, so a reader that wants them
    finds the shape the recorder writes: a ``clock`` pair, and ``poses``/``joints`` of no body.
    """
    path = Path(path)
    meta = {"format_version": FORMAT_VERSION, "run": "#0", **meta}
    version = meta["format_version"]
    writer = ChunkedWriter(path)
    writer.start(PROFILE, library="synthetic")
    writer.add_json_metadata(META_RECORDING, meta)
    channels = register(writer, version)
    epoch0 = float(meta.get("wall_start_epoch") or 1.7e9)
    for row in samples:
        t, w = float(row["t"]), float(row["w"])
        log_time, publish_time = ns(t), ns(epoch0 + w)
        writer.add_message(channels[CHANNEL_STATE], log_time, row.tobytes(), publish_time)
        writer.add_message(
            channels[CHANNEL_POSES], log_time, poses_message(version, t, epoch0 + w, {}),
            publish_time,
        )
        writer.add_message(
            channels[CHANNEL_JOINTS], log_time, joints_message(version, t, epoch0 + w, {}),
            publish_time,
        )
        writer.add_message(
            channels[CHANNEL_CLOCK],
            log_time,
            json_bytes({"wall_ts": epoch0 + w, "sim_ts": t}),
            publish_time,
        )
    if finish:
        writer.finish()
    else:
        writer.close_chunk()
        writer.abandon()
    return path


class RowWriter:
    """Write ``clock`` and ``poses`` messages one sample at a time, closing chunks on request.

    What the health tests drive: a clock row is one message, a sample's poses are one message
    holding every body, and ``chunk()`` is the recorder's once-a-second chunk close.

    In format 6 a ``poses`` channel names its bodies once, so a sample naming another set of
    bodies than the last one starts a new ``poses`` channel with those names -- what a test that
    swaps the world's bodies mid-file gets in place of a second recorder's file.
    """

    def __init__(
        self,
        path: Path,
        *,
        roster: list[dict] | None = None,
        meta: dict | None = None,
        version: int = FORMAT_VERSION,
    ):
        self.path = Path(path)
        self.version = version
        self.writer = ChunkedWriter(self.path)
        self.writer.start(PROFILE, library="synthetic")
        self.writer.add_json_metadata(
            META_RECORDING, {"format_version": version, "run": "#0", **(meta or {})}
        )
        if roster is not None:
            self.writer.add_json_metadata(META_ENTITIES, {"entities": roster})
        self.channels = register(self.writer, version)
        self._bodies: list[str] = []
        self.uncompressed = 0

    def roster(self, entities: list[dict]) -> None:
        self.writer.add_json_metadata(META_ENTITIES, {"entities": entities})

    def clock(self, wall: float, sim: float) -> None:
        data = json_bytes({"wall_ts": wall, "sim_ts": sim})
        self.uncompressed += len(data)
        self.writer.add_message(self.channels[CHANNEL_CLOCK], ns(sim), data, ns(wall))

    def poses(
        self, sim: float, bodies: dict[str, tuple[float, float, float]], wall: float | None = None
    ) -> None:
        wall = sim if wall is None else wall
        rows = {name: [*pos, 0.0, 0.0, 0.0, 1.0, *([0.0] * 6)] for name, pos in bodies.items()}
        assert all(len(v) == POSE_WIDTH for v in rows.values())
        if self.version != JSON_TRACKS and list(rows) != self._bodies:
            self._bodies = list(rows)
            schema_id = self.writer.register_schema(
                "roqsim.poses", "jsonschema", json_bytes(POSES_SCHEMA)
            )
            self.channels[CHANNEL_POSES] = self.writer.register_channel(
                CHANNEL_POSES, TRACK_ENCODING, schema_id,
                track_metadata(self._bodies, [])[CHANNEL_POSES],
            )
        data = poses_message(self.version, sim, wall, rows)
        self.uncompressed += len(data)
        self.writer.add_message(self.channels[CHANNEL_POSES], ns(sim), data, ns(wall))

    def raw(self, topic: str, data: bytes, sim: float = 0.0) -> None:
        """A message as given -- for a test that wants an unreadable one in the file."""
        self.writer.add_message(self.channels[topic], ns(sim), data, ns(sim))

    def chunk(self) -> None:
        self.writer.close_chunk()

    def finish(self) -> Path:
        self.writer.finish()
        return self.path

    def abandon(self) -> Path:
        """Close the open chunk and leave the file without a summary: a killed run."""
        self.writer.close_chunk()
        self.writer.abandon()
        return self.path
