"""The recording's on-disk shape: what the writer emits, and the framing loop that reads it back.

A run is recorded as **one mcap file** (https://mcap.dev) and nothing else. This module holds the
part of that which is pure format -- the channel and metadata names, the JSON schemas, the chunking
writer and the record framing -- and deliberately imports no MuJoCo, so that ``roqsim health`` can
follow a growing recording without importing the simulator it is checking.

**Why the reader is our own loop and not the library's.** The ``mcap`` package's reader wants the
summary section a finished file ends with, and refuses a file without one. A run killed with SIGKILL
has no summary: it has a header, every chunk closed before the kill, and possibly the front of one
more. That file is exactly the one somebody needs to read, so :func:`iter_records` walks the records
itself -- magic, then ``opcode, u64 length, body`` until the bytes run out -- and treats a partial
record at the tail as the end rather than as an error.

**Why chunks are closed by wall time as well as by size.** The library's writer closes a chunk when
it is full, which on a slow world can be minutes of samples held in memory and lost with the process.
:class:`ChunkedWriter` adds :meth:`ChunkedWriter.close_chunk`, and the recorder calls it at least once
per wall second, so a kill costs at most the open chunk.

The layout of every record here is the mcap specification's, spelled out in :mod:`struct` calls
rather than delegated to the library's record classes, so that a file written by any conforming
writer reads the same way and a change to the library's internals cannot change what this reads.
"""

from __future__ import annotations

import json
import os
import struct
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import zstandard
from mcap.opcode import Opcode
from mcap.writer import CompressionType, IndexType, Writer

from . import payload
from .exit_status import BAD_INPUT, RECORDING

#: The eight bytes an mcap file starts and ends with.
MAGIC = b"\x89MCAP0\r\n"

#: The profile the header names. A reader refuses any other: the channels below are this profile's.
PROFILE = "roqsim"

#: The recording's own format version, carried in the ``roqsim.recording`` metadata. Format 6
#: writes ``poses`` and ``joints`` as CBOR (:data:`TRACK_ENCODING`); format 5 wrote them as JSON
#: and is still read (:data:`READS`).
FORMAT_VERSION = 6

#: Every format version with a reader. Any other is refused by name.
READS = (5, 6)

#: The suffix a recording carries. What ``is_recording`` tests and what a bare ``--record out``
#: is completed with.
RECORDING_SUFFIX = ".mcap"

#: Channel topics. ``state`` is the MuJoCo state vector, the primary artifact; ``poses``, ``joints``
#: and ``clock`` are decoded observables a reader without the model can use, and ``events`` what
#: plugins reported.
CHANNEL_STATE = "state"
CHANNEL_POSES = "poses"
CHANNEL_JOINTS = "joints"
CHANNEL_CLOCK = "clock"
#: The extra state samples: at every tick of a rebuilt sensor, the state the step received (after
#: every ``pre_step``, before ``mj_step``), in float64. The ``state`` channel stays evenly spaced.
CHANNEL_STATE_TICKS = "state_ticks"
#: Channel prefixes of the stored outputs and the applied inputs, one channel per endpoint path
#: (:mod:`roqsim.endpoint_record`).
OUTPUTS = "outputs/"
INPUTS = "inputs/"
#: Its message encoding: little-endian ``f64 t, f64 w, f64[state_size]``.
STATE64_ENCODING = "roqsim.state64"
#: What plugins reported as it happened (:mod:`roqsim.events`), one message per event, its log time
#: the event's simulated time.
CHANNEL_EVENTS = "events"

#: Message encoding of the ``state`` channel: little-endian ``f64 t, f64 w, f32[state_size]`` and,
#: when the recording carries a camera track, ``f32[9]``. The sizes are in the recording metadata.
STATE_ENCODING = "roqsim.state"

#: Metadata record names. ``roqsim.recording`` is the provenance (written at the start and again at
#: close); ``roqsim.entities`` is the entity roster (at the start and whenever it changes). A reader
#: takes the **last** record of a name.
META_RECORDING = "roqsim.recording"
META_ENTITIES = "roqsim.entities"
#: Every endpoint of the world and how the recording keeps it (:mod:`roqsim.endpoint_record`).
META_ENDPOINTS = "roqsim.endpoints"
#: What each bound transport made of the endpoints: its settings and each endpoint's binding
#: (:meth:`roqsim.bridge.BridgeBase.record`).
META_TRANSPORTS = "roqsim.transports"

#: The one key of every metadata record: its value is a JSON document.
META_KEY = "json"

#: A chunk closes when it holds this much, whatever the clock says.
CHUNK_BYTES = 256 * 1024

#: ... and at least this often in wall seconds, so a kill loses at most this much of a run.
CHUNK_SECONDS = 1.0

#: The fields of one body in the ``poses`` channel, in order: world position, quaternion
#: ``(x, y, z, w)``, and the world-frame twist at the body origin (linear, angular).
POSE_FIELDS = ("x", "y", "z", "qx", "qy", "qz", "qw", "vx", "vy", "vz", "wx", "wy", "wz")

#: The width of one body's row in the ``poses`` channel.
POSE_WIDTH = len(POSE_FIELDS)

#: The message encoding of the ``poses`` and ``joints`` channels: CBOR (RFC 8949), mcap's
#: well-known name for it.
TRACK_ENCODING = payload.MESSAGE_ENCODING

#: The decimals a pose, twist or joint value is held to: micrometres and microradians, below
#: anything a trial is judged on. A stored integer ``k`` is the value ``k / 10**TRACK_DECIMALS``.
TRACK_DECIMALS = 6

#: A value whose micro-units reach this does not fit the int64 a track holds it in.
_INT64_LIMIT = float(2**63 - 1024)

_NUMBER = {"type": "number"}
_INT64_ARRAY = {"type": "array", "x-cbor": "RFC 8746 typed array", "x-dtype": "int64"}

#: Schema of a ``poses`` message: every recorded body at one sample.
POSES_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "roqsim.poses",
    "type": "object",
    "properties": {
        "t": {**_NUMBER, "description": "simulated seconds"},
        "w": {**_NUMBER, "description": "wall clock, seconds since the Unix epoch"},
        "pose": {
            **_INT64_ARRAY,
            "x-shape": ["fields", "bodies"],
            "description": "row-major, one row per field of the channel's 'fields' and one "
            "column per body of its 'bodies'; an integer k is the value k / 10**decimals "
            "('decimals' in the channel metadata); world frame, the twist from the solver, not "
            "from differencing",
        },
    },
    "required": ["t", "w", "pose"],
    "x-encoding": "CBOR; arrays are RFC 8746 typed arrays",
}

#: Schema of a ``joints`` message: every recorded hinge and slide joint at one sample.
JOINTS_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "roqsim.joints",
    "type": "object",
    "properties": {
        "t": {**_NUMBER, "description": "simulated seconds"},
        "w": {**_NUMBER, "description": "wall clock, seconds since the Unix epoch"},
        "q": {
            **_INT64_ARRAY,
            "x-shape": ["joints"],
            "description": "one position per joint of the channel's 'joints', radians for a hinge "
            "and metres for a slide; an integer k is the value k / 10**decimals",
        },
    },
    "required": ["t", "w", "q"],
    "x-encoding": "CBOR; arrays are RFC 8746 typed arrays",
}

#: JSON schema of a ``clock`` message: the pair a reader outside the process relates its own stamps to.
CLOCK_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "roqsim.clock",
    "type": "object",
    "properties": {
        "wall_ts": {**_NUMBER, "description": "wall clock, seconds since the Unix epoch"},
        "sim_ts": {**_NUMBER, "description": "simulated seconds"},
    },
    "required": ["wall_ts", "sim_ts"],
}

#: JSON schema of an ``events`` message: one event a plugin emitted (:mod:`roqsim.events`).
EVENTS_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "roqsim.event",
    "type": "object",
    "properties": {
        "t": {**_NUMBER, "description": "simulated seconds"},
        "run": {"type": "string", "description": "the run it belongs to, by name (roqsim.runs)"},
        "source": {"type": "string", "description": "who emitted it, usually a plugin's address"},
        "event": {"type": "string", "description": "what happened"},
    },
    "required": ["t", "run", "source", "event"],
    "additionalProperties": True,
}

#: Topic -> (schema name, schema document, message encoding) for the channels with one message per
#: sample beside ``state``, in registration order.
SAMPLE_CHANNELS = (
    (CHANNEL_POSES, "roqsim.poses", POSES_SCHEMA, TRACK_ENCODING),
    (CHANNEL_JOINTS, "roqsim.joints", JOINTS_SCHEMA, TRACK_ENCODING),
    (CHANNEL_CLOCK, "roqsim.clock", CLOCK_SCHEMA, "json"),
)

_RECORD_HEADER = struct.Struct("<BQ")
_CHUNK_HEAD = struct.Struct("<QQQI")
_MESSAGE_HEAD = struct.Struct("<HIQQ")


class RecordingError(RuntimeError):
    """A recording cannot be written or read (see the message)."""

    exit_status = RECORDING


class RecordingNotFoundError(RecordingError):
    """The recording named does not exist: a wrong input, not an unreadable recording."""

    exit_status = BAD_INPUT


class RecordingTargetError(RecordingError):
    """A recording target that is not an ``.mcap`` file path: a wrong input."""

    exit_status = BAD_INPUT


def recording_path(path: str | Path) -> Path:
    """``path`` as a recording target: a file path ending in :data:`RECORDING_SUFFIX`.

    Anything else raises :class:`RecordingTargetError` rather than being renamed, so the name a run
    is given is the name :meth:`roqsim.capture.StateRecorder.close` returns, a replay is handed and
    ``roqsim health`` finds.
    """
    given = os.fspath(path)
    if Path(given).suffix.lower() != RECORDING_SUFFIX or given.endswith(("/", os.sep)):
        raise RecordingTargetError(f"a recording is an {RECORDING_SUFFIX} file; got {given!r}")
    return Path(given)


def ns(seconds: float) -> int:
    """Seconds as the integer nanoseconds an mcap timestamp holds."""
    return int(round(seconds * 1e9))


def json_bytes(document) -> bytes:
    """A compact JSON encoding: no whitespace, since every sample carries one of these per channel."""
    return json.dumps(document, separators=(",", ":")).encode("utf-8")


# ==================================================================================================
# Writing
# ==================================================================================================


class ChunkedWriter(Writer):
    """The library's writer with one addition: a chunk can be closed on demand.

    The base class closes a chunk only when it exceeds ``chunk_size``; everything since the last one
    sits in memory until then, and dies with the process. :meth:`close_chunk` finalises the open
    chunk and flushes the file, which is what lets a recorder promise that a kill loses at most a
    second of a run. It reaches the base class's chunk finalisation by its mangled name, because the
    library exposes no hook: the constructor checks that the name still exists, so a library release
    that renames it fails here, loudly, rather than silently turning the guarantee off.
    """

    _FINALIZE = "_Writer__finalize_chunk"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._stream = open(self.path, "wb")  # noqa: SIM115 - closed by finish()/abandon()
        try:
            super().__init__(
                self._stream,
                chunk_size=CHUNK_BYTES,
                compression=CompressionType.ZSTD,
                # No per-chunk message index: nothing here seeks by time within a chunk, and with
                # chunks closed every second the indexes would rival the messages in size.
                index_types=IndexType.CHUNK | IndexType.METADATA | IndexType.ATTACHMENT,
            )
        except Exception:
            self._stream.close()
            raise
        if not callable(getattr(self, self._FINALIZE, None)):
            self._stream.close()
            raise RecordingError(
                f"the installed mcap writer has no {self._FINALIZE!r}: chunks could not be closed "
                "by time, so a killed run would lose everything since its last full chunk. "
                "Pin mcap to a release that has it."
            )

    def close_chunk(self) -> None:
        """Finalise the open chunk (if it holds any message) and flush the file to the OS."""
        getattr(self, self._FINALIZE)()
        self._stream.flush()

    def flush(self) -> None:
        """Flush what is written so far -- the header and metadata before any chunk has closed."""
        self._stream.flush()

    def finish(self) -> None:
        """Write the summary section and close the file. The file is complete after this."""
        try:
            super().finish()
        finally:
            self._stream.close()

    def abandon(self) -> None:
        """Close the file without a summary -- what a writer that cannot finish leaves behind."""
        self._stream.close()

    def add_json_metadata(self, name: str, document) -> None:
        """A metadata record whose one value is ``document`` as JSON (see :data:`META_KEY`)."""
        self.add_metadata(name, {META_KEY: json.dumps(document)})


def track_metadata(bodies: list[str], joints: list[str]) -> dict[str, dict[str, str]]:
    """The channel metadata of ``poses`` and ``joints``: the names their arrays' columns are."""
    return {
        CHANNEL_POSES: {
            "bodies": json.dumps(list(bodies)),
            "fields": json.dumps(list(POSE_FIELDS)),
            "decimals": str(TRACK_DECIMALS),
        },
        CHANNEL_JOINTS: {"joints": json.dumps(list(joints)), "decimals": str(TRACK_DECIMALS)},
    }


def register_channels(
    writer: Writer,
    bodies: list[str],
    joints: list[str],
    like: dict[str, tuple[str, str, str, bytes, dict]] | None = None,
) -> dict[str, int]:
    """Register the channels on ``writer``, in a fixed order, and return topic -> channel id.

    ``bodies`` and ``joints`` are the recorded tracks, in the order the ``poses`` and ``joints``
    arrays hold them; they go into those channels' metadata (:func:`track_metadata`). A topic in
    ``like`` -- ``(message encoding, schema name, schema encoding, schema data, metadata)``, a
    copy's source channel -- is registered as that instead, once like every other topic.
    """
    like = like or {}
    channels = {CHANNEL_STATE: writer.register_channel(CHANNEL_STATE, STATE_ENCODING, 0)}
    metadata = track_metadata(bodies, joints)
    for topic, schema_name, schema, encoding in (
        *SAMPLE_CHANNELS,
        (CHANNEL_EVENTS, "roqsim.event", EVENTS_SCHEMA, "json"),
    ):
        if topic in like:
            encoding, schema_name, schema_encoding, schema_data, channel_metadata = like[topic]
        else:
            schema_encoding, schema_data = "jsonschema", json_bytes(schema)
            channel_metadata = metadata.get(topic, {})
        schema_id = writer.register_schema(schema_name, schema_encoding, schema_data)
        channels[topic] = writer.register_channel(topic, encoding, schema_id, channel_metadata)
    return channels


def micro_units(values: np.ndarray, label) -> np.ndarray:
    """``values`` as int64 in units of ``10**-TRACK_DECIMALS``, the digits of ``round(x, 6)``.

    ``rint(x * 10**6)`` is that integer except where ``x * 10**6`` lies within rounding error of a
    half, where the product can land on the other side; those values alone are recomputed with
    ``round``, so every integer equals Python's own rounding for values up to about ``4e9`` in
    magnitude (above it the product is inexact by more than the guard sees). ``label(index)`` names the value at
    ``index`` for the error a value raises that no integer can hold: one not finite, or beyond the
    int64.
    """
    values = np.asarray(values, dtype=np.float64)
    scaled = values * 10.0**TRACK_DECIMALS
    bad = ~np.isfinite(scaled) | (np.abs(scaled) >= _INT64_LIMIT)
    if bad.any():
        index = tuple(int(i) for i in np.argwhere(bad)[0])
        index = index[0] if len(index) == 1 else index
        raise RecordingError(
            f"{label(index)} is {float(values[index])!r}, which a track cannot hold: its values "
            f"are finite and within +/-{_INT64_LIMIT / 10.0**TRACK_DECIMALS:.3g} (int64 in "
            f"units of 1e-{TRACK_DECIMALS})"
        )
    out = np.rint(scaled)
    near_half = np.abs(np.abs(scaled - np.trunc(scaled)) - 0.5) < 1e-6
    if near_half.any():
        for index in zip(*np.nonzero(near_half), strict=True):
            out[index] = round(round(float(values[index]), TRACK_DECIMALS) * 10**TRACK_DECIMALS)
    return out.astype(np.int64)


def encode_poses(t: float, w: float, micro: np.ndarray) -> bytes:
    """A ``poses`` message: ``micro`` is the ``(len(POSE_FIELDS), n_bodies)`` int64 array."""
    return payload.encode({"t": float(t), "w": float(w), "pose": micro})


def encode_joints(t: float, w: float, micro: np.ndarray) -> bytes:
    """A ``joints`` message: ``micro`` is the int64 array of one value per joint."""
    return payload.encode({"t": float(t), "w": float(w), "q": micro})


# ==================================================================================================
# Reading
# ==================================================================================================


@dataclass(frozen=True)
class Channel:
    id: int
    schema_id: int
    topic: str
    message_encoding: str
    metadata: dict = field(default_factory=dict, compare=False, hash=False)


@dataclass(frozen=True)
class Schema:
    id: int
    name: str
    encoding: str
    data: bytes


@dataclass(frozen=True)
class Message:
    channel_id: int
    log_time: int
    publish_time: int
    data: bytes


@dataclass(frozen=True)
class ChunkInfo:
    """A chunk's header: enough to decide whether to decompress it."""

    message_start_time: int
    message_end_time: int
    uncompressed_size: int
    compression: str


def frame(buf, pos: int = 0, stop: int | None = None) -> tuple[list[tuple[int, memoryview]], int]:
    """Every complete ``(opcode, body)`` record in ``buf[pos:stop]``, and where the last one ended.

    The one framing rule of the format: a record is one opcode byte, a little-endian ``u64`` body
    length, then the body. A record cut short by the end of the buffer is not returned, and the
    offset handed back stops *before* it -- so a reader following a growing file resumes there.
    """
    view = memoryview(buf)
    end = len(view) if stop is None else stop
    out: list[tuple[int, memoryview]] = []
    while pos + _RECORD_HEADER.size <= end:
        opcode, length = _RECORD_HEADER.unpack_from(view, pos)
        body_start = pos + _RECORD_HEADER.size
        if body_start + length > end:
            break
        out.append((opcode, view[body_start : body_start + length]))
        pos = body_start + length
    return out, pos


def _string(view: memoryview, pos: int) -> tuple[str, int]:
    (n,) = struct.unpack_from("<I", view, pos)
    return bytes(view[pos + 4 : pos + 4 + n]).decode("utf-8"), pos + 4 + n


def _string_map(view: memoryview, pos: int) -> tuple[dict[str, str], int]:
    (n,) = struct.unpack_from("<I", view, pos)
    pos += 4
    end = pos + n
    out: dict[str, str] = {}
    while pos < end:
        key, pos = _string(view, pos)
        value, pos = _string(view, pos)
        out[key] = value
    return out, end


def parse_header(body: memoryview) -> tuple[str, str]:
    profile, pos = _string(body, 0)
    library, _ = _string(body, pos)
    return profile, library


def parse_schema(body: memoryview) -> Schema:
    (sid,) = struct.unpack_from("<H", body, 0)
    name, pos = _string(body, 2)
    encoding, pos = _string(body, pos)
    (n,) = struct.unpack_from("<I", body, pos)
    return Schema(sid, name, encoding, bytes(body[pos + 4 : pos + 4 + n]))


def parse_channel(body: memoryview) -> Channel:
    cid, schema_id = struct.unpack_from("<HH", body, 0)
    topic, pos = _string(body, 4)
    encoding, pos = _string(body, pos)
    metadata = _string_map(body, pos)[0] if pos + 4 <= len(body) else {}
    return Channel(cid, schema_id, topic, encoding, metadata)


def parse_message(body: memoryview) -> Message:
    channel_id, _sequence, log_time, publish_time = _MESSAGE_HEAD.unpack_from(body, 0)
    return Message(channel_id, log_time, publish_time, bytes(body[_MESSAGE_HEAD.size :]))


def parse_metadata(body: memoryview) -> tuple[str, dict[str, str]]:
    name, pos = _string(body, 0)
    values, _ = _string_map(body, pos)
    return name, values


def _names(channel: Channel, key: str) -> list[str]:
    if key not in channel.metadata:
        raise RecordingError(f"the {channel.topic!r} channel's metadata has no {key!r}")
    try:
        names = json.loads(channel.metadata[key])
    except ValueError as err:
        raise RecordingError(
            f"the {channel.topic!r} channel's {key!r} is not JSON ({err})"
        ) from err
    if not isinstance(names, list):
        raise RecordingError(f"the {channel.topic!r} channel's {key!r} is not a list")
    return [str(n) for n in names]


def _scale(channel: Channel) -> int:
    try:
        decimals = int(channel.metadata["decimals"])
    except KeyError:
        raise RecordingError(
            f"the {channel.topic!r} channel's metadata has no 'decimals'"
        ) from None
    except ValueError as err:
        raise RecordingError(
            f"the {channel.topic!r} channel's 'decimals' is not an integer"
        ) from err
    return 10**decimals


def _int_array(channel: Channel, document, key: str, shape: tuple[int, ...]) -> np.ndarray:
    if key not in document:
        raise RecordingError(f"a {channel.topic!r} message has no {key!r}")
    array = document[key]
    if not isinstance(array, np.ndarray) or array.dtype.kind not in "iu":
        raise RecordingError(f"a {channel.topic!r} message's {key!r} is not an integer array")
    if array.shape != shape:
        raise RecordingError(
            f"a {channel.topic!r} message's {key!r} has shape {array.shape}, not {shape}"
        )
    return array


def track_document(channel: Channel, data: bytes) -> dict:
    """A ``poses`` or ``joints`` message, read by its channel's message encoding, as one document.

    ``poses``: ``{"t", "w", "bodies": {name: [13 values in POSE_FIELDS order]}}``; ``joints``:
    ``{"t", "w", "q": {name: value}}``. A ``json`` channel (format 5) is its own document. A
    ``cbor`` channel (format 6) holds integers whose names are in the channel's metadata; each is
    read as ``k / 10**decimals``, which gives back exactly the double of the rounded value up to
    about ``9e9`` in magnitude (a division is correctly rounded; a multiplication by ``1e-6`` is
    not the same number); beyond that, to the nearest double. Anything
    else -- another encoding, a missing key, an array of the wrong shape -- raises
    :class:`RecordingError` naming it.
    """
    encoding = channel.message_encoding
    if encoding == "json":
        try:
            return json.loads(data)
        except ValueError as err:
            raise RecordingError(f"a {channel.topic!r} message is not JSON ({err})") from err
    if encoding != TRACK_ENCODING:
        raise RecordingError(
            f"the {channel.topic!r} channel has message encoding {encoding!r}, which is neither "
            f"json nor {TRACK_ENCODING}"
        )
    try:
        document = payload.decode(data)
    except (payload.PayloadError, ValueError, IndexError) as err:
        raise RecordingError(f"a {channel.topic!r} message is not CBOR ({err})") from err
    scale = _scale(channel)
    if not isinstance(document, dict) or not {"t", "w"} <= document.keys():
        raise RecordingError(f"a {channel.topic!r} message has no 't' and 'w'")
    if channel.topic == CHANNEL_POSES:
        bodies = _names(channel, "bodies")
        fields = _names(channel, "fields")
        if tuple(fields) != POSE_FIELDS:
            raise RecordingError(
                f"the 'poses' channel's fields are {fields}, not {list(POSE_FIELDS)}"
            )
        rows = (_int_array(channel, document, "pose", (POSE_WIDTH, len(bodies))) / scale).T
        return {
            "t": document["t"],
            "w": document["w"],
            "bodies": dict(zip(bodies, rows.tolist(), strict=True)),
        }
    if channel.topic == CHANNEL_JOINTS:
        joints = _names(channel, "joints")
        q = _int_array(channel, document, "q", (len(joints),)) / scale
        return {
            "t": document["t"],
            "w": document["w"],
            "q": dict(zip(joints, q.tolist(), strict=True)),
        }
    raise RecordingError(f"{channel.topic!r} is not a track channel (poses or joints)")


def parse_chunk_info(body: memoryview) -> ChunkInfo:
    """The chunk's header alone -- read before deciding whether the chunk is worth decompressing."""
    start, end, size, _crc = _CHUNK_HEAD.unpack_from(body, 0)
    compression, _ = _string(body, _CHUNK_HEAD.size)
    return ChunkInfo(start, end, size, compression)


def chunk_records(body: memoryview) -> list[tuple[int, memoryview]]:
    """Decompress a chunk record's body and frame the records inside it."""
    info = parse_chunk_info(body)
    _, pos = _string(body, _CHUNK_HEAD.size)
    (n,) = struct.unpack_from("<Q", body, pos)
    payload = body[pos + 8 : pos + 8 + n]
    if info.compression == "zstd":
        try:
            data = zstandard.ZstdDecompressor().decompress(
                bytes(payload), max_output_size=info.uncompressed_size
            )
        except zstandard.ZstdError as err:
            raise RecordingError(f"a chunk could not be decompressed ({err})") from err
    elif info.compression == "":
        data = bytes(payload)
    elif info.compression == "lz4":
        try:
            import lz4.frame  # type: ignore[import-not-found]
        except ImportError as err:
            raise RecordingError(
                "the recording's chunks are lz4-compressed and the lz4 package is not installed"
            ) from err
        data = lz4.frame.decompress(bytes(payload))
    else:
        raise RecordingError(f"a chunk uses the compression {info.compression!r}, which is unknown")
    records, _ = frame(data)
    return records


def iter_records(buf, pos: int = 0) -> Iterator[tuple[int, memoryview]]:
    """Every record of an mcap byte buffer in file order, chunks expanded, stopping at a torn tail.

    ``buf`` starts with the magic. The summary section a finished file ends with is walked too --
    its schema and channel records repeat the data section's, which is harmless -- and the walk
    stops at the footer. A file whose last record is incomplete simply ends early, which is what
    reading a killed run means.
    """
    view = memoryview(buf)
    if len(view) < len(MAGIC) or bytes(view[: len(MAGIC)]) != MAGIC:
        raise RecordingError("not an mcap file: the magic bytes are missing")
    records, _ = frame(view, pos or len(MAGIC))
    for opcode, body in records:
        if opcode == Opcode.CHUNK:
            yield from chunk_records(body)
        elif opcode == Opcode.FOOTER:
            return
        else:
            yield opcode, body


@dataclass
class Contents:
    """What one read of a recording found: the header, every metadata record and every message.

    ``metadata`` maps a name to the **last** record of that name, since the recorder writes some of
    them more than once. ``messages`` holds each channel's messages in file order.
    """

    profile: str = ""
    library: str = ""
    metadata: dict[str, dict[str, str]] = field(default_factory=dict)
    schemas: dict[int, Schema] = field(default_factory=dict)
    channels: dict[int, Channel] = field(default_factory=dict)
    messages: dict[str, list[Message]] = field(default_factory=dict)
    #: Each channel by topic: its encoding, schema and metadata.
    topics: dict[str, Channel] = field(default_factory=dict)
    finished: bool = False
    unknown_channel: int = 0
    #: How often the run was reset while the file was written: a channel whose time did not advance.
    resets: int = 0

    def json_metadata(self, name: str):
        """The JSON document of the last metadata record called ``name``, or ``None``."""
        record = self.metadata.get(name)
        if record is None or META_KEY not in record:
            return None
        try:
            return json.loads(record[META_KEY])
        except ValueError as err:
            raise RecordingError(f"metadata {name!r} is not JSON ({err})") from err


def _advances(topic: str) -> bool:
    """Whether *topic*'s messages are stamped with the step that wrote them, each later than the
    one before within a run: the states and the stored outputs. An input is stamped where it
    applied and an event where it happened, so neither says where a run ends."""
    return topic in (CHANNEL_STATE, CHANNEL_STATE_TICKS) or topic.startswith(OUTPUTS)


def read_contents(buf, *, until_reset: bool = False) -> Contents:
    """Read a whole recording's bytes into :class:`Contents`.

    A file written over a reset holds several runs one after the other, each starting at time
    zero. Where a run ends is read from the file's order: the first message of a state or output
    channel whose time is not later than that channel's last. ``resets`` counts them; with
    ``until_reset`` the messages from the first one on are left out, so the contents are the first
    run's alone. Metadata is read to the end either way.
    """
    out = Contents(finished=is_finished_bytes(buf))
    latest: dict[int, int] = {}
    for opcode, body in iter_records(buf):
        if opcode == Opcode.MESSAGE:
            message = parse_message(body)
            channel = out.channels.get(message.channel_id)
            if channel is None:
                out.unknown_channel += 1
                continue
            if _advances(channel.topic):
                last = latest.get(message.channel_id)
                if last is not None and message.log_time <= last:
                    out.resets += 1
                    latest.clear()
                latest[message.channel_id] = message.log_time
            if until_reset and out.resets:
                continue
            out.messages.setdefault(channel.topic, []).append(message)
        elif opcode == Opcode.CHANNEL:
            channel = parse_channel(body)
            out.channels[channel.id] = channel
            out.topics[channel.topic] = channel
        elif opcode == Opcode.SCHEMA:
            schema = parse_schema(body)
            out.schemas[schema.id] = schema
        elif opcode == Opcode.METADATA:
            name, values = parse_metadata(body)
            out.metadata[name] = values
        elif opcode == Opcode.HEADER:
            out.profile, out.library = parse_header(body)
    return out


def read_file(path: str | Path) -> Contents:
    """Read a recording from disk. Works on a finished file and on a killed run's file alike."""
    return read_contents(Path(path).read_bytes())


def is_finished_bytes(buf) -> bool:
    """Whether the bytes end with a footer record and the closing magic: a summary was written.

    A recorder writes the summary from :meth:`ChunkedWriter.finish`, i.e. when a run ends on
    purpose; a killed run never reaches it. That is the one unambiguous end-of-run mark the file
    carries, which is what ``roqsim health --watch`` stops on.
    """
    view = memoryview(buf)
    tail = len(MAGIC) + _RECORD_HEADER.size + 20  # footer body: two u64 and a u32 crc
    if len(view) < len(MAGIC) + tail:
        return False
    if bytes(view[-len(MAGIC) :]) != MAGIC:
        return False
    opcode, length = _RECORD_HEADER.unpack_from(view, len(view) - tail)
    return opcode == Opcode.FOOTER and length == 20


def is_finished(path: str | Path) -> bool:
    """:func:`is_finished_bytes` on a file, reading only its tail."""
    path = Path(path)
    tail = 2 * len(MAGIC) + _RECORD_HEADER.size + 20
    try:
        with path.open("rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            if size < tail:
                return False
            handle.seek(size - tail)
            return is_finished_bytes(handle.read())
    except OSError:
        return False


def read_metadata(path: str | Path) -> dict[str, dict[str, str]]:
    """Every top-level metadata record of a recording, last of a name winning, reading nothing else.

    Metadata is written outside the chunks, so this seeks past every chunk body and reads only the
    record headers and the metadata bodies: the cost is the number of records, not the run's length.
    """
    out: dict[str, dict[str, str]] = {}
    with Path(path).open("rb") as handle:
        if handle.read(len(MAGIC)) != MAGIC:
            raise RecordingError(f"{path} is not an mcap file: the magic bytes are missing")
        while True:
            head = handle.read(_RECORD_HEADER.size)
            if len(head) < _RECORD_HEADER.size:
                return out
            opcode, length = _RECORD_HEADER.unpack(head)
            if opcode == Opcode.FOOTER:
                return out
            if opcode == Opcode.METADATA:
                body = handle.read(length)
                if len(body) < length:
                    return out
                name, values = parse_metadata(memoryview(body))
                out[name] = values
            else:
                handle.seek(length, 1)
