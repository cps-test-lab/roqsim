"""Read a recording back: rebuild its world, verify it, and hand out restored states by time.

A **public API**, not an internal helper. Two commands are thin layers on it -- ``roqsim render --state``
turns a restored state into pixels and ``roqsim state`` turns one into numbers -- and it is also the answer
to "how do I compute something you did not think of":

    from roqsim.recording import open_recording

    with open_recording("run.mcap") as rec:     # closes the rebuilt world's plugins on the way out
        for sample in rec.range(8.0, 20.0):
            sample.sim_time, sample.wall_time, sample.index, sample.data
            ...                   # any numpy/mujoco computation over a real restored state

Everything subtle lives here exactly once, so the two commands cannot drift on it: the world rebuild,
the provenance check, nearest-sample selection by time, and reporting *which* sample a request actually
landed on.

The file is one mcap (see :mod:`roqsim.mcap_format`): a ``state`` channel holding the MuJoCo state
vector per sample (``t`` sim seconds, ``w`` elapsed wall seconds, the state, and the camera when it
was tracked), three decoded channels -- ``poses`` and ``joints`` (CBOR from format 6, JSON in
format 5) and ``clock`` (JSON) -- a reader without the model can use, an ``events`` channel of
what plugins reported as it happened (:mod:`roqsim.events`), and the provenance and entity roster as
metadata. :func:`open_recording` reads it with its
own framing loop rather than the library's reader, so a file left by a killed run -- every chunk
closed before the kill, no summary -- opens like a finished one and yields every sample it holds.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import mujoco
import numpy as np

from .capture import (
    STATE_SPEC,
    RecordingError,
    RecordingNotFoundError,
    record_dtype,
    tick_dtype,
)
from .document import check_version
from .endpoint_record import INPUTS, OUTPUTS
from .mcap_format import (
    CHANNEL_CLOCK,
    CHANNEL_EVENTS,
    CHANNEL_JOINTS,
    CHANNEL_POSES,
    CHANNEL_STATE,
    CHANNEL_STATE_TICKS,
    MAGIC,
    META_ENDPOINTS,
    META_ENTITIES,
    META_RECORDING,
    META_TRANSPORTS,
    PROFILE,
    READS,
    Channel,
    Message,
    Schema,
    read_contents,
    recording_path,
    track_document,
)
from .presence import set_present

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Sample:
    """One restored moment: its two clocks, its index in the recording, and MuJoCo data posed at it.

    ``sim_time`` is what everything selects by; ``wall_time`` is elapsed real seconds from the start of
    the recording (see :data:`roqsim.capture.WALL_CLOCK_ORIGIN`) and carries no meaning for the physics --
    it is there to say what the run cost.
    """

    sim_time: float
    index: int
    data: mujoco.MjData
    camera: mujoco.MjvCamera | None = None
    wall_time: float = 0.0


class Recording:
    """An opened recording, with its world rebuilt and checked against what produced it."""

    #: The provenance shapes this reader understands (:data:`roqsim.mcap_format.READS`). A record
    #: written by a newer roqsim is REFUSED rather than read with the keys that happen to overlap:
    #: it was written to a contract this code has not seen, and guessing produces a
    #: plausible-looking replay of something else. An older one is refused too.
    READS = READS

    def __init__(
        self,
        path: Path,
        meta: dict,
        samples: np.ndarray,
        *,
        entities: list[dict] | None = None,
        channels: dict[str, list[Message]] | None = None,
        finished: bool = True,
        topics: dict | None = None,
        schemas: dict | None = None,
        metadata: dict | None = None,
        ticks: np.ndarray | None = None,
        resets: int = 0,
    ) -> None:
        self.path = path
        self.meta = meta
        #: How often the run was reset while the file was written. Opened ``until_reset``, the
        #: recording holds the run before the first of them.
        self.resets = resets
        # Only the versions in READS are read: a newer record and an older one are both refused,
        # and a provenance without a version is not a recording.
        if "format_version" not in meta:
            raise RecordingError(
                f"{path} names no recording format version, so it cannot be read as one."
            )
        self._version = check_version(
            meta,
            "format_version",
            reads=max(self.READS),
            document="recording format",
            where=str(path),
            error=RecordingError,
        )
        if self._version not in self.READS:
            readable = " and ".join(f"v{v}" for v in self.READS)
            raise RecordingError(
                f"{path} was written with recording format v{self._version}, which has no reader "
                f"in this roqsim: it reads {readable} mcap files only. Re-record the run."
            )
        self._samples = samples
        self._entities = entities
        self._channels = channels or {}
        #: Each channel by topic (encoding, schema, metadata), and the file's JSON metadata records.
        self._topics = topics or {}
        self._schemas = schemas or {}
        self._metadata = metadata or {}
        self._ticks = (
            ticks
            if ticks is not None
            else np.zeros(0, tick_dtype(int(meta.get("state_size", 1) or 1)))
        )
        self.finished = finished
        self._model: mujoco.MjModel | None = None
        self._ctx = None
        self._data: mujoco.MjData | None = None
        self._buf: np.ndarray | None = None
        self._view: dict | None = None
        self._run_sensors = False
        #: Plugins whose ``post_step`` raised on the latest restore, with the error; their endpoints
        #: still hold the previous sample's values (:meth:`failed_endpoints`).
        self.replay_failures: list[tuple[object, Exception]] = []
        self._warned: set[int] = set()

    def close(self) -> None:
        """Shut the rebuilt world's plugins down, releasing what they hold. Idempotent.

        A replayed camera holds an offscreen renderer that only its ``shutdown`` releases; one left
        to interpreter exit is torn down after the GL backend is gone. A no-op before :meth:`build`.

        The replay failures and the plugins already warned about belong to the closed world: a
        rebuilt one's plugin can reuse a closed one's ``id``, and would not be warned about.
        """
        engine = getattr(self._ctx, "engine", None)
        self._model, self._ctx, self._data, self._buf, self._view = None, None, None, None, None
        self.replay_failures = []
        self._warned.clear()
        if engine is not None:
            engine.shutdown()

    def __enter__(self) -> Recording:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- what the file says about itself ----------------------------------------------------------

    def __len__(self) -> int:
        return len(self._samples)

    @property
    def run(self) -> str:
        """The run this is a recording of, by name (:mod:`roqsim.runs`): with the seed, the key of
        every draw the live run made."""
        run = self.meta.get("run")
        if not isinstance(run, str) or not run:
            raise RecordingError(
                f"{self.path} names no run, which a v{min(self.READS)}+ recording does: it "
                f"cannot say which draws its run made. Re-record the run."
            )
        return run

    @property
    def times(self) -> np.ndarray:
        """Simulated seconds, one per sample -- the axis every selector works in."""
        return self._samples["t"]

    @property
    def wall_times(self) -> np.ndarray:
        """Elapsed real seconds, one per sample, from the start of the recording (never a timestamp)."""
        return self._samples["w"]

    @property
    def samples(self) -> np.ndarray:
        """The ``state`` channel as one structured array -- ``t``, ``w``, ``s``, and ``cam`` when tracked.

        Read-only, and the counterpart to :meth:`range`: no world is built and no state restored, so
        scanning a whole recording costs one array read rather than an ``mj_forward`` per sample. That
        also makes it the *only* way to ask anything of a recording whose world can no longer be
        rebuilt -- a model provider that is no longer installed leaves the file perfectly readable and
        :meth:`build` refusing.

        Use :meth:`range` wherever a posed ``MjData`` is what is wanted: contacts, sensors, site
        positions and body twists exist only after a restore.
        """
        view = self._samples.view()
        view.flags.writeable = False
        return view

    @property
    def qpos(self) -> np.ndarray:
        """``(samples, nq)`` joint positions, sliced out of the state without restoring it."""
        return self._state_block(1, int(self.meta["model"]["nq"]))

    @property
    def qvel(self) -> np.ndarray:
        """``(samples, nv)`` joint velocities, sliced out of the state without restoring it."""
        nq = int(self.meta["model"]["nq"])
        return self._state_block(1 + nq, int(self.meta["model"]["nv"]))

    def _state_block(self, start: int, width: int) -> np.ndarray:
        """One block of the MuJoCo state vector, for every sample.

        The state is written by ``mj_setState`` under :data:`roqsim.capture.STATE_SPEC`, so its blocks
        sit in ``mjtState`` order -- ``time, qpos, qvel, act, ctrl, ...`` -- sized by the model the run
        recorded against, which the provenance carries. Only ``time``, ``qpos`` and ``qvel`` are
        derivable from the provenance alone: everything after ``qvel`` starts at an offset that depends
        on ``na``, which ``meta["model"]`` does not record, so those blocks need the rebuilt model and
        are deliberately not offered here.
        """
        block = self._samples["s"][:, start : start + width]
        if block.shape[1] != width:
            raise RecordingError(
                f"{self.path}: its state holds {self._samples['s'].shape[1]} values, too few for "
                f"{width} starting at {start}. Recorded against nq={self.meta['model'].get('nq')} "
                f"nv={self.meta['model'].get('nv')}."
            )
        return block

    @property
    def span(self) -> tuple[float, float]:
        return float(self.times[0]), float(self.times[-1])

    @property
    def wall_span(self) -> tuple[float, float]:
        return float(self.wall_times[0]), float(self.wall_times[-1])

    @property
    def real_time_factor(self) -> float | None:
        """Simulated seconds per real second over the recording, or ``None`` for a single sample.

        Above 1 the run outpaced real time (``--pacing asap`` on a cheap world); below it the world was
        too expensive to keep up. ``None`` rather than a divide-by-zero when there is no span to divide.
        """
        w0, w1 = self.wall_span
        t0, t1 = self.span
        return (t1 - t0) / (w1 - w0) if w1 > w0 else None

    @property
    def fps(self) -> Fraction:
        num, den = self.meta["capture_fps"]
        return Fraction(int(num), int(den))

    @property
    def has_camera(self) -> bool:
        return bool(self.meta.get("camera_track")) and "cam" in (self._samples.dtype.names or ())

    @property
    def has_ceiling(self) -> bool:
        """Whether the recorded world put a roof on: a ``ceiling`` component it did not keep off.

        Read from the provenance, so a render can decide before building whether a view from above
        would be looking at that roof.
        """
        record = self.meta.get("world_model") or {}
        for spec in record.get("components") or []:
            if "ceiling" in (spec.get("ref"), spec.get("name")) and spec.get("enabled", True):
                return bool((spec.get("config") or {}).get("keep", True))
        return False

    @property
    def world(self) -> str | None:
        return self.meta.get("world")

    @property
    def view(self) -> dict | None:
        """The rebuilt world's ``sim.view``, so replaying a world looks like rendering it.

        Available only after :meth:`build`. Without this a replay auto-frames instead of honouring the
        camera the world states, and the same world would look different depending on whether you
        rendered it live or from a recording.
        """
        return self._view

    @property
    def entities(self) -> list[dict] | None:
        """The entity roster as the recording last wrote it, or ``None`` when the run kept none.

        Each entry is ``{"name", "kind", "body", "present"}`` from the registry: what the ``poses``
        channel's body names *are*, which a body name alone does not say.
        """
        return None if self._entities is None else [dict(e) for e in self._entities]

    def channel(self, topic: str) -> Channel | None:
        """The channel record of ``topic`` (its message encoding and metadata), or ``None``."""
        return self._topics.get(topic)

    def schema(self, topic: str) -> Schema | None:
        """The schema record of ``topic``'s channel, or ``None`` where it has none."""
        channel = self._topics.get(topic)
        return None if channel is None else self._schemas.get(channel.schema_id)

    def message(self, topic: str, index: int) -> Message | None:
        """The raw message of a sample channel at ``index``, or ``None`` where the file holds none.

        A killed run can hold one more ``state`` message than ``poses`` message: a chunk may close
        between the two, and the kill fall between the chunks. The last sample then has its state and
        not its decoded channels, which is reported here as ``None`` rather than as an error.
        """
        messages = self._channels.get(topic) or []
        return messages[index] if 0 <= index < len(messages) else None

    def message_times(self, topic: str) -> list[tuple[int, int]]:
        """``(log_time, publish_time)`` in nanoseconds for every message of ``topic``."""
        return [(m.log_time, m.publish_time) for m in self._channels.get(topic) or []]

    def _track(self, topic: str, index: int) -> dict:
        message = self.message(topic, index)
        if message is None:
            raise RecordingError(
                f"{self.path} has no {topic!r} message at sample {index} "
                f"({len(self._channels.get(topic) or [])} of them for {len(self)} samples)."
            )
        try:
            return track_document(self._topics[topic], message.data)
        except RecordingError as err:
            raise RecordingError(f"{self.path}: {topic!r} message {index}: {err}") from err

    def poses(self, index: int) -> dict:
        """The ``poses`` message at ``index``: ``{"t", "w", "bodies": {name: [x, y, z, qx, qy, qz, qw, vx, vy, vz, wx, wy, wz]}}``.

        World frame, quaternion ``(x, y, z, w)``, the twist from the solver. Decoded from the file
        rather than derived from a restored state, so it needs no world rebuild. The same document
        whichever format wrote it (:func:`roqsim.mcap_format.track_document`); a format 6 value
        is today's six-decimal value exactly for any pose or joint (up to about ``4e9`` in
        magnitude), a ``-0.0`` read as ``0.0``.
        """
        return self._track(CHANNEL_POSES, index)

    def joints(self, index: int) -> dict:
        """The ``joints`` message at ``index``: ``{"t", "w", "q": {joint: value}}`` for every scalar joint."""
        return self._track(CHANNEL_JOINTS, index)

    @property
    def clock(self) -> list[dict]:
        """Every ``clock`` message: ``{"wall_ts": epoch seconds, "sim_ts": sim seconds}``."""
        return [json.loads(m.data) for m in self._channels.get(CHANNEL_CLOCK) or []]

    @property
    def events(self) -> list[dict]:
        """Every event the run's plugins emitted (:mod:`roqsim.events`), in the order they happened.

        Each is ``{"t", "run", "source", "event", ...}`` with the fields its source added. A
        recording made before the channel existed has none.
        """
        return [json.loads(m.data) for m in self.event_messages]

    @property
    def event_messages(self) -> list:
        """The ``events`` channel's messages as stored, for a copy that keeps them as they are."""
        return list(self._channels.get(CHANNEL_EVENTS) or [])

    # -- the extra state samples (state_ticks) ---------------------------------------------------

    @property
    def tick_samples(self) -> np.ndarray:
        """The ``state_ticks`` channel as one structured array (``t``, ``w``, ``s``, float64): the
        state each tick of a rebuilt sensor started from, at its own time ``t`` -- one physics step
        before the frame drawn from it. Empty where the run kept none."""
        return self._ticks

    @property
    def all_samples(self) -> np.ndarray:
        """``state`` and ``state_ticks`` merged by time: ``t``, ``w``, the state in float64, and
        ``kind`` (0 for an evenly spaced sample, 1 for a tick)."""
        dtype = np.dtype(
            [("t", "<f8"), ("w", "<f8"), ("s", "<f8", self._samples["s"].shape[1:]), ("kind", "u1")]
        )
        out = np.zeros(len(self._samples) + len(self._ticks), dtype)
        n = len(self._samples)
        for name in ("t", "w", "s"):
            out[name][:n] = self._samples[name]
            out[name][n:] = self._ticks[name]
        out["kind"][n:] = 1
        return out[np.argsort(out["t"], kind="stable")]

    def tick_sample(self, index: int) -> Sample:
        """Restore tick sample ``index`` as the frame drawn from it saw it: the float64 state the
        step started from, its derived quantities computed, and the time advanced by the step, so a
        sensor captured now draws the run's frame at the run's stamp (and the run's noise)."""
        if not 0 <= index < len(self._ticks):
            raise RecordingError(
                f"{self.path} has no tick sample {index}: it holds {len(self._ticks)}."
            )
        model, ctx = self.build()
        row = self._ticks[index]
        t = float(row["t"])
        prior = int(np.searchsorted(self.times, t, side="right")) - 1
        self._apply_presence(max(prior, 0), ctx, t)
        mujoco.mj_setState(model, self._data, np.asarray(row["s"], dtype=np.float64), STATE_SPEC)
        mujoco.mj_forward(model, self._data)
        self._data.time = t
        if ctx is not None:
            # The state the step started from, as a live step under every integrator but rk4
            # kept it for its outputs.
            ctx.step_start.take(self._data)
        # As mj_step advances it, so the stamp is the run's to the last bit.
        self._data.time += model.opt.timestep
        return Sample(float(self._data.time), int(index), self._data, None, float(row["w"]))

    # -- what crossed the boundary (roqsim.endpoint_record) ------------------------------------------

    @property
    def endpoints(self) -> list[dict]:
        """Every endpoint of the world and how this recording keeps it (``roqsim.endpoints``)."""
        doc = self._metadata.get(META_ENDPOINTS) or {}
        return list(doc.get("endpoints") or [])

    @property
    def transports(self) -> list[dict]:
        """What each bound transport made of the endpoints (``roqsim.transports``), or ``[]``."""
        doc = self._metadata.get(META_TRANSPORTS) or {}
        return list(doc.get("transports") or [])

    def outputs(self) -> dict[str, dict]:
        """The stored outputs: ``{endpoint path: channel metadata}``."""
        return {
            topic[len(OUTPUTS) :]: dict(ch.metadata)
            for topic, ch in self._topics.items()
            if topic.startswith(OUTPUTS)
        }

    def inputs(self) -> dict[str, dict]:
        """The inputs that applied: ``{endpoint path: channel metadata}``."""
        return {
            topic[len(INPUTS) :]: dict(ch.metadata)
            for topic, ch in self._topics.items()
            if topic.startswith(INPUTS)
        }

    def output(self, path: str, *, raw: bool = False) -> list[tuple[float, object]]:
        """Every value the output at *path* gave, ``(sim seconds, value)`` in order, as its payload
        type (``raw``: the CBOR bytes as stored)."""
        return self._payloads(OUTPUTS, path, raw)

    def input(self, path: str) -> list[dict]:
        """Every input applied at *path*: ``{"t", "value", "source"}`` and a command's ``"outcome"``
        or ``"error"``, the value as its payload type."""
        return [body for _, body in self._payloads(INPUTS, path, False)]

    def _payloads(self, prefix: str, path: str, raw: bool) -> list[tuple[float, object]]:
        from . import payload as P

        topic = prefix + path
        if topic not in self._topics:
            have = sorted(t[len(prefix) :] for t in self._topics if t.startswith(prefix))
            raise RecordingError(
                f"{self.path} holds no {prefix.rstrip('/')[:-1]} {path!r}; it has "
                f"{', '.join(have) or 'none'}"
            )
        cls = _payload_class(self._topics[topic].metadata.get("payload"))
        out = []
        for m in self._channels.get(topic) or []:
            t = m.log_time / 1e9
            if raw:
                out.append((t, m.data))
            elif prefix == OUTPUTS:
                out.append((t, P.decode_as(m.data, cls)))
            else:
                body = P.decode(m.data)
                body["value"] = P.decode_as(body.get("value"), cls)
                out.append((t, body))
        return out

    def describe(self) -> dict:
        """A JSON-safe summary -- what ``--check`` reports, and what an MCP caller can read cheaply."""
        t0, t1 = self.span
        w0, w1 = self.wall_span
        return {
            "path": str(self.path),
            "samples": len(self),
            "span": [t0, t1],
            "wall_span": [w0, w1],
            "real_time_factor": self.real_time_factor,
            "fps": float(self.fps),
            "world": self.world,
            "camera_track": self.has_camera,
            "finished": bool(self.finished),
            "model": self.meta.get("model", {}),
            "packages": self.meta.get("packages", {}),
        }

    # -- the world -------------------------------------------------------------------------------

    def build(self, target: str | None = None, *, no_ceiling: bool = False):
        """Rebuild the recorded world (or ``target`` if given) and check it can hold these states.

        The world target is **optional**: the provenance names it, so a caller need not repeat what the
        file already knows. Passing one explicitly wins -- that is how you render a recording whose world
        was renamed or relocated -- but it is still size-checked, so an override cannot silently become a
        way to render the *wrong* world.
        """
        if self._model is not None:
            return self._model, self._ctx

        ref = target or self.world
        if not ref:
            raise RecordingError(
                f"{self.path} does not name the world it was recorded from, so it cannot be rebuilt. "
                "Pass the world explicitly."
            )
        from .render import build_target

        try:
            # Rebuilt from the RESOLVED tree when the record carries one: the components that ran,
            # with the config they ran with, so nothing is re-resolved and no later change to the
            # override grammar can make this disagree with the run it describes. `target` still wins,
            # which is how a recording whose world moved is rendered.
            world_model = self.meta.get("world_model") if target is None else None
            model, data, ctx, view, _cam = build_target(
                ref,
                self.meta.get("overrides") or None,
                no_ceiling=no_ceiling,
                world_model=world_model,
            )
        except Exception as err:
            raise RecordingError(self._rebuild_help(ref, err)) from err

        self._check_size(model, ref)
        # The recorded seed must reach the rebuilt world, or a re-run sensor draws different noise than
        # the live run published -- which is the entire point of recording the seed. Storing it and then
        # not applying it made every replayed scan differ while looking perfectly plausible.
        if ctx is not None and self.meta.get("seed") is not None:
            ctx.seed = int(self.meta["seed"])
        # The run is half of the same key, and restoring one without the other reproduces the
        # bug in miniature: the right seed at the wrong run draws noise that never happened.
        if ctx is not None:
            ctx.run = self.run
        self._model, self._ctx, self._data, self._view = model, ctx, data, view
        self._buf = np.empty(int(self.meta["state_size"]))
        return model, ctx

    def _rebuild_help(self, ref: str, err: Exception) -> str:
        """Distinguish "the world moved" from "the wrong packages are installed"."""
        recorded = self.meta.get("model", {})
        versions = ", ".join(f"{k} {v}" for k, v in (self.meta.get("packages") or {}).items())
        return (
            f"could not rebuild the world {ref!r} this recording came from: {err}\n"
            f"It was recorded against {recorded.get('nbody', '?')} bodies / "
            f"{recorded.get('ngeom', '?')} geoms with {versions or 'unknown versions'}. Either the "
            f"world moved (pass its current name explicitly) or the installed packages differ from the "
            f"ones that recorded it."
        )

    def _check_size(self, model, ref: str) -> None:
        """Refuse a recording this world cannot hold, before anything is rendered from it.

        Without this a different world produces plausible garbage, which is worse than an error.

        **The spec is checked before the size**, because a spec mismatch fully explains a size mismatch
        and the size message would otherwise accuse the world falsely -- it prints the recorded and
        rebuilt dimensions, which for a ``FULLPHYSICS`` recording are *identical*, so the reader is
        told the world does not match when the world is fine and the format is not.
        """
        spec = int(self.meta.get("state_spec", 0))
        if spec != STATE_SPEC:
            extra = ""
            if spec == int(mujoco.mjtState.mjSTATE_FULLPHYSICS):
                extra = (
                    " That is mjSTATE_FULLPHYSICS, which omits ctrl and the mocap fields, so replaying "
                    "it would show every walker and moving prop frozen at its compile-time pose and "
                    "every door driven toward 0 while the robot moved correctly."
                )
            raise RecordingError(
                f"{self.path} was recorded with state spec {spec}, but this roqsim reads "
                f"{STATE_SPEC}.{extra} Re-record it."
            )
        expected = int(self.meta["state_size"])
        actual = mujoco.mj_stateSize(model, spec)
        if actual != expected:
            m = self.meta.get("model", {})
            raise RecordingError(
                f"{ref} does not match this recording: its state is {actual} values, the recording "
                f"holds {expected}. Recorded against nq={m.get('nq')} nv={m.get('nv')} "
                f"nu={m.get('nu')} nmocap={m.get('nmocap')}; the rebuilt world has nq={model.nq} "
                f"nv={model.nv} nu={model.nu} nmocap={model.nmocap}."
            )

    # -- selecting moments -----------------------------------------------------------------------

    def _restore(self, index: int) -> Sample:
        model, ctx = self.build()
        row = self._samples[index]
        self._apply_presence(index, ctx, float(row["t"]))
        self._buf[:] = row["s"]  # float32 on disk -> float64 for mj_setState
        mujoco.mj_setState(
            model, self._data, self._buf, int(self.meta.get("state_spec", STATE_SPEC))
        )
        # The state holds time as float32; `t` holds it exactly. A sensor keys its noise on the
        # step this time falls on, and a rebuilt frame is stamped with it.
        self._data.time = float(row["t"])
        mujoco.mj_forward(model, self._data)
        if ctx is not None:
            # A replayed output reads its joint state where a live one does: the restored state, the
            # instant of the poses mj_forward just computed from it (architecture §2).
            ctx.step_start.take(self._data)
        if self._run_sensors and ctx is not None:
            self._drive_sensors(ctx)
        cam = None
        if self.has_camera:
            from .capture import camera_from_row

            cam = camera_from_row(row["cam"])
        return Sample(float(row["t"]), int(index), self._data, cam, float(row["w"]))

    def _apply_presence(self, index: int, ctx, sim_time: float) -> None:
        """Make each entity present or absent as it was at sample ``index``.

        Presence is a ``model`` field the samples cannot hold, so the recorder writes each change of
        the absent set into the provenance (``presence``) and this puts it back -- before the state is
        restored, since making an entity absent zeroes its velocities. A recording without the key
        replays every entity as the rebuilt world declares it.
        """
        changes = self.meta.get("presence")
        if not changes or ctx is None:
            return
        absent: set[str] = set()
        for change in changes:  # in sample order
            if int(change["index"]) > index:
                break
            absent = set(change["absent"])
        unknown = absent - set(ctx.entities.names())
        if unknown:
            raise RecordingError(
                f"{self.path} records {sorted(unknown)} as absent, but the rebuilt world has no "
                f"such entity -- it is not the world this run was recorded in."
            )
        self._data.time = sim_time  # so presence's log line carries the sample's time
        for entity in ctx.entities.all():
            set_present(ctx, entity, entity.name not in absent)

    def index_at(self, when: float) -> int:
        """The index of the sample **nearest** ``when``; ties resolve to the earlier one.

        Nearest rather than preceding, and never interpolated: blending two states would produce a pose
        the simulation never had. Out of range is an error rather than a clamp -- silently returning the
        first or last sample is what makes a wrong answer look like a right one.
        """
        t0, t1 = self.span
        period = float(1 / self.fps)
        if when < t0 - period or when > t1 + period:
            raise RecordingError(
                f"--at {when:g} is outside this recording: it spans {t0:.3f}..{t1:.3f} s of sim time "
                f"at {float(self.fps):g} fps ({len(self)} samples)."
            )
        # searchsorted + a single comparison, so a tie lands on the earlier sample.
        pos = int(np.searchsorted(self.times, when, side="left"))
        if pos == 0:
            return 0
        if pos >= len(self):
            return len(self) - 1
        before, after = self.times[pos - 1], self.times[pos]
        return pos - 1 if (when - before) <= (after - when) else pos

    def enable_sensors(self) -> None:
        """Run the world's observation plugins on each restored sample, so endpoints carry values.

        Off by default: rendering needs only the state, and running plugins it does not read would be
        pure cost. ``roqsim state --sensor`` turns it on.
        """
        self._run_sensors = True

    def _drive_sensors(self, ctx) -> None:
        """``post_step`` every plugin that has one, against the state just restored; ``capture``
        a sensor that can be rebuilt and does not render.

        This is the whole sensor-replay mechanism: a sensor registers its ports in ``configure`` and fills
        them in ``post_step``, both of which work against a compiled model with no engine loop -- so
        re-running one needs no lifecycle fiction. Plugins whose ``post_step`` depends on state MuJoCo does
        not carry (a controller's integrator, a walker's ORCA goals) will produce nonsense, which is why
        :func:`roqsim.state.replayable_sensors` only offers *outward* endpoints and why a stateful instance
        is refused by name rather than silently recomputed.
        """
        engine = getattr(ctx, "engine", None)
        self.replay_failures = []
        if engine is None:
            return
        # ctx.data is the engine's own buffer, and _restore posed exactly that object.
        for plugin in engine.plugins:
            try:
                # A sensor that can be rebuilt is captured at every restored sample: its own rate
                # gate counts the run's steps (roqsim.rates.on_tick), which a recording's samples
                # need not fall on. One that renders keeps its post_step, which draws only for a
                # consumer, so a replay asking for numbers draws nothing.
                cost = getattr(plugin, "rebuild_cost", None)
                hook = "capture" if cost is not None and cost != "render" else "post_step"
                getattr(plugin, hook)(ctx)
            except Exception as err:  # noqa: BLE001 - one broken sensor must not stop the rest
                # Not fatal here: most plugins are not what the caller asked for. A caller reading
                # a selected endpoint asks `failed_endpoints`.
                self.replay_failures.append((plugin, err))
                if id(plugin) not in self._warned:
                    self._warned.add(id(plugin))
                    log.warning(
                        "replay: %s (%s).%s raised at t=%.3f s: %s -- its endpoints keep "
                        "the previous sample's values",
                        getattr(plugin, "address", type(plugin).__name__),
                        type(plugin).__name__,
                        hook,
                        float(self._data.time) if self._data is not None else float("nan"),
                        err,
                    )

    def failed_endpoints(self, endpoints) -> dict[str, str]:
        """``{endpoint name: why}`` for each of *endpoints* whose producer raised on the latest
        restore -- whose value is therefore the previous sample's, not this one's.

        An endpoint is attributed to a plugin when its ``read`` is bound to that plugin or closes
        over it. While any plugin failed, an endpoint attributed to no plugin at all is reported
        too, since nothing shows its producer was not among them.
        """
        if not self.replay_failures:
            return {}
        out: dict[str, str] = {}
        for plugin, err in self.replay_failures:
            for endpoint in endpoints:
                if _reads_from(endpoint.read, plugin):
                    out[endpoint.name] = f"{_label(plugin)}.post_step raised: {err}"
        engine = getattr(self._ctx, "engine", None)
        plugins = list(engine.plugins) if engine is not None else []
        failed = ", ".join(f"{_label(p)} ({e})" for p, e in self.replay_failures)
        for endpoint in endpoints:
            if endpoint.name in out or any(_reads_from(endpoint.read, p) for p in plugins):
                continue
            out[endpoint.name] = f"its producer is not known, and these raised: {failed}"
        return out

    def sample(self, index: int) -> Sample:
        """Restore sample ``index`` directly -- no replay of the samples before it."""
        if not 0 <= index < len(self):
            raise RecordingError(f"{self.path} has no sample {index}: it holds {len(self)}.")
        return self._restore(int(index))

    def at(self, when: float | None = None) -> Sample:
        """The sample nearest ``when``, or the last one when ``when`` is ``None``.

        The last sample is the useful default for "what did this run end up looking like".
        """
        return self._restore(len(self) - 1 if when is None else self.index_at(when))

    def range(self, start: float | None = None, stop: float | None = None):
        """Yield every sample in ``[start, stop]`` in order, as :class:`Sample`.

        The same ``MjData`` is re-posed for each, so a consumer that keeps values must copy them -- which
        is what makes iterating a long recording allocation-free.
        """
        lo = 0 if start is None else self.index_at(start)
        hi = len(self) - 1 if stop is None else self.index_at(stop)
        if hi < lo:
            lo, hi = hi, lo
        for index in range(lo, hi + 1):
            yield self._restore(index)

    def at_record(self, when: float | None, sample: Sample) -> dict:
        """The fields every caller reports about a time request, so ``--at`` is auditable.

        A caller must be able to see that it landed 12 ms early rather than assume it got exactly what it
        asked for: at 25 fps a request can be 20 ms off, which is enough to matter for "was the gripper
        closed yet?". ``at_error`` is in sim time, because that is what was requested; ``wall_time``
        rides along to say when in the run's real elapsed time that moment happened.
        """
        return {
            "sim_time": round(sample.sim_time, 6),
            "wall_time": round(sample.wall_time, 6),
            "sample_index": sample.index,
            "requested_at": None if when is None else round(float(when), 6),
            "at_error": None if when is None else round(sample.sim_time - float(when), 6),
        }


def _label(plugin) -> str:
    return getattr(plugin, "address", type(plugin).__name__)


def _reads_from(read, plugin) -> bool:
    """Whether the callable *read* is *plugin*'s: a bound method of it, a closure over it, or a
    wrapper (``__wrapped__``) of one of those."""
    if read is None:
        return False
    if getattr(read, "__self__", None) is plugin:
        return True
    wrapped = getattr(read, "__wrapped__", None)
    if wrapped is not None and _reads_from(wrapped, plugin):
        return True
    for cell in getattr(read, "__closure__", None) or ():
        try:
            if cell.cell_contents is plugin:
                return True
        except ValueError:  # an empty cell
            continue
    return False


def open_recording(path: str | Path, *, until_reset: bool = False) -> Recording:
    """Open a recording, validating its shape before anything expensive happens.

    A file written over a reset holds several runs (:func:`roqsim.mcap_format.read_contents`);
    :attr:`Recording.resets` says how many resets it saw. With ``until_reset`` the recording is the
    first run alone, up to the first reset: its samples, ticks, outputs and inputs, and
    ``meta["stepped"]`` the steps that run took.

    Reads the file with :mod:`roqsim.mcap_format`'s own framing loop, so a file left by a killed run
    -- no summary, possibly a torn last chunk -- opens and yields every sample of the chunks that were
    closed. What is refused, by name: a path that is not an ``.mcap`` file (a wrong input, checked
    before whether it exists), a file that is not mcap at all, a profile other than ``roqsim``, and
    a provenance whose version or layout this reader does not know.
    """
    path = recording_path(path)
    if not path.exists():
        raise RecordingNotFoundError(f"{path}: no such recording")
    data = path.read_bytes()
    if not data:
        raise RecordingError(
            f"{path} is empty: a recording's header lands at the first sample, so a run killed "
            "before that left nothing to read."
        )
    if not data.startswith(MAGIC):
        what = "a zip archive" if data[:2] == b"PK" else "not an mcap file"
        raise RecordingError(
            f"{path} is {what}: a recording is an mcap file starting with its magic bytes."
        )
    try:
        contents = read_contents(data, until_reset=until_reset)
    except RecordingError as err:
        raise RecordingError(f"{path}: {err}") from err
    if contents.profile != PROFILE:
        raise RecordingError(
            f"{path} is an mcap file with profile {contents.profile!r}, not a roqsim recording "
            f"(profile {PROFILE!r})."
        )
    meta = contents.json_metadata(META_RECORDING)
    if not isinstance(meta, dict):
        raise RecordingError(
            f"{path} carries no {META_RECORDING!r} metadata, so nothing says what its samples are. "
            "A run killed before its first sample leaves no recording at all; this file was written "
            "by something else."
        )
    if until_reset and contents.resets:
        meta = dict(meta, stepped=_first_run_steps(meta, contents))
    roster = contents.json_metadata(META_ENTITIES)
    entities = roster.get("entities") if isinstance(roster, dict) else None
    states = contents.messages.get(CHANNEL_STATE) or []
    if not states:
        raise RecordingError(f"{path} holds no samples")
    # The layout must be what the provenance says, or every column is read as a different one.
    dtype = record_dtype(int(meta["state_size"]), bool(meta.get("camera_track")))
    bad = [i for i, m in enumerate(states) if len(m.data) != dtype.itemsize]
    if bad:
        raise RecordingError(
            f"{path}: state message {bad[0]} is {len(states[bad[0]].data)} bytes, but its "
            f"provenance describes {dtype.itemsize}-byte records ({dtype}). The file and its "
            "declared layout disagree."
        )
    samples = np.frombuffer(b"".join(m.data for m in states), dtype=dtype).copy()
    if contents.unknown_channel:
        log.debug("%s: %d messages on unknown channels ignored", path, contents.unknown_channel)
    channels = {
        topic: contents.messages.get(topic) or []
        for topic in (CHANNEL_POSES, CHANNEL_JOINTS, CHANNEL_CLOCK, CHANNEL_EVENTS)
    }
    for topic in contents.topics:
        if topic.startswith((OUTPUTS, INPUTS)):
            channels[topic] = contents.messages.get(topic) or []
    channels[CHANNEL_STATE] = states
    tdtype = tick_dtype(int(meta["state_size"]))
    tick_msgs = contents.messages.get(CHANNEL_STATE_TICKS) or []
    bad = [i for i, m in enumerate(tick_msgs) if len(m.data) != tdtype.itemsize]
    if bad:
        raise RecordingError(
            f"{path}: state_ticks message {bad[0]} is {len(tick_msgs[bad[0]].data)} bytes, but its "
            f"provenance describes {tdtype.itemsize}-byte records. The file and its layout disagree."
        )
    ticks = (
        np.frombuffer(b"".join(m.data for m in tick_msgs), dtype=tdtype).copy()
        if tick_msgs
        else np.zeros(0, tdtype)
    )
    metadata = {name: contents.json_metadata(name) for name in (META_ENDPOINTS, META_TRANSPORTS)}
    return Recording(
        path,
        meta,
        samples,
        entities=entities,
        channels=channels,
        finished=contents.finished,
        topics=dict(contents.topics),
        schemas=dict(contents.schemas),
        metadata=metadata,
        ticks=ticks,
        resets=contents.resets,
    )


def _first_run_steps(meta: dict, contents) -> list[float] | None:
    """The first and last step of the first run: as the recorder noted them where it was told of
    the reset (``runs``), else the span of the state and output messages kept."""
    runs = meta.get("runs")
    if runs:
        return list(runs[0])
    times = [
        m.log_time / 1e9
        for topic, messages in contents.messages.items()
        if topic == CHANNEL_STATE or topic.startswith(OUTPUTS)
        for m in messages
    ]
    return [min(times), max(times)] if times else None


def _payload_class(name: str | None):
    """The class a channel's ``payload`` metadata names, imported; ``None`` when it names none that
    imports (the value is then read as plain data)."""
    if not name or "." not in name:
        return None
    import importlib

    module, _, qual = name.rpartition(".")
    while module:
        try:
            obj = importlib.import_module(module)
        except ImportError:
            module, _, head = module.rpartition(".")
            qual = f"{head}.{qual}"
            continue
        for part in qual.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                return None
        return obj if isinstance(obj, type) else None
    return None
