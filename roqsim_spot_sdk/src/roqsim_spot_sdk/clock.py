"""The robot's clock and the time-sync estimate it answers with.

**The robot's clock is simulation time.** It starts at the wall-clock time the server started and
advances only with the simulation, continuously across resets: ``robot = anchor + every simulated
second so far``. Under realtime pacing it reads like a robot's own clock; a command's end time is
honoured in simulated seconds, so a velocity held for three seconds walks three simulated seconds
whatever the pacing. While the run is paused, or slower than realtime, the robot's clock falls behind
the wall clock, and a client's skew estimate (refreshed every 60 s by the SDK) goes stale by as much.

The clock advances on the physics thread (:meth:`RobotClock.advance`, once per step) and is read from
any thread; its resolution is one physics step.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field

NS = 1_000_000_000


class RobotClock:
    """Robot time in nanoseconds: the anchor plus the simulated time accumulated over every run."""

    def __init__(self, anchor_ns: int | None = None):
        self.anchor_ns = time.time_ns() if anchor_ns is None else int(anchor_ns)
        self._offset = 0.0  # sim seconds accumulated by the runs before the current one
        self._sim = 0.0  # the current run's sim time at the last step
        self._seconds = 0.0  # offset + sim, published for readers on other threads

    def advance(self, sim_time: float) -> None:
        """The current run reached ``sim_time`` (physics thread)."""
        self._sim = float(sim_time)
        self._seconds = self._offset + self._sim

    def new_run(self) -> None:
        """A reset: the next run's sim time restarts at 0, the robot's clock does not (physics thread)."""
        self._offset += self._sim
        self._sim = 0.0
        self._seconds = self._offset

    def seconds(self) -> float:
        """Simulated seconds since the server started, over every run."""
        return self._seconds

    def now_ns(self) -> int:
        return self.anchor_ns + round(self._seconds * NS)

    def sim_time_of(self, robot_ns: int) -> float:
        """The current run's sim time at robot time ``robot_ns`` (may lie in the past or future)."""
        return (robot_ns - self.anchor_ns) / NS - self._offset

    def robot_ns_of(self, sim_time: float) -> int:
        """Robot time at the current run's ``sim_time``."""
        return self.anchor_ns + round((self._offset + sim_time) * NS)


#: Samples a clock identifier needs before the estimate is reported ``STATUS_OK``.
SAMPLES_FOR_ESTIMATE = 3
#: Round trips kept per clock identifier; the estimate is the lowest-latency one among them.
SAMPLES_KEPT = 10
#: Clock identifiers kept; a new one beyond it forgets the one least recently used.
IDENTIFIERS_KEPT = 256


@dataclass
class _Sync:
    samples: list[tuple[int, int]] = field(default_factory=list)  # (rtt_ns, skew_ns)
    updated_ns: int = 0


class TimeSync:
    """The robot side of the SDK's time-sync protocol: an NTP estimate per clock identifier.

    A client sends each round trip it completed (its send and receive times, and the robot's receive
    and send times it read from the response header); the skew is the NTP offset of the round trip
    with the lowest latency among the last ``SAMPLES_KEPT``.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._syncs: dict[str, _Sync] = {}

    def identifier(self, requested: str) -> str:
        """The identifier to answer with: the client's when known, else a new one."""
        with self._lock:
            if requested and requested in self._syncs:
                self._syncs[requested] = self._syncs.pop(requested)  # most recently used last
                return requested
            new = f"roqsim-{uuid.uuid4().hex[:12]}"
            self._syncs[new] = _Sync()
            while len(self._syncs) > IDENTIFIERS_KEPT:
                del self._syncs[next(iter(self._syncs))]
            return new

    def known(self, identifier: str) -> bool:
        with self._lock:
            return bool(identifier) and identifier in self._syncs

    def add(self, identifier: str, client_tx, server_rx, server_tx, client_rx, now_ns: int) -> None:
        """Record one completed round trip, every time in nanoseconds."""
        if not (client_tx and client_rx and server_rx and server_tx):
            return
        rtt = (client_rx - client_tx) - (server_tx - server_rx)
        skew = ((server_rx - client_tx) + (server_tx - client_rx)) // 2
        with self._lock:
            sync = self._syncs.setdefault(identifier, _Sync())
            sync.samples = (sync.samples + [(max(rtt, 0), skew)])[-SAMPLES_KEPT:]
            sync.updated_ns = now_ns

    def estimate(self, identifier: str) -> tuple[int, int, int] | None:
        """``(rtt_ns, skew_ns, measured_ns)`` once enough samples arrived, else ``None``."""
        with self._lock:
            sync = self._syncs.get(identifier)
            if sync is None or len(sync.samples) < SAMPLES_FOR_ESTIMATE:
                return None
            rtt, skew = min(sync.samples)
            return rtt, skew, sync.updated_ns
