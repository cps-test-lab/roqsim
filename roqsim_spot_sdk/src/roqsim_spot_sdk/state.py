"""The robot's own state machines -- who is logged in, who holds the body, whether it may move --
as plain Python, with no gRPC and no simulation, so every transition is testable on its own.

Each class is thread-safe: the server's handlers call it from gRPC worker threads, and the plugin
reads the e-stop level from the physics thread. Times are wall-clock seconds (``time.monotonic``):
lease staleness and e-stop timeouts are about whether a client is still talking, which is a wall
clock matter whatever the simulation's pacing.
"""

from __future__ import annotations

import ctypes
import secrets
import threading
import uuid
from dataclasses import dataclass, field

# -- auth ---------------------------------------------------------------------------------------


class Auth:
    """Credentials and the tokens issued for them.

    ``credentials`` ``None`` accepts any username and password; a mapping with ``username`` and
    ``password`` accepts only those. A token is a random opaque string this server issued (the SDK
    does not decode it); it lives as long as the server.
    """

    def __init__(self, credentials: dict | None = None):
        self.credentials = dict(credentials) if credentials else None
        self._lock = threading.Lock()
        self._tokens: dict[str, str] = {}

    def login(self, username: str, password: str) -> str | None:
        """A new token, or ``None`` for a login this server refuses."""
        if self.credentials is not None and (
            username != self.credentials.get("username")
            or password != self.credentials.get("password")
        ):
            return None
        if self.credentials is None and not username:
            return None
        return self._issue(username)

    def refresh(self, token: str) -> str | None:
        """A fresh token for one this server issued, else ``None``."""
        with self._lock:
            user = self._tokens.get(token)
        return None if user is None else self._issue(user)

    def valid(self, token: str) -> bool:
        with self._lock:
            return token in self._tokens

    def user_of(self, token: str) -> str:
        with self._lock:
            return self._tokens.get(token, "")

    def _issue(self, user: str) -> str:
        token = secrets.token_urlsafe(32)
        with self._lock:
            self._tokens[token] = user
        return token


# -- lease --------------------------------------------------------------------------------------

#: The one resource a Spot without an arm leases.
BODY = "body"
#: Wall seconds without a use or a retain after which the holder's lease is stale, and another client
#: may acquire it.
LEASE_STALE_SECONDS = 5.0


@dataclass(frozen=True)
class LeaseValue:
    resource: str
    epoch: str
    sequence: tuple[int, ...]
    client_names: tuple[str, ...] = ()


# Statuses, named as the protos name them so the services map them one to one.
OK = "STATUS_OK"
RESOURCE_ALREADY_CLAIMED = "STATUS_RESOURCE_ALREADY_CLAIMED"
INVALID_RESOURCE = "STATUS_INVALID_RESOURCE"
NOT_ACTIVE_LEASE = "STATUS_NOT_ACTIVE_LEASE"
INVALID_LEASE = "STATUS_INVALID_LEASE"
OLDER = "STATUS_OLDER"
REVOKED = "STATUS_REVOKED"
UNMANAGED = "STATUS_UNMANAGED"
WRONG_EPOCH = "STATUS_WRONG_EPOCH"


@dataclass
class LeaseState:
    """What :meth:`Leases.state` reports of the body."""

    lease: LeaseValue
    owner_client: str
    owner_user: str
    held: bool
    stale: bool
    stale_at: float  # wall time (monotonic) the holder goes stale


class Leases:
    """The body's lease: one epoch per server, a sequence advanced by every acquire and take."""

    def __init__(self, epoch: str | None = None):
        self.epoch = epoch or uuid.uuid4().hex
        self._lock = threading.Lock()
        self._sequence = 0
        self._owner: tuple[str, str] | None = None  # (client name, user)
        self._seen = 0.0

    def _current(self) -> LeaseValue:
        names = (self._owner[0],) if self._owner else ()
        return LeaseValue(BODY, self.epoch, (self._sequence,), names)

    def _stale(self, now: float) -> bool:
        return self._owner is not None and now - self._seen > LEASE_STALE_SECONDS

    def acquire(self, resource: str, client: str, user: str, now: float):
        """``(status, lease, (owner client, owner user))``: the lease, unless someone fresh holds it."""
        with self._lock:
            if resource != BODY:
                return INVALID_RESOURCE, None, None
            if self._owner is not None and not self._stale(now) and self._owner[0] != client:
                return RESOURCE_ALREADY_CLAIMED, self._current(), self._owner
            return OK, self._grant(client, user, now), self._owner

    def take(self, resource: str, client: str, user: str, now: float):
        """``(status, lease, owner)``: the lease, from whoever holds it."""
        with self._lock:
            if resource != BODY:
                return INVALID_RESOURCE, None, None
            return OK, self._grant(client, user, now), self._owner

    def _grant(self, client: str, user: str, now: float) -> LeaseValue:
        self._sequence += 1
        self._owner = (client, user)
        self._seen = now
        return self._current()

    def give_back(self, lease: LeaseValue) -> str:
        """Return a lease: only the current one, which leaves the body unowned."""
        with self._lock:
            if lease.resource != BODY:
                return INVALID_RESOURCE
            if self._owner is None or self._compare(lease) != OK:
                return NOT_ACTIVE_LEASE
            self._owner = None
            return OK

    def use(self, lease: LeaseValue | None, now: float) -> tuple[str, LeaseValue, tuple | None]:
        """Whether a request may act with ``lease``: ``(status, latest lease, owner)``.

        The current lease, a sublease of it (a longer sequence with the same prefix) and a newer one
        are accepted, and a use keeps the holder fresh; an older one, one of another epoch or for
        another resource, or one returned since, is refused.
        """
        with self._lock:
            if lease is None or not lease.resource or not lease.sequence:
                return INVALID_LEASE, self._current(), self._owner
            if lease.resource != BODY:
                return UNMANAGED, self._current(), self._owner
            if lease.epoch != self.epoch:
                return WRONG_EPOCH, self._current(), self._owner
            status = self._compare(lease)
            if status == OK and self._owner is None:
                status = REVOKED
            if status == OK:
                self._seen = now
            return status, self._current(), self._owner

    def _compare(self, lease: LeaseValue) -> str:
        if lease.sequence[0] > self._sequence:  # newer: the client advanced it itself
            self._sequence = lease.sequence[0]
            return OK
        return OK if lease.sequence[0] == self._sequence else OLDER

    def state(self, now: float) -> LeaseState:
        with self._lock:
            owner = self._owner or ("", "")
            return LeaseState(
                self._current(),
                owner[0],
                owner[1],
                self._owner is not None,
                self._stale(now),
                self._seen + LEASE_STALE_SECONDS,
            )


# -- e-stop -------------------------------------------------------------------------------------

#: E-stop levels, ordered by how much they stop: the system takes the most severe of its endpoints.
CUT = "ESTOP_LEVEL_CUT"
SETTLE_THEN_CUT = "ESTOP_LEVEL_SETTLE_THEN_CUT"
NONE = "ESTOP_LEVEL_NONE"
_SEVERITY = {NONE: 0, SETTLE_THEN_CUT: 1, CUT: 2}

SUCCESS = "STATUS_SUCCESS"
CONFIG_MISMATCH = "STATUS_CONFIG_MISMATCH"
ENDPOINT_MISMATCH = "STATUS_ENDPOINT_MISMATCH"
INVALID_ENDPOINT = "STATUS_INVALID_ENDPOINT"
INVALID_ID = "STATUS_INVALID_ID"
MOTORS_ON = "STATUS_MOTORS_ON"
ENDPOINT_UNKNOWN = "STATUS_ENDPOINT_UNKNOWN"
INCORRECT_CHALLENGE_RESPONSE = "STATUS_INCORRECT_CHALLENGE_RESPONSE"


def response_for(challenge: int) -> int:
    """The response a check-in must carry for ``challenge``: its bitwise complement, as a uint64."""
    return ctypes.c_ulonglong(~challenge).value


@dataclass
class EstopEndpointState:
    role: str
    unique_id: str
    name: str = ""
    timeout: float = 0.0
    cut_power_timeout: float | None = None
    registered: bool = False
    challenge: int = field(default_factory=lambda: secrets.randbits(64))
    level: str = CUT
    last_valid: float | None = None


class Estop:
    """The software e-stop: a configuration of endpoints, each checking in within its timeout.

    An endpoint is at the level it last checked in at, or ``CUT`` when it never checked in correctly
    or missed its timeout; the system is at the most severe level of its endpoints, and at ``CUT``
    with none configured -- the robot cannot be powered until a client stands ready to stop it.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.config_id = uuid.uuid4().hex
        self._endpoints: list[EstopEndpointState] = []

    def config(self) -> tuple[str, list[EstopEndpointState]]:
        with self._lock:
            return self.config_id, [EstopEndpointState(**vars(e)) for e in self._endpoints]

    def set_config(self, target_config_id: str, endpoints: list[dict], motors_on: bool) -> str:
        """Replace the configuration; ``endpoints`` are ``{role, name, timeout, cut_power_timeout}``."""
        with self._lock:
            if target_config_id != self.config_id:
                return INVALID_ID
            if motors_on:
                return MOTORS_ON
            self.config_id = uuid.uuid4().hex
            self._endpoints = [
                EstopEndpointState(
                    role=e.get("role", ""),
                    unique_id=uuid.uuid4().hex,
                    name=e.get("name", ""),
                    timeout=float(e.get("timeout", 0.0)),
                    cut_power_timeout=e.get("cut_power_timeout"),
                )
                for e in endpoints
            ]
            return SUCCESS

    def register(self, target_config_id: str, role: str, unique_id: str, new: dict):
        """Fill a configured endpoint slot with a client: ``(status, endpoint)``."""
        with self._lock:
            if target_config_id != self.config_id:
                return CONFIG_MISMATCH, None
            slot = next(
                (
                    e
                    for e in self._endpoints
                    if e.role == role and (not unique_id or e.unique_id == unique_id)
                ),
                None,
            )
            if slot is None:
                return ENDPOINT_MISMATCH, None
            timeout = float(new.get("timeout", 0.0))
            if timeout <= 0:
                return INVALID_ENDPOINT, None
            slot.name = new.get("name", slot.name)
            slot.timeout = timeout
            slot.cut_power_timeout = new.get("cut_power_timeout", slot.cut_power_timeout)
            slot.registered = True
            slot.level, slot.last_valid = CUT, None
            slot.challenge = secrets.randbits(64)
            return SUCCESS, EstopEndpointState(**vars(slot))

    def deregister(self, target_config_id: str, unique_id: str, motors_on: bool) -> str:
        with self._lock:
            if target_config_id != self.config_id:
                return CONFIG_MISMATCH
            slot = next((e for e in self._endpoints if e.unique_id == unique_id), None)
            if slot is None or not slot.registered:
                return ENDPOINT_MISMATCH
            if motors_on:
                return MOTORS_ON
            slot.registered = False
            slot.level, slot.last_valid = CUT, None
            return SUCCESS

    def check_in(self, unique_id: str, challenge: int, response: int, level: str, now: float):
        """``(status, next challenge)``; a correct check-in sets the endpoint's level."""
        with self._lock:
            slot = next(
                (e for e in self._endpoints if e.unique_id == unique_id and e.registered), None
            )
            if slot is None:
                return ENDPOINT_UNKNOWN, 0
            if challenge != slot.challenge or response != response_for(slot.challenge):
                return INCORRECT_CHALLENGE_RESPONSE, slot.challenge
            slot.level = level if level in _SEVERITY else CUT
            slot.last_valid = now
            slot.challenge = secrets.randbits(64)
            return OK, slot.challenge

    def _endpoint_level(self, e: EstopEndpointState, now: float) -> str:
        if not e.registered or e.last_valid is None or now - e.last_valid > e.timeout:
            return CUT
        return e.level

    def status(self, now: float) -> tuple[str, list[tuple[EstopEndpointState, str, float | None]]]:
        """The system level and, per endpoint, its level and the seconds since its last valid
        check-in (``None`` when it never had one)."""
        with self._lock:
            rows = [
                (
                    EstopEndpointState(**vars(e)),
                    self._endpoint_level(e, now),
                    None if e.last_valid is None else now - e.last_valid,
                )
                for e in self._endpoints
            ]
        if not rows:
            return CUT, rows
        level = max((r[1] for r in rows), key=_SEVERITY.__getitem__)
        return level, rows

    def level(self, now: float) -> str:
        return self.status(now)[0]
