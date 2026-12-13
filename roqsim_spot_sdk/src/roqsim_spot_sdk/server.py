"""The gRPC server: one TLS port, every service on it, a token checked on every call.

The SDK opens one channel per *authority* -- ``auth.spot.robot``, ``api.spot.robot`` and whatever the
directory lists for the rest -- all to the same address and port, so one server answers them all and
routes by method path. Each service is a subclass of the servicer ``bosdyn-api`` generates; an RPC a
subclass does not override keeps the generated default, gRPC ``UNIMPLEMENTED``, which the SDK raises
as ``UnimplementedError``.

**Threading.** Handlers run on gRPC worker threads and never touch ``model`` or ``data``: a read of
the simulation, and every change to it, is :meth:`Robot.on_physics` -- ``ctx.submit`` and a wait --
so it runs on the physics thread between steps (or in the driver's idle loop while paused).
"""

from __future__ import annotations

import functools
import logging
import threading
import time
from collections.abc import Callable
from concurrent import futures
from dataclasses import dataclass
from typing import Any

import grpc
from bosdyn.api import header_pb2

from .clock import RobotClock, TimeSync
from .kinematics import Frames
from .state import Auth, Estop, Leases

log = logging.getLogger(__name__)

#: Methods a client calls before it holds a token: the SDK authenticates, and reads the robot's id,
#: through the bootstrap authorities.
NO_TOKEN = frozenset(
    {
        "/bosdyn.api.AuthService/GetAuthToken",
        "/bosdyn.api.RobotIdService/GetRobotId",
    }
)

#: How long a handler waits for the physics thread (s); past it the request fails, never succeeds.
PHYSICS_TIMEOUT = 5.0


class Cancelled(Exception):
    """Work for the physics thread whose caller stopped waiting before it ran: it is not run."""


class Refused(Exception):
    """A request a served RPC cannot carry out and has no status of its own for: the response header
    says ``CODE_INVALID_REQUEST`` with this message, which the SDK raises as ``InvalidRequestError``."""


@dataclass(frozen=True)
class Service:
    """One served service, as the directory lists it."""

    name: str  # the SDK's default service name ("robot-state")
    type: str  # the proto's full service name ("bosdyn.api.RobotStateService")
    authority: str  # "<short>.spot.robot"
    add: Callable  # bosdyn-api's add_<X>Servicer_to_server
    servicer: Any


class Robot:
    """What every service shares: the clock, the state machines and the way to the simulation."""

    def __init__(self, *, ctx, entity: str, handle, auth: Auth, clock: RobotClock):
        self.ctx = ctx
        self.entity = entity
        self.spot = handle
        self.auth = auth
        self.clock = clock
        self.time_sync = TimeSync()
        self.leases = Leases()
        self.frames = Frames(handle)
        self.estop = Estop()
        #: Set by the power service: motor power as the robot reports it (see services/power.py).
        self.power = None
        self.services: list[Service] = []
        #: Physics-thread hooks a service adds: called by the plugin at each reset, before each
        #: step and after each step, in the order the services were made.
        self.reset_hooks: list[Callable] = []
        self.pre_step_hooks: list[Callable] = []
        self.post_step_hooks: list[Callable] = []

    def on_physics(self, fn: Callable, timeout: float = PHYSICS_TIMEOUT):
        """Run ``fn(ctx)`` on the physics thread and return what it returned (or raise what it
        raised); a run that neither steps nor idles within ``timeout`` raises ``TimeoutError``.

        Either ``fn`` runs and its caller gets its outcome, or it never runs: on a timeout the
        submitted work is cancelled before it starts, so a command a client was told failed is not
        carried out later. Work the physics thread has already started is waited for to the end.
        """
        lock = threading.Lock()
        started = cancelled = False

        def run(ctx):
            nonlocal started
            with lock:
                if cancelled:
                    log.info("spot_sdk_server: dropped a request whose client stopped waiting")
                    return None
                started = True
            return fn(ctx)

        future = self.ctx.submit(run)
        try:
            return future.result(timeout)
        except TimeoutError:
            with lock:
                if not started:
                    cancelled = True
                    raise
            return future.result(None)  # it started just as the wait ran out: finish it

    def timestamp(self, proto, robot_ns: int | None = None) -> None:
        """Fill a ``google.protobuf.Timestamp`` with robot time (now, unless given)."""
        proto.FromNanoseconds(self.clock.now_ns() if robot_ns is None else robot_ns)


def rpc(response_cls):
    """Wrap a servicer method: build the response, fill its header, turn a failure into a code.

    The method is called as ``method(self, request, response, context)`` and fills ``response``. A
    :class:`Refused` sets ``CODE_INVALID_REQUEST``; any other exception (the simulation did not answer
    in time, a defect) ``CODE_INTERNAL_SERVER_ERROR``, with the error's text -- a client never reads a
    success for a request that was not carried out.
    """

    def decorate(method):
        @functools.wraps(method)
        def wrapper(self, request, context):
            robot: Robot = self.robot
            received = robot.clock.now_ns()
            response = response_cls()
            code, message = header_pb2.CommonError.CODE_OK, ""
            try:
                method(self, request, response, context)
            except Refused as exc:
                code, message = header_pb2.CommonError.CODE_INVALID_REQUEST, str(exc)
            except Exception as exc:  # reported to the client, and logged here
                log.exception("spot_sdk_server: %s failed", method.__qualname__)
                code = header_pb2.CommonError.CODE_INTERNAL_SERVER_ERROR
                message = f"{type(exc).__name__}: {exc}"
            header = response.header
            if request.HasField("header"):
                header.request_header.CopyFrom(request.header)
            robot.timestamp(header.request_received_timestamp, received)
            robot.timestamp(header.response_timestamp)
            header.error.code = code
            header.error.message = message
            return response

        return wrapper

    return decorate


class TokenInterceptor(grpc.ServerInterceptor):
    """Refuse every call without a token this server issued, as ``UNAUTHENTICATED``."""

    def __init__(self, auth: Auth):
        self.auth = auth

        def deny(request, context):
            context.abort(
                grpc.StatusCode.UNAUTHENTICATED,
                "no valid user token: authenticate first (robot.authenticate)",
            )

        self._deny = grpc.unary_unary_rpc_method_handler(deny)

    def intercept_service(self, continuation, details):
        if details.method in NO_TOKEN:
            return continuation(details)
        value = dict(details.invocation_metadata or ()).get("authorization", "")
        token = value[len("Bearer ") :] if value.startswith("Bearer ") else ""
        if token and self.auth.valid(token):
            return continuation(details)
        return self._deny


def start(robot: Robot, *, bind: str, port: int, cert: bytes, key: bytes, workers: int = 16):
    """Start the server on ``bind:port`` with ``robot.services``; returns ``(server, port)``.

    Raises ``OSError`` naming the address when the port cannot be bound.
    """
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="spot-sdk"),
        interceptors=[TokenInterceptor(robot.auth)],
        options=[
            ("grpc.so_reuseport", 0),
            ("grpc.max_send_message_length", 100 * 1024 * 1024),
            ("grpc.max_receive_message_length", 100 * 1024 * 1024),
        ],
    )
    for service in robot.services:
        service.add(service.servicer, server)
    credentials = grpc.ssl_server_credentials([(key, cert)])
    try:
        bound = server.add_secure_port(f"{bind}:{port}", credentials)
    except RuntimeError as exc:  # grpcio raises this where an older one returned 0
        raise OSError(f"cannot bind {bind}:{port}: {exc}") from exc
    if not bound:
        raise OSError(f"cannot bind {bind}:{port}: the address is in use or not available here")
    server.start()
    return server, bound


def monotonic() -> float:
    """The wall clock the liveness timeouts run on."""
    return time.monotonic()
