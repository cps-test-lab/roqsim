"""Transport plugin: Boston Dynamics' Spot SDK services for a simulated Spot, over gRPC and TLS.

A program written with ``bosdyn-client`` for the real robot runs against the simulation with two
changes: where it connects, and which certificate it trusts::

    sdk = bosdyn.client.create_standard_sdk("MyClient", cert_resource_glob=<ca.pem>)
    robot = sdk.create_robot("127.0.0.1")
    robot.update_secure_channel_port(50443)
    robot.authenticate(username, password)       # any, unless the world pins them

Nest it under the Spot it serves; the robot's ``spot_locomotion`` (its manifest brings one) must come
first, which it does wherever the world lists this entry::

    - spawn_robot: {model: spot}
      name: robot
      components:
        - spot_sdk_server: {}

Config::

    spot_sdk_server:
      port: 50443            # TLS port; 0 takes a free one (endpoint `address` says which)
      bind: 127.0.0.1        # loopback; name another address to open it to that network
      credentials: null      # {username, password}: only those log in; null accepts any login
      certificate: null      # {cert, key, ca}: PEM files to serve and to trust (relative to the
                             #   world); null makes a CA and a *.spot.robot certificate once per user
                             #   under $XDG_DATA_HOME/roqsim/spot_sdk and reuses them

The first run starts as a Spot boots: sitting on the floor, the motors off, the e-stop not released.
Every later run starts sitting with the motors off; the e-stop, the lease and the clients' tokens
are the server's and keep their state across a reset, as they would on a robot. The motors are
never on while the e-stop is not released (``docs/spot_sdk.rst``), so a robot served here has no
standing start; a world that wants Spot walking from the reset leaves the server out.

The server starts in ``configure`` and stops in ``shutdown``: it lives exactly as long as the
simulation, and a port already in use fails the world's start naming it. It is ``transport_only``,
so a preview (``roqsim render``, the scene builder) never binds the port, and ``roqsim sim
--no-communication`` leaves it out.

What each service answers, from what in the simulation, and what it refuses: ``docs/spot_sdk.rst``.
The robot's clock is simulation time (:mod:`roqsim_spot_sdk.clock`).
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

from roqsim import endpoint
from roqsim.context import SimContext
from roqsim.plugin import Plugin

log = logging.getLogger(__name__)

DEFAULT_PORT = 50443
DEFAULT_BIND = "127.0.0.1"
_KEYS = ("port", "bind", "credentials", "certificate")
#: Keys a world might expect from ``spot_locomotion``, refused with why.
_REFUSED = {
    "start": "'start' is not a key: a robot the Spot SDK serves boots sitting with its motors off and "
    "its e-stop not released, as a Spot does; leave the server out for a standing start",
}


@dataclass
class ServerAddress:
    """Where the Spot SDK server listens and the certificate a client trusts.

    Attributes:
        host: the address it is bound to
        port: the TLS port
        ca: the CA certificate (PEM) a client passes as cert_resource_glob
    """

    host: str
    port: int
    ca: str


class SpotSdkServerPlugin(Plugin):
    transport_only = True
    requires_owner = True

    def __init__(self, config=None, *, name=None, entity=None, label=None):
        super().__init__(config, name=name, entity=entity, label=label)
        self.port = self.config.get("port", DEFAULT_PORT)
        self.bind = str(self.config.get("bind", DEFAULT_BIND))
        self.robot = None
        self._server = None
        self._address: ServerAddress | None = None
        self._watching: threading.Event | None = None

    def validate_config(self, config: dict) -> list[str]:
        errors = [
            _REFUSED.get(k, f"unknown key {k!r}; the keys are {', '.join(_KEYS)}")
            for k in config
            if k not in _KEYS
        ]
        port = config.get("port", DEFAULT_PORT)
        if not isinstance(port, int) or isinstance(port, bool) or not 0 <= port <= 65535:
            errors.append(f"'port' is a TCP port, 0..65535 (0: a free one), not {port!r}")
        creds = config.get("credentials")
        if creds is not None and (
            not isinstance(creds, dict)
            or set(creds) != {"username", "password"}
            or not all(isinstance(v, str) and v for v in creds.values())
        ):
            errors.append("'credentials' is {username, password}, both non-empty, or null")
        cert = config.get("certificate")
        if cert is not None and (not isinstance(cert, dict) or set(cert) != {"cert", "key", "ca"}):
            errors.append("'certificate' is {cert, key, ca}, three PEM files, or null")
        return errors

    # -- lifecycle --------------------------------------------------------------------------------
    def certificate_files(self):
        """The certificate, key and CA this server uses: the files its ``certificate:`` names, each
        resolved where its key resolves (:meth:`roqsim.plugin.Plugin.dir_for`), else ones made for
        it once."""
        from . import certs

        if self.config.get("certificate"):
            return certs.given(
                self.config["certificate"],
                Path(self.base_dir),
                dir_for=lambda key: self.dir_for(f"certificate.{key}"),
            )
        return certs.ensure_generated()

    def configure(self, ctx: SimContext) -> None:
        handle = (
            ctx.blackboard.get(f"spot:{self.entity}")
            if f"spot:{self.entity}" in ctx.blackboard
            else None
        )
        if handle is None:
            raise RuntimeError(
                f"spot_sdk_server ({self.entity}): no Spot controller to serve. Nest it under a "
                "Spot's spawn_robot whose spot_locomotion is listed before it (the spot model's "
                "manifest brings one); no 'spot:<entity>' handle was published"
            )
        # gRPC and bosdyn are imported here, not with the module: listing the plugins loads neither.
        from . import certs
        from .clock import RobotClock
        from .server import Robot, start
        from .services import all_services
        from .state import Auth

        files = self.certificate_files()
        for path in (files.cert, files.key, files.ca):
            if not path.is_file():
                raise RuntimeError(
                    f"spot_sdk_server ({self.entity}): certificate file {path} not found"
                )
        cert, key = files.cert.read_bytes(), files.key.read_bytes()
        robot = Robot(
            ctx=ctx,
            entity=self.entity,
            handle=handle,
            auth=Auth(self.config.get("credentials")),
            clock=RobotClock(),
        )
        robot.services = [make(robot) for make in all_services()]
        missing = [s.authority for s in robot.services if not certs.covers(cert, s.authority)]
        if missing:
            raise RuntimeError(
                f"spot_sdk_server ({self.entity}): {files.cert} does not cover "
                f"{', '.join(missing)}, names the SDK connects under (*.spot.robot); every "
                "handshake under them would fail"
            )
        self.robot = robot
        try:
            self._server, port = start(
                self.robot, bind=self.bind, port=int(self.port), cert=cert, key=key
            )
        except OSError as exc:
            raise RuntimeError(
                f"spot_sdk_server ({self.entity}): {exc}; set another `port:` (0 takes a free one)"
            ) from exc
        self._address = ServerAddress(self.bind, int(port), str(files.ca))
        # The e-stop's watch: a lapse is acted on even while nothing steps or asks.
        self._watching = threading.Event()
        threading.Thread(
            target=self.robot.power.watch,
            args=(self._watching,),
            name=f"spot-sdk-estop-{self.entity}",
            daemon=True,
        ).start()
        log.info(
            "spot_sdk_server (%s): serving the Spot SDK at %s:%d, %s\n"
            "  trust: create_standard_sdk(..., cert_resource_glob=%r)\n"
            "  then:  robot.update_secure_channel_port(%d)",
            self.entity,
            self.bind,
            port,
            "any credentials"
            if not self.config.get("credentials")
            else "the configured credentials",
            str(files.ca),
            port,
        )

    def on_reset(self, ctx: SimContext) -> None:
        if self.robot is None:
            return
        self.robot.clock.new_run()
        self.robot.spot.power_off_sitting()
        self.robot.frames.capture(ctx.data)
        for hook in self.robot.reset_hooks:
            hook(ctx)

    def pre_step(self, ctx: SimContext) -> None:
        if self.robot is not None:
            for hook in self.robot.pre_step_hooks:
                hook(ctx)

    def post_step(self, ctx: SimContext) -> None:
        if self.robot is not None:
            self.robot.clock.advance(ctx.sim_time)
            for hook in self.robot.post_step_hooks:
                hook(ctx)

    def shutdown(self, ctx: SimContext) -> None:
        if self._watching is not None:
            self._watching.set()
            self._watching = None
        if self._server is not None:
            self._server.stop(grace=1.0).wait(5.0)
            self._server = None

    @endpoint.out(name="address", ros2=None)
    def serving_at(self) -> ServerAddress:
        """Where the Spot SDK server listens, and the CA certificate a client trusts."""
        return self._address or ServerAddress(self.bind, 0, "")
