"""A running Spot world with the SDK server on a free port, and a ``bosdyn-client`` robot for it.

The world steps on a thread of its own, paced in realtime as ``roqsim sim`` paces it (the robot's
clock is simulation time, and the client's time sync assumes it keeps pace); ``pause()`` idles it as
the runner does while paused.
"""

from __future__ import annotations

# `roqsim` selects MuJoCo's GL backend on import, so it comes first.
import roqsim  # noqa: F401, I001
import os  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from roqsim.config import load_config_from_dict  # noqa: E402
from roqsim.engine import Engine  # noqa: E402
from roqsim_quadruped.policy import DEFAULT_POLICY  # noqa: E402

POLICY = os.environ.get("SPOT_POLICY_PATH") or str(DEFAULT_POLICY)
HAVE_POLICY = Path(POLICY).exists()
NO_POLICY = f"no Spot policy at {POLICY}: python -m roqsim_quadruped.policy.fetch_policy"


def world(server: dict | None = None, *, cameras: bool = False, **loco) -> dict:
    """A Spot with the SDK server under it; without ``cameras`` the stations are left out."""
    components = [{"spot_locomotion": loco}] if loco else []
    components.append({"spot_sdk_server": {"port": 0, **(server or {})}})
    spawn = {"model": "spot"}
    if not cameras:
        # The manifest's lidar and cameras cost nothing here, but a test that reads no image need
        # not depend on GL: switch the stations off.
        components[:0] = [
            {"spawn_sensor": {}, "name": s, "enabled": False}
            for s in ("frontleft", "frontright", "left", "right", "back")
        ]
    return {
        "sim": {"timestep": 0.002},
        "components": [{"spawn_robot": spawn, "name": "robot", "components": components}],
    }


class RunningWorld:
    def __init__(self, doc: dict):
        self.engine = Engine(load_config_from_dict(doc, base_dir=Path(".")))
        self.engine.ctx.seed = 1
        self.engine.setup()
        self.engine.reset()
        self.server = next(p for p in self.engine.plugins if p.address == "robot.spot_sdk_server")
        self.port = self.server.serving_at().port
        self.ca = self.server.serving_at().ca
        self._paused = threading.Event()
        self._frozen = threading.Event()
        self._stop = threading.Event()
        self._reset = threading.Event()
        self.error: BaseException | None = None
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        # Paced against the wall clock, making up what a late step lost: a stepping thread beside
        # the test's own sleeps more coarsely than the main thread `roqsim sim` steps in, and
        # roqsim's Pacer abandons the deficit, so sim time would fall behind the wall clock by
        # about a seventh and every client's time sync with it.
        dt = self.engine.ctx.dt
        start, steps = time.perf_counter(), 0
        try:
            while not self._stop.is_set():
                if self._reset.is_set():
                    self.engine.reset()
                    self._reset.clear()
                if self._frozen.is_set():  # neither steps nor drains: a stalled simulator
                    time.sleep(0.005)
                    start, steps = time.perf_counter(), 0
                    continue
                if self._paused.is_set():
                    self.engine.idle()
                    time.sleep(0.005)
                    start, steps = time.perf_counter(), 0
                    continue
                ahead = start + steps * dt - time.perf_counter()
                if ahead > 0:
                    time.sleep(ahead)
                self.engine.step()
                steps += 1
        except BaseException as exc:  # surfaced by close()
            self.error = exc

    @property
    def spot(self):
        return self.engine.ctx.blackboard.get("spot:robot")

    def on_physics(self, fn, timeout: float = 5.0):
        return self.engine.ctx.submit(fn).result(timeout)

    def pause(self) -> None:
        """Stop stepping; returns once the step in flight, if any, has ended."""
        self._paused.set()
        time.sleep(0.05)

    def resume(self) -> None:
        self._paused.clear()

    def freeze(self) -> None:
        """Neither step nor drain: what a client meets when the simulator stalls."""
        self._frozen.set()
        time.sleep(0.05)

    def thaw(self) -> None:
        self._frozen.clear()

    def reset(self) -> None:
        self._reset.set()
        while self._reset.is_set():
            time.sleep(0.01)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(10)
        self.engine.shutdown()
        if self.error is not None:
            raise self.error


def sdk_robot(running: RunningWorld, *, name: str = "roqsim-test", authenticate=("user", "pw")):
    """A ``bosdyn.client`` robot for the running world, authenticated unless told otherwise."""
    import bosdyn.client

    sdk = bosdyn.client.create_standard_sdk(name, cert_resource_glob=running.ca)
    robot = sdk.create_robot("127.0.0.1")
    robot.update_secure_channel_port(running.port)
    if authenticate:
        robot.authenticate(*authenticate)
    return robot


class Session:
    """A client holding the lease and the e-stop, the motors on."""

    def __init__(self, running):
        from bosdyn.client.estop import EstopClient, EstopEndpoint, EstopKeepAlive
        from bosdyn.client.lease import LeaseClient, LeaseKeepAlive
        from bosdyn.client.robot_command import RobotCommandClient

        self.running = running
        self.robot = sdk_robot(running)
        self.robot.time_sync.wait_for_sync(timeout_sec=10)
        endpoint = EstopEndpoint(
            self.robot.ensure_client(EstopClient.default_service_name), "test", 9.0
        )
        endpoint.force_simple_setup()
        self.endpoint = endpoint
        self.estop = EstopKeepAlive(endpoint)
        self.lease = LeaseKeepAlive(
            self.robot.ensure_client(LeaseClient.default_service_name), must_acquire=True
        )
        self.command = self.robot.ensure_client(RobotCommandClient.default_service_name)
        end = time.monotonic() + 5
        while self.robot.is_estopped() and time.monotonic() < end:
            time.sleep(0.05)
        self.robot.power_on(timeout_sec=10)

    def stand(self) -> None:
        from bosdyn.client.robot_command import blocking_stand

        blocking_stand(self.command, timeout_sec=10)

    def close(self):
        self.lease.shutdown()
        self.estop.shutdown()
