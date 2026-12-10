"""``power``: the leg motors, on and off, through ``spot_locomotion``'s handle.

``REQUEST_ON_MOTORS`` powers them holding the legs where they are (the robot stays sitting until a
stand); ``REQUEST_OFF_MOTORS`` cuts them, and the legs go limp. Each answers ``STATUS_IN_PROGRESS``
with a command id, and its feedback turns ``STATUS_SUCCESS`` once the physics thread applied it. Power
on is refused ``STATUS_ESTOPPED`` while the e-stop is not released, and its feedback turns
``STATUS_ESTOPPED`` where the e-stop stops between the request and the step. Requests for the robot's own
power, its payload ports or its radio are not simulated and refused ``CODE_INVALID_REQUEST``; fan
control and the safety-stop reset are not served (``UNIMPLEMENTED``).

:class:`PowerControl` is also what the e-stop and a safe power off act through. **A stop latches.**
Every stop the e-stop counts (a check-in at a stop level, an endpoint missing its timeout) is acted on
at the next step, or the next drain of a paused run, whatever the level is by then: ``CUT`` cuts the
motors, ``SETTLE_THEN_CUT`` and a safe power off sit the robot first. The motors then stay off until a
new power-on, and a power-on asked for before a stop is refused ``STATUS_ESTOPPED``, however soon the
e-stop is released again.
"""

from __future__ import annotations

import itertools
import threading

from bosdyn.api import power_pb2, power_service_pb2, power_service_pb2_grpc, robot_state_pb2

from .. import state
from ..server import PHYSICS_TIMEOUT, Cancelled, Refused, Robot, Service, monotonic, rpc
from . import lease

Request = power_pb2.PowerCommandRequest
PowerState = robot_state_pb2.PowerState


class Estopped(RuntimeError):
    """A power-on the e-stop stopped between the request and the step that would carry it out."""


class PowerControl:
    """Motor power as the robot reports it, and the stops that change it (physics-thread hooks)."""

    def __init__(self, robot: Robot):
        self.robot = robot
        self._lock = threading.Lock()
        self._ids = itertools.count(1)
        self._commands: dict[int, tuple[str, object]] = {}
        self.settling = False  # sitting before the motors are cut
        self._acted = state.Stops()  # the e-stop's stops already acted on
        self.posture = None  # the last posture read, published for other threads
        robot.pre_step_hooks.append(self.enforce)
        robot.post_step_hooks.append(self._after_step)
        robot.reset_hooks.append(self._after_reset)

    # -- read from any thread -------------------------------------------------------------------
    def motors_on(self) -> bool:
        posture = self.posture
        return bool(posture and posture.motors)

    def motor_power_state(self, posture=None) -> int:
        """The motor power the robot reports; ``posture`` read from the model on the physics thread,
        else the one the last step or command left."""
        with self._lock:
            pending = [kind for kind, fut, _ in self._commands.values() if not fut.done()]
        if "on" in pending:
            return PowerState.MOTOR_POWER_STATE_POWERING_ON
        if "off" in pending or self.settling:
            return PowerState.MOTOR_POWER_STATE_POWERING_OFF
        on = posture.motors if posture is not None else self.motors_on()
        return PowerState.MOTOR_POWER_STATE_ON if on else PowerState.MOTOR_POWER_STATE_OFF

    # -- requests -------------------------------------------------------------------------------
    #: Power commands remembered for their feedback; the oldest finished ones are forgotten.
    KEPT = 64

    def command(self, on: bool) -> int:
        asked = self.robot.estop.stops(monotonic())  # a stop after this refuses the power-on
        sent = monotonic()
        future = self.robot.ctx.submit(lambda _ctx: self._power(on, asked, sent))
        command_id = next(self._ids)
        with self._lock:
            self._commands[command_id] = ("on" if on else "off", future, monotonic())
            finished = [i for i, (_, f, _) in self._commands.items() if f.done()]
            for i in finished[: max(0, len(self._commands) - self.KEPT)]:
                del self._commands[i]
        return command_id

    def status(self, command_id: int) -> int:
        with self._lock:
            entry = self._commands.get(command_id)
        if entry is None:
            raise Refused(f"no power command {command_id} was issued by this robot")
        _kind, future, _ = entry
        if not future.done():
            return power_pb2.STATUS_IN_PROGRESS
        try:
            future.result(0)
        except Estopped:
            return power_pb2.STATUS_ESTOPPED
        except Exception:
            return power_pb2.STATUS_INTERNAL_ERROR
        return power_pb2.STATUS_SUCCESS

    # -- physics thread -------------------------------------------------------------------------
    def _power(self, on: bool, asked: state.Stops, sent: float):
        # A command the physics thread reaches only after PHYSICS_TIMEOUT is dropped, as every
        # other request is (server.Robot.on_physics): a client has given up on it by then.
        if monotonic() - sent > PHYSICS_TIMEOUT:
            raise Cancelled("the simulation did not run the power command in time")
        # The worker thread checked the e-stop when it took the request; it may have stopped since,
        # and been released again.
        self.enforce()
        if on and (
            self.robot.estop.level(monotonic()) != state.NONE
            or self.robot.estop.stops(monotonic()).total > asked.total
        ):
            raise Estopped("the e-stop stopped the robot after the power-on was asked for")
        self.posture = self.robot.spot.motor_power(on)
        return self.posture

    def safe_power_off(self) -> None:
        """Sit, then cut the motors (a safe power off and ``SETTLE_THEN_CUT``)."""
        if self.robot.spot.posture().motors:
            self.settling = True

    def enforce(self, ctx=None) -> None:
        """Act on every stop not acted on yet (physics thread): cut, or sit then cut, the motors.

        A robot a world starts standing, with no e-stop configured, stays up: being at CUT is not a
        stop; a stop is what an endpoint asks for or misses.
        """
        stops = self.robot.estop.stops(monotonic())
        cut = stops.cuts > self._acted.cuts
        settle = stops.settles > self._acted.settles
        self._acted = stops
        if not (cut or settle):
            return
        posture = self.robot.spot.posture()
        if posture.motors and cut:
            self.settling = False
            posture = self.robot.spot.motor_power(False)
        elif posture.motors and not self.settling:
            self.safe_power_off()
        self.posture = posture

    def stop_pending(self) -> bool:
        """Whether the e-stop counted a stop not acted on yet (any thread)."""
        return self.robot.estop.stops(monotonic()).total > self._acted.total

    def watch(self, stop: threading.Event, period: float = 0.05) -> None:
        """Until ``stop``: hand every stop not acted on yet to the physics thread.

        The e-stop notices a lapse only when something reads it; this does, every ``period``, and
        posts :meth:`enforce`, which the next step -- or a paused run's next drain -- runs. Its own
        thread, started and stopped with the server.
        """
        posted = None
        while not stop.wait(period):
            stops = self.robot.estop.stops(monotonic())
            if stops.total > self._acted.total and stops != posted:
                posted = stops
                self.robot.ctx.post(self.enforce)

    def _after_step(self, ctx) -> None:
        spot = self.robot.spot
        posture = spot.posture()
        if self.settling:
            if not posture.motors:
                self.settling = False
            elif posture.mode not in ("sitting", "sat"):
                posture = spot.sit()
            elif posture.sitting:
                posture = spot.motor_power(False)
                self.settling = False
        self.posture = posture

    def _after_reset(self, ctx) -> None:
        self.settling = False
        # A reset places the robot afresh; a stop counted before it is not carried into the new run.
        self._acted = self.robot.estop.stops(monotonic())
        self.posture = self.robot.spot.posture()


class PowerServicer(power_service_pb2_grpc.PowerServiceServicer):
    def __init__(self, robot: Robot):
        self.robot = robot

    @rpc(power_pb2.PowerCommandResponse)
    def PowerCommand(self, request, response, context):
        if not lease.check(self.robot, request.lease, response.lease_use_result):
            response.status = power_pb2.STATUS_UNKNOWN
            return
        if request.request == Request.REQUEST_ON_MOTORS:
            if self.robot.estop.level(monotonic()) != state.NONE:
                response.status = power_pb2.STATUS_ESTOPPED
                return
            on = True
        elif request.request == Request.REQUEST_OFF_MOTORS:
            on = False
        else:
            raise Refused(
                f"{Request.Request.Name(request.request)} is not simulated: roqsim powers the leg "
                "motors on and off only"
            )
        response.power_command_id = self.robot.power.command(on)
        response.status = power_pb2.STATUS_IN_PROGRESS

    @rpc(power_pb2.PowerCommandFeedbackResponse)
    def PowerCommandFeedback(self, request, response, context):
        response.status = self.robot.power.status(request.power_command_id)


def service(robot: Robot) -> Service:
    robot.power = PowerControl(robot)
    return Service(
        name="power",
        type=power_service_pb2.DESCRIPTOR.services_by_name["PowerService"].full_name,
        authority="power.spot.robot",
        add=power_service_pb2_grpc.add_PowerServiceServicer_to_server,
        servicer=PowerServicer(robot),
    )
