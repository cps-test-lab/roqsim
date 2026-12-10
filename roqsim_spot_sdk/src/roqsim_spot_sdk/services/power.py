"""``power``: the leg motors, on and off, through ``spot_locomotion``'s handle.

``REQUEST_ON_MOTORS`` powers them holding the legs where they are (the robot stays sitting until a
stand); ``REQUEST_OFF_MOTORS`` cuts them, and the legs go limp. Each answers ``STATUS_IN_PROGRESS``
with a command id, and its feedback turns ``STATUS_SUCCESS`` once the physics thread applied it. Power
on is refused ``STATUS_ESTOPPED`` while the e-stop is not released, and its feedback turns
``STATUS_ESTOPPED`` where the e-stop stops between the request and the step. Requests for the robot's own
power, its payload ports or its radio are not simulated and refused ``CODE_INVALID_REQUEST``; fan
control and the safety-stop reset are not served (``UNIMPLEMENTED``).

:class:`PowerControl` is also what the e-stop and a safe power off act through: a ``CUT`` cuts the
motors at the next step, a ``SETTLE_THEN_CUT`` and a safe power off sit the robot first.
"""

from __future__ import annotations

import itertools
import threading

from bosdyn.api import power_pb2, power_service_pb2, power_service_pb2_grpc, robot_state_pb2

from .. import state
from ..server import Refused, Robot, Service, monotonic, rpc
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
        self._level = None  # the e-stop level at the last step
        self.posture = None  # the last posture read, published for other threads
        robot.pre_step_hooks.append(self._enforce_estop)
        robot.post_step_hooks.append(self._after_step)
        robot.reset_hooks.append(self._after_reset)

    # -- read from any thread -------------------------------------------------------------------
    def motors_on(self) -> bool:
        posture = self.posture
        return bool(posture and posture.motors)

    def motor_power_state(self) -> int:
        with self._lock:
            pending = [kind for kind, fut in self._commands.values() if not fut.done()]
        if "on" in pending:
            return PowerState.MOTOR_POWER_STATE_POWERING_ON
        if "off" in pending or self.settling:
            return PowerState.MOTOR_POWER_STATE_POWERING_OFF
        return (
            PowerState.MOTOR_POWER_STATE_ON
            if self.motors_on()
            else PowerState.MOTOR_POWER_STATE_OFF
        )

    # -- requests -------------------------------------------------------------------------------
    def command(self, on: bool) -> int:
        future = self.robot.ctx.submit(lambda _ctx: self._power(on))
        command_id = next(self._ids)
        with self._lock:
            self._commands[command_id] = ("on" if on else "off", future)
        return command_id

    def status(self, command_id: int) -> int:
        with self._lock:
            entry = self._commands.get(command_id)
        if entry is None:
            raise Refused(f"no power command {command_id} was issued by this robot")
        _kind, future = entry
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
    def _power(self, on: bool):
        # The worker thread checked the e-stop when it took the request; it may have lapsed since.
        if on and self.robot.estop.level(monotonic()) != state.NONE:
            raise Estopped("the e-stop is not released")
        self.posture = self.robot.spot.motor_power(on)
        return self.posture

    def safe_power_off(self) -> None:
        """Sit, then cut the motors (a safe power off and ``SETTLE_THEN_CUT``)."""
        if self.robot.spot.posture().motors:
            self.settling = True

    def _enforce_estop(self, ctx) -> None:
        # A stop acts when it arrives: a level that changes to CUT or SETTLE_THEN_CUT. A robot a
        # world starts standing, with no e-stop configured, stays up until one is and then lapses.
        level, previous = self.robot.estop.level(monotonic()), self._level
        self._level = level
        if level == previous or not self.robot.spot.posture().motors:
            return
        if level == state.CUT:
            self.settling = False
            self.posture = self.robot.spot.motor_power(False)
        elif level == state.SETTLE_THEN_CUT and not self.settling:
            self.safe_power_off()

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
        self._level = self.robot.estop.level(monotonic())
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
