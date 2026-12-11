"""``robot-command``: stand, sit, walk at a velocity until an end time, stop, and power off safely.

Carried out through ``spot_locomotion``'s handle; what the feedback reports is read from the model
(:class:`roqsim_quadruped.handle.Posture`), never from what was asked:

- mobility ``stand_request``: ``STATUS_IS_STANDING`` once the policy walks and the body stands;
- mobility ``sit_request``: ``STATUS_IS_SITTING`` once the sit pose is reached;
- mobility ``se2_velocity_request``: a velocity in ``body``, ``flat_body``, ``odom`` or ``vision``
  (the last two turned into the body frame every step), held until its ``end_time`` in robot time,
  then ``STATUS_COMMAND_TIMED_OUT``; ``MobilityParams.vel_limit`` clamps it, as does the policy's
  trained range (``spot_locomotion``'s ``max_*_vel``);
- mobility or full-body ``stop_request``: the velocity drops to zero, standing;
- full-body ``safe_power_off_request``: sit, then cut the motors.

A newer command overrides the one running (``STATUS_COMMAND_OVERRIDDEN``), as does a power cut.

Refused, as the SDK expects: ``STATUS_UNSUPPORTED`` (``UnsupportedError``) for what the simulation
cannot do -- the arm and the gripper, ``se2_trajectory``, ``stance``, ``follow_arm``, ``freeze``,
``selfright``, the battery-change pose, payload estimation, constrained manipulation, joint control,
and mobility params asking for a body offset or rotation, a gait other than trot, stairs mode on,
or an external force; ``STATUS_NOT_POWERED_ON`` (the motors off, or the e-stop not released),
``STATUS_NO_TIMESYNC`` (an end time against an unknown clock), ``STATUS_EXPIRED`` (an end time already past), ``STATUS_UNKNOWN_FRAME`` and
``STATUS_INVALID_REQUEST`` (a velocity without an end time). Defaults the robot applies and the
simulation does not -- obstacle avoidance, stair detection, terrain and swing parameters, slew-rate
limits -- are accepted and not carried out (``docs/spot_sdk.rst``). ``ClearBehaviorFault`` answers
``STATUS_NOT_CLEARED``: no behaviour faults are simulated.
"""

from __future__ import annotations

import itertools
import math
import threading
from dataclasses import dataclass

from bosdyn.api import (
    basic_command_pb2,
    robot_command_pb2,
    robot_command_service_pb2,
    robot_command_service_pb2_grpc,
)
from bosdyn.api.spot import robot_command_pb2 as spot_command_pb2

from ..kinematics import heading
from ..server import Refused, Robot, Service, rpc
from . import lease

Response = robot_command_pb2.RobotCommandResponse
FB = basic_command_pb2.RobotCommandFeedbackStatus
#: Commands a power cut does not end: they stop the robot, or power it off.
POWERED_OFF_KINDS = ("safe_power_off", "full_stop", "stop")
FRAMES = ("body", "flat_body", "odom", "vision")
#: Gaits the policy walks: AUTO lets the robot choose, and it trots.
GAITS = {
    spot_command_pb2.HINT_UNKNOWN,
    spot_command_pb2.HINT_AUTO,
    spot_command_pb2.HINT_TROT,
    spot_command_pb2.HINT_SPEED_SELECT_TROT,
}


class Unsupported(Exception):
    pass


class Rejected(Exception):
    """A command refused with one of the response's statuses."""

    def __init__(self, status, message: str):
        super().__init__(message)
        self.status = status


@dataclass
class Record:
    kind: str  # stand | sit | velocity | stop | full_stop | safe_power_off
    overridden: bool = False
    until: float | None = None  # sim time a velocity ends, set on the physics thread
    end_ns: int | None = None  # its end in robot time, as the request gave it
    frame: str = "body"
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)  # in ``frame``


def _identity_pose(pose) -> bool:
    p, q = pose.position, pose.rotation
    still = max(abs(p.x), abs(p.y), abs(p.z)) < 1e-6
    unit = (q.w, q.x, q.y, q.z) == (0, 0, 0, 0) or (
        abs(abs(q.w) - 1.0) < 1e-6 and max(abs(q.x), abs(q.y), abs(q.z)) < 1e-6
    )
    return still and unit


def check_params(any_params) -> spot_command_pb2.MobilityParams | None:
    """The mobility params, refused (:class:`Unsupported`) where the simulation cannot honour them."""
    if not any_params.type_url:
        return None
    params = spot_command_pb2.MobilityParams()
    if not any_params.Unpack(params):
        raise Unsupported(f"mobility params of type {any_params.type_url} are not Spot's")
    if params.HasField("body_control"):
        which = params.body_control.WhichOneof("param")
        if which == "base_offset_rt_footprint":
            if not all(
                _identity_pose(pt.pose)
                for pt in params.body_control.base_offset_rt_footprint.points
            ):
                raise Unsupported("a body height or orientation offset is not simulated")
        elif which is not None:
            raise Unsupported(f"body_control {which} is not simulated")
    if params.locomotion_hint not in GAITS:
        name = spot_command_pb2.LocomotionHint.Name(params.locomotion_hint)
        raise Unsupported(f"locomotion hint {name} is not simulated: the policy trots")
    if params.stair_hint or params.stairs_mode == spot_command_pb2.MobilityParams.STAIRS_MODE_ON:
        raise Unsupported("stairs mode is not simulated")
    if params.HasField("external_force_params"):
        raise Unsupported("external force params are not simulated")
    return params


def _clamp(velocity, params) -> tuple[float, float, float]:
    vx, vy, wz = velocity
    if params is not None and params.HasField("vel_limit"):
        limit = params.vel_limit
        if limit.HasField("max_vel"):
            hi = limit.max_vel
            vx, vy, wz = min(vx, hi.linear.x), min(vy, hi.linear.y), min(wz, hi.angular)
        if limit.HasField("min_vel"):
            lo = limit.min_vel
            vx, vy, wz = max(vx, lo.linear.x), max(vy, lo.linear.y), max(wz, lo.angular)
    return vx, vy, wz


class Commands:
    """The commands issued, the one running, and the per-step work a velocity in odom needs."""

    def __init__(self, robot: Robot):
        self.robot = robot
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self.records: dict[int, Record] = {}
        self.active: int | None = None
        robot.pre_step_hooks.append(self._steer)
        robot.reset_hooks.append(self._reset)
        robot.power.ended_hooks.append(self._ended)

    # physics thread ----------------------------------------------------------------------------
    def issue(self, record: Record) -> int:
        spot = self.robot.spot
        if record.kind == "stand":
            spot.stand()
        elif record.kind == "sit":
            spot.sit()
        elif record.kind in ("stop", "full_stop"):
            spot.drive(0.0, 0.0, 0.0)
        elif record.kind == "velocity":
            self._drive(record)
        elif record.kind == "safe_power_off":
            self.robot.power.safe_power_off()
        with self._lock:
            if self.active is not None:
                self.records[self.active].overridden = True
            command_id = next(self._ids)
            self.records[command_id] = record
            self.active = command_id
            for old in list(self.records)[: max(0, len(self.records) - self.KEPT)]:
                del self.records[old]  # the oldest, long overridden: their feedback is forgotten
        return command_id

    #: Commands remembered for their feedback; older ones answer as unknown.
    KEPT = 256

    def _drive(self, record: Record) -> None:
        vx, vy, wz = record.velocity
        if record.frame in ("odom", "vision"):
            _, rot = self.robot.frames.body_in_odom(self.robot.ctx.data)
            yaw = heading(rot)
            c, s = math.cos(yaw), math.sin(yaw)
            vx, vy = c * vx + s * vy, -s * vx + c * vy
        self.robot.spot.drive(vx, vy, wz, until=record.until)

    def _ended(self, by_power_on: bool) -> None:
        """The motors were cut, or a power-on ended a sit before the cut: the command running is over,
        but for a stop or a safe power off a cut carries out."""
        with self._lock:
            if self.active is None:
                return
            record = self.records[self.active]
            if by_power_on or record.kind not in POWERED_OFF_KINDS:
                record.overridden = True
                self.active = None

    def _steer(self, ctx) -> None:
        active = self.active
        if active is None:
            return
        record = self.records[active]
        if record.kind in POWERED_OFF_KINDS:
            return
        if not self.robot.spot.posture().motors:
            # A power cut overrides the command running: it stays overridden once the motors are
            # back, and a velocity is not steered again.
            with self._lock:
                record.overridden = True
                if self.active == active:
                    self.active = None
            return
        if record.kind == "velocity" and record.frame in ("odom", "vision"):
            if record.until is not None and ctx.sim_time < record.until:
                self._drive(record)

    def _reset(self, ctx) -> None:
        with self._lock:
            for record in self.records.values():
                record.overridden = True
            self.active = None

    def feedback(self, command_id: int, ctx, out) -> None:
        record = self.records.get(command_id)
        if record is None:
            raise Refused(f"no robot command {command_id} was issued by this robot")
        posture = self.robot.spot.posture()
        ended = record.overridden or (not posture.motors and record.kind not in POWERED_OFF_KINDS)
        status = FB.STATUS_COMMAND_OVERRIDDEN if ended else FB.STATUS_PROCESSING
        if record.kind in ("safe_power_off", "full_stop"):
            full = out.full_body_feedback
            full.status = status
            if record.kind == "full_stop":
                full.stop_feedback.SetInParent()
            else:
                done = not posture.motors and not self.robot.power.settling
                full.safe_power_off_feedback.status = (
                    basic_command_pb2.SafePowerOffCommand.Feedback.STATUS_POWERED_OFF
                    if done
                    else basic_command_pb2.SafePowerOffCommand.Feedback.STATUS_IN_PROGRESS
                )
            return
        mobility = out.synchronized_feedback.mobility_command_feedback
        if record.kind == "velocity" and not ended and ctx.sim_time >= record.until - 1e-9:
            status = FB.STATUS_COMMAND_TIMED_OUT
        mobility.status = status
        if record.kind == "stand":
            stand = mobility.stand_feedback
            if posture.standing:
                stand.status = basic_command_pb2.StandCommand.Feedback.STATUS_IS_STANDING
                stand.standing_state = basic_command_pb2.StandCommand.Feedback.STANDING_CONTROLLED
            else:
                stand.status = basic_command_pb2.StandCommand.Feedback.STATUS_IN_PROGRESS
        elif record.kind == "sit":
            mobility.sit_feedback.status = (
                basic_command_pb2.SitCommand.Feedback.STATUS_IS_SITTING
                if posture.sitting
                else basic_command_pb2.SitCommand.Feedback.STATUS_IN_PROGRESS
            )
        elif record.kind == "velocity":
            mobility.se2_velocity_feedback.SetInParent()
        else:
            mobility.stop_feedback.SetInParent()


class RobotCommandServicer(robot_command_service_pb2_grpc.RobotCommandServiceServicer):
    def __init__(self, robot: Robot):
        self.robot = robot
        self.commands = Commands(robot)

    def _parse(self, request) -> Record:
        command = request.command
        which = command.WhichOneof("command")
        if which == "full_body_command":
            full = command.full_body_command
            kind = full.WhichOneof("command")
            if kind == "stop_request":
                return Record("full_stop")
            if kind == "safe_power_off_request":
                return Record("safe_power_off")
            if kind is None:
                raise Rejected(Response.STATUS_INVALID_REQUEST, "the full-body command is empty")
            raise Unsupported(f"full-body {kind} is not simulated")
        if which != "synchronized_command":
            raise Rejected(Response.STATUS_INVALID_REQUEST, "the robot command is empty")
        sync = command.synchronized_command
        if sync.HasField("arm_command") or sync.HasField("gripper_command"):
            raise Unsupported("this Spot has no arm or gripper")
        if not sync.HasField("mobility_command"):
            raise Rejected(Response.STATUS_INVALID_REQUEST, "the synchronized command is empty")
        mobility = sync.mobility_command
        params = check_params(mobility.params)
        kind = mobility.WhichOneof("command")
        if kind == "stand_request":
            return Record("stand")
        if kind == "sit_request":
            return Record("sit")
        if kind == "stop_request":
            return Record("stop")
        if kind == "se2_velocity_request":
            return self._velocity(request, mobility.se2_velocity_request, params)
        if kind is None:
            raise Rejected(Response.STATUS_INVALID_REQUEST, "the mobility command is empty")
        raise Unsupported(f"mobility {kind} is not simulated")

    def _velocity(self, request, vel, params) -> Record:
        frame = vel.se2_frame_name or "body"
        if frame not in FRAMES:
            raise Rejected(
                Response.STATUS_UNKNOWN_FRAME,
                f"frame {frame!r} is not one of {', '.join(FRAMES)}",
            )
        if not vel.HasField("end_time"):
            raise Rejected(Response.STATUS_INVALID_REQUEST, "a velocity command needs an end_time")
        if not self.robot.time_sync.known(request.clock_identifier):
            raise Rejected(
                Response.STATUS_NO_TIMESYNC,
                "the end time is in a clock this robot has not synced with (time-sync first)",
            )
        end_ns = vel.end_time.ToNanoseconds()
        if end_ns <= self.robot.clock.now_ns():
            raise Rejected(Response.STATUS_EXPIRED, "the end time has already passed")
        asked = (vel.velocity.linear.x, vel.velocity.linear.y, vel.velocity.angular)
        velocity = _clamp(asked, params)
        if not all(math.isfinite(v) for v in (*asked, *velocity)):
            raise Rejected(
                Response.STATUS_INVALID_REQUEST, "a velocity and its limits must be finite"
            )
        return Record(
            "velocity",
            end_ns=end_ns,
            frame=frame,
            velocity=tuple(float(v) for v in velocity),
        )

    @rpc(robot_command_pb2.RobotCommandResponse)
    def RobotCommand(self, request, response, context):
        if not lease.check(self.robot, request.lease, response.lease_use_result):
            return
        try:
            record = self._parse(request)
        except Unsupported as exc:
            response.status, response.message = Response.STATUS_UNSUPPORTED, str(exc)
            return
        except Rejected as exc:
            response.status, response.message = exc.status, str(exc)
            return

        def apply(ctx):
            self.robot.power.enforce()
            needs_power = record.kind in ("stand", "sit", "velocity")
            if needs_power and not self.robot.spot.posture().motors:
                return "not powered"
            if needs_power and not self.robot.power.released():
                return "estopped"  # the motors are on their way off: a sit before the cut
            if needs_power and self.robot.power.settling:
                return "powering off"  # a safe power off sits the robot, then cuts the motors
            if record.end_ns is not None:
                # Here, not on the worker: a reset in between moves the robot clock's run offset.
                record.until = self.robot.clock.sim_time_of(record.end_ns)
                if record.until <= ctx.sim_time:
                    return "expired"
            return self.commands.issue(record)

        command_id = self.robot.on_physics(apply)
        if command_id == "not powered":
            response.status = Response.STATUS_NOT_POWERED_ON
            response.message = "the motors are off: power them on first"
            return
        if command_id == "estopped":
            response.status = Response.STATUS_NOT_POWERED_ON
            response.message = "the e-stop is not released: the motors are being cut"
            return
        if command_id == "powering off":
            response.status = Response.STATUS_NOT_POWERED_ON
            response.message = "the motors are powering off: the robot sits, then they are cut"
            return
        if command_id == "expired":
            response.status = Response.STATUS_EXPIRED
            response.message = "the end time passed before the robot could act on it"
            return
        response.status = Response.STATUS_OK
        response.robot_command_id = command_id

    @rpc(robot_command_pb2.RobotCommandFeedbackResponse)
    def RobotCommandFeedback(self, request, response, context):
        fb = self.robot.on_physics(lambda ctx: self._feedback(request.robot_command_id, ctx))
        response.feedback.CopyFrom(fb)

    def _feedback(self, command_id, ctx):
        out = robot_command_pb2.RobotCommandFeedback()
        self.commands.feedback(command_id, ctx, out)
        return out

    @rpc(robot_command_pb2.ClearBehaviorFaultResponse)
    def ClearBehaviorFault(self, request, response, context):
        if not lease.check(self.robot, request.lease, response.lease_use_result):
            return
        response.status = robot_command_pb2.ClearBehaviorFaultResponse.STATUS_NOT_CLEARED


def service(robot: Robot) -> Service:
    return Service(
        name="robot-command",
        type=robot_command_service_pb2.DESCRIPTOR.services_by_name["RobotCommandService"].full_name,
        authority="command.spot.robot",
        add=robot_command_service_pb2_grpc.add_RobotCommandServiceServicer_to_server,
        servicer=RobotCommandServicer(robot),
    )
