"""``robot-state``: the robot as the model has it, read on the physics thread at the request.

``GetRobotState`` answers with:

- ``power_state``: the leg motors (``POWERING_ON``/``POWERING_OFF`` while a change is pending), the
  robot itself on, shore power off, and a locomotion charge of 100 %;
- ``battery_states``: one battery, ``simulated``, at 100 % and never draining;
- ``estop_states``: the software e-stop (``ESTOPPED`` unless the e-stop system is at
  ``ESTOP_LEVEL_NONE``) and a hardware e-stop that is never pressed;
- ``kinematic_state``: the twelve leg joints under the API's names (``fl.hx`` ... ``hr.kn``) with
  position, velocity and load (the actuator's force), the frames ``body``, ``odom``, ``vision``,
  ``flat_body`` and ``gpe`` (:mod:`roqsim_spot_sdk.kinematics`), and the body's velocity in ``odom``
  and ``vision``;
- ``foot_state``: each foot's position in ``body`` and whether it touches anything;
- no faults, and no ``manipulator_state`` (this Spot has no arm, so ``robot.has_arm()`` is false).

Who holds the lease is the lease service's to say (``ListLeases``), as on the robot. Metrics, the
hardware configuration and the link model are not served (``UNIMPLEMENTED``).
"""

from __future__ import annotations

import numpy as np
from bosdyn.api import (
    robot_state_pb2,
    robot_state_service_pb2,
    robot_state_service_pb2_grpc,
)

from .. import state
from ..kinematics import fill_velocity, quat_mat
from ..server import Robot, Service, monotonic, rpc

RS = robot_state_pb2


def api_joint_name(name: str) -> str:
    """``fl_hx`` -> ``fl.hx``: the name the Spot API gives a leg joint."""
    leg, joint = name.split("_", 1)
    return f"{leg}.{joint}"


def fill_state(robot: Robot, ctx, out) -> None:
    """Fill a ``RobotState`` from the model (physics thread)."""
    data = ctx.data
    start = ctx.step_start  # joint state at the instant of data's poses (One instant per step)
    spot = robot.spot
    now = robot.clock.now_ns()

    power = out.power_state
    power.timestamp.FromNanoseconds(now)
    robot.power.enforce()  # a stop not acted on yet is, before the state says the motors are on
    power.motor_power_state = robot.power.motor_power_state(spot.posture())
    power.shore_power_state = RS.PowerState.SHORE_POWER_STATE_OFF
    power.robot_power_state = RS.PowerState.ROBOT_POWER_STATE_ON
    power.payload_ports_power_state = RS.PowerState.PAYLOAD_PORTS_POWER_STATE_ON
    power.wifi_radio_power_state = RS.PowerState.WIFI_RADIO_POWER_STATE_ON
    power.locomotion_charge_percentage.value = 100.0

    battery = out.battery_states.add()
    battery.timestamp.FromNanoseconds(now)
    battery.identifier = "simulated"
    battery.charge_percentage.value = 100.0
    battery.status = RS.BatteryState.STATUS_DISCHARGING

    level = robot.estop.level(monotonic())
    software = out.estop_states.add()
    software.timestamp.FromNanoseconds(now)
    software.name = "software_estop"
    software.type = RS.EStopState.TYPE_SOFTWARE
    software.state = (
        RS.EStopState.STATE_NOT_ESTOPPED if level == state.NONE else RS.EStopState.STATE_ESTOPPED
    )
    software.state_description = f"e-stop system at {level}"
    hardware = out.estop_states.add()
    hardware.timestamp.FromNanoseconds(now)
    hardware.name = "hardware_estop"
    hardware.type = RS.EStopState.TYPE_HARDWARE
    hardware.state = RS.EStopState.STATE_NOT_ESTOPPED
    hardware.state_description = "simulated: never pressed"

    kin = out.kinematic_state
    kin.acquisition_timestamp.FromNanoseconds(now)
    for joint in spot.joints:
        row = kin.joint_states.add()
        row.name = api_joint_name(joint.name)
        row.position.value = float(start.qpos[joint.qpos])
        row.velocity.value = float(start.qvel[joint.dof])
        row.acceleration.value = float(data.qacc[joint.dof])
        row.load.value = float(data.actuator_force[joint.actuator])
    robot.frames.fill_snapshot(kin.transforms_snapshot, data)
    linear, angular = robot.frames.velocity_in_odom(data, start)
    fill_velocity(kin.velocity_of_body_in_odom, linear, angular)
    fill_velocity(kin.velocity_of_body_in_vision, linear, angular)

    touching = set(np.asarray(data.contact.geom[: data.ncon]).ravel().tolist())
    base = data.xpos[spot.base_body]
    rot = quat_mat(data.xquat[spot.base_body])
    for geom in spot.feet:
        foot = out.foot_state.add()
        rel = rot.T @ (data.geom_xpos[geom] - base)
        foot.foot_position_rt_body.x, foot.foot_position_rt_body.y, foot.foot_position_rt_body.z = (
            float(v) for v in rel
        )
        foot.contact = RS.FootState.CONTACT_MADE if geom in touching else RS.FootState.CONTACT_LOST

    out.system_fault_state.SetInParent()
    out.behavior_fault_state.SetInParent()


class RobotStateServicer(robot_state_service_pb2_grpc.RobotStateServiceServicer):
    def __init__(self, robot: Robot):
        self.robot = robot

    @rpc(robot_state_pb2.RobotStateResponse)
    def GetRobotState(self, request, response, context):
        built = self.robot.on_physics(lambda ctx: _built(self.robot, ctx))
        response.robot_state.CopyFrom(built)


def _built(robot, ctx):
    out = robot_state_pb2.RobotState()
    fill_state(robot, ctx, out)
    return out


def service(robot: Robot) -> Service:
    return Service(
        name="robot-state",
        type=robot_state_service_pb2.DESCRIPTOR.services_by_name["RobotStateService"].full_name,
        authority="state.spot.robot",
        add=robot_state_service_pb2_grpc.add_RobotStateServiceServicer_to_server,
        servicer=RobotStateServicer(robot),
    )
