"""``robot-id``: an identity that says the robot is a simulation.

``species`` is ``spot`` (what a program checks to know what it talks to); the serial number is
``roqsim-<entity>``, the nickname the entity's name, and the software release is named ``roqsim
simulation`` and carries the installed ``bosdyn-api`` version, the API this server answers.
"""

from __future__ import annotations

from importlib.metadata import version

from bosdyn.api import robot_id_pb2, robot_id_service_pb2, robot_id_service_pb2_grpc

from ..server import Robot, Service, rpc


def api_version() -> tuple[int, int, int]:
    parts = [int(p) for p in version("bosdyn-api").split(".")[:3] if p.isdigit()]
    return tuple((parts + [0, 0, 0])[:3])


class RobotIdServicer(robot_id_service_pb2_grpc.RobotIdServiceServicer):
    def __init__(self, robot: Robot):
        self.robot = robot

    @rpc(robot_id_pb2.RobotIdResponse)
    def GetRobotId(self, request, response, context):
        major, minor, patch = api_version()
        rid = response.robot_id
        rid.serial_number = f"roqsim-{self.robot.entity}"
        rid.species = "spot"
        rid.version = f"{major}.{minor}.{patch}"
        rid.nickname = self.robot.entity
        rid.computer_serial_number = f"roqsim-{self.robot.entity}"
        release = rid.software_release
        release.version.major_version = major
        release.version.minor_version = minor
        release.version.patch_level = patch
        release.name = "roqsim simulation"
        release.type = "simulation"
        release.api_version = f"{major}.{minor}.{patch}"
        release.build_information = "roqsim_spot_sdk"
        self.robot.timestamp(release.changeset_date, self.robot.clock.anchor_ns)


def service(robot: Robot) -> Service:
    return Service(
        name="robot-id",
        type=robot_id_service_pb2.DESCRIPTOR.services_by_name["RobotIdService"].full_name,
        authority="id.spot.robot",
        add=robot_id_service_pb2_grpc.add_RobotIdServiceServicer_to_server,
        servicer=RobotIdServicer(robot),
    )
