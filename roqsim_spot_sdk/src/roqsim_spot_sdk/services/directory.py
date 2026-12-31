"""``directory``: the services this server answers, each under its authority.

A service it does not answer -- the arm, GraphNav, Autowalk, docking, the data and payload services,
Spot CAM -- is not listed, so the SDK's ``ensure_client`` raises ``UnregisteredServiceNameError`` for
it, as on a robot that lacks it.
"""

from __future__ import annotations

from bosdyn.api import directory_pb2, directory_service_pb2, directory_service_pb2_grpc

from ..server import Robot, Service, rpc


class DirectoryServicer(directory_service_pb2_grpc.DirectoryServiceServicer):
    def __init__(self, robot: Robot):
        self.robot = robot

    def _fill(self, entry, service: Service) -> None:
        entry.name = service.name
        entry.type = service.type
        entry.authority = service.authority
        entry.user_token_required = service.name != "auth"
        self.robot.timestamp(entry.last_update, self.robot.clock.anchor_ns)

    @rpc(directory_pb2.ListServiceEntriesResponse)
    def ListServiceEntries(self, request, response, context):
        for service in self.robot.services:
            self._fill(response.service_entries.add(), service)

    @rpc(directory_pb2.GetServiceEntryResponse)
    def GetServiceEntry(self, request, response, context):
        found = next((s for s in self.robot.services if s.name == request.service_name), None)
        if found is None:
            response.status = directory_pb2.GetServiceEntryResponse.STATUS_NONEXISTENT_SERVICE
            return
        response.status = directory_pb2.GetServiceEntryResponse.STATUS_OK
        self._fill(response.service_entry, found)


def service(robot: Robot) -> Service:
    return Service(
        name="directory",
        type=directory_service_pb2.DESCRIPTOR.services_by_name["DirectoryService"].full_name,
        authority="api.spot.robot",
        add=directory_service_pb2_grpc.add_DirectoryServiceServicer_to_server,
        servicer=DirectoryServicer(robot),
    )
