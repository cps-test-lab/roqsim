"""``auth``: a token for a username and password, or for a token this server issued."""

from __future__ import annotations

from bosdyn.api import auth_pb2, auth_service_pb2, auth_service_pb2_grpc

from ..server import Robot, Service, rpc

Response = auth_pb2.GetAuthTokenResponse


class AuthServicer(auth_service_pb2_grpc.AuthServiceServicer):
    def __init__(self, robot: Robot):
        self.robot = robot

    @rpc(Response)
    def GetAuthToken(self, request, response, context):
        if request.token:
            token = self.robot.auth.refresh(request.token)
            response.status = Response.STATUS_OK if token else Response.STATUS_INVALID_TOKEN
        else:
            token = self.robot.auth.login(request.username, request.password)
            response.status = Response.STATUS_OK if token else Response.STATUS_INVALID_LOGIN
        response.token = token or ""


def service(robot: Robot) -> Service:
    return Service(
        name="auth",
        type=auth_service_pb2.DESCRIPTOR.services_by_name["AuthService"].full_name,
        authority="auth.spot.robot",
        add=auth_service_pb2_grpc.add_AuthServiceServicer_to_server,
        servicer=AuthServicer(robot),
    )
