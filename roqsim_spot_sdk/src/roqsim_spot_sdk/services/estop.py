"""``estop``: the software e-stop, as a client configures it, registers to it and checks in.

The robot is stopped (``ESTOP_LEVEL_CUT``) until a client registers an endpoint and checks in at
``ESTOP_LEVEL_NONE``, and again whenever an endpoint misses its timeout (wall clock) or asks for a
stop. While it is not ``NONE`` the motors cannot be powered (``EstoppedError``); a ``CUT`` that
arrives with them on cuts them at the next step -- the legs go limp and the robot folds onto the
floor -- and a ``SETTLE_THEN_CUT`` sits it first (services/power.py).
"""

from __future__ import annotations

from bosdyn.api import estop_pb2, estop_service_pb2, estop_service_pb2_grpc

from .. import state
from ..server import Robot, Service, monotonic, rpc


def _seconds(duration) -> float:
    return duration.seconds + duration.nanos * 1e-9


def fill_endpoint(proto, e: state.EstopEndpointState) -> None:
    proto.role = e.role
    proto.name = e.name
    proto.unique_id = e.unique_id
    proto.timeout.FromNanoseconds(round(e.timeout * 1e9))
    if e.cut_power_timeout is not None:
        proto.cut_power_timeout.FromNanoseconds(round(e.cut_power_timeout * 1e9))


def _endpoint_dict(proto) -> dict:
    out = {"role": proto.role, "name": proto.name, "timeout": _seconds(proto.timeout)}
    if proto.HasField("cut_power_timeout"):
        out["cut_power_timeout"] = _seconds(proto.cut_power_timeout)
    return out


class EstopServicer(estop_service_pb2_grpc.EstopServiceServicer):
    def __init__(self, robot: Robot):
        self.robot = robot

    def _motors_on(self) -> bool:
        return self.robot.power.motors_on()

    def _fill_config(self, proto) -> None:
        config_id, endpoints = self.robot.estop.config()
        proto.unique_id = config_id
        for e in endpoints:
            fill_endpoint(proto.endpoints.add(), e)

    @rpc(estop_pb2.GetEstopConfigResponse)
    def GetEstopConfig(self, request, response, context):
        response.request.CopyFrom(request)
        self._fill_config(response.active_config)

    @rpc(estop_pb2.SetEstopConfigResponse)
    def SetEstopConfig(self, request, response, context):
        response.request.CopyFrom(request)
        status = self.robot.estop.set_config(
            request.target_config_id,
            [_endpoint_dict(e) for e in request.config.endpoints],
            self._motors_on(),
        )
        response.status = estop_pb2.SetEstopConfigResponse.Status.Value(status)
        self._fill_config(response.active_config)

    @rpc(estop_pb2.RegisterEstopEndpointResponse)
    def RegisterEstopEndpoint(self, request, response, context):
        response.request.CopyFrom(request)
        status, endpoint = self.robot.estop.register(
            request.target_config_id,
            request.target_endpoint.role,
            request.target_endpoint.unique_id,
            _endpoint_dict(request.new_endpoint),
        )
        response.status = estop_pb2.RegisterEstopEndpointResponse.Status.Value(status)
        if endpoint is not None:
            fill_endpoint(response.new_endpoint, endpoint)

    @rpc(estop_pb2.DeregisterEstopEndpointResponse)
    def DeregisterEstopEndpoint(self, request, response, context):
        response.request.CopyFrom(request)
        status = self.robot.estop.deregister(
            request.target_config_id, request.target_endpoint.unique_id, self._motors_on()
        )
        response.status = estop_pb2.DeregisterEstopEndpointResponse.Status.Value(status)

    @rpc(estop_pb2.EstopCheckInResponse)
    def EstopCheckIn(self, request, response, context):
        response.request.CopyFrom(request)
        status, challenge = self.robot.estop.check_in(
            request.endpoint.unique_id,
            request.challenge,
            request.response,
            estop_pb2.EstopStopLevel.Name(request.stop_level),
            monotonic(),
        )
        response.status = estop_pb2.EstopCheckInResponse.Status.Value(status)
        response.challenge = challenge
        if self.robot.power.stop_pending():
            # Acted on at the next step, or the next drain of a paused run.
            self.robot.ctx.post(self.robot.power.enforce)

    @rpc(estop_pb2.GetEstopSystemStatusResponse)
    def GetEstopSystemStatus(self, request, response, context):
        level, rows = self.robot.estop.status(monotonic())
        response.status.stop_level = estop_pb2.EstopStopLevel.Value(level)
        if not rows:
            response.status.stop_level_details = "no e-stop endpoint is configured"
        for endpoint, endpoint_level, since in rows:
            row = response.status.endpoints.add()
            fill_endpoint(row.endpoint, endpoint)
            row.stop_level = estop_pb2.EstopStopLevel.Value(endpoint_level)
            if since is not None:
                row.time_since_valid_response.FromNanoseconds(round(since * 1e9))


def service(robot: Robot) -> Service:
    return Service(
        name="estop",
        type=estop_service_pb2.DESCRIPTOR.services_by_name["EstopService"].full_name,
        authority="estop.spot.robot",
        add=estop_service_pb2_grpc.add_EstopServiceServicer_to_server,
        servicer=EstopServicer(robot),
    )
