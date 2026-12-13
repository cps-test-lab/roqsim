"""``lease``: who holds the body. One epoch per server; ``body`` is the only resource (a Spot without
an arm), so every lease a client holds is a ``body`` lease or a sublease of it.

A request that acts on the robot -- a power or robot command -- carries a lease; :func:`check` judges
it and fills the response's ``lease_use_result``, which the SDK raises from (``LeaseUseError``) before
it reads the response's own status.
"""

from __future__ import annotations

from bosdyn.api import lease_pb2, lease_service_pb2, lease_service_pb2_grpc

from .. import state
from ..server import Robot, Service, monotonic, rpc


def to_value(proto) -> state.LeaseValue:
    return state.LeaseValue(
        proto.resource, proto.epoch, tuple(proto.sequence), tuple(proto.client_names)
    )


def fill(proto, value: state.LeaseValue | None) -> None:
    if value is None:
        return
    proto.resource = value.resource
    proto.epoch = value.epoch
    proto.sequence[:] = list(value.sequence)
    proto.client_names[:] = list(value.client_names)


def fill_owner(proto, owner) -> None:
    if owner:
        proto.client_name, proto.user_name = owner


def check(robot: Robot, lease_proto, result) -> bool:
    """Whether a request may act with the lease it carries; fills ``result`` (a ``LeaseUseResult``)."""
    attempted = to_value(lease_proto) if lease_proto is not None and lease_proto.resource else None
    status, latest, owner = robot.leases.use(attempted, monotonic())
    result.status = lease_pb2.LeaseUseResult.Status.Value(status)
    if attempted is not None:
        result.attempted_lease.CopyFrom(lease_proto)
    fill(result.latest_known_lease, latest)
    fill_owner(result.owner, owner)
    return status == state.OK


def _client(request) -> str:
    return request.header.client_name if request.HasField("header") else ""


class LeaseServicer(lease_service_pb2_grpc.LeaseServiceServicer):
    def __init__(self, robot: Robot):
        self.robot = robot

    def _user(self, context) -> str:
        value = dict(context.invocation_metadata() or ()).get("authorization", "")
        return self.robot.auth.user_of(value[len("Bearer ") :])

    @rpc(lease_pb2.AcquireLeaseResponse)
    def AcquireLease(self, request, response, context):
        status, lease, owner = self.robot.leases.acquire(
            request.resource, _client(request), self._user(context), monotonic()
        )
        response.status = lease_pb2.AcquireLeaseResponse.Status.Value(status)
        fill(response.lease, lease if status == state.OK else None)
        fill_owner(response.lease_owner, owner)

    @rpc(lease_pb2.TakeLeaseResponse)
    def TakeLease(self, request, response, context):
        status, lease, owner = self.robot.leases.take(
            request.resource, _client(request), self._user(context), monotonic()
        )
        response.status = lease_pb2.TakeLeaseResponse.Status.Value(status)
        fill(response.lease, lease)
        fill_owner(response.lease_owner, owner)

    @rpc(lease_pb2.ReturnLeaseResponse)
    def ReturnLease(self, request, response, context):
        status = self.robot.leases.give_back(to_value(request.lease))
        response.status = lease_pb2.ReturnLeaseResponse.Status.Value(status)

    @rpc(lease_pb2.RetainLeaseResponse)
    def RetainLease(self, request, response, context):
        check(self.robot, request.lease, response.lease_use_result)

    @rpc(lease_pb2.ListLeasesResponse)
    def ListLeases(self, request, response, context):
        now = monotonic()
        current = self.robot.leases.state(now)
        resource = response.resources.add()
        resource.resource = state.BODY
        if current.held:
            fill(resource.lease, current.lease)
            resource.lease_owner.client_name = current.owner_client
            resource.lease_owner.user_name = current.owner_user
            stale_in = current.stale_at - now
            self.robot.timestamp(
                resource.stale_time, self.robot.clock.now_ns() + round(stale_in * 1e9)
            )
        resource.is_stale = current.stale
        response.resource_tree.resource = state.BODY


def service(robot: Robot) -> Service:
    return Service(
        name="lease",
        type=lease_service_pb2.DESCRIPTOR.services_by_name["LeaseService"].full_name,
        authority="lease.spot.robot",
        add=lease_service_pb2_grpc.add_LeaseServiceServicer_to_server,
        servicer=LeaseServicer(robot),
    )
