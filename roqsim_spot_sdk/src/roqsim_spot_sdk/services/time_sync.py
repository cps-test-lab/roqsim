"""``time-sync``: the robot's clock, and the estimate of a client's skew against it.

The robot's clock is simulation time anchored to the wall clock (:mod:`roqsim_spot_sdk.clock`). A
client's ``TimeSyncUpdate`` carries the round trip it completed last; after three the estimate is
``STATUS_OK``, the NTP offset of the lowest-latency round trip of the last ten.
"""

from __future__ import annotations

from bosdyn.api import time_sync_pb2, time_sync_service_pb2, time_sync_service_pb2_grpc

from ..server import Robot, Service, rpc

State = time_sync_pb2.TimeSyncState


def _ns(ts) -> int:
    return ts.ToNanoseconds() if (ts.seconds or ts.nanos) else 0


class TimeSyncServicer(time_sync_service_pb2_grpc.TimeSyncServiceServicer):
    def __init__(self, robot: Robot):
        self.robot = robot

    @rpc(time_sync_pb2.TimeSyncUpdateResponse)
    def TimeSyncUpdate(self, request, response, context):
        sync = self.robot.time_sync
        identifier = sync.identifier(request.clock_identifier)
        response.clock_identifier = identifier
        if identifier == request.clock_identifier and request.HasField("previous_round_trip"):
            trip = request.previous_round_trip
            sync.add(
                identifier,
                _ns(trip.client_tx),
                _ns(trip.server_rx),
                _ns(trip.server_tx),
                _ns(trip.client_rx),
                self.robot.clock.now_ns(),
            )
        estimate = sync.estimate(identifier)
        if estimate is None:
            response.state.status = State.STATUS_MORE_SAMPLES_NEEDED
            return
        rtt, skew, measured = estimate
        response.state.status = State.STATUS_OK
        response.state.best_estimate.round_trip_time.FromNanoseconds(rtt)
        response.state.best_estimate.clock_skew.FromNanoseconds(skew)
        response.state.measurement_time.FromNanoseconds(measured)
        response.previous_estimate.CopyFrom(response.state.best_estimate)


def service(robot: Robot) -> Service:
    return Service(
        name="time-sync",
        type=time_sync_service_pb2.DESCRIPTOR.services_by_name["TimeSyncService"].full_name,
        authority="time-sync.spot.robot",
        add=time_sync_service_pb2_grpc.add_TimeSyncServiceServicer_to_server,
        servicer=TimeSyncServicer(robot),
    )
