"""Walk a Spot forward for a set time and look around, with Boston Dynamics' Python SDK.

Written as a program for the real robot is written; against the simulation only the certificate it
trusts and the port it connects to differ (``--cert``, ``--port``). Start a simulation first::

    roqsim sim roqsim_spot_sdk:spot_sdk --headless
    python -m roqsim_spot_sdk.examples.walk_and_look

It authenticates, syncs time, takes the lease, releases the e-stop, powers on and stands, walks at
``--speed`` for ``--seconds``, reads the robot state, fetches an image from each body camera, sits and
powers off -- and compares the distance the body moved in ``odom`` with the one commanded.

Needs ``bosdyn-client`` (``pip install 'roqsim_spot_sdk[client]'``).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

STATIONS = ("frontleft", "frontright", "left", "right", "back")


def default_cert() -> str:
    base = os.environ.get("XDG_DATA_HOME") or os.path.join(
        os.path.expanduser("~"), ".local", "share"
    )
    return os.path.join(base, "roqsim", "spot_sdk", "ca.pem")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hostname", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=50443)
    parser.add_argument("--cert", default=default_cert(), help="the CA the client trusts")
    parser.add_argument("--username", default=os.environ.get("BOSDYN_CLIENT_USERNAME", "user"))
    parser.add_argument("--password", default=os.environ.get("BOSDYN_CLIENT_PASSWORD", "password"))
    parser.add_argument("--speed", type=float, default=0.5, help="forward speed, m/s")
    parser.add_argument("--seconds", type=float, default=3.0, help="how long to walk, s")
    args = parser.parse_args(argv)

    import bosdyn.client
    from bosdyn.api import robot_state_pb2
    from bosdyn.client.estop import EstopClient, EstopEndpoint, EstopKeepAlive
    from bosdyn.client.frame_helpers import get_odom_tform_body
    from bosdyn.client.image import ImageClient
    from bosdyn.client.lease import LeaseClient, LeaseKeepAlive
    from bosdyn.client.robot_command import (
        RobotCommandBuilder,
        RobotCommandClient,
        blocking_sit,
        blocking_stand,
    )
    from bosdyn.client.robot_state import RobotStateClient

    # The two lines that differ from a program for the real robot: the CA and the port.
    sdk = bosdyn.client.create_standard_sdk("WalkAndLook", cert_resource_glob=args.cert)
    robot = sdk.create_robot(args.hostname)
    robot.update_secure_channel_port(args.port)

    robot.authenticate(args.username, args.password)
    robot.time_sync.wait_for_sync(timeout_sec=10)
    robot_id = robot.get_id()
    print(f"robot: {robot_id.nickname} ({robot_id.species}, {robot_id.software_release.name})")

    state_client = robot.ensure_client(RobotStateClient.default_service_name)
    command_client = robot.ensure_client(RobotCommandClient.default_service_name)
    image_client = robot.ensure_client(ImageClient.default_service_name)

    def odom():
        state = state_client.get_robot_state()
        return get_odom_tform_body(state.kinematic_state.transforms_snapshot)

    endpoint = EstopEndpoint(
        robot.ensure_client(EstopClient.default_service_name), "walk-and-look", 9.0
    )
    endpoint.force_simple_setup()
    with (
        EstopKeepAlive(endpoint),
        LeaseKeepAlive(
            robot.ensure_client(LeaseClient.default_service_name),
            must_acquire=True,
            return_at_exit=True,
        ),
    ):
        while robot.is_estopped():
            time.sleep(0.1)
        print("e-stop released; powering on")
        robot.power_on(timeout_sec=20)
        blocking_stand(command_client, timeout_sec=10)
        start = odom()
        print(f"standing, body {start.z:.2f} m above the ground")

        command_client.robot_command(
            RobotCommandBuilder.synchro_velocity_command(v_x=args.speed, v_y=0.0, v_rot=0.0),
            end_time_secs=time.time() + args.seconds,
        )
        time.sleep(args.seconds + 1.5)  # the command ends by itself; let the robot come to rest
        end = odom()
        walked = math.hypot(end.x - start.x, end.y - start.y)
        commanded = args.speed * args.seconds
        print(
            f"walked {walked:.2f} m for {commanded:.2f} m commanded "
            f"({args.speed} m/s for {args.seconds} s): {100 * (walked - commanded) / commanded:+.0f} %"
        )

        state = state_client.get_robot_state()
        joints = ", ".join(
            f"{j.name} {j.position.value:+.2f}" for j in state.kinematic_state.joint_states[:3]
        )
        motors = robot_state_pb2.PowerState.MotorPowerState.Name(
            state.power_state.motor_power_state
        )
        print(f"state: motors {motors}, joints {joints}, ...")

        sources = [f"{s}_fisheye_image" for s in STATIONS] + [f"{s}_depth" for s in STATIONS]
        for response in image_client.get_image_from_sources(sources):
            image = response.shot.image
            print(
                f"image {response.source.name}: {image.cols}x{image.rows}, "
                f"{len(image.data)} bytes, sensor frame {response.shot.frame_name_image_sensor}"
            )

        blocking_sit(command_client, timeout_sec=10)
        robot.power_off(cut_immediately=False, timeout_sec=20)
        print(f"sat and powered off: motors on is {robot.is_powered_on()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
