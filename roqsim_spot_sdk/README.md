# roqsim_spot_sdk

Boston Dynamics' Spot SDK services for a simulated Spot. A program written against the real robot
with the Python SDK (`bosdyn-client`) runs against roqsim with two changes: where it connects, and
which certificate it trusts.

```yaml
- spawn_robot: {model: spot}
  name: robot
  components:
    - spot_sdk_server: {}          # port 50443 on 127.0.0.1, any credentials
```

```python
sdk = bosdyn.client.create_standard_sdk("MyClient", cert_resource_glob=CA)   # roqsim spot-sdk cert
robot = sdk.create_robot("127.0.0.1")
robot.update_secure_channel_port(50443)
robot.authenticate(username, password)
```

Served: auth, directory, robot-id, time-sync, lease, estop, power, robot-command (stand, sit,
velocity with an end time, stop, safe power off), robot-state and image (the five body-camera
stations). Everything else is refused the way the SDK expects -- a service not in the directory, an
`UNIMPLEMENTED` RPC, `STATUS_UNSUPPORTED` for a command the simulation cannot carry out. The robot
boots sitting with its motors off and its e-stop not released, as a real one does.

Try it:

```
roqsim sim roqsim_spot_sdk:spot_sdk --headless
python -m roqsim_spot_sdk.examples.walk_and_look      # another shell
```

What each service answers and from what, what it refuses, the robot's clock, and what could not be
checked against a real Spot: `docs/spot_sdk.rst`.

## Licence

roqsim's code here is Apache-2.0. It depends on `bosdyn-api` (and, for the tests and the example, `bosdyn-client`),
which are Boston Dynamics' proprietary SDK under its own licence: see [THIRD_PARTY.md](THIRD_PARTY.md).
roqsim is not affiliated with or endorsed by Boston Dynamics.
