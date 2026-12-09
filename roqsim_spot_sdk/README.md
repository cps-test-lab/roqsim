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

## Licence

roqsim's code here is Apache-2.0. It depends on `bosdyn-api` (and, for the tests, `bosdyn-client`),
which are Boston Dynamics' proprietary SDK under its own licence: see [THIRD_PARTY.md](THIRD_PARTY.md).
roqsim is not affiliated with or endorsed by Boston Dynamics.
