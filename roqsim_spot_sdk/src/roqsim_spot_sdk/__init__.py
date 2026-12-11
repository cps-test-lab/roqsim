"""The Spot SDK's services for a simulated Spot: a ``bosdyn-client`` program runs against roqsim.

``spot_sdk_server``, nested under a Spot's ``spawn_robot``, serves Boston Dynamics' gRPC API -- auth,
directory, robot-id, time-sync, lease, estop, power, robot-command, robot-state and image -- over TLS
for the run's lifetime. A program written for the real robot changes only where it connects and
which certificate it trusts. What it answers, and what it refuses, is ``docs/spot_sdk.rst``.

The stubs and messages are imported from the installed ``bosdyn-api`` (Boston Dynamics' SDK licence,
20191101-BDSDK-SL; ``THIRD_PARTY.md``): nothing of the SDK is copied here. roqsim is not affiliated
with or endorsed by Boston Dynamics.
"""

import os

__version__ = "0.1.0"

#: The example world(s), for ``roqsim sim roqsim_spot_sdk:spot_sdk``.
WORLDS_DIR = os.path.join(os.path.dirname(__file__), "worlds")
