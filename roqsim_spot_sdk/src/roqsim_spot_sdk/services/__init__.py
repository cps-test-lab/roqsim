"""One module per Spot SDK service; each makes a :class:`roqsim_spot_sdk.server.Service`."""


def all_services():
    """The makers of every served service, in the order the directory lists them."""
    from . import (
        auth,
        directory,
        estop,
        image,
        lease,
        power,
        robot_command,
        robot_id,
        robot_state,
        time_sync,
    )

    return [
        auth.service,
        directory.service,
        robot_id.service,
        time_sync.service,
        lease.service,
        power.service,
        estop.service,
        robot_state.service,
        robot_command.service,
        image.service,
    ]
