"""``roqsim spot-sdk`` -- what a Spot SDK program needs to reach a simulated Spot.

Every command wraps a module under :mod:`roqsim_spot_sdk.cli` and keeps that module's own ``--help``::

    python -m pydoc roqsim_spot_sdk.cli.cert
"""

from __future__ import annotations

import click

from roqsim.commands import tool


@click.group("spot-sdk")
def spot_sdk() -> None:
    """Reach a simulated Spot with Boston Dynamics' Python SDK."""


spot_sdk.add_command(tool("roqsim_spot_sdk.cli.cert"))
