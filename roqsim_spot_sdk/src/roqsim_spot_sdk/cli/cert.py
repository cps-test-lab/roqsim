"""Print the path of the CA certificate a Spot SDK client trusts, making it if missing.

The server's default certificate is made once per user, under ``$XDG_DATA_HOME/roqsim/spot_sdk``
(else ``~/.local/share/roqsim/spot_sdk``), and reused by every run, so a program names this path once::

    sdk = bosdyn.client.create_standard_sdk("MyClient", cert_resource_glob="<this path>")

A world that names its own files (``spot_sdk_server: {certificate: {cert, key, ca}}``) is trusted
through its own ``ca`` instead.
"""

from __future__ import annotations

import argparse
import sys

from roqsim_spot_sdk import certs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="roqsim spot-sdk cert",
        description=(
            "Print the path of the CA certificate a Spot SDK client trusts, as cert_resource_glob; "
            "the certificate is made on first use."
        ),
    )
    parser.add_argument(
        "--dir", help="where the certificate lives (default: the per-user data directory)"
    )
    args = parser.parse_args(argv)
    files = certs.ensure_generated(args.dir)
    print(files.ca)
    return 0


if __name__ == "__main__":
    sys.exit(main())
