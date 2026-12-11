# Copyright (C) 2026 Frederik Pasch
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions
# and limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""The ``check_world`` MCP tool: ``roqsim check --json``, for a client that has no shell.

An agent that writes a world through MCP alone must be able to ask whether it loads before anything
runs it; the answer already exists as ``roqsim check``, so this is that command and nothing more.

It runs the command in a **subprocess** rather than calling :func:`roqsim.check.check_world` in this
server's process, unlike the catalog tools beside it, which only read registries. A check compiles
the model and runs every plugin's ``build``, ``configure`` and ``on_reset``: anything one of them
prints lands on this server's stdout, which on the stdio transport IS the protocol stream, and a
MuJoCo compile that aborts would take the long-lived server down with it. The subprocess keeps both
out, and the command stays the one implementation. Its stdin is closed for the same reason: the
server's own stdin is the client's half of that stream.
"""

from __future__ import annotations

import json
import subprocess
import sys

from roqsim import exit_status

#: The statuses ``roqsim check`` prints a report with: a clean world, a target that names no world,
#: and a problem at a later stage. Any other status is a check that did not run.
_VERDICTS = (exit_status.OK, exit_status.BAD_INPUT, exit_status.FINDING)


def check_world(world: str) -> dict:
    """Load a world as far as it goes and report every problem at once, as ``roqsim check --json``.

    Use it after writing or editing a world, before running it. Once it loads and resets, the world
    is stepped briefly to find outputs that read the step's end (``instants``, a warning each).

    Args:
        world: a world YAML path, or a ``<package>:<world>`` ref -- what ``roqsim check`` takes.

    Returns:
        ``roqsim check``'s report: ``{"target", "ok", "reached", "problems", "warnings", "inputs",
        "world", "derived", "instants"}``. ``ok`` is false when any stage found a problem, each
        problem naming its ``stage``, ``message`` and ``hint``; ``warnings`` never change ``ok``.
        ``instants`` says whether the outputs were judged, in how many steps and how long it took.

    Raises:
        ValueError: if ``world`` is empty.
        RuntimeError: if the check itself could not run -- the message is the command's own.
    """
    if not world or not world.strip():
        raise ValueError("world: give a world YAML path or a '<package>:<world>' ref")
    proc = subprocess.run(  # noqa: S603 - argv, no shell
        [sys.executable, "-m", "roqsim.check", world, "--json"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    # BAD_INPUT is also an unreadable override, which prints no report: only parsed stdout is one.
    if proc.returncode in _VERDICTS:
        try:
            return json.loads(proc.stdout)
        except json.JSONDecodeError:
            pass
    detail = (proc.stderr or proc.stdout or "").strip().splitlines()
    raise RuntimeError(detail[-1] if detail else f"roqsim check failed (exit {proc.returncode})")
