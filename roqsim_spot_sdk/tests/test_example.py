"""The example, run as a user runs it: ``roqsim sim`` serving the example world in one process, the
SDK program in another. It walks, looks through every station, sits and powers off, and the distance
it walked matches the velocity and time it commanded."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import time

import pytest
from harness import HAVE_POLICY, NO_POLICY

pytest.importorskip("bosdyn.client")
pytestmark = pytest.mark.skipif(not HAVE_POLICY, reason=NO_POLICY)

SERVING = re.compile(r"serving the Spot SDK at 127\.0\.0\.1:(\d+)")


@pytest.fixture
def simulation(tmp_path):
    env = dict(os.environ, XDG_DATA_HOME=str(tmp_path / "xdg"))
    log = tmp_path / "sim.log"
    with open(log, "w") as out:
        proc = subprocess.Popen(
            [
                os.path.join(os.path.dirname(sys.executable), "roqsim"),
                "sim",
                "roqsim_spot_sdk:spot_sdk",
                "--headless",
                "--control",
                "none",
                "--set",
                "components.robot.spot_sdk_server.port=0",
            ],
            stdout=out,
            stderr=subprocess.STDOUT,
            env=env,
        )
    try:
        port = None
        deadline = time.monotonic() + 120
        while port is None and time.monotonic() < deadline and proc.poll() is None:
            match = SERVING.search(log.read_text())
            port = int(match.group(1)) if match else None
            time.sleep(0.2)
        assert port, f"the simulation did not start serving:\n{log.read_text()[-3000:]}"
        yield port, env["XDG_DATA_HOME"], log
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def test_the_example_walks_looks_sits_and_powers_off(simulation, capsys):
    port, xdg, log = simulation
    from roqsim_spot_sdk.examples import walk_and_look

    ca = os.path.join(xdg, "roqsim", "spot_sdk", "ca.pem")
    assert walk_and_look.main(["--port", str(port), "--cert", ca]) == 0
    out = capsys.readouterr().out
    print(out)  # the report quotes it
    walked = re.search(r"walked ([\d.]+) m for ([\d.]+) m commanded", out)
    assert walked, out
    assert float(walked.group(1)) == pytest.approx(float(walked.group(2)), rel=0.2)
    assert len(re.findall(r"^image \S+: \d+x\d+, [1-9]\d* bytes", out, re.MULTILINE)) == 10
    assert "motors on is False" in out
