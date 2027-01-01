"""The server lives as long as the world, on TLS with a *.spot.robot certificate, and lets in only a
client holding a token it issued -- each checked with Boston Dynamics' own client."""

from __future__ import annotations

import socket
import stat
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from harness import RunningWorld, sdk_robot, world

from roqsim.config import PluginError, load_config_from_dict
from roqsim.engine import Engine
from roqsim_spot_sdk import certs

bosdyn_client = pytest.importorskip("bosdyn.client")


@pytest.fixture
def running():
    w = RunningWorld(world())
    yield w
    w.close()


def test_a_client_authenticates_lists_the_services_and_reads_the_id(running):
    robot = sdk_robot(running)
    names = {s.name for s in robot.list_services()}
    assert {"auth", "directory", "robot-id"} <= names
    for entry in robot.list_services():
        assert entry.authority.endswith(".spot.robot")
    rid = robot.get_id()
    assert (rid.species, rid.serial_number, rid.nickname) == ("spot", "roqsim-robot", "robot")
    assert rid.software_release.name == "roqsim simulation"


def test_a_call_without_a_token_is_unauthenticated(running):
    from bosdyn.client.exceptions import UnauthenticatedError

    robot = sdk_robot(running, authenticate=None)
    assert robot.get_id().species == "spot"  # the id is read before authenticating
    with pytest.raises(UnauthenticatedError):
        robot.list_services()


def test_a_service_the_simulation_does_not_serve_is_not_in_the_directory(running):
    from bosdyn.client.robot import UnregisteredServiceNameError

    robot = sdk_robot(running)
    for name in ("graph-nav-service", "arm-surface-contact", "docking", "auto-walk-service"):
        with pytest.raises(UnregisteredServiceNameError):
            robot.ensure_client(name)


def test_pinned_credentials_refuse_any_other_login():
    from bosdyn.client.auth import InvalidLoginError

    w = RunningWorld(world({"credentials": {"username": "alice", "password": "s3cret"}}))
    try:
        with pytest.raises(InvalidLoginError):
            sdk_robot(w, authenticate=("alice", "wrong"))
        sdk_robot(w, authenticate=("alice", "s3cret")).list_services()
    finally:
        w.close()


def test_a_refreshed_token_works_and_an_unknown_one_is_refused(running):
    from bosdyn.client.auth import InvalidTokenError

    robot = sdk_robot(running)
    robot.authenticate_with_token(robot.user_token)
    robot.list_services()
    with pytest.raises(InvalidTokenError):
        robot.authenticate_with_token("not-a-token")


def test_the_port_is_freed_when_the_world_shuts_down():
    w = RunningWorld(world())
    port = w.port
    w.close()
    with socket.socket() as s:
        s.bind(("127.0.0.1", port))


def test_a_port_in_use_fails_the_start_naming_it():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        engine = Engine(load_config_from_dict(world({"port": port}), base_dir="."))
        engine.ctx.seed = 1
        with pytest.raises(RuntimeError, match=rf"127\.0\.0\.1:{port}.*`port:`"):
            engine.setup()


def test_the_certificate_is_made_once_and_only_its_server_key_kept(tmp_path):
    directory = tmp_path / "spot_sdk"
    files = certs.ensure_generated(directory)
    first = files.cert.read_bytes()
    assert certs.ensure_generated(directory).cert.read_bytes() == first
    assert certs.covers(first, "auth.spot.robot") and certs.covers(first, "api.spot.robot")
    assert not certs.covers(first, "a.b.spot.robot") and not certs.covers(first, "example.com")
    assert stat.S_IMODE(files.key.stat().st_mode) == 0o600
    assert sorted(p.name for p in directory.iterdir()) == ["ca.pem", "server.key", "server.pem"]
    assert not list(tmp_path.glob(".spot_sdk-*"))  # no scratch directory left behind


def test_two_starts_at_once_share_one_certificate(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from cryptography import x509

    directory = tmp_path / "spot_sdk"
    with ThreadPoolExecutor(8) as pool:
        made = list(pool.map(lambda _: certs.ensure_generated(directory), range(8)))
    assert len({f.cert for f in made}) == 1
    cert = x509.load_pem_x509_certificate(made[0].cert.read_bytes())
    ca = x509.load_pem_x509_certificate(made[0].ca.read_bytes())
    cert.verify_directly_issued_by(ca)  # the certificate kept is the one its CA signed


def test_starts_at_once_replace_an_incomplete_directory_whole(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    for trial in range(10):
        directory = tmp_path / str(trial) / "spot_sdk"
        directory.mkdir(parents=True)
        (directory / "ca.pem").write_text("left by hand")  # incomplete: no key, no certificate
        with ThreadPoolExecutor(8) as pool:
            made = list(pool.map(lambda _: certs.ensure_generated(directory), range(8)))
        cert = x509.load_pem_x509_certificate(made[0].cert.read_bytes())
        key = serialization.load_pem_private_key(made[0].key.read_bytes(), None)
        cert.verify_directly_issued_by(x509.load_pem_x509_certificate(made[0].ca.read_bytes()))
        assert cert.public_key().public_numbers() == key.public_key().public_numbers()


@pytest.mark.parametrize(
    "names, missing",
    [(["example.com"], "auth.spot.robot"), (["auth.spot.robot"], "command.spot.robot")],
)
def test_a_given_certificate_not_for_spot_robot_is_refused(tmp_path, names, missing):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    import datetime

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "example.com")])
    now = datetime.datetime.now(datetime.UTC)
    cert = (
        x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
        .serial_number(1).not_valid_before(now).not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(n) for n in names]), critical=False)
        .sign(key, hashes.SHA256())
    )
    (tmp_path / "c.pem").write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    (tmp_path / "k.pem").write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    doc = world(
        {"certificate": {"cert": str(tmp_path / "c.pem"), "key": str(tmp_path / "k.pem"), "ca": str(tmp_path / "c.pem")}}
    )
    engine = Engine(load_config_from_dict(doc, base_dir="."))
    engine.ctx.seed = 1
    with pytest.raises(RuntimeError, match=rf"does not cover .*{missing}"):
        engine.setup()


@pytest.mark.parametrize(
    "config, match",
    [
        ({"port": "50443"}, "'port' is a TCP port"),
        ({"credentials": {"username": "a"}}, "'credentials' is"),
        ({"certificate": "x.pem"}, "'certificate' is"),
        ({"start": "standing"}, "'start' is not a key"),
        ({"prot": 1}, "unknown key 'prot'"),
    ],
)
def test_the_config_is_checked(config, match):
    with pytest.raises(PluginError, match=match):
        Engine(load_config_from_dict(world(config), base_dir="."))


def test_without_a_spot_controller_the_server_refuses_naming_the_fix():
    doc = {
        "sim": {"timestep": 0.002},
        "components": [
            {
                "spawn_robot": {"model": "spot", "default_plugins": False},
                "name": "robot",
                "components": [{"spot_sdk_server": {"port": 0}}],
            }
        ],
    }
    engine = Engine(load_config_from_dict(doc, base_dir="."))
    engine.ctx.seed = 1
    with pytest.raises(RuntimeError, match="spot_locomotion"):
        engine.setup()


def test_listing_the_plugins_loads_neither_grpc_nor_bosdyn():
    code = (
        "import sys, roqsim\n"
        "import roqsim_spot_sdk.plugin\n"
        "from roqsim.introspection import get_plugin_details\n"
        "get_plugin_details('spot_sdk_server')\n"
        "print(sorted(m for m in ('grpc', 'bosdyn') if m in sys.modules))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "[]", out.stdout


def test_roqsim_quadruped_stays_free_of_bosdyn():
    from importlib.metadata import requires

    assert not [r for r in requires("roqsim_quadruped") or [] if r.lower().startswith("bosdyn")]


def test_the_cert_tool_prints_the_ca_it_made(tmp_path, capsys):
    from roqsim_spot_sdk.cli.cert import main

    assert main(["--dir", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == str(tmp_path / "ca.pem")
    assert (tmp_path / "ca.pem").is_file()


def test_the_package_brings_the_torch_its_spot_walks_on():
    """It serves only a Spot run by spot_locomotion, whose policy needs roqsim_quadruped's extra."""
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    project = tomllib.loads(pyproject.read_text())["project"]
    assert "roqsim_quadruped[spot]" in project["dependencies"]
