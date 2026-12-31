"""The TLS certificate the server presents and the CA a client trusts.

The SDK opens every channel with ``grpc.ssl_target_name_override`` set to the service's authority
(``auth.spot.robot``, ``api.spot.robot``, ...), so the server's certificate must be valid for
``*.spot.robot``, and the client must trust its issuer: ``create_standard_sdk(...,
cert_resource_glob=<ca.pem>)``.

By default the server uses a CA and a server certificate it makes on first use, under the user's
data directory (``$XDG_DATA_HOME/roqsim/spot_sdk``, else ``~/.local/share/roqsim/spot_sdk``), and
reuses them on every later run, so a program names one path once. The server's key is written mode
0600 and never leaves that directory; the CA's key signs once and is not kept, so nothing can issue
another certificate this CA vouches for. A world may name its own files instead (``certificate: {cert, key,
ca}``); a certificate that does not cover ``*.spot.robot`` is refused, since every client would fail
its handshake.
"""

from __future__ import annotations

import contextlib
import datetime
import fcntl
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

#: The names the SDK's authorities fall under.
DNS_NAMES = ("*.spot.robot", "spot.robot")
#: An authority the SDK always uses, checked against a given certificate.
PROBE_AUTHORITY = "auth.spot.robot"


@dataclass(frozen=True)
class CertificateFiles:
    cert: Path  # the server certificate (PEM), followed by nothing else
    key: Path  # its private key (PEM)
    ca: Path  # the certificate a client trusts (PEM)


def default_dir() -> Path:
    """Where the generated certificate lives for this user."""
    base = os.environ.get("XDG_DATA_HOME") or os.path.join(
        os.path.expanduser("~"), ".local", "share"
    )
    return Path(base) / "roqsim" / "spot_sdk"


def ensure_generated(directory: Path | None = None) -> CertificateFiles:
    """The generated CA and server certificate, made now if missing."""
    directory = Path(directory) if directory is not None else default_dir()
    files = CertificateFiles(
        directory / "server.pem", directory / "server.key", directory / "ca.pem"
    )
    if _complete(files):
        return files
    # Made whole in a directory of its own, then renamed into place: two simulations starting at once
    # each make one, the first rename wins, and the other uses the winner's -- never a key from one
    # and a certificate from the other.
    directory.parent.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=f".{directory.name}-", dir=directory.parent))
    try:
        made = CertificateFiles(
            scratch / files.cert.name, scratch / files.key.name, scratch / files.ca.name
        )
        _generate(scratch, made)
        try:
            os.rename(scratch, directory)  # succeeds where the directory is missing or empty
            return files
        except OSError:
            return _replace_incomplete(directory, scratch, files)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _replace_incomplete(
    directory: Path, scratch: Path, files: CertificateFiles
) -> CertificateFiles:
    """Put the made directory in place of an incomplete one (left by hand), whole.

    One start at a time, under a lock beside the directory; the incomplete directory is set aside
    and the made one renamed into its place, so a reader finds no directory, the old incomplete one,
    or a complete one -- never a key from one start and a certificate from another.
    """
    with open(directory.parent / f".{directory.name}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if _complete(files):
            return files
        aside = Path(
            tempfile.mkdtemp(prefix=f".{directory.name}-incomplete-", dir=directory.parent)
        )
        try:
            with contextlib.suppress(FileNotFoundError):
                os.rename(directory, aside / directory.name)
            with contextlib.suppress(OSError):
                os.rename(scratch, directory)  # fails where a start that found none made one
        finally:
            shutil.rmtree(aside, ignore_errors=True)
    return files


def _complete(files: CertificateFiles) -> bool:
    return files.cert.is_file() and files.key.is_file() and files.ca.is_file()


def _write(path: Path, data: bytes, *, secret: bool) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600 if secret else 0o644)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def _generate(directory: Path, files: CertificateFiles) -> None:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    now = datetime.datetime.now(datetime.UTC)
    until = now + datetime.timedelta(days=3650)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name(
        [
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "roqsim"),
            x509.NameAttribute(NameOID.COMMON_NAME, "roqsim simulated robot CA"),
        ]
    )
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(until)
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                key_cert_sign=True,
                crl_sign=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .sign(ca_key, hashes.SHA256())
    )
    key = ec.generate_private_key(ec.SECP256R1())
    cert = (
        x509.CertificateBuilder()
        .subject_name(
            x509.Name(
                [
                    x509.NameAttribute(NameOID.ORGANIZATION_NAME, "roqsim"),
                    x509.NameAttribute(NameOID.COMMON_NAME, "spot.robot"),
                ]
            )
        )
        .issuer_name(ca_name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(until)
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName(n) for n in DNS_NAMES]), critical=False
        )
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    pem = serialization.Encoding.PEM
    private = dict(
        encoding=pem,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    _write(files.key, key.private_bytes(**private), secret=True)
    _write(files.cert, cert.public_bytes(pem), secret=False)
    _write(files.ca, ca_cert.public_bytes(pem), secret=False)


def covers(cert_pem: bytes, name: str = PROBE_AUTHORITY) -> bool:
    """Whether the certificate's subject alternative names cover ``name`` (one wildcard label)."""
    from cryptography import x509

    cert = x509.load_pem_x509_certificate(cert_pem)
    try:
        sans = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName)
    except x509.ExtensionNotFound:
        return False
    for pattern in sans.value.get_values_for_type(x509.DNSName):
        if pattern == name:
            return True
        if pattern.startswith("*.") and name.split(".", 1)[-1] == pattern[2:] and "." in name:
            return True
    return False


def given(config: dict, base_dir: Path, dir_for=None) -> CertificateFiles:
    """The files a world names, each resolved against *base_dir*, or against ``dir_for(key)`` for
    its key (``cert``, ``key``, ``ca``) where that is given -- the directory an override that set
    the key was written for."""

    def resolve(key) -> Path:
        path = Path(os.path.expanduser(str(config[key])))
        if path.is_absolute():
            return path
        return (Path(dir_for(key)) if dir_for is not None else base_dir) / path

    return CertificateFiles(resolve("cert"), resolve("key"), resolve("ca"))
