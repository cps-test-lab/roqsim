"""The certificate files a world names resolve where their keys do: beside the document that declared
the server, or, for a key an override set, beside the world being run."""

from __future__ import annotations

from pathlib import Path

from roqsim_spot_sdk.plugin import SpotSdkServerPlugin


def _server(base_dir, key_dirs=None):
    config = {
        "certificate": {"cert": "tls/server.pem", "key": "tls/server.key", "ca": "tls/ca.pem"}
    }
    plugin = SpotSdkServerPlugin(config, entity="spot")
    plugin.base_dir = Path(base_dir)
    plugin.key_dirs = dict(key_dirs or {})
    return plugin


def test_the_files_resolve_beside_the_document_that_declared_the_server(tmp_path):
    files = _server(tmp_path / "lib").certificate_files()
    assert files.cert == tmp_path / "lib" / "tls" / "server.pem"
    assert files.ca == tmp_path / "lib" / "tls" / "ca.pem"


def test_a_file_an_override_set_resolves_beside_the_world_being_run(tmp_path):
    run = tmp_path / "run"
    files = _server(tmp_path / "lib", {"certificate.cert": run}).certificate_files()
    assert files.cert == run / "tls" / "server.pem"  # the overridden key
    assert files.key == tmp_path / "lib" / "tls" / "server.key"  # the rest stay
    files = _server(tmp_path / "lib", {"certificate": run}).certificate_files()
    assert files.cert == files.key.parent / "server.pem" == run / "tls" / "server.pem"
