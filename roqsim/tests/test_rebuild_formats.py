"""``roqsim rebuild --format``: the default writes roqsim's types, any other format is a package's."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from roqsim import exit_status, rebuild


def test_format_is_taken_out_of_the_command_line_either_way():
    assert rebuild._split_format(["--state", "r.mcap", "--format", "x", "--list"]) == (
        "x",
        ["--state", "r.mcap", "--list"],
    )
    assert rebuild._split_format(["--format=x", "--state", "r.mcap"]) == (
        "x",
        ["--state", "r.mcap"],
    )
    assert rebuild._split_format(["--state", "r.mcap"]) == ("roqsim", ["--state", "r.mcap"])


def test_an_installed_format_gets_the_rest_of_the_command_line(monkeypatch):
    seen = []
    entry = SimpleNamespace(name="demo", load=lambda: lambda argv: seen.append(argv) or 0)
    monkeypatch.setattr(rebuild, "formats", lambda: {"demo": entry})
    assert rebuild.main(["--state", "r.mcap", "--format", "demo", "--output", "out"]) == 0
    assert seen == [["--state", "r.mcap", "--output", "out"]]


def test_a_format_not_installed_is_refused_by_name(monkeypatch, capsys):
    monkeypatch.setattr(rebuild, "formats", lambda: {})
    assert rebuild.main(["--state", "r.mcap", "--format", "nope"]) == exit_status.BAD_INPUT
    err = capsys.readouterr().err
    assert "'nope'" in err and "installed: roqsim" in err and rebuild.FORMATS_GROUP in err


def test_rosbag_is_registered_by_its_package():
    pytest.importorskip("roqsim_ros_messages")
    assert "rosbag" in rebuild.formats()


def test_a_shortened_format_is_refused_rather_than_ignored(capsys):
    with pytest.raises(SystemExit) as stop:
        rebuild.main(["--state", "r.mcap", "--form", "rosbag", "--list"])
    assert stop.value.code == 2
    assert "--format in full" in capsys.readouterr().err


def test_format_without_a_name_is_refused(capsys):
    assert rebuild.main(["--state", "r.mcap", "--format"]) == exit_status.BAD_INPUT
    assert "--format needs a name" in capsys.readouterr().err
