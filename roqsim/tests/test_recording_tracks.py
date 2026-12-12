"""The ``poses`` and ``joints`` channels of recording format 6: their CBOR layout, their values, and
what the writer refuses.

A track value is held as an int64 in micro-units, the names once in the channel's metadata. What a
reader gets back must be exactly the value format 5 wrote as JSON -- the six-decimal ``round`` of
the run's own value -- so every comparison here is bit for bit, ``-0.0`` the one documented
exception.
"""

from __future__ import annotations

import json
import math
import struct

import mujoco
import numpy as np
import pytest
from synthetic_recording import JSON_TRACKS, joints_message, poses_message, write_state_recording

from roqsim.capture import STATE_SPEC, StateRecorder, decimated, record_dtype, snap_fps
from roqsim.kinematics import body_twist
from roqsim.mcap_format import (
    CHANNEL_JOINTS,
    CHANNEL_POSES,
    POSE_FIELDS,
    TRACK_DECIMALS,
    Channel,
    RecordingError,
    micro_units,
    track_document,
    track_metadata,
)
from roqsim.recording import open_recording

_XML = """
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <geom type="plane" size="5 5 .1"/>
    <body name="base" pos="0 0 .3">
      <freejoint/>
      <geom type="box" size=".1 .1 .1"/>
      <body name="link" pos="0 0 .1">
        <joint name="hinge" type="hinge" axis="0 1 0"/>
        <geom type="capsule" size=".02" fromto="0 0 0 .3 0 0"/>
        <body name="tool" pos=".3 0 0">
          <joint name="slide" type="slide" axis="1 0 0" range="-.1 .1"/>
          <geom type="sphere" size=".03"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <velocity joint="hinge" kv="2"/>
    <position joint="slide" kp="50"/>
  </actuator>
</mujoco>
"""


class _Ctx:
    """What a recorder needs of a run's context, and the hooks the engine runs before physics."""

    def __init__(self, model, data):
        self.model, self.data = model, data
        self.run = "#0"
        self.before_physics: list = []

    @property
    def sim_time(self) -> float:
        return float(self.data.time)

    def step(self) -> None:
        """One step as the engine takes it: the hooks before physics, then ``mj_step``."""
        for observe in self.before_physics:
            observe(self)
        mujoco.mj_step(self.model, self.data)


def _world():
    model = mujoco.MjModel.from_xml_string(_XML)
    data = mujoco.MjData(model)
    data.ctrl[:] = [3.0, 0.08]
    return model, _Ctx(model, data)


def _format5_rows(model, data, bodies) -> dict:
    """The ``bodies`` of a ``poses`` document as format 5 wrote it: ``round(float(v), 6)`` each."""
    out = {}
    for name in bodies:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        pos, quat = data.xpos[bid], data.xquat[bid]
        tw = body_twist(model, data, bid)
        values = [*pos, quat[1], quat[2], quat[3], quat[0], *tw.linear, *tw.angular]
        out[name] = [round(float(v), TRACK_DECIMALS) for v in values]
    return out


def _bits(value: float) -> bytes:
    return struct.pack("<d", value)


def _same(got: float, want: float) -> bool:
    """Bit for bit, except that a ``-0.0`` is read back as ``0.0``."""
    return _bits(got) == _bits(want) or (want == 0.0 and got == 0.0)


def _record(tmp_path, steps=400, fps=50, name="run.mcap", expected=None):
    model, ctx = _world()
    rec = StateRecorder(ctx, tmp_path / name, snap_fps(fps, model.opt.timestep), world="w.yaml")
    for _ in range(steps):
        ctx.step()
        if rec.sample(ctx) and expected is not None:
            expected.append(_format5_rows(model, ctx.data, ("base", "link", "tool")))
    rec.close()
    return model, ctx, open_recording(tmp_path / name)


# -- the layout ------------------------------------------------------------------------------------


def _cbor_head(data: bytes, pos: int) -> tuple[int, int, int]:
    """``(major type, value, next position)`` of the CBOR item head at ``pos``: a reader written
    here, so the layout is checked against RFC 8949 rather than against roqsim's own decoder."""
    first = data[pos]
    major, info = first >> 5, first & 0x1F
    if info < 24:
        return major, info, pos + 1
    size = {24: 1, 25: 2, 26: 4, 27: 8}[info]
    return major, int.from_bytes(data[pos + 1 : pos + 1 + size], "big"), pos + 1 + size


def test_the_track_channels_are_cbor_with_their_names_in_the_metadata(tmp_path):
    _, _, rec = _record(tmp_path, steps=50)
    poses, joints = rec.channel(CHANNEL_POSES), rec.channel(CHANNEL_JOINTS)
    assert (poses.message_encoding, joints.message_encoding) == ("cbor", "cbor")
    assert rec.schema(CHANNEL_POSES).name == "roqsim.poses"
    assert rec.schema(CHANNEL_JOINTS).name == "roqsim.joints"
    assert json.loads(poses.metadata["bodies"]) == rec.meta["tracks"]["bodies"]
    assert json.loads(poses.metadata["fields"]) == list(POSE_FIELDS)
    assert json.loads(joints.metadata["joints"]) == rec.meta["tracks"]["joints"] == [
        "hinge",
        "slide",
    ]
    assert poses.metadata["decimals"] == joints.metadata["decimals"] == "6"


def test_a_poses_message_is_the_documented_bytes(tmp_path):
    """``{"t": f64, "w": f64, "pose": tag 40 [[13, n], tag 79 bstr(13*n*8)]}``, in that order."""
    _, _, rec = _record(tmp_path, steps=50)
    n = len(rec.meta["tracks"]["bodies"])
    data = rec.message(CHANNEL_POSES, 1).data
    assert data[:3] == b"\xa3\x61t" and data[3] == 0xFB
    t = struct.unpack(">d", data[4:12])[0]
    assert t == rec.times[1]
    assert data[12:14] == b"\x61w" and data[14] == 0xFB
    assert data[23:28] == b"\x64pose"
    pos = 28
    assert _cbor_head(data, pos)[:2] == (6, 40)
    pos = _cbor_head(data, pos)[2]
    assert data[pos : pos + 2] == b"\x82\x82"
    major, rows, pos = _cbor_head(data, pos + 2)
    _, cols, pos = _cbor_head(data, pos)
    assert (rows, cols) == (13, n)
    major, tag, pos = _cbor_head(data, pos)
    assert (major, tag) == (6, 79), "int64, little-endian"
    major, length, pos = _cbor_head(data, pos)
    assert (major, length) == (2, 13 * n * 8)
    assert pos + length == len(data), "nothing follows the array"
    k = np.frombuffer(data[pos:], dtype="<i8").reshape(13, n)
    body = rec.meta["tracks"]["bodies"].index("tool")
    assert (k[:, body] / 10**6).tolist() == rec.poses(1)["bodies"]["tool"]


# -- the values ------------------------------------------------------------------------------------


def test_the_values_are_format_5s_bit_for_bit_except_negative_zero(tmp_path):
    expected: list[dict] = []
    _, _, rec = _record(tmp_path, expected=expected)
    assert len(expected) == len(rec) > 10
    negative_zeros = 0
    for i, want in enumerate(expected):
        got = rec.poses(i)["bodies"]
        for name, values in want.items():
            for field, w, g in zip(POSE_FIELDS, values, got[name]):
                assert _same(g, w), (i, name, field, g, w)
                negative_zeros += math.copysign(1.0, w) < 0 and w == 0.0
    assert all(math.copysign(1.0, v) > 0 for d in (rec.poses(i) for i in range(len(rec)))
               for row in d["bodies"].values() for v in row if v == 0.0)
    assert negative_zeros, "the run holds a -0.0, so the one exception is exercised"


def test_micro_units_are_the_digits_of_round_to_six_decimals():
    """Including the values whose scaled product lands next to a half, where ``rint(x * 1e6)``
    alone can round the other way from ``round(x, 6)``."""
    rng = np.random.default_rng(7)
    values = np.concatenate(
        [
            rng.normal(0.0, 3.0, 20000),
            rng.normal(0.0, 3000.0, 2000),
            (np.arange(-2000, 2000) + 0.5) / 10**6,  # exactly on a half, as far as a double can be
            np.array([0.0, -0.0, -4e-9, 2147.483647, -1e9, 1e12]),
        ]
    )
    k = micro_units(values, lambda i: str(i))
    assert k.dtype == np.int64
    want = [round(float(v), 6) for v in values]
    got = (k / 10**6).tolist()
    assert all(_same(g, w) for g, w in zip(got, want))
    assert got != (k * 1e-6).tolist(), "a multiplication is not the same number"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 1e13])
def test_a_pose_value_no_track_can_hold_is_refused_naming_body_and_field(tmp_path, bad):
    model, ctx = _world()
    rec = StateRecorder(ctx, tmp_path / "run.mcap", snap_fps(50, model.opt.timestep))
    ctx.step()
    ctx.data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tool"), 1] = bad
    with pytest.raises(RecordingError, match=r"body 'tool' field 'y' is .*cannot hold"):
        rec.sample(ctx)


def test_a_joint_value_no_track_can_hold_is_refused_naming_the_joint():
    with pytest.raises(RecordingError, match=r"joint 'slide' is nan"):
        micro_units(np.array([0.1, float("nan")]), lambda i: f"joint {['hinge', 'slide'][i]!r}")


# -- format 5 and the readers ----------------------------------------------------------------------


def _channel(topic: str, encoding: str, metadata: dict) -> Channel:
    return Channel(1, 1, topic, encoding, metadata)


def test_either_format_gives_the_same_documents():
    rows = {"a": [1.0, -2.5, 0.123456, 0, 0, 0, 1, 0.1, 0, 0, 0, 0, 3.0], "b": [7.0] * 13}
    q = {"hinge": 12.345678, "slide": -0.05}
    meta = track_metadata(list(rows), list(q))
    for topic, message, key in (
        (CHANNEL_POSES, poses_message, rows),
        (CHANNEL_JOINTS, joints_message, q),
    ):
        old = track_document(_channel(topic, "json", {}), message(JSON_TRACKS, 1.5, 9.0, key))
        new = track_document(_channel(topic, "cbor", meta[topic]), message(6, 1.5, 9.0, key))
        assert old == new and new["t"] == 1.5 and new["w"] == 9.0


@pytest.mark.parametrize(
    "metadata,named",
    [
        ({"fields": json.dumps(list(POSE_FIELDS)), "decimals": "6"}, "has no 'bodies'"),
        ({"bodies": '["a"]', "fields": json.dumps(list(POSE_FIELDS))}, "has no 'decimals'"),
        ({"bodies": '["a", "b"]', "fields": json.dumps(list(POSE_FIELDS)), "decimals": "6"},
         r"shape \(13, 1\), not \(13, 2\)"),
        ({"bodies": '["a"]', "fields": '["x"]', "decimals": "6"}, "fields are"),
    ],
)
def test_a_cbor_track_it_cannot_read_is_refused_by_name(metadata, named):
    data = poses_message(6, 0.0, 0.0, {"a": [0.0] * 13})
    with pytest.raises(RecordingError, match=named):
        track_document(_channel(CHANNEL_POSES, "cbor", metadata), data)


def test_a_track_in_another_encoding_is_refused_by_name():
    with pytest.raises(RecordingError, match="'protobuf', which is neither json nor cbor"):
        track_document(_channel(CHANNEL_POSES, "protobuf", {}), b"")


def _state_meta(model, version):
    return {
        "format_version": version,
        "state_size": mujoco.mj_stateSize(model, STATE_SPEC),
        "capture_fps": [25, 1],
        "camera_track": False,
        "state_spec": STATE_SPEC,
    }


@pytest.mark.parametrize("version", [5, 6])
def test_a_format_5_and_a_format_6_file_both_open_with_their_tracks(tmp_path, version):
    model, _ = _world()
    meta = _state_meta(model, version)
    samples = np.zeros(3, record_dtype(meta["state_size"], False))
    samples["t"] = [0.0, 0.04, 0.08]
    write_state_recording(tmp_path / "r.mcap", meta, samples)
    rec = open_recording(tmp_path / "r.mcap")
    assert rec.channel(CHANNEL_POSES).message_encoding == ("json" if version == 5 else "cbor")
    assert rec.poses(2)["bodies"] == {} and rec.poses(2)["t"] == 0.08
    assert rec.joints(1)["q"] == {}


# -- copies ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("version", [5, 6])
def test_decimating_keeps_the_track_channels_encoding_and_metadata(tmp_path, version):
    if version == 6:
        _, _, rec = _record(tmp_path, steps=200)
    else:
        model, _ = _world()
        meta = _state_meta(model, version)
        samples = np.zeros(6, record_dtype(meta["state_size"], False))
        samples["t"] = np.arange(6) * 0.04
        write_state_recording(tmp_path / "run.mcap", meta, samples)
        rec = open_recording(tmp_path / "run.mcap")
    thin = open_recording(decimated(rec, 2, tmp_path / "thin.mcap"))
    for topic in (CHANNEL_POSES, CHANNEL_JOINTS):
        assert thin.channel(topic).message_encoding == rec.channel(topic).message_encoding
        assert thin.channel(topic).metadata == rec.channel(topic).metadata
        assert thin.schema(topic).data == rec.schema(topic).data
    for i in range(len(thin)):
        assert thin.poses(i) == rec.poses(2 * i)
        assert thin.joints(i) == rec.joints(2 * i)
