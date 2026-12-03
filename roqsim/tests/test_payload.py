"""The payload encoding gives back exactly what it was given (roqsim.payload)."""

from __future__ import annotations

import dataclasses
import math
import struct

import numpy as np
import pytest

from roqsim import payload as P
from roqsim import types as T


def roundtrip(value, cls=None):
    return P.decode_as(P.encode(value), cls if cls is not None else type(value))


def test_every_neutral_type_round_trips_field_for_field():
    values = [
        T.Twist(0.25, 0.0, 0.0, 0.0, 0.0, -0.5),
        T.Pose(np.array([1.0, 2.0, 3.0]), np.array([1.0, 0.0, 0.0, 0.0]), "map"),
        T.Odometry.planar(-8.0, 0.1, 0.3, 0.26, 0.0, 0.1),
        T.JointState(["l", "r"], np.array([0.1, 0.2]), np.array([1.5, 1.6])),
        T.JointState(["l"], np.array([0.1]), np.array([1.5]), np.array([0.01])),
        T.Imu(linear_acceleration=np.array([0.0, 0.0, 9.81]), orientation_valid=False),
        T.LaserScan(np.array([1.0, np.inf, 0.5], np.float32), -math.pi, math.pi, 0.1, 0.15, 12.0),
        T.CameraInfo(320, 240, 277.0, 277.0, 160.5, 120.5),
        T.PointCloud(np.arange(12, dtype=np.float32).reshape(4, 3)),
        T.Transform("odom", "base_link", np.array([1.0, 2.0, 0.0]), np.array([1.0, 0, 0, 0])),
        T.Transforms([T.Transform("a", "b"), T.Transform("b", "c")]),
        T.Wrench(np.array([1.0, 0, 0]), np.array([0, 0, 2.0])),
        T.Image(np.zeros((2, 3, 3), np.uint8), "rgb8", 1.25),
    ]
    for value in values:
        back = roundtrip(value)
        assert type(back) is type(value)
        for f in dataclasses.fields(value):
            a, b = getattr(value, f.name), getattr(back, f.name)
            if isinstance(a, np.ndarray):
                assert b.dtype == a.dtype and b.shape == a.shape
                assert a.tobytes() == b.tobytes(), f"{type(value).__name__}.{f.name}"
            elif isinstance(a, list) and a and dataclasses.is_dataclass(a[0]):
                assert [type(x) for x in b] == [type(x) for x in a]
            else:
                assert a == b, f"{type(value).__name__}.{f.name}"


def test_non_finite_values_and_widths_survive():
    depth = np.array([[np.nan, 1.5], [np.inf, -np.inf]], dtype=np.float32)
    back = P.decode(P.encode(depth))
    assert back.dtype == np.float32 and back.shape == (2, 2)
    assert back.tobytes() == depth.tobytes()  # NaN's bit pattern included
    assert math.isinf(P.decode(P.encode(float("inf"))))
    assert P.decode(P.encode(np.float32(0.1))) == np.float32(0.1)
    # A Python float is written as float64, so 0.1 is not rounded through float32.
    assert P.decode(P.encode(0.1)) == 0.1


def test_bool_and_integer_arrays_keep_their_dtype():
    for arr in (
        np.array([True, False, True]),
        np.arange(6, dtype=np.uint16).reshape(2, 3),
        np.array([-1, 2], dtype=np.int64),
    ):
        back = P.decode(P.encode(arr))
        assert back.dtype == arr.dtype and np.array_equal(back, arr)


def test_a_value_it_cannot_hold_exactly_is_refused_by_name():
    with pytest.raises(P.PayloadError, match="set"):
        P.encode({"x": {1, 2}})
    with pytest.raises(P.PayloadError, match="string"):
        P.encode({1: "a"})


def test_the_encoding_is_cbor_as_rfc_8949_spells_it():
    # A float64 is major type 7 / 27; a short text is 0x60 | len; a map 0xa0 | n.
    assert P.encode(1.5) == b"\xfb" + struct.pack(">d", 1.5)
    assert P.encode({"a": 1}) == b"\xa1\x61a\x01"
    # A float32 array is RFC 8746 tag 85 (0xd8 0x55) around a byte string.
    assert P.encode(np.array([1.0], np.float32)).startswith(b"\xd8\x55\x44")


def test_an_independent_cbor_reader_agrees():
    cbor2 = pytest.importorskip("cbor2")
    value = {"t": 1.5, "n": -3, "s": "x", "b": True, "z": None, "l": [1, 2]}
    assert cbor2.loads(P.encode(value)) == value
    tag = cbor2.loads(P.encode(np.array([1.0, 2.0], np.float64)))
    assert tag.tag == 86 and np.frombuffer(tag.value, "<f8").tolist() == [1.0, 2.0]


def test_the_schema_names_fields_units_and_required_ones():
    s = P.schema(T.LaserScan)
    assert s["title"] == "roqsim.types.LaserScan"
    assert s["properties"]["ranges"]["x-unit"] == "m"
    assert s["properties"]["angle_min"]["type"] == "number"
    assert "ranges" in s["required"]
    assert P.schema(bool)["type"] == "boolean"
