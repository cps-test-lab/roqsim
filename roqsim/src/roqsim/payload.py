"""roqsim's own types as bytes: the encoding a recording stores an endpoint's payload in.

A recording holds what an endpoint gave or took (:mod:`roqsim.capture`), in roqsim's own types
(:mod:`roqsim.types`, or any dataclass a plugin declares) and never as a transport's message. This
module turns such a value into bytes and back, exactly: a ``float32`` array stays ``float32``, an
infinite range stays ``inf``, a ``NaN`` depth stays ``NaN``.

**The encoding is CBOR** (RFC 8949), one of mcap's well-known message encodings, so any mcap tool
can open the channels:

* a dataclass is a map of its fields by name, in declaration order;
* a ``numpy`` array is an RFC 8746 typed array of its own dtype, little-endian (tag 64..86), and one
  of more than one dimension is the row-major multi-dimensional array around it (tag 40); a boolean
  array is a ``uint8`` typed array inside tag 40 with the dtype named (see :data:`BOOL_ARRAY_TAG`);
* a Python ``float`` is a float64, a ``numpy`` scalar keeps its own width;
* ``bool``, ``int``, ``str``, ``bytes``, ``None``, lists, tuples and maps with string keys are CBOR's
  own.

Nothing else is accepted: a value that cannot be written exactly raises :class:`PayloadError` naming
it, rather than being written approximately.

:func:`schema` describes a type as a JSON schema, which is what a channel's schema record carries, so
a reader without roqsim can say what the fields are. :func:`decode_as` rebuilds the dataclass.
"""

from __future__ import annotations

import dataclasses
import struct
import typing
from typing import Any

import numpy as np

__all__ = ["PayloadError", "decode", "decode_as", "encode", "plain", "schema", "type_name"]

#: The mcap message encoding of a payload channel.
MESSAGE_ENCODING = "cbor"
#: The mcap schema encoding of its schema record.
SCHEMA_ENCODING = "jsonschema"

#: RFC 8746 typed-array tags, little-endian, by numpy dtype string.
_TAGS = {
    "|u1": 64,
    "<u2": 69,
    "<u4": 70,
    "<u8": 71,
    "|i1": 72,
    "<i2": 77,
    "<i4": 78,
    "<i8": 79,
    "<f2": 84,
    "<f4": 85,
    "<f8": 86,
}
_DTYPES = {tag: np.dtype(code) for code, tag in _TAGS.items()}
#: RFC 8746's multi-dimensional array, row-major: ``[dimensions, typed array]``.
MULTI_DIM_TAG = 40
#: A boolean array: tag 40 around ``[dimensions, uint8 typed array]`` with this tag outside it.
#: CBOR registers no boolean typed array; this private-use tag keeps the dtype so a ``bool`` array
#: comes back as one.
BOOL_ARRAY_TAG = 1_380_799_809  # "RQBA"


class PayloadError(TypeError):
    """A value this encoding cannot hold exactly (see the message)."""


# -- encoding ---------------------------------------------------------------------------------------
def _head(major: int, value: int) -> bytes:
    if value < 24:
        return bytes([(major << 5) | value])
    if value < 0x100:
        return bytes([(major << 5) | 24, value])
    if value < 0x10000:
        return bytes([(major << 5) | 25]) + struct.pack(">H", value)
    if value < 0x100000000:
        return bytes([(major << 5) | 26]) + struct.pack(">I", value)
    if value < 0x10000000000000000:
        return bytes([(major << 5) | 27]) + struct.pack(">Q", value)
    raise PayloadError(f"the integer {value} does not fit 64 bits")


def _array(arr: np.ndarray, out: list) -> None:
    arr = np.asarray(arr)
    boolean = arr.dtype == np.bool_
    flat = arr.astype(np.uint8) if boolean else arr
    dtype = flat.dtype.newbyteorder("<") if flat.dtype.byteorder == ">" else flat.dtype
    tag = _TAGS.get(dtype.str)
    if tag is None:
        raise PayloadError(f"a numpy array of dtype {arr.dtype} has no typed-array tag")
    data = np.ascontiguousarray(flat, dtype=dtype).tobytes()
    if boolean:
        out.append(_head(6, BOOL_ARRAY_TAG))
    if arr.ndim != 1 or boolean:
        out.append(_head(6, MULTI_DIM_TAG))
        out.append(_head(4, 2))
        out.append(_head(4, arr.ndim))
        for n in arr.shape:
            out.append(_head(0, int(n)))
    out.append(_head(6, tag))
    out.append(_head(2, len(data)))
    out.append(data)


def _encode(value: Any, out: list, where: str) -> None:
    if value is None:
        out.append(b"\xf6")
    elif value is True or value is False:
        out.append(b"\xf5" if value else b"\xf4")
    elif isinstance(value, np.ndarray):
        _array(value, out)
    elif isinstance(value, np.bool_):
        out.append(b"\xf5" if bool(value) else b"\xf4")
    elif isinstance(value, np.floating):
        if value.dtype == np.float32:
            out.append(b"\xfa" + struct.pack(">f", float(value)))
        elif value.dtype == np.float16:
            out.append(b"\xf9" + struct.pack(">e", float(value)))
        else:
            out.append(b"\xfb" + struct.pack(">d", float(value)))
    elif isinstance(value, (int, np.integer)):
        n = int(value)
        out.append(_head(0, n) if n >= 0 else _head(1, -1 - n))
    elif isinstance(value, float):
        out.append(b"\xfb" + struct.pack(">d", value))
    elif isinstance(value, str):
        data = value.encode("utf-8")
        out.append(_head(3, len(data)))
        out.append(data)
    elif isinstance(value, (bytes, bytearray, memoryview)):
        data = bytes(value)
        out.append(_head(2, len(data)))
        out.append(data)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = dataclasses.fields(value)
        out.append(_head(5, len(fields)))
        for f in fields:
            _encode(f.name, out, where)
            _encode(getattr(value, f.name), out, f"{where}.{f.name}")
    elif isinstance(value, typing.Mapping):
        out.append(_head(5, len(value)))
        for key, item in value.items():
            if not isinstance(key, str):
                raise PayloadError(f"{where}: a map key must be a string, got {key!r}")
            _encode(key, out, where)
            _encode(item, out, f"{where}.{key}")
    elif isinstance(value, (list, tuple)):
        out.append(_head(4, len(value)))
        for i, item in enumerate(value):
            _encode(item, out, f"{where}[{i}]")
    else:
        raise PayloadError(
            f"{where}: a {type(value).__name__} cannot be stored exactly; a payload is a "
            "dataclass, a numpy array, a number, a bool, a string, bytes, None, or a list or map "
            "of them"
        )


def encode(value: Any) -> bytes:
    """*value* as CBOR (see the module docstring)."""
    out: list[bytes] = []
    _encode(value, out, type(value).__name__)
    return b"".join(out)


# -- decoding ---------------------------------------------------------------------------------------
class _Reader:
    __slots__ = ("data", "pos")

    def __init__(self, data: bytes) -> None:
        self.data = memoryview(data)
        self.pos = 0

    def take(self, n: int) -> memoryview:
        if self.pos + n > len(self.data):
            raise PayloadError("the payload ends inside a value")
        chunk = self.data[self.pos : self.pos + n]
        self.pos += n
        return chunk

    def head(self) -> tuple[int, int]:
        first = self.take(1)[0]
        major, info = first >> 5, first & 0x1F
        if info < 24:
            return major, info
        if info == 24:
            return major, self.take(1)[0]
        if info == 25:
            return major, struct.unpack(">H", self.take(2))[0]
        if info == 26:
            return major, struct.unpack(">I", self.take(4))[0]
        if info == 27:
            return major, struct.unpack(">Q", self.take(8))[0]
        if major == 7:
            return major, info
        raise PayloadError(
            f"indefinite or reserved length (additional info {info}) is not used here"
        )


def _decode(r: _Reader) -> Any:
    pos = r.pos
    first = r.data[pos]
    if first == 0xFA:
        r.pos += 1
        return np.float32(struct.unpack(">f", r.take(4))[0])
    if first == 0xFB:
        r.pos += 1
        return struct.unpack(">d", r.take(8))[0]
    if first == 0xF9:
        r.pos += 1
        return np.float16(struct.unpack(">e", r.take(2))[0])
    major, value = r.head()
    if major == 0:
        return value
    if major == 1:
        return -1 - value
    if major == 2:
        return bytes(r.take(value))
    if major == 3:
        return bytes(r.take(value)).decode("utf-8")
    if major == 4:
        return [_decode(r) for _ in range(value)]
    if major == 5:
        out = {}
        for _ in range(value):
            key = _decode(r)
            out[key] = _decode(r)
        return out
    if major == 6:
        return _tagged(value, r)
    if major == 7:
        if value == 20:
            return False
        if value == 21:
            return True
        if value in (22, 23):
            return None
    raise PayloadError(f"a CBOR item (major {major}, {value}) this encoding does not write")


def _tagged(tag: int, r: _Reader) -> Any:
    if tag in _DTYPES:
        major, n = r.head()
        if major != 2:
            raise PayloadError(f"typed-array tag {tag} around a non-byte-string")
        return np.frombuffer(bytes(r.take(n)), dtype=_DTYPES[tag]).copy()
    if tag == MULTI_DIM_TAG:
        dims, flat = _decode(r)
        return np.asarray(flat).reshape([int(d) for d in dims])
    if tag == BOOL_ARRAY_TAG:
        return np.asarray(_decode(r)).astype(np.bool_)
    raise PayloadError(f"CBOR tag {tag} is not one this encoding writes")


def decode(data: bytes) -> Any:
    """CBOR bytes back to plain values: maps, lists, numpy arrays, numbers, strings."""
    r = _Reader(bytes(data))
    value = _decode(r)
    if r.pos != len(r.data):
        raise PayloadError(f"{len(r.data) - r.pos} bytes follow the payload")
    return value


def decode_as(data: bytes | Any, cls: type | None) -> Any:
    """CBOR bytes (or an already decoded value) as *cls*: a dataclass is rebuilt field by field,
    nested dataclasses included; any other *cls* gets the decoded value as it is."""
    value = decode(data) if isinstance(data, (bytes, bytearray, memoryview)) else data
    return _rebuild(value, cls)


def _rebuild(value: Any, cls: Any) -> Any:
    origin = typing.get_origin(cls)
    if origin is typing.Annotated:
        return _rebuild(value, typing.get_args(cls)[0])
    if origin in (typing.Union, getattr(__import__("types"), "UnionType", None)):
        options = [a for a in typing.get_args(cls) if a is not type(None)]
        if value is None or len(options) != 1:
            return value
        return _rebuild(value, options[0])
    if isinstance(cls, type) and dataclasses.is_dataclass(cls) and isinstance(value, dict):
        hints = typing.get_type_hints(cls, include_extras=True)
        kwargs = {
            f.name: _rebuild(value[f.name], hints.get(f.name))
            for f in dataclasses.fields(cls)
            if f.name in value
        }
        return cls(**kwargs)
    if origin in (list, tuple) and isinstance(value, list):
        args = [a for a in typing.get_args(cls) if a is not Ellipsis]
        items = [_rebuild(v, args[0]) for v in value] if len(args) == 1 else value
        return tuple(items) if origin is tuple else items
    if cls is float and isinstance(value, (int, np.floating)) and not isinstance(value, bool):
        return float(value)
    return value


# -- describing -------------------------------------------------------------------------------------
def type_name(cls: Any) -> str:
    """The qualified name a channel's metadata gives a payload type: ``roqsim.types.Odometry``."""
    if cls is None:
        return "map"
    return f"{cls.__module__}.{cls.__qualname__}" if isinstance(cls, type) else str(cls)


def _type_schema(hint: Any) -> dict:
    origin = typing.get_origin(hint)
    if origin is typing.Annotated:
        args = typing.get_args(hint)
        base = _type_schema(args[0])
        for meta in args[1:]:
            unit = getattr(meta, "symbol", None)
            if unit:
                base["x-unit"] = unit
            dims = getattr(meta, "dims", None)
            if dims is not None:
                base["x-shape"] = [d for d in dims]
        return base
    if origin in (typing.Union, getattr(__import__("types"), "UnionType", None)):
        return {"anyOf": [_type_schema(a) for a in typing.get_args(hint)]}
    if hint is type(None):
        return {"type": "null"}
    if hint is bool:
        return {"type": "boolean"}
    if hint is int:
        return {"type": "integer"}
    if hint is float:
        return {"type": "number"}
    if hint is str:
        return {"type": "string"}
    if hint in (bytes, bytearray):
        return {"type": "string", "contentEncoding": "cbor-bytes"}
    if hint is np.ndarray or origin is np.ndarray:
        dtype = None
        args = typing.get_args(hint)
        if len(args) == 2:
            dt_args = typing.get_args(args[1])
            if dt_args:
                dtype = getattr(dt_args[0], "__name__", str(dt_args[0]))
        out = {"type": "array", "x-cbor": "RFC 8746 typed array"}
        if dtype:
            out["x-dtype"] = dtype
        return out
    if origin in (list, tuple, typing.Sequence):
        args = typing.get_args(hint)
        return {"type": "array", **({"items": _type_schema(args[0])} if args else {})}
    if origin in (dict, typing.Mapping):
        return {"type": "object"}
    if isinstance(hint, type) and dataclasses.is_dataclass(hint):
        return schema(hint)
    return {}


def schema(cls: Any) -> dict:
    """A JSON schema of *cls*: a dataclass's fields with their types, units and shapes."""
    if not (isinstance(cls, type) and dataclasses.is_dataclass(cls)):
        out = _type_schema(cls) if cls is not None else {"type": "object"}
        out["title"] = type_name(cls)
        return out
    hints = typing.get_type_hints(cls, include_extras=True)
    props = {f.name: _type_schema(hints.get(f.name)) for f in dataclasses.fields(cls)}
    required = [
        f.name
        for f in dataclasses.fields(cls)
        if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
    ]
    return {
        "title": type_name(cls),
        "type": "object",
        "properties": props,
        "required": required,
        "x-encoding": "CBOR; arrays are RFC 8746 typed arrays",
    }


def plain(value: Any) -> Any:
    """*value* as JSON-able data: dataclasses as dicts, arrays as lists. For a report, not storage."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, typing.Mapping):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value
