"""ROS 2 messages without ROS: objects to fill, and the bytes a ROS 2 publisher puts on the wire.

The converters of :mod:`roqsim_ros_messages.typemap` fill a message by its attributes
(``msg.header.stamp = stamp``, ``msg.pose.pose.position.x = ...``). The ROS 2 bridge hands them an
``rclpy`` message; an export with no ROS installed hands them one of these, made from the type's
definition (:mod:`roqsim_ros_messages.definitions`), and :func:`serialize` turns it into CDR. One set
of converters therefore serves both, and an exported message is the one the bridge published.

* :func:`message_class` / :func:`new` -- a message object with every field at its default, nested
  messages included; :func:`new` with ``like=`` an ``rclpy`` message makes an ``rclpy`` one instead,
  so a converter that builds a nested message (a ``TransformStamped`` in a ``TFMessage``) builds it
  of the same kind as the message it fills.
* :func:`serialize` -- little-endian plain CDR with its 4-byte encapsulation header, as ROS 2's
  default middleware writes it: every primitive aligned to its own size counted from after the
  header, a sequence a ``uint32`` count then its elements, a string a ``uint32`` length including
  its terminating NUL, the whole padded to a multiple of four bytes as the middleware sends it.
* :func:`schema` -- the ``ros2msg`` text an mcap ``ros2`` profile file carries for the type.

A type this package has no definition of is refused by name (:class:`UnknownType`).
"""

from __future__ import annotations

import array
import functools
import importlib
import re
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np

from .definitions import DEFINITIONS

__all__ = ["Message", "UnknownType", "canonical", "message_class", "new", "schema", "serialize"]

_SEPARATOR = "\n" + "=" * 80 + "\n"

#: Each primitive's struct code, little-endian; ``string`` is handled on its own.
_PRIMITIVES = {
    "bool": "?",
    "byte": "B",
    "char": "B",
    "int8": "b",
    "uint8": "B",
    "int16": "h",
    "uint16": "H",
    "int32": "i",
    "uint32": "I",
    "int64": "q",
    "uint64": "Q",
    "float32": "f",
    "float64": "d",
}
#: The spelling ``rclpy``'s ``get_fields_and_field_types`` uses, which the by-name mapping reads.
_RCLPY_NAMES = {
    "bool": "boolean",
    "byte": "octet",
    "char": "uint8",
    "float32": "float",
    "float64": "double",
}

_FIELD = re.compile(
    r"^(?P<type>[\w/]+)(?P<string_bound><=\d+)?(?P<array>\[(?P<bound><=)?(?P<size>\d*)\])?\s+(?P<name>\w+)(?:\s*=\s*(?P<const>.+)|\s+(?P<default>.+))?$"
)


class UnknownType(KeyError):
    """A message type this package has no definition of."""

    def __str__(self) -> str:
        return (
            f"no ROS-free definition of {self.args[0]!r}; roqsim_ros_messages knows "
            f"{', '.join(sorted(DEFINITIONS))}"
        )


def canonical(type_name: str) -> str:
    """``sensor_msgs.msg.Image`` or ``sensor_msgs/Image`` as ``sensor_msgs/msg/Image``."""
    name = type_name.replace(".", "/")
    parts = name.split("/")
    if len(parts) == 2:
        return f"{parts[0]}/msg/{parts[1]}"
    return name


@dataclass(frozen=True)
class Field:
    name: str
    type: str  # a primitive, "string", or a canonical message type
    array: str | None  # None, "fixed", "sequence"
    size: int = 0  # the fixed length

    @property
    def primitive(self) -> bool:
        return self.type in _PRIMITIVES

    def rclpy_type(self) -> str:
        base = _RCLPY_NAMES.get(self.type, self.type)
        if "/" in base:
            pkg, _, name = base.split("/")
            base = f"{pkg}/{name}"
        if self.array == "sequence":
            return f"sequence<{base}>"
        if self.array == "fixed":
            return f"{base}[{self.size}]"
        return base


@dataclass(frozen=True)
class Definition:
    type: str
    fields: tuple[Field, ...]
    constants: tuple[tuple[str, Any], ...]


def _qualify(type_name: str, package: str) -> str:
    if type_name in _PRIMITIVES or type_name in ("string", "wstring"):
        return "string" if type_name == "wstring" else type_name
    if "/" not in type_name:
        return f"{package}/msg/{type_name}"
    return canonical(type_name)


def _constant(type_name: str, text: str):
    text = text.strip()
    if type_name == "string":
        return text.strip("'\"")
    if type_name in ("float32", "float64"):
        return float(text)
    if type_name == "bool":
        return text.lower() in ("true", "1")
    return int(text, 0)


def _parse(type_name: str, text: str) -> Definition:
    package = type_name.split("/")[0]
    fields, constants = [], []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        m = _FIELD.match(line)
        if m is None:
            raise ValueError(f"{type_name}: cannot read the definition line {raw!r}")
        base = _qualify(m["type"], package)
        if m["const"] is not None:
            constants.append((m["name"], _constant(base, m["const"])))
            continue
        array_kind, size = None, 0
        if m["array"]:
            if m["size"] and not m["bound"]:
                array_kind, size = "fixed", int(m["size"])
            else:
                array_kind = "sequence"
        fields.append(Field(m["name"], base, array_kind, size))
    return Definition(type_name, tuple(fields), tuple(constants))


@functools.cache
def _definitions() -> dict[str, Definition]:
    out: dict[str, Definition] = {}
    for top, text in DEFINITIONS.items():
        sections = text.split(_SEPARATOR)
        out.setdefault(top, _parse(top, sections[0]))
        for section in sections[1:]:
            head, _, body = section.partition("\n")
            name = canonical(head.removeprefix("MSG: ").strip())
            out.setdefault(name, _parse(name, body))
    return out


def definition(type_name: str) -> Definition:
    name = canonical(type_name)
    try:
        return _definitions()[name]
    except KeyError:
        raise UnknownType(name) from None


def known(type_name: str) -> bool:
    return canonical(type_name) in _definitions()


def schema(type_name: str) -> str:
    """The ``ros2msg`` schema of a top-level type, as ``ros2 bag record`` stores it in an mcap."""
    name = canonical(type_name)
    try:
        return DEFINITIONS[name]
    except KeyError:
        raise UnknownType(name) from None


# -- objects ----------------------------------------------------------------------------------------
class Message:
    """A ROS 2 message without ROS: its fields as attributes, at their defaults until filled."""

    __slots__ = ()
    _definition: Definition

    def __init__(self, **values: Any) -> None:
        for f in self._definition.fields:
            object.__setattr__(self, f.name, _default(f))
        for key, value in values.items():
            setattr(self, key, value)

    def __setattr__(self, key: str, value: Any) -> None:
        if key not in self.__slots__:
            raise AttributeError(
                f"{self._definition.type} has no field {key!r}; its fields are "
                f"{', '.join(f.name for f in self._definition.fields)}"
            )
        object.__setattr__(self, key, value)

    @classmethod
    def get_fields_and_field_types(cls) -> dict[str, str]:
        """``{field: type}`` in ``rclpy``'s spelling, which the by-name mapping reads."""
        return {f.name: f.rclpy_type() for f in cls._definition.fields}

    def __repr__(self) -> str:
        inner = ", ".join(f"{f.name}={getattr(self, f.name)!r}" for f in self._definition.fields)
        return f"{self._definition.type}({inner})"

    def __eq__(self, other) -> bool:
        return type(other) is type(self) and serialize(self) == serialize(other)

    __hash__ = None


def _default(f: Field):
    if f.array == "sequence":
        return []
    if f.array == "fixed":
        return [_scalar_default(f.type) for _ in range(f.size)]
    return _scalar_default(f.type)


def _scalar_default(type_name: str):
    if type_name == "string":
        return ""
    if type_name == "bool":
        return False
    if type_name in ("float32", "float64"):
        return 0.0
    if type_name in _PRIMITIVES:
        return 0
    return message_class(type_name)()


@functools.cache
def message_class(type_name: str) -> type[Message]:
    """The ROS-free class of *type_name* (``sensor_msgs/msg/LaserScan`` or the dotted spelling)."""
    d = definition(type_name)
    attrs: dict[str, Any] = {
        "__slots__": tuple(f.name for f in d.fields),
        "_definition": d,
        "__msgtype__": d.type,
    }
    attrs.update(dict(d.constants))
    return type(d.type.rsplit("/", 1)[-1], (Message,), attrs)


def new(type_name: str, like: Any = None, **values: Any):
    """A message of *type_name*: ROS-free, unless *like* is an ``rclpy`` message, whose kind it then
    takes (``geometry_msgs.msg.TransformStamped`` imported from its package)."""
    if like is None or isinstance(like, Message):
        return message_class(type_name)(**values)
    name = canonical(type_name)
    pkg, kind, cls = name.split("/")
    return getattr(importlib.import_module(f"{pkg}.{kind}"), cls)(**values)


def time(sec: int, nanosec: int, like: Any = None):
    """A ``builtin_interfaces/Time``, of the kind of *like* (see :func:`new`)."""
    return new("builtin_interfaces/msg/Time", like, sec=int(sec), nanosec=int(nanosec))


# -- CDR --------------------------------------------------------------------------------------------
class _Writer:
    HEADER = b"\x00\x01\x00\x00"  # CDR_LE, no options

    def __init__(self) -> None:
        self.buf = bytearray(self.HEADER)

    def align(self, size: int) -> None:
        pad = -(len(self.buf) - 4) % size
        if pad:
            self.buf += b"\x00" * pad

    def primitive(self, code: str, value) -> None:
        size = struct.calcsize(code)
        self.align(size)
        if isinstance(value, (bytes, bytearray)):
            value = value[0] if value else 0
        if code == "?":
            value = bool(value)
        elif code in "fd":
            value = float(value)
        else:
            value = int(value)
        self.buf += struct.pack("<" + code, value)

    def string(self, value: str) -> None:
        raw = (value or "").encode("utf-8")
        self.primitive("I", len(raw) + 1)
        self.buf += raw + b"\x00"

    def primitives(self, code: str, values) -> None:
        """A run of one primitive type, from bytes, an ``array.array``, numpy or a list."""
        size = struct.calcsize(code)
        if isinstance(values, (bytes, bytearray, memoryview)):
            data = bytes(values)
            if size != 1:
                data = np.frombuffer(data, dtype=np.dtype("<" + code)).tobytes()
        elif isinstance(values, array.array):
            data = (
                np.frombuffer(values.tobytes(), dtype=values.typecode).astype("<" + code).tobytes()
            )
        else:
            data = np.asarray(
                [v[0] if isinstance(v, (bytes, bytearray)) else v for v in values]
                if not isinstance(values, np.ndarray)
                else values,
                dtype=np.dtype("<" + code) if code != "?" else np.bool_,
            ).tobytes()
        if data:
            self.align(size)
            self.buf += data


def _count(values) -> int:
    if isinstance(values, (bytes, bytearray, memoryview)):
        return len(bytes(values))
    return len(values)


def _write(w: _Writer, value, d: Definition) -> None:
    for f in d.fields:
        v = getattr(value, f.name)
        if f.array is None:
            _write_one(w, f.type, v)
            continue
        if f.array == "sequence":
            n = _count(v) if not f.primitive else _primitive_count(f.type, v)
            w.primitive("I", n)
        if f.primitive:
            w.primitives(_PRIMITIVES[f.type], v)
        else:
            for item in v:
                _write_one(w, f.type, item)


def _primitive_count(type_name: str, values) -> int:
    if isinstance(values, (bytes, bytearray, memoryview)):
        return len(bytes(values)) // struct.calcsize(_PRIMITIVES[type_name])
    return len(values)


def _write_one(w: _Writer, type_name: str, value) -> None:
    if type_name == "string":
        w.string(value)
    elif type_name in _PRIMITIVES:
        w.primitive(_PRIMITIVES[type_name], value)
    else:
        _write(w, value, definition(type_name))


def serialize(msg, type_name: str | None = None) -> bytes:
    """*msg* (ROS-free, or anything with the type's fields as attributes) as CDR bytes."""
    name = type_name or getattr(msg, "__msgtype__", None)
    if name is None:
        raise TypeError(f"serialize needs the message type of a {type(msg).__name__}")
    w = _Writer()
    _write(w, msg, definition(name))
    # The middleware pads a serialised message to a whole number of 4-byte words, so a message a
    # publisher sent -- and a bag recorded live -- ends there; a reader ignores the padding.
    w.buf += b"\x00" * (-len(w.buf) % 4)
    return bytes(w.buf)
