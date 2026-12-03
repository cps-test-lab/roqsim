"""What the simulator took in: every input applied on the physics thread, at the moment it applied.

A run's recording holds everything that crossed the simulator's boundary, both ways. The outputs
are read off the endpoints (:mod:`roqsim.endpoint_record`); the inputs are written here, where they
take effect, by whoever applies them:

* a decorated ``stream`` (:mod:`roqsim.endpoint`), when :meth:`~roqsim.context.SimContext.drain_commands`
  hands the slot's latest value over -- a value superseded within a step was never applied and is
  never here;
* a decorated ``command``, when its method runs, with what it returned or the error it raised;
* a world change asked from outside (:mod:`roqsim.entity_control`, and a transport serving the same
  requests), with its own path.

Each input is ``{"path", "kind", "t", "value", "source"}`` and, for a command, ``"outcome"`` or
``"error"``. ``t`` is the simulated time at which it applied: drained at the start of a step, it acts
in that step, so the first state it shows in is the one stamped ``t + dt``.

The log is off until a recording asks for it (:meth:`InputLog.enable`), so a run nobody records
keeps nothing; once on it keeps every input of the process, and the recorder reads it with
:meth:`InputLog.since`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

#: The ``kind`` of a world change asked from outside, beside ``stream`` and ``command``.
REQUEST = "request"


class InputLog:
    """The inputs applied while a recording listens, in the order they applied."""

    def __init__(self, clock: Callable[[], float]) -> None:
        self._clock = clock
        self._inputs: list[dict] = []
        self.enabled = False

    def enable(self) -> int:
        """Start keeping inputs; returns how many are kept already, which a new reader skips."""
        self.enabled = True
        return len(self._inputs)

    def add(
        self,
        path: str,
        kind: str,
        value: Any,
        *,
        source: str | None = None,
        **outcome: Any,
    ) -> None:
        """Keep one input applied now. Physics thread only. A no-op while nobody records."""
        if not self.enabled:
            return
        record = {
            "path": path,
            "kind": kind,
            "t": float(self._clock()),
            "value": value,
            "source": source,
        }
        record.update(outcome)
        self._inputs.append(record)

    def __len__(self) -> int:
        return len(self._inputs)

    def since(self, index: int) -> list[dict]:
        return self._inputs[index:]


def as_payload(params: dict[str, Any], payload_cls: Any) -> Any:
    """A stream's or command's bound parameters as the value it took: its payload type, where the
    parameters are that dataclass's fields or its one parameter is the whole value; else the
    mapping of parameters as it is."""
    if len(params) == 1:
        (only,) = params.values()
        if payload_cls is not None and isinstance(only, payload_cls):
            return only
    if (
        isinstance(payload_cls, type)
        and dataclasses.is_dataclass(payload_cls)
        and set(params) <= {f.name for f in dataclasses.fields(payload_cls)}
    ):
        try:
            return payload_cls(**params)
        except TypeError:
            return dict(params)
    return dict(params)
