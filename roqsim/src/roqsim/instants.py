"""Which outputs read the step's end? The check that every output describes one instant.

Every output of a step describes the instant of the poses MuJoCo leaves after ``mj_step``
(architecture §2, "One instant per step"): the state the step started from under ``euler``,
``implicit`` and ``implicitfast``, the step's end under ``rk4``. An output reads ``data``'s poses,
contacts and sensor data, and ``ctx.step_start`` for joint state, which holds that instant under
every integrator. After ``mj_step``, ``data.qpos``, ``data.qvel`` and ``data.act`` are the step's
end, so an output that reads them there describes another instant than the frame, the scan and the
ground truth stamped with it under the first three, and breaks the rule under any.

:func:`end_reads` finds such outputs on any world, by behaviour rather than by reading code: it
names no plugin, world or payload field, so it holds a plugin outside this package to the rule by
the same mechanism. It replays the start of a run three times on the engine it is given, each pass
a reset to the same run followed by the same steps, and reads every ``out`` endpoint after every
step, as a transport would:

1. plain;
2. plain again -- an endpoint that differs from pass 1 does not replay after a reset (a value
   carried across runs, a wall clock) and is set aside, named, rather than judged;
3. with ``data``'s joint state hidden: between ``mj_step`` and the render tick
   (``ctx.after_physics``, after ``ctx.step_start`` is taken under every integrator) ``qpos``,
   ``qvel`` and ``act`` are perturbed, and they are restored once the step's outputs are read. An
   endpoint that differs from pass 2 read them: that is a finding.

A ``post_step`` that writes ``qpos``, ``qvel`` or ``act`` is a finding too: the lifecycle gives
``post_step`` the data to read, and a write there is what the restore would undo. Physics is the
same in all three passes as long as no output feeds back into it; a pass whose physics departs from
pass 2 stops being judged at that step, and the report says so.

It judges what runs on the engine it is given. ``roqsim check`` and the test over the shipped
worlds give it a preview engine (``Engine(preview=True)``), on which a plugin that does nothing in a
preview -- a scenario's program, a scenario file -- runs no code and is not judged; such a plugin
is held to the rule by its own tests on a running engine.

The cost is three resets and ``3 * steps`` steps of the engine already set up, with every output
read after every step; no second engine is built. ``roqsim check`` runs it as its ``instants``
stage, and :func:`start_reads` -- the same replay with the instant the outputs describe perturbed on
the first step instead -- tells an output that follows that instant from one that is unaffected by
it, which the test over every shipped world pins.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from collections.abc import Iterable
from dataclasses import dataclass, field

import mujoco
import numpy as np

#: The run name the replays reset to: any fixed name, so the three passes draw the same noise.
RUN = "instants"
#: Simulated seconds a pass covers when the caller names no step count. Step 1 after a reset is a
#: tick of every rate gate (:func:`roqsim.rates.on_tick`), so every producer has produced by then;
#: the rest lets an end read that only shows on a later step (a threshold, an integral) show.
SECONDS = 0.05
#: The fewest steps a pass takes, whatever the timestep.
MIN_STEPS = 10
#: Standard deviation of the perturbation: of the velocity integrated into ``qpos`` for one unit of
#: time (radians or metres), of what is added to ``qvel`` and ``act``. Large enough to cross a
#: threshold an output compares against, small enough to keep a quaternion a rotation.
SCALE = 0.1

#: The quantities :func:`start_reads` perturbs, those that describe the instant a step's outputs do:
#: under ``euler``, ``implicit`` and ``implicitfast`` all that ``mj_forward`` computed inside the
#: step, the state the step started from.
DERIVED = (
    "xpos",
    "xquat",
    "xmat",
    "xipos",
    "ximat",
    "geom_xpos",
    "geom_xmat",
    "site_xpos",
    "site_xmat",
    "cam_xpos",
    "cam_xmat",
    "cvel",
    "subtree_com",
    "sensordata",
    "efc_force",
    "actuator_force",
    "qfrc_actuator",
    "qfrc_bias",
    "qfrc_passive",
)
#: The same under ``rk4``, which leaves the poses, velocities and centres of mass at the step's end
#: but ``sensordata`` at its start and the constraint forces at neither: those are left out, so an
#: output that reads them is not counted as following the instant.
DERIVED_RK4 = DERIVED[: DERIVED.index("sensordata")]


@dataclass
class InstantReport:
    """What :func:`end_reads` found."""

    #: Steps per pass.
    steps: int = 0
    #: Endpoint path -> the first step (1-based) whose output changed with the step's end hidden.
    end_reads: dict[str, int] = field(default_factory=dict)
    #: Endpoint path -> the producing plugin's address, for every path named above.
    producers: dict[str, str] = field(default_factory=dict)
    #: What a ``post_step`` wrote into the step's end: ``qpos[<joint>]`` and the like -> first step.
    writes: dict[str, int] = field(default_factory=dict)
    #: Endpoints whose output differs between two plain replays: not judged.
    unreplayable: list[str] = field(default_factory=list)
    #: The step from which the perturbed pass's physics left the plain one, if it did.
    diverged_at: int | None = None
    #: Every ``out`` endpoint read.
    endpoints: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.end_reads and not self.writes

    def messages(self) -> list[str]:
        """One line per finding, naming the endpoint and the plugin that produces it."""
        lines = [
            f"{path} ({self.producers.get(path) or '?'}) reads the step's end: its value changed "
            f"from step {step} with data's qpos/qvel/act after mj_step hidden; read joint state "
            "from ctx.step_start instead"
            for path, step in sorted(self.end_reads.items())
        ]
        lines += [
            f"a post_step wrote {what} after mj_step (first at step {step}); a post_step reads "
            "data, and a state change belongs in pre_step"
            for what, step in sorted(self.writes.items())
        ]
        return lines


def default_steps(dt: float) -> int:
    """The steps a pass takes at timestep *dt*: :data:`SECONDS`, at least :data:`MIN_STEPS`."""
    return max(MIN_STEPS, math.ceil(SECONDS / dt - 1e-9))


def end_reads(engine, steps: int | None = None) -> InstantReport:
    """Which ``out`` endpoints of *engine*'s world read the step's end; see the module docstring.

    *engine* is set up; it is reset three times and stepped, and is left after the last pass.
    """
    ctx = engine.ctx
    steps = default_steps(ctx.dt) if steps is None else int(steps)
    endpoints = _outputs(ctx)
    report = InstantReport(steps=steps, endpoints=[path for path, _ in endpoints])
    for path, ep in endpoints:
        report.producers[path] = ep.producer
    with _claimed(ep for _, ep in endpoints):
        first = _replay(engine, endpoints, steps)
        second = _replay(engine, endpoints, steps)
        report.unreplayable = sorted(
            path for path in first.outputs if first.outputs[path] != second.outputs[path]
        )
        third = _replay(engine, endpoints, steps, perturb=_EndPerturbation(ctx.model))
    # Judged only while the perturbed pass's physics is the plain one's; the step that left it is
    # still judged, since its outputs were read before anything fed back.
    judged = steps
    diverged = _first_difference(second.physics, third.physics)
    if diverged is not None:
        report.diverged_at = diverged
        judged = diverged
    for path in second.outputs:
        if path in report.unreplayable:
            continue
        step = _first_difference(second.outputs[path], third.outputs[path], until=judged)
        if step is not None:
            report.end_reads[path] = step
    report.writes = dict(third.writes)
    report.producers = {path: report.producers[path] for path in report.end_reads}
    return report


def start_reads(engine) -> dict[str, str]:
    """Each ``out`` endpoint's instant on the first step after a reset: ``"follows"`` when it
    changes with the instant the step's outputs describe perturbed -- the derived quantities of that
    instant (:data:`DERIVED`, :data:`DERIVED_RK4` under ``rk4``) and ``ctx.step_start`` --
    ``"unaffected"`` when it does not (configuration, a status, a command, a sensor with nothing in
    view on that step, or under ``rk4`` one read from ``sensordata``), and ``"unreplayable"`` when
    two plain replays differ.

    *engine* is set up; it is reset three times and stepped once per pass.
    """
    ctx = engine.ctx
    endpoints = _outputs(ctx)
    with _claimed(ep for _, ep in endpoints):
        first = _replay(engine, endpoints, 1)
        second = _replay(engine, endpoints, 1)
        third = _replay(engine, endpoints, 1, perturb=_StartPerturbation(ctx.model))
    instants = {}
    for path in second.outputs:
        if first.outputs[path] != second.outputs[path]:
            instants[path] = "unreplayable"
        elif second.outputs[path] != third.outputs[path]:
            instants[path] = "follows"
        else:
            instants[path] = "unaffected"
    return instants


# -- the replay ----------------------------------------------------------------------------------


@dataclass
class _Pass:
    outputs: dict[str, list[bytes]]
    physics: list[bytes]
    writes: dict[str, int]


def _replay(engine, endpoints, steps: int, perturb=None) -> _Pass:
    ctx = engine.ctx
    engine.reset(run=RUN)
    outputs: dict[str, list[bytes]] = {path: [] for path, _ in endpoints}
    physics: list[bytes] = []
    writes: dict[str, int] = {}
    hook = None
    if perturb is not None:
        hook = perturb.apply
        ctx.after_physics.append(hook)
    try:
        for step in range(1, steps + 1):
            if perturb is not None:
                perturb.step = step
            engine.step()
            for path, ep in endpoints:
                outputs[path].append(_digest(_read(ep)))
            if perturb is not None:
                for what in perturb.written(ctx.data):
                    writes.setdefault(what, step)
                perturb.restore(ctx.data)
            # The physics after this step, as the next one receives it: equal across passes as long
            # as nothing an output read fed back into the simulation.
            physics.append(ctx.data.qpos.tobytes() + ctx.data.qvel.tobytes())
    finally:
        if hook is not None:
            ctx.after_physics.remove(hook)
    return _Pass(outputs, physics, writes)


class _EndPerturbation:
    """Hide the step's end: perturb ``qpos``, ``qvel`` and ``act`` after ``mj_step``."""

    def __init__(self, model) -> None:
        self._model = model
        self._rng = np.random.default_rng(20260)
        self.step = 0
        self._saved = None
        self._perturbed = None

    def apply(self, ctx) -> None:
        m, d = self._model, ctx.data
        self._saved = (d.qpos.copy(), d.qvel.copy(), d.act.copy())
        if m.nv:
            mujoco.mj_integratePos(m, d.qpos, self._rng.normal(0.0, SCALE, m.nv), 1.0)
            d.qvel[:] += self._rng.normal(0.0, SCALE, m.nv) * (1.0 + np.abs(d.qvel))
        if m.na:
            d.act[:] += self._rng.normal(0.0, SCALE, m.na)
        self._perturbed = (d.qpos.copy(), d.qvel.copy(), d.act.copy())

    def written(self, d) -> list[str]:
        if self._perturbed is None:
            return []
        found = []
        for name, now, then in zip(
            ("qpos", "qvel", "act"), (d.qpos, d.qvel, d.act), self._perturbed, strict=True
        ):
            for index in np.flatnonzero(now != then):
                found.append(f"{name}[{_owner(self._model, name, int(index))}]")
        return found

    def restore(self, d) -> None:
        if self._saved is None:
            return
        d.qpos[:], d.qvel[:], d.act[:] = self._saved
        self._saved = self._perturbed = None


class _StartPerturbation:
    """Perturb the instant the outputs describe after the first ``mj_step``: its derived quantities,
    which the next ``mj_step`` recomputes, and the engine's copy of its joint state
    (``ctx.step_start``), which the next step retakes -- so nothing needs restoring."""

    def __init__(self, model) -> None:
        self._rng = np.random.default_rng(20261)
        self.step = 0
        rk4 = int(model.opt.integrator) == int(mujoco.mjtIntegrator.mjINT_RK4)
        self._derived = DERIVED_RK4 if rk4 else DERIVED

    def apply(self, ctx) -> None:
        if self.step != 1:
            return
        d = ctx.data
        for name in self._derived:
            array = getattr(d, name)
            if array.size:
                array[...] += self._rng.normal(0.0, SCALE, array.shape)
        start = ctx.step_start
        for array in (start._qpos, start._qvel, start._act):
            if array.size:
                array += self._rng.normal(0.0, SCALE, array.shape)

    def written(self, d) -> list[str]:
        return []

    def restore(self, d) -> None:
        return None


# -- helpers -------------------------------------------------------------------------------------


def _outputs(ctx) -> list[tuple[str, object]]:
    from .endpoint import path_of

    return [
        (path_of(ep), ep)
        for ep in ctx.interface.all()
        if ep.direction == "out" and ep.read is not None
    ]


class _claimed:
    """Claim every endpoint for the replay, as a recorder does, so a producer gated on its
    consumers produces."""

    def __init__(self, endpoints: Iterable) -> None:
        self._endpoints = list(endpoints)

    def __enter__(self):
        for ep in self._endpoints:
            ep.claim()
        return self

    def __exit__(self, *exc) -> None:
        for ep in self._endpoints:
            ep.release()


def _read(ep):
    try:
        return ep.read()
    except Exception as exc:  # noqa: BLE001 - what a reader raises is part of what it gives
        return ("raised", type(exc).__name__, str(exc))


def _digest(value) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    _feed(h, value)
    return h.digest()


def _feed(h, v) -> None:
    if v is None or isinstance(v, (str, bool, int)):
        h.update(repr(v).encode())
    elif isinstance(v, (float, np.floating)):
        h.update(np.float64(v).tobytes())
    elif isinstance(v, np.ndarray):
        h.update(str(v.dtype).encode())
        h.update(str(v.shape).encode())
        h.update(np.ascontiguousarray(v).tobytes())
    elif isinstance(v, (bytes, bytearray, memoryview)):
        h.update(bytes(v))
    elif dataclasses.is_dataclass(v) and not isinstance(v, type):
        h.update(type(v).__name__.encode())
        for f in dataclasses.fields(v):
            h.update(f.name.encode())
            _feed(h, getattr(v, f.name))
    elif isinstance(v, dict):
        for key, value in v.items():
            h.update(repr(key).encode())
            _feed(h, value)
    elif isinstance(v, (list, tuple)):
        h.update(b"[")
        for x in v:
            _feed(h, x)
        h.update(b"]")
    else:
        h.update(repr(v).encode())


def _first_difference(a: list, b: list, until: int | None = None) -> int | None:
    """The first 1-based index at which *a* and *b* differ, up to *until*."""
    n = min(len(a), len(b)) if until is None else min(len(a), len(b), until)
    for i in range(n):
        if a[i] != b[i]:
            return i + 1
    return None


def _owner(model, array: str, index: int) -> str:
    """The joint (or actuator) an element of ``qpos``/``qvel``/``act`` belongs to."""
    if array == "act":
        for a in range(model.nu):
            adr = int(model.actuator_actadr[a])
            if adr <= index < adr + int(model.actuator_actnum[a]):
                return model.actuator(a).name or str(a)
        return str(index)
    adr = model.jnt_qposadr if array == "qpos" else model.jnt_dofadr
    joint = int(np.searchsorted(adr, index, side="right")) - 1
    if joint < 0:
        return str(index)
    return model.joint(joint).name or str(joint)
