# Copyright (C) 2026 Frederik Pasch
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions
# and limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""Would this world load, and what would it be? One command, before any compute is spent.

Everything this reports is knowable elsewhere, just not in one place: it takes ``roqsim scenes
inputs`` to learn whether the files resolve, ``roqsim scenes describe`` to learn what the world
contains, ``roqsim render --check`` to learn whether it compiles, and a run to learn whether the
plugins agree with the model. Four commands, three of them in a package a world need not depend on,
each stopping at the first thing it happens to look at.

``roqsim check`` does the whole load once and reports **every** problem it found, in the order the
loader would hit them::

    roqsim check worlds/depot_nav.yaml
    roqsim check roqsim_mobile:husky_demo --json
    roqsim check worlds/depot_nav.yaml --override run.overrides.yaml --set sim.timestep=0.001

``--set`` and ``--override`` are ``roqsim sim``'s own options, merged by the same function
(:mod:`roqsim.override_options`) and applied by the same loader, so what is checked is the world a
run with those overrides builds -- a campaign's obstacles and plugin settings included, and an
address the world does not have refused as the run would refuse it. The report records the merged
overrides under ``overrides`` (``{}`` for none), so a caller can tell which world was checked.

Six stages, each of which can fail without the next being meaningless:

``resolve``
    the target names a world (a path, or a ``<package>:<world>`` ref that a provider answers).
``inputs``
    the files the world is defined by -- its MJCF, its meshes, the world it ``extends`` -- listed,
    so the answer to "what has to travel with this" comes out of the same call.
``config``
    the document parses and every plugin accepts its own config. This is where the aggregated
    per-plugin validation lands, so a world with three bad keys reports three, not the first.
``build``
    the model compiles: every plugin's ``build`` runs and MuJoCo accepts the result.
``configure``
    every plugin resolves what it needs *in* the compiled model -- the body a sensor is mounted on,
    the actuator a controller drives. Most "it loaded and then died" failures are here, and they are
    exactly the ones a syntax check cannot see.
``reset``
    every plugin's ``on_reset`` runs, as it does before each trial, and leaves the state the trial
    starts from: keyframes and home poses applied, props re-seated.

What it does **not** do is start a transport: a plugin that declares ``transport_only`` (the ROS
bridge, an autopilot link) has its config validated and is then left out, with a ``transport``
warning naming it, because its ``configure`` would connect to -- or wait for -- a process a check
does not run.

It steps the simulation only to judge its outputs' instants, after everything else is known:
``instants`` replays the first ``0.05`` s of a run three times on the engine already set up and
names every output that reads ``data.qpos``, ``qvel`` or ``act`` after ``mj_step`` -- the step's
end -- rather than ``ctx.step_start``, the instant of the poses (:mod:`roqsim.instants`;
architecture §2, "One instant per step"). It builds no second engine, its findings are warnings
(``check: instants``), never a problem, so the exit status and ``ok`` stay what the load decides,
and ``instants`` in the report gives the steps judged and the seconds it took. ``--no-instants``
skips it (``{"skipped": true}``). The check's engine is a preview, so a plugin that does nothing in
a preview -- a scenario's program -- is not judged.
A world that passes here can still behave wrongly; what it cannot do is fail to start, which is the
failure worth catching before a campaign queues a thousand of them.

**Warnings** are what the load found that does not stop a world from starting but is likely to make
it misbehave -- each one ``{"check", "message", "hint"}``, and none of them clears ``ok``. One
check that produces them is ``interpenetration``: the reset state puts two bodies inside one
another deeper than the contact's tolerance (an arm's ``home`` that buries its tool in the table, a
prop spawned into another), which the contact solver resolves on the first steps with forces large
enough to fling them (:mod:`roqsim.interpenetration`). A warning rather than a problem because the
world does start, the tolerance is a judgement rather than a rule, and an overlap can be deliberate;
the run itself logs the same finding at reset, so it is in the run's record too. ``friction-cone``
is another: the world leaves MuJoCo's friction cone pyramidal while it carries an arm or an
``object`` entity -- something a tool holds or a process moves by contact. A pyramidal cone
quantises the direction of the tangential contact force to its facets, which is harmless for a
base rolling over a floor and decides the outcome where a grasp holds, a pushed part turns or a
belt carries; ``sim: {cone: elliptic}`` is the physically correct cone, and the warning says so
unless the world already chose. The others are the flex checks under ``derived`` below.

The inventory it prints when there are no problems is the other half: the entities that registered,
the endpoints they publish (with topics), the model's own totals, and each flex -- what it compiled
into (dim, vertices, elements, ``dof`` mode, pins, parent body, entity, elastic, passive contact).
That is what an agent or a person needs to write the next thing -- a scenario that drives ``robot``,
a bridge that expects ``scan`` -- without opening the world file and its manifests to work out what
is in there.

Each endpoint says, beside its ROS ``type`` and ``topic`` (before the namespace, which it gives
separately) and its ``rate_hz``, what it costs to produce: ``lazy`` (not read while no transport
subscriber listens), ``cost`` (``"render"``, ``"raycast"`` or ``null``, from the producing plugin's
:meth:`~roqsim.plugin.Plugin.output_cost`) and ``rebuildable`` (``roqsim rebuild`` produces it
afterwards from a ``roqsim sim --record`` recording, :mod:`roqsim.rebuild`). That is what a tool
deciding before a run which streams to record live -- and which to leave to a rebuild -- reads.

``derived`` is what the model will *do*, worked out without stepping it: for each flex its first
elastic modes, the damping ratio each rings down with at this timestep and the integrator's share of
it, whether the timestep resolves each mode, and whether its contact ``solref`` is above the floor
MuJoCo raises it to (numerical damping under ``discrete`` and the resolution limit,
:mod:`roqsim.flex_modes`; the ``solref`` floor, :mod:`roqsim.solref`). The modes are
the one costly computation here -- two passive-force evaluations per flex DOF and an eigen solve,
seconds at most -- and a flex above :data:`roqsim.flex_modes.MODES_DOF_CAP` DOFs is reported
without them rather than analysed at any cost. Three warnings come from it, for what such a world
will do that its author probably did not intend: ``flex-damping`` (its damping is mostly the
integrator's), ``flex-timestep`` (the timestep under-resolves a reported mode, so that mode's damping
ratio and frequency are not the ones that run, and are marked so) and ``flex-solref`` (its contact
stiffness is not the one that runs). A flex's warning also names the flex in an extra ``flex`` key.

Exit status (``roqsim.exit_status``): ``0`` when the world loads (``ok`` is true; warnings do not
change it), ``2`` when the target names no world, ``5`` when a later stage reported a problem. The
report itself is on stdout in every case, so a caller branches on the status and reads the JSON for
what went wrong. An override that cannot be read is ``2`` with no report: no world was checked.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import sys
import time
from pathlib import Path

from . import exit_status

#: Stage names, in the order they run. A problem in one does not stop the report; it stops that
#: world from reaching the next stage, which is stated rather than implied by an empty section.
STAGES = ("resolve", "inputs", "config", "build", "configure", "reset")


def _problem(stage: str, message: str, hint: str | None = None) -> dict:
    problem = {"stage": stage, "message": message}
    if hint:
        problem["hint"] = hint
    return problem


def _warning(check: str, message: str, hint: str | None = None, **extra) -> dict:
    """A finding that does not clear ``ok``: ``{"check", "message", "hint"}``, plus any *extra* keys
    a check adds for a caller that filters by them (a flex's warning names the flex in ``flex``)."""
    warning = {"check": check, "message": message}
    if hint:
        warning["hint"] = hint
    warning.update(extra)
    return warning


def check_world(target: str, overrides: dict | None = None, instants: bool = True) -> dict:
    """Load *target* as far as it goes and report what happened, as plain data.

    *overrides* is the nested override dict ``roqsim sim`` applies
    (:func:`roqsim.override_options.overrides_from_options`), applied here by the same loader.

    Returns ``{"target", "overrides", "ok", "reached", "problems": [...], "warnings": [...],
    "world": {...}, "derived": {...}, "inputs": [...]}``, ``overrides`` being what was applied.
    ``reached`` is the last stage that completed, so a caller can tell "the config is wrong" from
    "the config is fine and the model does not compile" without parsing messages.
    ``warnings`` never affect ``ok``: they are things a world that loads will do that its author
    probably did not mean.

    With *instants* (the default), a world that resets is then replayed for a few steps on the same
    engine to find the outputs that read the step's end (:mod:`roqsim.instants`): ``instants`` in
    the report says what was read and how long it took, and each finding is a warning (``check:
    instants``), so it never changes ``ok`` or the exit status. Without, ``instants`` is
    ``{"skipped": true}``.
    """
    from roqsim.config import (
        PluginError,
        drop_transport,
        input_errors,
        instantiate_plugins,
        load_config,
    )

    overrides = overrides or {}
    report: dict = {
        "target": target,
        "overrides": overrides,
        "ok": False,
        "reached": None,
        "problems": [],
        "warnings": [],
        "inputs": [],
        "world": {},
        "derived": {},
        "instants": {"skipped": not instants},
    }

    # -- resolve ---------------------------------------------------------------------------
    path = _resolve(target, report)
    if path is None:
        return report
    report["reached"] = "resolve"

    # -- config (which also expands `extends` and resolves every plugin ref) -----------------
    try:
        cfg = load_config(path, overrides)
    except PluginError as exc:
        # The aggregated one: every plugin's validation errors, in one message.
        report["problems"].append(_problem("config", str(exc)))
        return report
    # Only bad input is a finding; anything else is a bug here and keeps its traceback.
    except input_errors() as exc:
        report["problems"].append(_problem("config", f"{type(exc).__name__}: {exc}"))
        return report

    # -- inputs ------------------------------------------------------------------------------
    # After parsing rather than before it: the list of files a world is defined by is not known
    # until its `extends` chain and its models are resolved, which is what loading does.
    report["inputs"] = _inputs(path, report)

    # -- config, part two: the plugins accept what they were given -----------------------------
    # Constructing every declared plugin is what runs `validate_config` and aggregates the errors --
    # the transport's too, which the build leaves out. It belongs to this stage, not to `build`:
    # nothing has been compiled yet, and the report would otherwise blame the model for a typo in a
    # key. The engine is handed the constructed plugins rather than constructing them again, so each
    # plugin is validated, and its undocumented keys logged, once.
    from roqsim.engine import Engine

    try:
        # The config the load runs, without its transport -- on a copy, so `cfg` keeps what the
        # world declares and the transport's rates stay readable from it.
        loaded = copy.copy(cfg)
        transport = drop_transport(loaded)
        declared = instantiate_plugins(cfg)
        built = [plugin for plugin in declared if not type(plugin).transport_only]
        engine = Engine(loaded, plugins=built, preview=True)
    except PluginError as exc:
        report["problems"].append(_problem("config", str(exc)))
        return report
    except Exception as exc:  # noqa: BLE001 - a config problem: nothing has been built yet
        report["problems"].append(_problem("config", f"{type(exc).__name__}: {exc}"))
        return report
    report["reached"] = "config"
    from roqsim.config import transport_rate_overrides, undocumented_key_warnings

    report["warnings"].extend(undocumented_key_warnings(declared))
    rates = transport_rate_overrides(cfg)

    # A transport plugin is config-checked above with the rest, and left out of the load as a
    # preview engine leaves it out: its `configure` opens a middleware node or waits for a peer (an
    # autopilot dialling in), which is a run's business. Said in the report, so nobody reads the
    # inventory as "the bridge came up".
    if transport:
        report["warnings"].append(
            _warning(
                "transport",
                f"not started: {', '.join(transport)} -- a transport plugin connects to processes a "
                f"check does not run, so its config was validated and nothing else",
            )
        )

    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(engine)
        except Exception as exc:  # noqa: BLE001 - any plugin's failure is this command's finding
            # Which half of setup() failed, asked of the context rather than guessed: `build` hooks and
            # the compile happen before there is a model, `configure` after. Reporting the wrong one
            # sends a reader to the wrong file -- an unresolvable site is a name that does not exist in
            # a model that compiled fine.
            stage = "configure" if getattr(engine.ctx, "model", None) is not None else "build"
            report["problems"].append(
                _problem(
                    stage,
                    f"{type(exc).__name__}: {exc}",
                    hint=(
                        "a plugin refused what the compiled model offers -- check the names it resolves "
                        "(bodies, sites, actuators) against `roqsim catalog model <model>`"
                        if stage == "configure"
                        else None
                    ),
                )
            )
            return report
        report["reached"] = "configure"

        # -- reset: the state a trial starts from ------------------------------------------------
        try:
            engine.reset()
        except Exception as exc:  # noqa: BLE001 - a plugin's on_reset failing is a trial that cannot start
            report["problems"].append(_problem("reset", f"{type(exc).__name__}: {exc}"))
            return report
        report["reached"] = "reset"
        from roqsim.interpenetration import as_warnings

        report["warnings"].extend(as_warnings(engine.interpenetrations))
        from roqsim.conditions import as_check_warnings

        report["warnings"].extend(as_check_warnings(engine.ctx.conditions))
        report["warnings"].extend(friction_cone_warnings(engine))

        report["world"] = _inventory(engine, rates)
        from roqsim.endpoint import rate_snap_warnings

        report["warnings"].extend(rate_snap_warnings(report["world"]["endpoints"]))
        report["derived"], flex_warnings = _derive(engine)
        report["warnings"].extend(_warning(**warning) for warning in flex_warnings)
        # A world MuJoCo's renderer cannot hold loads and steps, and then no camera, viewer or
        # render of it opens.
        from roqsim.rendering import render_limit_problems

        limits = render_limit_problems(engine.ctx.model)
        if limits:
            report["problems"].extend(
                _problem(
                    "configure",
                    f"{problem}: no camera, viewer or render of this world can open",
                    hint="share materials and textures between the world's models, or leave some out",
                )
                for problem in limits
            )
            return report
        report["ok"] = True
        if instants:
            # Last, on the engine already set up: everything above describes the reset state, and
            # this resets and steps it. A finding is a warning, so a world that loads still exits 0.
            report["instants"] = _instants(engine, report["warnings"])
    return report


def _instants(engine, warnings: list) -> dict:
    """Run :func:`roqsim.instants.end_reads` on *engine*; its findings go to *warnings*."""
    from roqsim.instants import end_reads

    t0 = time.perf_counter()
    try:
        found = end_reads(engine)
    except Exception as exc:  # noqa: BLE001 - a world that cannot be stepped here still loads
        warnings.append(
            _warning(
                "instants",
                f"not judged: stepping the world raised {type(exc).__name__}: {exc}",
                hint="`roqsim sim --steps 10` steps it with the full log",
            )
        )
        return {"judged": False, "seconds": round(time.perf_counter() - t0, 3)}
    hint = 'architecture §2, "One instant per step"'
    for message in found.messages():
        warnings.append(_warning("instants", message, hint=hint))
    if found.unreplayable:
        warnings.append(
            _warning(
                "instants",
                "not judged, as two replays from a reset differ: " + ", ".join(found.unreplayable),
                hint="an output that carries state across resets, or reads a wall clock",
            )
        )
    return {
        "judged": True,
        "steps": found.steps,
        "seconds": round(time.perf_counter() - t0, 3),
        "end_reads": sorted(found.end_reads),
        "writes": sorted(found.writes),
        "unreplayable": found.unreplayable,
        "diverged_at": found.diverged_at,
    }


def _resolve(target: str, report: dict) -> Path | None:
    """The world file *target* names, or ``None`` with the reason recorded."""
    from roqsim.world import resolve_world_yaml_ref

    path = Path(target)
    if path.is_file():
        return path
    if ":" in target and not path.exists():
        try:
            resolved = resolve_world_yaml_ref(target)
        except FileNotFoundError as exc:
            report["problems"].append(_problem("resolve", str(exc)))
            return None
        if resolved:
            return Path(resolved)
        report["problems"].append(
            _problem(
                "resolve",
                f"{target!r} names no known 'roqsim.worlds' provider",
                hint="`roqsim catalog worlds` lists the refs that resolve here",
            )
        )
        return None
    report["problems"].append(
        _problem(
            "resolve",
            f"{target!r} is neither a file nor a '<package>:<world>' ref",
            hint="`roqsim catalog worlds` lists what this installation has",
        )
    )
    return None


def _inputs(path: Path, report: dict) -> list[str]:
    """Every file this world is defined by -- the same walk ``roqsim scenes inputs`` prints.

    Reported even though the load succeeded, because it is the other question asked at the same
    moment: what has to travel with this world into a container, and what would make something
    compiled from it stale. :func:`roqsim.config.world_sources` is best-effort by contract (it
    yields what resolved rather than raising), which is why a short list is not itself a problem
    here -- an input that actually matters and is missing fails the stages above.
    """
    from roqsim.config import world_sources

    try:
        return [str(p) for p in world_sources(path)]
    except Exception as exc:  # noqa: BLE001 - a listing failure is a finding, not a crash
        report["problems"].append(_problem("inputs", f"{type(exc).__name__}: {exc}"))
        return []


def _inventory(engine, rates: dict | None = None) -> dict:
    """What the loaded world turned out to be -- the half of this that is not about failure.

    *rates* are the transport's per-endpoint ``rates:``, read before the transport was dropped, so
    each output's rate is the one a run publishes it at.
    """
    import mujoco

    from roqsim.config import realised_values
    from roqsim.endpoint import describe_endpoints, path_of
    from roqsim.endpoint_record import decide
    from roqsim.rebuild import rebuildable_streams

    ctx = engine.ctx
    model = ctx.model
    producers = {p.address: p for p in engine.plugins}
    rebuildable = {(s.sensor, s.name) for s in rebuildable_streams(ctx, engine.plugins)[0]}

    def cost_fields(endpoint) -> dict:
        producer = producers.get(endpoint.producer)
        row = {
            "path": path_of(endpoint),
            "lazy": bool(endpoint.lazy),
            "cost": producer.output_cost(endpoint) if producer is not None else None,
            "rebuildable": (endpoint.producer.replace(".", "/"), endpoint.name) in rebuildable,
        }
        # How a recording keeps it (roqsim.endpoint_record), judged without the transport this
        # check leaves out: an output published only on request is "not_recorded" here and is
        # recorded in a run whose transport publishes it every step.
        if endpoint.direction == "out":
            side = decide(ctx, endpoint, producer)
            row["record"], row["record_reason"] = side.side, side.reason
        else:
            recorded = endpoint.kind in ("stream", "command")
            row["record"] = "input" if recorded else "not_recorded"
        return row

    endpoints = describe_endpoints(ctx, "ros2", rates, extra=cost_fields)
    entities = [
        {
            "name": entity.name,
            "kind": entity.kind,
            "body": entity.body,
            "namespace": entity.meta.get("namespace", ""),
            "prefix": entity.meta.get("prefix", ""),
        }
        for entity in (ctx.entities.get(n) for n in ctx.entities.names())
    ]
    from roqsim.flex_modes import describe_flexes

    flexes = describe_flexes(model, {e["name"]: e["body"] for e in entities})
    return {
        "components": [
            {"address": spec.address, "ref": spec.ref, "enabled": spec.enabled}
            for spec in engine.config.plugins
        ],
        "entities": entities,
        "endpoints": endpoints,
        "realised": realised_values(engine.plugins),
        "model": {
            "nbody": int(model.nbody),
            "ngeom": int(model.ngeom),
            "njnt": int(model.njnt),
            "nu": int(model.nu),
            "nsensor": int(model.nsensor),
            "ncam": int(model.ncam),
            "nflex": int(model.nflex),
            "timestep": float(model.opt.timestep),
            "gravity": [float(v) for v in model.opt.gravity],
        },
        # "implicitfast", the spelling a world writes in `sim.integrator` -- not the enum's
        # mjINT_IMPLICITFAST, which is a name for the C header and not for a config key.
        "integrator": mujoco.mjtIntegrator(model.opt.integrator)
        .name.removeprefix("mjINT_")
        .lower(),
        # Whether it was stated or chosen by `sim.integrator: auto`, and for auto, the flex that
        # decided it -- the reason a world that never named an integrator runs under `discrete`.
        "integrator_reason": engine.integrator.reason,
        # What each flex compiled into: dim, vertices, elements, dof mode, pins, parent, entity,
        # whether it is elastic and has passive contact. Fields only -- the costly half is _derive.
        "flexes": flexes,
    }


def _derive(engine) -> tuple[dict, list[dict]]:
    """What the loaded world will *do*, worked out from the model without stepping it.

    For each flex: its first elastic modes, the damping ratio each will ring down with at this
    timestep and how much of it is the integrator's, whether the timestep resolves each mode well
    enough for those figures to hold, and whether its contact ``solref`` is one MuJoCo
    will actually use (:func:`roqsim.flex_modes.explain_flex`). The modes are the one costly thing
    ``check`` does -- a finite-difference stiffness and an eigen solve per flex, seconds at most,
    refused above :data:`roqsim.flex_modes.MODES_DOF_CAP` degrees of freedom -- and nothing but
    ``check`` computes them.

    Returns ``(derived, warnings)``. A warning names something a world that loads fine will do and
    its author probably did not intend; it never makes the check fail.
    """
    from roqsim.flex_modes import explain_flex

    model = engine.ctx.model
    derived: dict = {"flexes": []}
    warnings: list[dict] = []
    for flex_id in range(model.nflex):
        row, flex_warnings = explain_flex(model, flex_id)
        derived["flexes"].append(row)
        warnings.extend(flex_warnings)
    return derived, warnings


def friction_cone_warnings(engine) -> list[dict]:
    """A pyramidal cone in a world whose outcome rides on tangential contact force.

    The signal is what the world registered: an ``arm`` entity, or an ``object`` entity -- the
    kind a conveyor's package, a carried part or a driven prop registers as, as opposed to a
    ``prop`` that is scenery or an obstacle. A base pushing an obstacle is not reported: the
    cone's quantisation shows in what is grasped, carried or turned, not in a bump.
    """
    import mujoco

    model = getattr(engine.ctx, "model", None)
    if model is None or int(model.opt.cone) != int(mujoco.mjtCone.mjCONE_PYRAMIDAL):
        return []
    entities = engine.ctx.entities.all()
    arms = sorted(e.name for e in entities if e.kind == "arm")
    objects = sorted(e.name for e in entities if e.kind == "object")
    if not arms and not objects:
        return []
    carried = []
    if arms:
        carried.append(f"{'an arm' if len(arms) == 1 else 'arms'} ({', '.join(arms)})")
    if objects:
        carried.append(
            f"{'an object' if len(objects) == 1 else 'objects'} moved by contact "
            f"({', '.join(objects)})"
        )
    return [
        _warning(
            "friction-cone",
            f"the friction cone is pyramidal (MuJoCo's default) and this world has "
            f"{' and '.join(carried)}: a pyramidal cone quantises the direction of the "
            f"tangential contact force to its facets, and what is grasped, pushed or carried "
            f"slides and turns by that force",
            hint=(
                "set `sim: {cone: elliptic}` unless pyramidal is what the setup being reproduced "
                "ran; a grasp also wants `sim: {noslip_iterations: 10}` (docs/architecture.rst, "
                "contact overrides)"
            ),
        )
    ]


def _render_warnings(report: dict) -> list[str]:
    lines = []
    for warning in report.get("warnings", []):
        lines.append(f"WARN  [{warning['check']}] {warning['message']}")
        if warning.get("hint"):
            lines.append(f"      hint: {warning['hint']}")
    return lines


def _render_text(report: dict) -> str:
    lines = [f"world: {report['target']}"]
    if report.get("overrides"):
        lines.append(f"overrides: {json.dumps(report['overrides'], sort_keys=True)}")
    if report["problems"]:
        lines.append("")
        for problem in report["problems"]:
            lines.append(f"FAIL  [{problem['stage']}] {problem['message']}")
            if problem.get("hint"):
                lines.append(f"      hint: {problem['hint']}")
        reached = report["reached"] or "nothing"
        lines.append("")
        lines.append(f"reached: {reached} (of {' -> '.join(STAGES)})")
        return "\n".join(lines)

    world = report["world"]
    model = world["model"]
    lines.append("ok    loads, compiles, every component resolved, and it resets")
    if report.get("warnings"):
        lines.append("")
        lines.extend(_render_warnings(report))
    lines.append("")
    lines.append(
        f"model: {model['nbody']} bodies, {model['ngeom']} geoms, {model['njnt']} joints, "
        f"{model['nu']} actuators, {model['nsensor']} sensors, {model['ncam']} cameras"
    )
    lines.append(
        f"       timestep {model['timestep']}s, integrator {world['integrator']} "
        f"({world['integrator_reason']})"
    )
    lines.extend(_render_flexes(world.get("flexes", []), report.get("derived", {})))
    if world["entities"]:
        lines.append("")
        lines.append("entities:")
        for entity in world["entities"]:
            scope = f" (namespace {entity['namespace']})" if entity["namespace"] else ""
            lines.append(f"  {entity['name']}  [{entity['kind']}] on {entity['body']}{scope}")
    if world["endpoints"]:
        lines.append("")
        lines.append("endpoints:")
        for endpoint in world["endpoints"]:
            topic = endpoint["topic"] or endpoint["name"]
            lines.append(f"  {endpoint['direction']:3s} {topic:34s} {endpoint['type'] or ''}")
    return "\n".join(lines)


def _render_flexes(flexes: list[dict], derived: dict) -> list[str]:
    """The flex block of the text report: one line of what each is, two of what it will do."""
    from roqsim.solref import floor_text

    if not flexes:
        return []
    by_name = {row["name"]: row for row in derived.get("flexes", [])}
    lines = ["", f"flexes ({len(flexes)}):"]
    for flex in flexes:
        count = f"{flex['vertices']} vertices, {flex['elements']} elements"
        dof = flex["dof"] if flex["dof"] == "full" else f"{flex['dof']} ({flex['nodes']} nodes)"
        owner = f" (entity {flex['entity']})" if flex["entity"] else ""
        traits = [
            "rigid" if flex["rigid"] else ("elastic" if flex["elastic"] else "not elastic"),
            "passive contact" if flex["passive_contact"] else "no passive contact",
        ]
        lines.append(
            f"  {flex['name']}  dim {flex['dim']}, {count}, dof {dof}, {flex['pinned']} pinned, "
            f"on {flex['parent']}{owner}; {', '.join(traits)}"
        )
        row = by_name.get(flex["name"])
        if row is None:
            continue
        modes = row.get("modes")
        if modes is None:
            lines.append(f"       modes not computed: {row.get('modes_skipped', '')}")
        elif modes:
            # A mode the timestep under-resolves is starred: its figures are not the ones that run.
            star = ["*" if m.get("resolved") is False else "" for m in modes]
            hz = ", ".join(f"{m['hz']:.3g}{s}" for m, s in zip(modes, star, strict=True))
            zeta = ", ".join(f"{m['zeta']:.3g}{s}" for m, s in zip(modes, star, strict=True))
            share = row.get("numerical_share")
            numerical = (
                f" (numerical share {share:.0%} at timestep {row['timestep']:g} s)"
                if share is not None
                else ""
            )
            lines.append(
                f"       modes {hz} Hz; damping ratio {zeta} at damping {row['damping']:g} s"
                f"{numerical}"
            )
            if any(star):
                from roqsim.flex_modes import MAX_OMEGA_DT

                lines.append(
                    f"       * under-resolved (omega * timestep above {MAX_OMEGA_DT:g}): a run "
                    "damps and rings a starred mode differently -- see the flex-timestep warning"
                )
        floor = row.get("solref_floor")
        solref = " ".join(f"{v:g}" for v in row["solref"])
        lines.append(
            f"       contact solref {solref} ({row['solref_source']}), "
            + (
                f"floor {floor_text(floor)} s"
                if floor is not None
                else "no floor (direct form)"
                if row["solref"][0] <= 0
                else "no floor (refsafe disabled)"
            )
        )
    return lines


def main(argv=None) -> int:
    from .override_options import add_override_options, overrides_from_options
    from .plugin import PluginError

    parser = argparse.ArgumentParser(
        prog="roqsim check",
        description="Load a world as far as it goes and report every problem at once.",
        epilog=exit_status.epilog(
            exit_status.BAD_INPUT,
            exit_status.FINDING,
            note="2 is a target that names no world, and 5 a problem at any later stage; the "
            "report is on stdout either way. An override that cannot be read is 2 with no report. "
            "Warnings do not change the status.",
        ),
    )
    parser.add_argument("world", help="a world YAML path, or a '<package>:<world>' ref")
    # `roqsim sim`'s own --set/--override, so the world checked is the one that run would build.
    add_override_options(parser)
    parser.add_argument("--json", action="store_true", help="report as JSON rather than as text")
    parser.add_argument(
        "--no-instants",
        dest="instants",
        action="store_false",
        help="skip replaying the world to find outputs that read the step's end",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    from . import logging_setup

    logging_setup.configure(verbose=args.verbose)

    try:
        overrides = overrides_from_options(args)
    except PluginError as err:
        # An override file that cannot be read is the caller's input, not a verdict on the world.
        return exit_status.fail("roqsim check", err)
    report = check_world(args.world, overrides, instants=args.instants)
    print(json.dumps(report, indent=2) if args.json else _render_text(report))
    if report["ok"]:
        return exit_status.OK
    # A target that names no world is the caller's input, not a finding about a world.
    return exit_status.BAD_INPUT if report["reached"] is None else exit_status.FINDING


if __name__ == "__main__":
    sys.exit(main())
