# Copyright (C) 2026 Frederik Pasch
#
# SPDX-License-Identifier: Apache-2.0

"""Bake a world's lighting with Blender's Cycles, once, into the world's own files.

    roqsim bake <world.yaml|pkg:world> [--device cpu|cuda|optix|hip|metal] [--jobs N]
                [--blender PATH] [--work DIR] [--dry-run | --compose-only] [--set key=value ...]

The world names how it is baked: its ``baked_lighting`` component (``quality``, ``texels_per_m``,
``samples``, ``shrink_unseen``, ``denoise``, ``lights``, ``emitters``, ``exclude``, ``occluders``,
``max_mb``, ``store_composed``, ``path``).
This command loads the world exactly as ``roqsim sim`` does, takes from that component the world as it
loads (its export, lights and fingerprint, :mod:`roqsim.bake.analysis`), hands it to Blender
(:mod:`roqsim.bake.blender_bake`, ``--jobs`` processes side by side, largest first) and writes the bake
where the component reads it (:mod:`roqsim.bake.store`). What it changes is the bake only: the
device, the job count and Blender's path are not in it.

On the CPU (the default) a furnished room bakes in minutes with the ``default`` preset; ``quality:
high`` wants a GPU (``--device optix`` on NVIDIA RTX, ``cuda``, ``hip`` on AMD, ``metal`` on Apple). A
GPU type that is not there fails and names ``--device cpu``. A bake over the component's ``max_mb``
fails and names its largest maps: lower ``texels_per_m``, or raise ``max_mb`` on purpose. It is
judged twice: before Blender starts, from the light maps' sizes at the bytes per texel the world's
last bake took with the same settings (else at a low default), refusing only a bake certainly over;
and exactly once encoded, the passes then kept so that a second run with ``max_mb`` raised only
encodes them. With the component's ``store_composed``, the bake also keeps each light map's composed
texture (:func:`roqsim.bake.compose.compose_bake`), composed from the encoded light maps after
Blender. They count in the exact judgement; before Blender they count only in the size it says, as no
least size of them is sure. A bake going on from its passes composes them again, without Blender.
``--compose-only`` gives a fresh bake made without them its composed textures, from its light maps and
the world, without Blender (:func:`compose_only`). An entity whose geometry and size are unchanged
since the last bake reuses its lightmap UVs (the slowest step), so a bake after a light or a setting
changed path-traces again without laying out again.

Blender's passes are made in a work directory: ``--work DIR``, kept, or without it one in the user's
cache (``$XDG_CACHE_HOME/roqsim/bake/<hash of the bake's path>``, :func:`default_work`), kept until the
bake succeeds, so running the same command again after a failure goes on from it. It holds: ``work.json`` (what the passes depend on: the world's
fingerprint, the settings, every light map's size, Blender's version), ``passes/`` (per light map its
passes and, once all are written, ``<entity>.done.json``) and the logs of every run
(``run<k>.blender<i>.log``). A bake given the same directory again bakes only the light maps not done
there, when ``work.json`` still fits the world; when it does not, a ``--work`` is refused saying what
differs (give another directory, or delete it to bake afresh), and the cache's is cleared, saying so.
A ``--work`` with no ``work.json`` is refused too. A light map Blender cannot bake is said with its
reason and the rest are baked; the bake then fails listing them, and the same command again bakes
only those.

While Blender runs it says on stderr, at most every 10 s and when a light map is new, how far it is:
``roqsim bake: 37 of 420 light maps, 12:04 so far, about 48:10 left`` (the light maps done before this
run counted, the time this run's, what is left estimated from the cost baked per second so far).

Prints one line of JSON on stdout: the bake's path, its size and how much of it composed textures
are, the times per step (Blender's summed over every run that made it), the number of runs, the
device.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time
from importlib import resources
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from .. import exit_status
from . import fingerprint as fp
from . import islands
from .analysis import Analysis
from .compose import compose_record, rasterize
from .export import separate_sheets
from .settings import CAP_MAX, FORMAT_VERSION, SHELL_P95
from .store import (
    INDIRECT_DIVISOR,
    LUMA,
    EntityMaps,
    _down,
    bake_meta,
    encode_entity,
    read_entity,
    read_meta,
    size_on_disk,
    write_composed,
)
from .store import write as write_bake

DEVICES = ("cpu", "cuda", "optix", "hip", "metal", "oneapi")
#: The Cycles threads per Blender process on the CPU (``--jobs`` defaults to the cores over this).
THREADS_PER_JOB = 4
#: Blender's major.minor the bake is written against.
BLENDER_MIN = (4, 2)


class BakeRunError(Exception):
    """A bake that cannot be made, with the next step in its message."""


# -- Blender ------------------------------------------------------------------------------------------


def find_blender(given: str | None = None) -> tuple[str, str]:
    """Blender's executable and version, or a :class:`BakeRunError` saying how to get one."""
    exe = given or os.environ.get("BLENDER") or shutil.which("blender")
    if not exe or not (Path(exe).is_file() or shutil.which(exe)):
        raise BakeRunError(
            "roqsim bake needs Blender 4.2 or later (Cycles bakes the light): install it from "
            "https://www.blender.org/download/ and put `blender` on PATH, or pass --blender PATH"
        )
    try:
        out = subprocess.run(
            [exe, "-b", "--factory-startup", "--version"],
            capture_output=True,
            text=True,
            timeout=120,
        ).stdout
    except (OSError, subprocess.TimeoutExpired) as err:
        raise BakeRunError(f"{exe} does not run as Blender ({err}); pass --blender PATH") from None
    match = re.search(r"Blender (\d+)\.(\d+)(\.\d+)?", out)
    if not match:
        raise BakeRunError(f"{exe} did not report a Blender version; pass --blender PATH")
    version = tuple(int(v) for v in match.groups()[:2])
    if version < BLENDER_MIN:
        raise BakeRunError(f"{exe} is Blender {match.group(0)[8:]}; the bake needs 4.2 or later")
    return exe, match.group(0)[8:]


def blender_script() -> str:
    return str(resources.files("roqsim.bake").joinpath("blender_bake.py"))


# -- the work directory -----------------------------------------------------------------------------


def sheets_apart(entities: dict) -> dict[str, np.ndarray]:
    """The triangles Blender bakes of each of *entities*: its own, with each geom's coincident,
    opposite triangles pushed apart (:func:`roqsim.bake.export.separate_sheets`), so each side of a
    sheet is lit as itself. A geom is taken whole, across the entities its triangles lie in: a
    two-sided floor's top goes to the floor's light map and its underside to the shell's. The
    world's visual meshes keep the triangles where they are."""
    pos = {name: np.array(ent.pos, float) for name, ent in entities.items()}
    parts: dict[int, list] = {}
    for name, ent in entities.items():
        for g in np.unique(ent.geom):
            parts.setdefault(int(g), []).append((name, np.flatnonzero(ent.geom == g)))
    for pieces in parts.values():
        moved = separate_sheets(np.concatenate([pos[n][rows] for n, rows in pieces]))
        at = 0
        for n, rows in pieces:
            pos[n][rows] = moved[at : at + len(rows)]
            at += len(rows)
    return pos


def write_work(analysis: Analysis, work: Path) -> None:
    """What Blender reads (see :mod:`roqsim.bake.blender_bake`)."""
    export = analysis.export
    (work / "entities").mkdir(parents=True, exist_ok=True)
    (work / "textures").mkdir(exist_ok=True)
    materials = []
    for mat in export.materials:
        entry = {"rgba": mat["rgba"]}
        if mat["texture"] >= 0:
            name = f"textures/tex{mat['texture']}.png"
            if not (work / name).exists():
                # MuJoCo's row 0 is v = 0, which Blender's image holds at the bottom: written as is, the
                # PNG's top row is v = 0, so the albedo UVs go to Blender with v turned (1 - v).
                Image.fromarray(export.textures[mat["texture"]]).save(work / name)
            entry["texture_file"] = name
        materials.append(entry)
    entities = {}
    apart = sheets_apart(export.entities)
    for name, ent in export.entities.items():
        uv1 = ent.uv1.copy()
        uv1[..., 1] = 1.0 - uv1[..., 1]
        np.savez_compressed(
            work / "entities" / f"{name}.npz",
            pos=apart[name].astype(np.float32),
            nrm=ent.nrm.astype(np.float32),
            uv1=uv1.astype(np.float32),
            mat=ent.mat,
            geom=ent.geom,
        )
        entities[name] = {
            "size": ent.size,
            "class": ent.cls,
            "two_sided": ent.two_sided,
            "triangles": int(len(ent.pos)),
        }
    np.savez_compressed(
        work / "occluders.npz", pos=export.occluders.reshape(-1, 3).astype(np.float32)
    )
    sources = analysis.light["emitters"]
    if export.emitters:
        pos, nrm, src = [], [], []
        index = {s["geom"]: i for i, s in enumerate(sources)}
        for g, (p, n) in export.emitters.items():
            rec = next(r for r in export.geoms if r.id == g)
            pos.append(p)
            nrm.append(n)
            src.append(np.full(len(p), index[rec.key]))
        np.savez_compressed(
            work / "emitters.npz",
            pos=np.concatenate(pos).astype(np.float32),
            nrm=np.concatenate(nrm).astype(np.float32),
            source=np.concatenate(src),
        )
    light = {"lights": analysis.light["lights"], "sky": analysis.light["sky"]}
    manifest = {
        "entities": entities,
        "materials": materials,
        "emitters": sources if export.emitters else [],
        "light": light,
        "settings": analysis.settings.as_record(),
        "cap_max": CAP_MAX,  # the largest cap a world may set: a map at it has no larger to take
    }
    (work / "manifest.json").write_text(json.dumps(manifest, indent=1))


def entity_cost(ent) -> float:
    """An estimate of what an entity costs to bake, in no unit: the passes grow with the texels and
    the sides baked, the UV layout with the triangles."""
    return (ent.size / 512.0) ** 2 * (2 if ent.two_sided else 1) + len(ent.pos) / 20000.0


#: The work directory's layout (``work.json``'s ``format``); a work of another is not gone on from.
WORK_FORMAT = 1
WORK_JSON = "work.json"
#: Where every Blender process writes its passes, one set per entity.
PASSES = "passes"


def work_record(analysis: Analysis, blender_version: str) -> dict:
    """What the passes in a work directory depend on: its ``work.json`` (without the ``runs``)."""
    return {
        "format": WORK_FORMAT,
        "fingerprint": analysis.fingerprint,
        "entities": {
            n: {"size": int(e.size), "two_sided": bool(e.two_sided)}
            for n, e in analysis.export.entities.items()
        },
        "blender": ".".join(blender_version.split(".")[:2]),
    }


def _names(names: list[str], n: int = 4) -> str:
    return ", ".join(names[:n]) + (f" and {len(names) - n} more" if len(names) > n else "")


def work_differences(old: dict, new: dict) -> list[str]:
    """Why passes made for *old* (a ``work.json``) are not passes of *new* (:func:`work_record`);
    empty when they are."""
    if old.get("format") != new["format"]:
        return [f"its layout is format {old.get('format')}, this roqsim bake's is {new['format']}"]
    out = []
    cmp = fp.compare(old.get("fingerprint", {}), new["fingerprint"])
    out += cmp["reasons"]
    if cmp["missing"]:
        out.append(
            f"{len(cmp['missing'])} baked geom(s) the world no longer has: {_names(cmp['missing'])}"
        )
    oe, ne = old.get("entities", {}), new["entities"]
    if gone := sorted(set(oe) - set(ne)):
        out.append(f"light maps the world no longer has: {_names(gone)}")
    if added := sorted(set(ne) - set(oe)):
        out.append(f"light maps the passes do not have: {_names(added)}")
    both = sorted(set(oe) & set(ne))
    if resized := [
        f"{n} {oe[n].get('size')} -> {ne[n]['size']} px"
        for n in both
        if oe[n].get("size") != ne[n]["size"]
    ]:
        out.append(f"light maps of another size: {_names(resized)}")
    if sided := [n for n in both if oe[n].get("two_sided") != ne[n]["two_sided"]]:
        out.append(f"light maps baked with other sides: {_names(sided)}")
    if old.get("blender") != new["blender"]:
        out.append(f"baked with Blender {old.get('blender')}, this is {new['blender']}")
    return out


def _clear(work: Path) -> None:
    for p in work.iterdir():
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
        else:
            p.unlink()


def open_work(work: Path, record: dict, *, named: bool, log) -> dict:
    """The work directory's state (*record* and its ``runs``), going on from what *work* holds when
    it was made for the same *record*. Passes of another bake in a directory the user *named* are
    refused, saying what differs; in one the bake owns they are cleared, saying so."""
    path = work / WORK_JSON
    if path.is_file():
        try:
            old = json.loads(path.read_text())
        except json.JSONDecodeError:
            old = {}
        diff = work_differences(old, record)
        if not diff:
            return {**old, "runs": list(old.get("runs", []))}
        if named:
            raise BakeRunError(
                f"--work {work} holds the passes of another bake ({'; '.join(diff)}): give another "
                f"--work, or delete {work} to bake afresh"
            )
        log(
            f"roqsim bake: the passes in {work} are of another bake ({'; '.join(diff)}); baking afresh"
        )
        _clear(work)
    elif work.is_dir() and any(work.iterdir()):
        if named:
            raise BakeRunError(
                f"--work {work} is not empty and has no {WORK_JSON} (an older roqsim bake's work, or "
                f"not a bake's): give another --work, or delete {work}"
            )
        _clear(work)
    work.mkdir(parents=True, exist_ok=True)
    state = {**record, "runs": []}
    save_work(work, state)
    return state


def save_work(work: Path, state: dict) -> None:
    tmp = work / (WORK_JSON + ".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    tmp.replace(work / WORK_JSON)


def default_work(root: Path) -> Path:
    """Where a bake given no ``--work`` keeps its passes until it succeeds: one directory per bake
    (by its path) in the user's cache, so running the same command again goes on from there."""
    import hashlib

    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    key = hashlib.sha256(str(Path(root).resolve()).encode()).hexdigest()[:16]
    return cache / "roqsim" / "bake" / key


def plan_jobs(analysis: Analysis, jobs: int, names=None) -> list[list[str]]:
    """The entities (*names*, default all) split over *jobs* processes, largest first onto the least
    loaded (by :func:`entity_cost`)."""
    entities = analysis.export.entities
    cost = {n: entity_cost(entities[n]) for n in (entities if names is None else names)}
    jobs = max(1, min(jobs, len(cost)))
    load = [0.0] * jobs
    parts: list[list[str]] = [[] for _ in range(jobs)]
    for name in sorted(cost, key=lambda n: -cost[n]):
        i = load.index(min(load))
        parts[i].append(name)
        load[i] += cost[name]
    return [p for p in parts if p]


#: Blender's exit code when ``blender_bake.py`` raises (``--python-exit-code``); 3 and 4 are the
#: script's own (no such device, no OIDN).
SCRIPT_ERROR = 2
#: How often the running Blender processes are looked at, in seconds.
POLL_S = 0.5
#: The least time between two progress lines, in seconds.
PROGRESS_S = 10.0


def _clock(seconds: float) -> str:
    """``12:04`` or ``1:02:09``."""
    s = int(round(seconds))
    h, m = divmod(s // 60, 60)
    return f"{h}:{m:02d}:{s % 60:02d}" if h else f"{m}:{s % 60:02d}"


class Progress:
    """Says how far a bake is, at most every :data:`PROGRESS_S` and only when a light map is new:
    the light maps done of all (those done before this run included), the time this run has taken,
    and what is left, estimated from the cost (:func:`entity_cost`) baked so far per second."""

    def __init__(
        self, analysis: Analysis, passes: Path, todo: list[str], log, clock=time.monotonic
    ):
        entities = analysis.export.entities
        self.cost = {n: entity_cost(entities[n]) for n in todo}
        self.passes, self.todo, self.log, self.clock = passes, todo, log, clock
        self.total, self.before = len(entities), len(entities) - len(todo)
        self.t0 = clock()
        self.said_at: float | None = None
        self.said = 0

    def tick(self, final: bool = False) -> None:
        settled = [n for n in self.todo if _settled(self.passes, n)]
        now = self.clock()
        if len(settled) == self.said:
            return
        if not final and self.said_at is not None and now - self.said_at < PROGRESS_S:
            return
        self.said, self.said_at = len(settled), now
        elapsed = now - self.t0
        done = [n for n in settled if _done(self.passes, n)]
        failed = len(settled) - len(done)
        baked = sum(self.cost[n] for n in settled)
        left = sum(self.cost.values()) - baked
        msg = (
            f"roqsim bake: {self.before + len(done)} of {self.total} light maps, "
            f"{_clock(elapsed)} so far"
        )
        if failed:
            msg += f", {failed} Blender cannot bake"
        if left > 0 and baked > 0:
            msg += f", about {_clock(left * elapsed / baked)} left"
        self.log(msg)


def _said(text: str) -> list[str]:
    return [
        ln[len("roqsim-bake: ") :] for ln in text.splitlines() if ln.startswith("roqsim-bake: ")
    ]


def _done(out: Path, name: str) -> bool:
    return (out / f"{name}.done.json").is_file()


def _failed(out: Path, name: str) -> bool:
    return (out / f"{name}.failed.json").is_file()


def _settled(out: Path, name: str) -> bool:
    """Blender is through with *name*: done, or said why it cannot bake it."""
    return _done(out, name) or _failed(out, name)


def _stopped(code: int, part: list[str], out: Path, log_path: Path, device: str) -> BakeRunError:
    """The error of a Blender process that exited *code* without every entity of *part* done."""
    text = log_path.read_text(errors="replace") if log_path.exists() else ""
    said = _said(text)
    if code == 3:
        return BakeRunError(
            said[-1] if said else f"no {device} device; --device cpu bakes on the CPU"
        )
    if code == 4:
        return BakeRunError(said[-1] if said else "Open Image Denoise not found; `denoise: false`")
    left = [n for n in part if not _settled(out, n)]
    tail = "\n".join(text.splitlines()[-15:])
    stopped = f"stopped on {left[0]}" if left else "failed"
    return BakeRunError(
        f"Blender {stopped} (exit {code}, {len(part) - len(left)} of {len(part)} of its light maps "
        f"done) baking {', '.join(part)}; its log ({log_path}) ends:\n{tail}"
    )


def run_blender(
    exe: str,
    work: Path,
    parts: list[list[str]],
    device: str,
    threads: int,
    uv_from: Path | None,
    log,
    run_no: int = 1,
    on_tick=None,
) -> None:
    """Run the Blender processes side by side, each writing its entities' passes into
    ``work/passes`` (:data:`PASSES`); their logs are ``work/run<run_no>.blender<i>.log``.

    A process that exits with any of its entities neither done (``<e>.done.json``) nor failed
    (``<e>.failed.json``, an entity Blender cannot bake: the process goes on with the rest) fails
    the bake at once, whatever its exit code: the others are stopped and the error names the entity
    it stopped on and the end of its log."""
    script = blender_script()
    procs = []
    try:
        out = work / PASSES
        out.mkdir(parents=True, exist_ok=True)
        for i, part in enumerate(parts):
            cmd = [
                exe,
                "-b",
                "--factory-startup",
                "--python-exit-code",
                str(SCRIPT_ERROR),
                "--python",
                script,
                "--",
                "--work",
                str(work),
                "--out",
                str(out),
                "--entities",
                ",".join(part),
                "--device",
                device.upper(),
                "--threads",
                str(threads),
            ]
            if uv_from is not None:
                cmd += ["--uv-from", str(uv_from)]
            log_path = work / f"run{run_no}.blender{i}.log"
            logf = open(log_path, "w")  # noqa: SIM115 - closed below
            proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
            procs.append((proc, logf, out, part, log_path))
        running = list(procs)
        while running:
            time.sleep(POLL_S)
            if on_tick is not None:
                on_tick()
            for item in list(running):
                proc, logf, out, part, log_path = item
                code = proc.poll()
                if code is None:
                    continue
                running.remove(item)
                logf.close()
                if code != 0 or not all(_settled(out, n) for n in part):
                    raise _stopped(code, part, out, log_path, device)
    finally:
        for proc, logf, *_ in procs:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            logf.close()


# -- from the passes to the bake -----------------------------------------------------------------------


def _load(passes: Path, name: str, kind: str) -> np.ndarray:
    p = passes / f"{name}.{kind}.npy"
    if not p.exists():
        raise BakeRunError(
            f"{p} is missing though {name} is marked done; delete {passes.parent} to bake afresh"
        )
    return np.load(p).astype(np.float32)


def choose_sides(light, back, uv, size, outward=None) -> tuple[np.ndarray, np.ndarray]:
    """Per triangle, whether its back sees more light (sampled at seven points inside it), and per
    texel, whether it takes the back's value. A triangle *outward* names (per triangle) is wound to
    face out and keeps its front: a hidden face, dark on both sides, would otherwise take whichever
    side the samples' noise favours and could turn to face the same way as a face it touches."""
    w = np.random.default_rng(0).dirichlet([1, 1, 1], 7)
    q = np.einsum("sk,tkd->tsd", w, uv.astype(np.float64))
    ij = np.clip(np.floor(q * size).astype(int), 0, size - 1)
    front = (light[ij[..., 1], ij[..., 0]] @ LUMA).mean(1)
    rear = (back[ij[..., 1], ij[..., 0]] @ LUMA).mean(1)
    flip = rear > front
    if outward is not None:
        flip &= ~np.asarray(outward, bool)
    ids = rasterize(uv, size)
    side = np.zeros((size, size), bool)
    side[ids >= 0] = flip[ids[ids >= 0]]
    return flip, side


def keeps_front(analysis: Analysis, ent) -> np.ndarray:
    """Per triangle of *ent*, whether it keeps its front whatever its back sees: a primitive's
    (:func:`primitive_triangles`), and on a map that is not a prop's, every triangle but those of a
    geom drawn from both sides -- a wall sharing a shell map with a sheet stays single-sided."""
    keep = primitive_triangles(analysis, ent)
    if ent.cls != "props":
        both = np.array([g.double_sided for g in analysis.export.geoms], bool)[ent.geom]
        keep = keep | ~both
    return keep


def primitive_triangles(analysis: Analysis, ent) -> np.ndarray:
    """Per triangle of *ent*, whether it belongs to a primitive geom (a box, a cylinder, ...), whose
    triangles :mod:`.export` winds to face out; only a mesh's winding is not known."""
    ids = np.array([g.id for g in analysis.export.geoms], np.int64)[ent.geom]
    return analysis.model.geom_type[ids] != int(mujoco.mjtGeom.mjGEOM_MESH)


def exposure_of(maps: dict[str, dict]) -> float:
    """The exposure that puts the 95th percentile of the shell's lit vertical texels at
    :data:`roqsim.bake.settings.SHELL_P95` (or of every entity's, in a world without a shell)."""
    values = []
    for m in maps.values():
        if m["class"] != "shell" and any(v["class"] == "shell" for v in maps.values()):
            continue
        n = m["normal"] * 2 - 1
        y = m["light"] @ LUMA
        vertical = (np.abs(n[..., 2]) < 0.3) & (np.linalg.norm(n, axis=-1) > 0.5) & (y > 0)
        values.append(y[vertical if vertical.any() else y > 0])
    v = np.concatenate(values) if values else np.zeros(0)
    if not len(v) or float(np.percentile(v, 95)) <= 0:
        raise BakeRunError("the bake is dark everywhere: the world's lights reach no baked surface")
    return SHELL_P95 / float(np.percentile(v, 95))


def finish(analysis: Analysis, passes: Path) -> tuple[dict[str, bytes], dict, dict]:
    """The bake's files, its ``bake.json`` entries per entity and the per-entity statistics, from
    the passes in *passes*: only of entities Blender marked done, and only when all are."""
    export = analysis.export
    missing = [n for n in export.entities if not _done(passes, n)]
    if missing:
        raise BakeRunError(f"Blender did not finish {_names(missing)}")
    raw = {}
    for name, ent in export.entities.items():
        light = _load(passes, name, "light")
        uv = _load(passes, name, "uv2")
        m = {
            "class": ent.cls,
            "light": light,
            "direct": _load(passes, name, "direct"),
            "ao": _load(passes, name, "ao"),
            "normal": _load(passes, name, "normal"),
            "uv": uv,
            "flip": np.zeros(len(uv), bool),
        }
        if ent.two_sided:
            back = _load(passes, name, "light_back")
            flip, side = choose_sides(light, back, uv, light.shape[0], keeps_front(analysis, ent))
            for k in ("light", "direct", "ao"):
                b = _load(passes, name, f"{k}_back")
                m[k] = np.where(side[..., None], b, m[k])
            m["normal"] = np.where(side[..., None], 1.0 - m["normal"], m["normal"])
            m["flip"] = flip
        # A face holding no baked texel (narrower than one) takes its neighbours' (islands.py).
        normal_map = np.asarray(_load(passes, name, "normal"), np.float32)
        m["uv"], lent_by = islands.borrow_texels(
            m["uv"], ent.pos, ent.geom, normal_map, np.asarray(ent.nrm, float).mean(1)
        )
        lends = lent_by >= 0
        m["flip"] = np.asarray(m["flip"]).copy()
        m["flip"][lends] = m["flip"][lent_by[lends]]
        # A layout taken over already lays its borrowers on their lenders' texels, where they now
        # stand: the earlier bake's count is theirs, and any newly borrowing face adds to it.
        done = json.loads((passes / f"{name}.done.json").read_text())
        earlier = int(done.get("faces_borrowing", 0)) if done.get("uv_reused") else 0
        m["borrowing"] = int(lends.sum()) + earlier
        raw[name] = m
    exposure = exposure_of(raw)
    files, entries = {}, {}
    for name, m in raw.items():
        indirect = np.clip(m["light"] - m["direct"], 0, None) @ LUMA
        maps = EntityMaps(
            light=m["light"],
            indirect=_down(indirect, INDIRECT_DIVISOR),
            ao=_down(m["ao"] @ LUMA, INDIRECT_DIVISOR),
            uv=m["uv"],
            geom=export.entities[name].geom,
            flip=m["flip"],
        )
        f, entry = encode_entity(name, maps)
        entry["size_asked"] = int(export.entities[name].size)  # before its layout grew it
        entry.update(_layout_terms(analysis, m["class"]))
        entry["class"] = m["class"]
        entry["faces_turned"] = int(m["flip"].sum())
        entry["faces_borrowing"] = m["borrowing"]
        files.update(f)
        entries[name] = entry
    return files, entries, {"exposure": exposure}


#: Bytes on disk per light-map texel, at the least and at the most, for a world baked before by no
#: bake to measure: measured 0.09 (a floor) to 0.21 (a prop) on a furnished room at 64 samples.
BYTES_PER_TEXEL = (0.08, 0.25)
#: Bytes on disk per composed texel (``store_composed``), at the most as a rule, for a world whose
#: last bake holds none to measure: about 0.22 measured with a building's baked light on its props,
#: 0.3 with a smooth made-up light over all of it. A grainy texture takes more; this is only said,
#: and the encoded bake judged exactly.
COMPOSED_BYTES_PER_TEXEL = 0.45
#: How far a world's next bake may differ from its last one's bytes per texel, either way.
RATE_SLACK = 1.25
#: Why the bytes are capped, said with every refusal.
MAX_MB_NEXT = (
    "Lower texels_per_m for those classes, or raise max_mb on purpose (every rebake adds its size "
    "to the history of the repository the world is committed in)"
)


def _max_mb_next(store_composed: bool) -> str:
    """What to do about a bake over ``max_mb`` once encoded, its composed textures counted."""
    if not store_composed:
        return MAX_MB_NEXT
    return MAX_MB_NEXT + ", or keep the composed textures out of the bake (store_composed: false)"


def compose_for_bake(
    analysis: Analysis, files: dict, entries: dict, exposure: float, staging: Path
):
    """The composed texture of every entity of a bake about to be written (*files*, *entries* and
    *exposure*, :func:`finish`), from its light maps as a load reads them, encoded: written to
    *staging* (emptied first) and composed from there (:func:`roqsim.bake.compose.compose_bake`). Its
    files are returned, its records set in *entries*."""
    from .compose import ComposeError, compose_bake

    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    for name, data in files.items():
        (staging / name).write_bytes(data)
    meta = bake_meta(analysis, entries, exposure, {})
    try:
        composed, records = compose_bake(analysis, staging, meta)
    except ComposeError as err:
        raise BakeRunError(f"the composed textures cannot be made: {err}") from None
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    for name, record in records.items():
        entries[name]["composed"] = record
    return composed


def _mb(b: float) -> str:
    """*b* bytes in MB, to a tenth from 1 MB up and to three digits below."""
    return f"{b / 1e6:.1f}" if b >= 1e6 else f"{b / 1e6:.3g}"


def estimate_bytes(
    analysis: Analysis, root: Path, store_composed: bool = False
) -> tuple[float, float, dict[str, float]]:
    """The bake's size on disk, at the least and at the most, from the light maps' sizes alone,
    and the least per entity: per class of surface at the bytes per texel the world's last bake
    took (within :data:`RATE_SLACK`) when it was baked with the same settings, else at
    :data:`BYTES_PER_TEXEL` (the samples, the bounces and the denoiser change the rate several times
    over). With *store_composed*, each entity's composed texture counts too, at the most only: its
    texels from the light map's size and how much finer its textures make it
    (:func:`roqsim.bake.compose.detail_upscale`), at the bytes per composed texel the world's last bake
    took per class of surface (within :data:`RATE_SLACK`) when it holds composed textures of the same
    settings and :data:`~roqsim.bake.compose.COMPOSE_VERSION`, else at
    :data:`COMPOSED_BYTES_PER_TEXEL`. Nothing is sure at the least, which is what refuses a bake: a plain
    texture many times finer than an even light takes next to nothing, and a light map that grows may
    be composed at fewer texels than its asked size gives."""
    rates: dict[str, tuple[float, float]] = {}
    meta = read_meta(root) if Path(root).is_dir() else None
    same = bool(
        meta
        and meta.get("format") == FORMAT_VERSION
        and meta.get("settings") == analysis.settings.as_record()
    )
    if same:
        by_class: dict[str, list[float]] = {}
        for entry in meta.get("entities", {}).values():
            files = [Path(root) / f for f in entry.get("files", [])]
            if not files or not all(f.is_file() for f in files) or not entry.get("size"):
                continue
            acc = by_class.setdefault(entry.get("class", ""), [0.0, 0.0])
            acc[0] += sum(f.stat().st_size for f in files)
            acc[1] += float(entry["size"]) ** 2
        rates = {c: (b / t / RATE_SLACK, b / t * RATE_SLACK) for c, (b, t) in by_class.items() if t}
    low, high, per = 0.0, 0.0, {}
    for name, ent in analysis.export.entities.items():
        lo, hi = rates.get(ent.cls, BYTES_PER_TEXEL)
        texels = float(ent.size) ** 2
        per[name] = lo * texels
        low += lo * texels
        high += hi * texels
    if store_composed:
        from .compose import COMPOSE_VERSION, detail_upscale

        composed: dict[str, float] = {}
        record = meta.get("composed") if same else None
        if isinstance(record, dict) and record.get("version") == COMPOSE_VERSION:
            by_class = {}
            for entry in meta.get("entities", {}).values():
                rec = entry.get("composed")
                # A record damaged in bake.json measures nothing; the bake writes it anew.
                if not isinstance(rec, dict):
                    continue
                file, size = rec.get("file"), rec.get("size")
                if not isinstance(file, str) or not isinstance(size, int) or size <= 0:
                    continue
                path = Path(root) / file
                if not path.is_file():
                    continue
                acc = by_class.setdefault(entry.get("class", ""), [0.0, 0.0])
                acc[0] += path.stat().st_size
                acc[1] += float(size) ** 2
            composed = {c: b / t * RATE_SLACK for c, (b, t) in by_class.items()}
        export = analysis.export
        for ent in export.entities.values():
            k = detail_upscale(
                ent.pos, ent.uv1, ent.mat, export.materials, export.textures, ent.size
            )
            high += composed.get(ent.cls, COMPOSED_BYTES_PER_TEXEL) * float(ent.size * k) ** 2
    return low, high, per


def _layout_terms(analysis: Analysis, cls: str) -> dict:
    """What a light map's layout was made for besides its geometry: the size it may grow to and
    the texels per metre asked."""
    s = analysis.settings
    return {
        "cap": int(s.prop_cap if cls == "props" else s.map_cap),
        "texels_per_m_asked": float(s.texels_per_m[cls]),
    }


def reusable_uvs(analysis: Analysis, root: Path, into: Path) -> list[str]:
    """Write the old bake's lightmap UVs of every entity whose geometry and size are unchanged, as
    Blender's ``--uv-from`` reads them; the entities they are for."""
    meta = read_meta(root) if root.is_dir() else None
    if not meta or meta.get("format") != FORMAT_VERSION:
        return []
    if meta.get("settings", {}).get("layout") != analysis.settings.layout:
        return []  # laid out by an older layout, whose faces may share texels
    old_geoms = meta.get("fingerprint", {}).get("geoms", {})
    cur_geoms = analysis.fingerprint["geoms"]
    # A shell's layout shrank its unseen faces, or did not: not reused where that changed.
    old_shrink = meta.get("settings", {}).get("shrink_unseen")
    shrink_changed = old_shrink != analysis.settings.shrink_unseen
    reused = []
    into.mkdir(parents=True, exist_ok=True)
    for name, ent in analysis.export.entities.items():
        entry = meta.get("entities", {}).get(name)
        # A map its layout grew is laid out for the size the export asks: reused at the grown one.
        if not entry or entry.get("size_asked", entry.get("size")) != ent.size:
            continue
        if shrink_changed and ent.cls == "shell":
            continue
        # Laid out for another cap or density, a layout may have grown otherwise: laid out afresh.
        terms = _layout_terms(analysis, ent.cls)
        if any(entry.get(k) != v for k, v in terms.items()):
            continue
        keys = {analysis.export.geoms[int(g)].key for g in np.unique(ent.geom)}
        if keys != {k for k, v in old_geoms.items() if name in v.get("entities", {})}:
            continue
        if not all(
            fp._close(cur_geoms[k]["entities"].get(name), old_geoms[k]["entities"].get(name))
            for k in keys
        ):
            continue
        times = entry.get("times", {})
        # A map at its cap is judged against what the cap holds of its area: laid out afresh where
        # its bake did not record it.
        if times.get("capped") and "texels_per_m_at_cap" not in times:
            continue
        try:
            maps = read_entity(root, name, entry)
        except Exception:  # noqa: BLE001 - an unreadable old bake is laid out afresh
            continue
        if len(maps.uv) != len(ent.pos):
            continue
        np.save(into / f"{name}.uv2.npy", maps.uv.astype(np.float32))
        # What the layout reached, said again by the bake that takes it over.
        carried = {"size": int(entry["size"])}
        carried.update(
            {
                k: times[k]
                for k in (
                    "texels_per_m",
                    "capped",
                    "texels_per_m_at_cap",
                    "islands_before_packing",
                    "faces_overlapping",
                )
                if k in times
            }
        )
        if "faces_borrowing" in entry:  # their texels are their lenders' in the layout taken over
            carried["faces_borrowing"] = int(entry["faces_borrowing"])
        (into / f"{name}.layout.json").write_text(json.dumps(carried))
        reused.append(name)
    return reused


def bake(
    plugin,
    *,
    device: str = "cpu",
    jobs: int | None = None,
    blender: str | None = None,
    work: Path | None = None,
    keep_work: bool = False,
    log=None,
) -> dict:
    """Bake the world *plugin* (a set-up :class:`~roqsim.plugins.baked_lighting.BakedLightingPlugin`)
    was loaded into; returns the summary ``roqsim bake`` prints.

    The passes are made in *work*, or without it in :func:`default_work`, which is removed once the
    bake is written unless *keep_work*; after a failure either is kept, and a second call goes on
    from it (:func:`open_work`)."""
    log = log or (lambda msg: print(msg, file=sys.stderr, flush=True))
    analysis: Analysis = plugin.analysis
    root: Path = plugin.root
    if device not in DEVICES:
        raise BakeRunError(f"--device {device}: one of {', '.join(DEVICES)}")
    exe, version = find_blender(blender)
    times = {"analyse_s": round(getattr(plugin, "analysis_seconds", 0.0), 2)}
    if not analysis.export.entities:
        raise BakeRunError("the world has no static, drawn geometry to bake")
    # Refused before anything is path-traced: a light map Blender bakes, and the search for its
    # faces' lenders (islands.py) could not then take.
    vast = [
        n
        for n, e in analysis.export.entities.items()
        if not islands.lenders_searchable(e.pos.mean(1))
    ]
    if vast:
        raise BakeRunError(
            f"light map(s) {', '.join(sorted(vast))} span more than the search for a narrow face's "
            f"lender keys at {islands.BORROW_REACH[0] * 1000:g} mm cells (about 1.6 km across): "
            "bake the world in parts, leaving the far geoms out (exclude:)"
        )
    # Cycles spreads a pass over a process's threads, and the passes are most of a bake: a few
    # processes of several threads each keep every core busy without one large light map waiting on
    # a single thread.
    jobs = jobs or max(1, (os.cpu_count() or 1) // THREADS_PER_JOB)
    if device != "cpu":
        jobs = 1  # one GPU, one process
    cap = float(plugin.config.get("max_mb", 5.0)) * 1e6
    store_composed = bool(plugin.config.get("store_composed", False))
    low, high, per = estimate_bytes(analysis, root, store_composed)
    owned = work is None
    work = default_work(root) if work is None else Path(work)
    # Kept until the bake succeeds, so a failed one goes on from there.
    again = f"The passes are kept in {work}: the same command again goes on from them" + (
        " (delete the directory to give up)" if owned else ""
    )
    state = open_work(work, work_record(analysis, version), named=not owned, log=log)
    if owned:
        log(f"roqsim bake: working in {work}, kept until the bake succeeds")
    passes = work / PASSES
    names = list(analysis.export.entities)
    todo = [n for n in names if not _done(passes, n)]
    if todo and low > cap:
        # Certainly over: refused before anything is path-traced. A bake only perhaps over is
        # judged exactly once encoded, its passes kept for a second try with max_mb raised.
        largest = sorted(((b, n) for n, b in per.items()), reverse=True)[:5]
        if owned and not state["runs"]:
            shutil.rmtree(work, ignore_errors=True)  # nothing made: nothing to keep
        raise BakeRunError(
            f"the bake would take at least {_mb(low)} MB (from its light maps' sizes, "
            f"before baking), over max_mb {cap / 1e6:g}: largest "
            + ", ".join(
                f"{n} {analysis.export.entities[n].size} px ~{_mb(b)} MB" for b, n in largest
            )
            + f". {MAX_MB_NEXT}"
        )
    t0 = time.perf_counter()
    write_work(analysis, work)
    old_meta = read_meta(root) if root.is_dir() else None
    reused = reusable_uvs(analysis, root, work / "uv_from")
    times["export_s"] = round(time.perf_counter() - t0, 2)
    if len(todo) < len(names):
        log(
            f"roqsim bake: going on from {work}: {len(names) - len(todo)} of {len(names)} light "
            f"maps there, baking {len(todo)}"
        )
    for n in todo:  # tried again
        (passes / f"{n}.failed.json").unlink(missing_ok=True)
    parts = plan_jobs(analysis, jobs, todo) if todo else []
    if parts:
        threads = max(1, (os.cpu_count() or 1) // len(parts))
        log(
            f"roqsim bake: {len(todo)} light maps in {len(parts)} Blender process(es) "
            f"on the {device.upper()}, {analysis.settings.samples} samples; about "
            f"{_mb(low)} to {_mb(high)} MB"
            + (" with the composed textures" if store_composed else "")
            + f", max_mb {cap / 1e6:g}; sky "
            f"{analysis.light['sky']:g}"
            + ("" if analysis.light.get("sky_given") else " (the rule's)")
            + (f"; reusing the UV layout of {len(reused)}" if reused else "")
        )
        this_run = {
            "started": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            "device": device,
            "jobs": len(parts),
            "light_maps": 0,
            "blender_s": 0.0,
        }
        state["runs"].append(this_run)
        save_work(work, state)
        progress = Progress(analysis, passes, todo, log)
        t0 = time.perf_counter()
        try:
            run_blender(
                exe,
                work,
                parts,
                device,
                threads,
                work / "uv_from" if reused else None,
                log,
                run_no=len(state["runs"]),
                on_tick=progress.tick,
            )
            progress.tick(final=True)
        except BakeRunError as err:
            raise BakeRunError(f"{err}\n{again}.") from None
        finally:
            # A run that failed made what it finished: its time counts too.
            this_run["blender_s"] = round(time.perf_counter() - t0, 2)
            this_run["light_maps"] = sum(_done(passes, n) for n in todo)
            save_work(work, state)
    else:
        log(f"roqsim bake: every light map is in {work}; encoding only")
    # Every run that made the passes this bake is encoded from, this one included.
    times["blender_s"] = round(sum(r.get("blender_s", 0.0) for r in state["runs"]), 2)
    failed = {
        n: json.loads((passes / f"{n}.failed.json").read_text()).get("reason", "")
        for n in todo
        if _failed(passes, n)
    }
    if failed:
        raise BakeRunError(
            f"Blender could not bake {len(failed)} light map(s): "
            + "; ".join(f"{n}: {r}" for n, r in failed.items())
            + f". The other {len(names) - len(failed)} are done. {again}, baking only these."
        )
    per_entity = {
        f.name[: -len(".done.json")]: json.loads(f.read_text()) for f in passes.glob("*.done.json")
    }
    # What the cap chose is said: a map at its class's cap keeps the density it reached.
    asked = analysis.settings.texels_per_m
    for n in names:
        t = per_entity.get(n, {})
        if t.get("capped"):
            cls = analysis.export.entities[n].cls
            log(
                f"roqsim bake: {n} reaches {t.get('texels_per_m', 0):g} texels/m of the "
                f"{asked[cls]:g} asked: its light map is at the {cls} cap ({t['capped']} px, "
                f"{'prop_cap' if cls == 'props' else 'map_cap'})"
            )
    t0 = time.perf_counter()
    files, entries, info = finish(analysis, passes)
    times["encode_s"] = round(time.perf_counter() - t0, 2)
    composed_bytes = 0
    if store_composed:
        t0 = time.perf_counter()
        composed = compose_for_bake(analysis, files, entries, info["exposure"], work / "encoded")
        files.update(composed)
        composed_bytes = sum(len(b) for b in composed.values())
        times["compose_s"] = round(time.perf_counter() - t0, 2)
    total = sum(len(b) for b in files.values())
    if total > cap:
        largest = sorted(((len(b), n) for n, b in files.items()), reverse=True)[:5]
        raise BakeRunError(
            f"the bake would take {total / 1e6:.1f} MB"
            + (
                f" ({composed_bytes / 1e6:.1f} MB of it composed textures)"
                if store_composed
                else ""
            )
            + f", over max_mb {cap / 1e6:g}: largest "
            + ", ".join(f"{n} {b / 1e6:.2f} MB" for b, n in largest)
            + f". {_max_mb_next(store_composed)}. {again}; with max_mb raised it only encodes"
            + (" and composes" if store_composed else "")
            + " them, without baking."
        )
    for name, entry in entries.items():
        entry["times"] = per_entity.get(name, {})
    last = state["runs"][-1] if state["runs"] else {"device": device, "jobs": len(parts)}
    # What the default chose is said, never hidden: the faces laid out at a twentieth, per map.
    shrunk = {n: int(per_entity.get(n, {}).get("faces_shrunk", 0)) for n in entries}
    for n in reused:  # a layout taken over keeps the faces its bake shrank
        old = ((old_meta or {}).get("entities", {}).get(n, {}) or {}).get("times", {})
        shrunk[n] = int(old["faces_shrunk"]) if "faces_shrunk" in old else None
    for n, v in shrunk.items():
        if v is not None:
            entries[n]["times"] = {**entries[n]["times"], "faces_shrunk": v}
    unknown = sorted(n for n, v in shrunk.items() if v is None)
    log(
        f"roqsim bake: {sum(v for v in shrunk.values() if v)} shell face(s) nothing in the world faces "
        "laid out at a twentieth of the resolution"
        + (f", unknown for {', '.join(unknown)} (a layout taken over uncounted)" if unknown else "")
        + (
            " (shrink_unseen: true; false keeps them full size, for a world seen from outside)"
            if analysis.settings.shrink_unseen
            else " (shrink_unseen: false)"
        )
    )
    borrowing = sum(e.get("faces_borrowing", 0) for e in entries.values())
    log(
        f"roqsim bake: {borrowing} face(s) narrower than a texel held none of their own and took "
        "their neighbours' texels"
    )
    # And the texels the bake filled from their neighbours: their sample point lay under a covering.
    filled = {n: int(per_entity.get(n, {}).get("texels_buried_filled", 0)) for n in entries}
    log(
        f"roqsim bake: {sum(filled.values())} texel(s) lay under a covering (a print, a part resting on "
        "a surface) and took their neighbours' light"
    )
    meta = bake_meta(
        analysis,
        entries,
        info["exposure"],
        {
            "baked_at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            "device": last["device"],
            "blender": version,
            "jobs": last["jobs"],
            "times": times,
            "runs": state["runs"],
            "faces_shrunk": shrunk,
            "texels_buried_filled": filled,
            **({"composed": compose_record()} if store_composed else {}),
        },
    )
    write_bake(root, meta, files)
    if owned and not keep_work:
        shutil.rmtree(work, ignore_errors=True)
    return {
        "path": str(root),
        "bytes": size_on_disk(root),
        "composed_bytes": composed_bytes,
        "entities": len(entries),
        "device": last["device"],
        "blender": version,
        "jobs": last["jobs"],
        "times": times,
        "runs": len(state["runs"]),
        "uv_reused": reused,
        "faces_shrunk": shrunk,
        "texels_buried_filled": filled,
        "digest": meta["digest"],
    }


def compose_only(plugin, log=None) -> dict:
    """Give the world's bake its composed textures (``store_composed``) from its light maps and the
    world *plugin* (a set-up :class:`~roqsim.plugins.baked_lighting.BakedLightingPlugin`) was loaded
    into, without Blender: its light maps and fingerprint stay as they are. Refused for a world whose
    ``store_composed`` is false, for a bake missing, stale or partial (composed whole, as a bake is),
    and over ``max_mb``; returns the summary ``roqsim bake --compose-only`` prints."""
    from .compose import ComposeError, compose_bake

    log = log or (lambda msg: print(msg, file=sys.stderr, flush=True))
    analysis: Analysis = plugin.analysis
    root: Path = plugin.root
    if not plugin.config.get("store_composed", False):
        raise BakeRunError(
            "--compose-only writes the composed textures a world keeps with store_composed: true, "
            "and this world's store_composed is false: set it in its baked_lighting component "
            "(or the next bake drops them again)"
        )
    meta = read_meta(root) if root.is_dir() else None
    if meta is None:
        raise BakeRunError(f"no bake at {root}: roqsim bake without --compose-only makes one")
    verdict = fp.compare(meta.get("fingerprint", {}), analysis.fingerprint)
    if verdict["status"] == "stale":
        raise BakeRunError(
            f"the bake at {root} is stale ({'; '.join(verdict['reasons'])}): bake it again, "
            "without --compose-only"
        )
    if verdict["status"] == "partial":
        raise BakeRunError(
            f"{len(verdict['missing'])} baked geom(s) are not in the world as it loads "
            f"({_names(verdict['missing'])}): load it whole, as it was baked (a --set that keeps "
            "what a plugin removes), to compose its textures"
        )
    t0 = time.perf_counter()
    try:
        files, records = compose_bake(analysis, root, meta)
    except ComposeError as err:
        raise BakeRunError(f"the composed textures cannot be made: {err}") from None
    seconds = round(time.perf_counter() - t0, 2)
    composed_bytes = sum(len(b) for b in files.values())
    sizes = {
        f: (root / f).stat().st_size for e in meta["entities"].values() for f in e.get("files", [])
    }
    total = sum(sizes.values()) + composed_bytes
    cap = float(plugin.config.get("max_mb", 5.0)) * 1e6
    if total > cap:
        largest = sorted(
            [(len(b), n) for n, b in files.items()] + [(b, n) for n, b in sizes.items()],
            reverse=True,
        )[:5]
        raise BakeRunError(
            f"the bake would take {total / 1e6:.1f} MB ({composed_bytes / 1e6:.1f} MB of it composed "
            f"textures), over max_mb {cap / 1e6:g}: largest "
            + ", ".join(f"{n} {b / 1e6:.2f} MB" for b, n in largest)
            + ". Raise max_mb on purpose (every rebake adds its size to the history of the "
            "repository the world is committed in), or keep the composed textures out of the bake "
            "(store_composed: false)"
        )
    entities = {n: {**e, "composed": records[n]} for n, e in meta["entities"].items()}
    times = {**meta.get("times", {}), "compose_s": seconds}
    write_composed(
        root, {**meta, "entities": entities, "times": times, "composed": compose_record()}, files
    )
    log(
        f"roqsim bake: composed {len(records)} light maps into {root} in {_clock(seconds)}, without Blender"
    )
    return {
        "path": str(root),
        "bytes": size_on_disk(root),
        "composed_bytes": composed_bytes,
        "entities": len(records),
        "times": {"compose_s": seconds},
        "digest": meta.get("digest"),
    }


def main(argv=None) -> int:
    from ..config import load_config
    from ..engine import Engine
    from ..override_options import add_override_options, overrides_from_options
    from ..plugins.baked_lighting import BAKING, BakedLightingPlugin
    from ..world import resolve_world_yaml_ref

    parser = argparse.ArgumentParser(
        prog="roqsim bake",
        description="Bake a world's lighting with Blender's Cycles into its baked_lighting component's "
        "bake (lighting, shadows, global illumination, ambient occlusion; once, by hand). A room "
        "takes minutes on the CPU, a building of some 400 light maps 30 to 60 minutes (7 processes, "
        "64 samples). A bake that fails "
        "keeps what Blender finished, and the same command again bakes only the rest.",
        epilog=exit_status.epilog(
            exit_status.BAD_INPUT,
            note="1: the bake failed (no Blender, no such "
            "GPU, over max_mb, Blender's own error, a light map it cannot bake), with the next "
            "step.",
        ),
    )
    parser.add_argument("world", help="world YAML, or a package ref such as roqsim_scenes:depot")
    parser.add_argument(
        "--device", default="cpu", choices=DEVICES, help="where Cycles runs (default: cpu)"
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="Blender processes on the CPU (default: the cores over 4)",
    )
    parser.add_argument(
        "--blender", default=None, help="Blender's executable (default: blender on PATH)"
    )
    parser.add_argument(
        "--work",
        type=Path,
        default=None,
        metavar="DIR",
        help="keep Blender's passes here; a bake given the same DIR again bakes only the light maps "
        "missing there (refused when the world, its settings or a light map's size changed). "
        "Default: a directory in the user's cache, kept until the bake succeeds, so the same "
        "command again goes on after a failure",
    )
    instead = parser.add_mutually_exclusive_group()
    instead.add_argument(
        "--dry-run", action="store_true", help="say what would be baked, bake nothing"
    )
    instead.add_argument(
        "--compose-only",
        action="store_true",
        help="give the world's fresh bake its composed textures (store_composed: true) from its "
        "light maps and the world, without Blender (its options, --device to --work, are not used); "
        "the light maps stay as they are",
    )
    add_override_options(parser)
    args = parser.parse_args(argv)
    target = args.world
    if ":" in target and not Path(target).exists():
        target = resolve_world_yaml_ref(target) or target
    try:
        cfg = load_config(target, overrides_from_options(args))
    except Exception as err:  # noqa: BLE001 - the world's own error, said once
        return exit_status.fail("roqsim bake", err)
    engine = Engine(cfg, preview=True)
    engine.ctx.blackboard.set(BAKING, True)
    try:
        engine.setup()
        plugins = [p for p in engine.plugins if isinstance(p, BakedLightingPlugin)]
        if not plugins:
            raise BakeRunError(
                f"{target} has no baked_lighting component: add `- baked_lighting: {{}}` to its "
                "components, then bake it"
            )
        plugin = plugins[0]
        if args.dry_run:
            export = plugin.analysis.export
            print(
                json.dumps(
                    {
                        "path": str(plugin.root),
                        "entities": {
                            n: {"class": e.cls, "size": e.size, "triangles": int(len(e.pos))}
                            for n, e in export.entities.items()
                        },
                        "lights": plugin.analysis.light["rule"],
                        "emitters": [s["geom"] for s in plugin.analysis.light["emitters"]],
                        "digest": fp.digest(plugin.analysis.fingerprint),
                        "settings": plugin.analysis.settings.as_record(),
                    }
                )
            )
            return 0
        if args.compose_only:
            print(json.dumps(compose_only(plugin)))
            return 0
        summary = bake(
            plugin,
            device=args.device,
            jobs=args.jobs,
            blender=args.blender,
            work=args.work,
            keep_work=args.work is not None,
        )
    except BakeRunError as err:
        print(f"roqsim bake: {err}", file=sys.stderr)
        return 1
    except Exception as err:  # noqa: BLE001 - a plugin's or the world's error, said once
        return exit_status.fail("roqsim bake", err)
    finally:
        engine.shutdown()
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
