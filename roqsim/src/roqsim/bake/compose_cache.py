# Copyright (C) 2026 Frederik Pasch
#
# SPDX-License-Identifier: Apache-2.0

"""The composed atlas pages of a bake, kept in the user's cache so a world loads them again instead
of composing them.

Composing is most of what loading a baked world costs, and its result is a function of exact inputs:
every file of the bake, the triangles, UVs and materials of each entity it draws, the textures those
read, and the composition's own constants. :func:`key` hashes all of them, so any change composes
again; nothing is compared within a tolerance. An entry is a directory under :func:`default_dir`
named by its key: the pages as PNG and ``composed.json`` (each entity's tile, emission and what its
composition cost, the pages' sizes). The most recently used :data:`KEEP` entries are kept.

An entry that cannot be read is composed again and replaced, with a warning: the cache only ever
saves time, it never decides what is drawn.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import logging
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

#: The entries kept: those most recently used.
KEEP = 8
META = "composed.json"
#: Pages read or written at once.
THREADS = 8


def default_dir() -> Path:
    """``$XDG_CACHE_HOME/roqsim/composed`` (``~/.cache`` when it is not set)."""
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return cache / "roqsim" / "composed"


class _Hash:
    def __init__(self) -> None:
        self._h = hashlib.blake2b(digest_size=20)

    def text(self, value) -> None:
        data = json.dumps(value, sort_keys=True, default=str).encode()
        self._h.update(len(data).to_bytes(8, "little"))
        self._h.update(data)

    def bytes(self, data: bytes) -> None:
        self._h.update(len(data).to_bytes(8, "little"))
        self._h.update(data)

    def array(self, a) -> None:
        a = np.ascontiguousarray(a)
        self.text([str(a.dtype), list(a.shape)])
        self._h.update(memoryview(a).cast("B"))

    def hexdigest(self) -> str:
        return self._h.hexdigest()


@functools.cache
def code_digest() -> str:
    """A hash of the bake package's source, the code a composition runs: an entry composed by
    other code is never a hit, whatever its inputs."""
    h = hashlib.blake2b(digest_size=20)
    for path in sorted(Path(__file__).parent.glob("*.py")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def key(root: Path, constants: dict, jobs, materials, textures) -> str:
    """The key of a composition: a hash of the code that composes it (:func:`code_digest`), every
    file of the bake at *root*, the *constants* that shape it, and per job (an entity drawn) its
    layout and the triangles it reads, with every material and the textures they name."""
    h = _Hash()
    h.text({"code": code_digest(), "constants": constants})
    for path in sorted(p for p in Path(root).rglob("*") if p.is_file()):
        h.text(path.relative_to(root).as_posix())
        h.bytes(path.read_bytes())
    used = set()
    for ename, cur, sub, ci, _keep, _present in jobs:
        h.text(ename)
        for a in (sub.uv, sub.geom, sub.flip, cur.pos[ci], cur.nrm[ci], cur.uv1[ci], cur.mat[ci]):
            h.array(a)
        used.update(int(m) for m in np.unique(cur.mat[ci]))
    for m in sorted(used):
        mat = materials[m]
        h.text([m, list(map(float, mat["rgba"])), int(mat["texture"])])
        if mat["texture"] >= 0:
            h.array(textures[mat["texture"]])
    return h.hexdigest()


def texture_digests(textures):
    """A function giving texture *i*'s digest, each texture hashed once however many entities read it."""

    @functools.cache
    def digest(i: int) -> str:
        h = _Hash()
        h.array(textures[i])
        return h.hexdigest()

    return digest


#: The steps of 1 a digest takes a normal's components in: as fine as single precision, in which a
#: composition reads them, tells values near 1 apart.
NORMAL_STEPS = 1 << 24
#: Where in a step the next begins. The components a mesh or a turn by a round angle gives (0, 0.5,
#: halfway between two of single precision) lie on the steps or halfway, far from it.
NORMAL_OFFSET = 0.3183


def _normals(nrm) -> np.ndarray:
    """Normals in the steps a digest takes them in (:data:`NORMAL_STEPS`). Their last bits in double
    precision, which depend on the CPU that turned the geom, move none across a step but by chance."""
    steps = np.asarray(nrm, np.float64) * NORMAL_STEPS + NORMAL_OFFSET
    return np.floor(steps).astype(np.int64)


def entity_digest(job, root: Path, meta: dict, materials, texture_digest, upscale: int) -> str:
    """A digest of everything the composition of one entity reads: its light map's files and scale,
    the bake's exposure, its layout cut to the triangles in the world, the world's normals, albedo UVs
    and materials for them, each of those materials' colour and texture (*texture_digest*,
    :func:`texture_digests`), and *upscale*, how much finer than its light map it is composed
    (:func:`roqsim.bake.compose.detail_upscale`). *job* is one of :func:`roqsim.bake.compose.match`'s.
    Two compositions of the same digest make the same texture, up to the float noise in the normals.

    The triangles' positions shape a composition through *upscale* alone, and its normals in single
    precision, so they are taken as that (:func:`_normals`): their last bits in double precision are
    another CPU's to decide, and a bake made on one machine is read on another.

    A material is taken by what it is, numbered in the order the entity's triangles first use it,
    not by its index in the world: a world drawn without some of its geoms (a removed ceiling) numbers
    its materials otherwise, and composes the same textures."""
    ename, cur, sub, ci, _keep, _present = job
    entry = meta["entities"][ename]
    h = _Hash()
    h.text(
        [ename, float(meta["exposure"]), entry.get("light_scale"), entry.get("size"), int(upscale)]
    )
    for kind in ("light", "chroma"):
        h.bytes((Path(root) / f"{ename}.{kind}.png").read_bytes())
    mat = np.asarray(cur.mat[ci])
    used, first, inverse = np.unique(mat, return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty(len(used), np.int64)
    rank[order] = np.arange(len(used))
    for a in (sub.uv, sub.geom, sub.flip, _normals(cur.nrm[ci]), cur.uv1[ci], rank[inverse]):
        h.array(a)
    for m in used[order]:
        material = materials[int(m)]
        tex = int(material["texture"])
        h.text([list(map(float, material["rgba"])), texture_digest(tex) if tex >= 0 else None])
    return h.hexdigest()


def load(directory: Path, entry_key: str):
    """The entry *entry_key* under *directory*, as ``(pages, meta)``: the pages ``(h, w, 3)`` uint8
    and ``composed.json``; ``None`` where there is none or it cannot be read (said with a warning)."""
    entry = Path(directory) / entry_key
    if not (entry / META).is_file():
        return None
    try:
        from PIL import Image

        meta = json.loads((entry / META).read_text())

        def read(i):
            with Image.open(entry / f"page{i}.png") as img:
                page = np.asarray(img if img.mode == "RGB" else img.convert("RGB"), np.uint8)
            w, h = meta["pages"][i]
            if page.shape != (h, w, 3):
                raise ValueError(f"page {i} is {page.shape[1]}x{page.shape[0]}, not {w}x{h}")
            return page

        # Side by side: decoding a PNG releases the interpreter's lock.
        with ThreadPoolExecutor(max_workers=THREADS) as pool:
            pages = list(pool.map(read, range(len(meta["pages"]))))
    except Exception as err:  # noqa: BLE001 - any unreadable entry is composed again
        log.warning("composed bake cache %s cannot be read (%s): composing again", entry, err)
        shutil.rmtree(entry, ignore_errors=True)
        return None
    # Most recently used; another process may have pruned it since, which costs nothing here.
    with contextlib.suppress(FileNotFoundError):
        os.utime(entry)
    return pages, meta


def save(directory: Path, entry_key: str, pages, meta: dict) -> None:
    """Keep *pages* and *meta* as the entry *entry_key*, whole or not at all, and drop the entries
    beyond :data:`KEEP`. A cache that cannot be written is said with a warning and changes nothing
    else."""
    from PIL import Image

    directory = Path(directory)
    entry = directory / entry_key
    tmp = directory / f".{entry_key}.{os.getpid()}.tmp"
    try:
        tmp.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=THREADS) as pool:
            list(
                pool.map(
                    lambda i: Image.fromarray(pages[i]).save(
                        tmp / f"page{i}.png", compress_level=1
                    ),
                    range(len(pages)),
                )
            )
        (tmp / META).write_text(json.dumps(meta))
        if entry.exists():
            shutil.rmtree(entry, ignore_errors=True)
        tmp.replace(entry)
    except OSError as err:
        log.warning("composed bake cache %s cannot be written (%s)", entry, err)
        shutil.rmtree(tmp, ignore_errors=True)
        return
    try:
        prune(directory)
    except OSError as err:
        log.warning("composed bake cache %s cannot be pruned (%s)", directory, err)


def prune(directory: Path, keep: int = KEEP) -> None:
    """Remove all but the *keep* most recently used entries under *directory*, and leftovers of a
    save that did not finish (older than an hour). Another process may be saving, loading or pruning
    the same directory: an entry gone meanwhile is simply not counted."""
    entries = []
    for p in Path(directory).iterdir():
        try:
            if p.is_dir():
                entries.append((p, p.stat().st_mtime))
        except FileNotFoundError:
            continue
    stale = time.time() - 3600
    for p, mtime in entries:
        if p.name.startswith(".") and mtime < stale:
            shutil.rmtree(p, ignore_errors=True)
    kept = sorted(
        ((p, mtime) for p, mtime in entries if not p.name.startswith(".")),
        key=lambda item: item[1],
        reverse=True,
    )
    for p, _ in kept[keep:]:
        shutil.rmtree(p, ignore_errors=True)
