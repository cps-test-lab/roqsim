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

"""An in-process renderer drawn in a process of its own: ``sim.render.process``.

Every instance of a renderer (``sim.render.workers``) gets a process with its own GL context, so the
physics thread steps on while frames are drawn, and the instances draw side by side. In threads of
one process they do not: a GPU driver serialises the GL contexts of one process, so a second
context in a thread draws slower than one alone, and more of them slower still, where contexts in
separate processes draw in parallel.

:class:`ProcessRenderer` stands in the render service's worker for the renderer it runs, and
forwards the contract to a child process, a fresh interpreter running this module
(:func:`main`), which imports nothing of the script that started roqsim:

* the model goes once, as an ``.mjb`` file the service writes (:class:`ModelFile`), which every
  child loads;
* each batch, the snapshot's ``MjData`` arrays of fixed size (:func:`state_layout`) and the model
  values presence changes at run time go through one block of shared memory, and the requests
  through a pipe; the child draws them with the renderer;
* the images come back through a second block, laid out for the batch's requests
  (:func:`frame_layout`), and only what describes them through the pipe: pickled, a frame's images
  would be copied through the socket in pieces.

What a child draws is the frame the renderer draws in roqsim's process from the same state: the
model is the same model, and the state is every array of ``MjData`` a drawing reads. The exception is
a tendon coloured by its limit's force, which is one of the constraint solver's arrays: a world with
one (:func:`limit_coloured_tendon`) is drawn in roqsim's process. A request with MuJoCo decorations (``CameraRequest.decorate``, a callable) cannot cross a process: a renderer run
so declares none.

:func:`auto_workers` is what ``sim.render.workers: auto`` resolves to.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import importlib.util
import logging
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import weakref
from collections.abc import Mapping, Sequence
from multiprocessing import resource_tracker, shared_memory
from multiprocessing.connection import Connection
from pathlib import Path

import mujoco
import numpy as np

from . import gl
from .render_api import (
    IMAGE_FORMATS,
    IMAGES,
    CameraRequest,
    Frame,
    Renderer,
    RendererCapabilities,
    RenderError,
    SceneDescription,
    StateSnapshot,
)

log = logging.getLogger(__name__)

#: How long a child may take to load the model and open its renderer, and to answer a batch.
OPEN_TIMEOUT_S = 300.0
#: The share of the free host memory and of the free GPU memory ``workers: auto`` lets its
#: instances take, each holding the model once.
MEMORY_SHARE = 0.5
#: Cores ``workers: auto`` leaves to the physics thread and the rest of the process.
CORES_KEPT = 2
#: The geoms a world draws from which ``process: auto`` spreads its instances over processes on a
#: GPU. Below it a batch is too little work for parallel drawing to repay what a process adds to
#: each one (copying the state in and the images out, a round trip), and one instance in roqsim's
#: process draws faster; a software rasteriser repays it at any size.
PROCESS_MIN_GEOMS = 500

# ``MjData`` arrays whose length is the constraint solver's, not the model's: a drawing reads them only
# for the colour of a limited spatial tendon (:func:`limit_coloured_tendon`).
_VARIABLE_PREFIXES = ("efc_",)
_ALIGN = 64


@dataclasses.dataclass(frozen=True)
class Field:
    """One array of the shared state block: its name, shape, dtype and byte offset."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    offset: int

    @property
    def nbytes(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64)) * np.dtype(self.dtype).itemsize


def limit_coloured_tendon(model: mujoco.MjModel) -> str | None:
    """The first tendon whose drawing reads the constraint solver's forces, or ``None``.

    MuJoCo draws a spatial tendon at its limit in a colour that follows the limit's force, which is
    not in the state a child is given. A fixed tendon (one that wraps joints) is not drawn.
    """
    for i in range(model.ntendon):
        wraps = model.wrap_type[model.tendon_adr[i]]
        if model.tendon_limited[i] and wraps != mujoco.mjtWrap.mjWRAP_JOINT:
            return model.tendon(i).name or f"#{i}"
    return None


def state_layout(model: mujoco.MjModel, model_fields: Sequence[str]) -> tuple[list[Field], int]:
    """The shared block's layout: every ``MjData`` array of fixed size, then *model_fields*.

    An array of fixed size is one whose shape the model decides; the constraint arrays, sized by
    each step's contacts, are left out. Returns the fields and the block's size in bytes.
    """
    data = mujoco.MjData(model)
    fields: list[Field] = []
    offset = 0

    def add(name: str, values: np.ndarray) -> None:
        nonlocal offset
        fields.append(Field(name, tuple(values.shape), values.dtype.str, offset))
        offset += -(-values.nbytes // _ALIGN) * _ALIGN

    for name in sorted(dir(data)):
        if name.startswith("_") or name.startswith(_VARIABLE_PREFIXES):
            continue
        try:
            values = getattr(data, name)
        except Exception:  # noqa: BLE001,S112 -- a property MjData refuses here is no array
            continue
        if isinstance(values, np.ndarray) and values.size:
            add(name, values)
    for name in model_fields:
        add(f"model/{name}", np.asarray(getattr(model, name)))
    return fields, max(offset, _ALIGN)


def frame_layout(requests: Sequence[CameraRequest]) -> tuple[dict[tuple[str, str], Field], int]:
    """Where each image a batch asks for goes in the frame block: ``{(view id, kind): Field}`` and
    the block's size, each image of its camera's size and its kind's format (:data:`IMAGE_FORMATS`)."""
    slots: dict[tuple[str, str], Field] = {}
    offset = 0
    for request in requests:
        for kind in IMAGES:
            if kind not in request.images:
                continue
            channels, dtype = IMAGE_FORMATS[kind]
            shape = (int(request.camera.height), int(request.camera.width), *channels)
            slot = Field(f"{request.id}/{kind}", shape, dtype.str, offset)
            slots[(request.id, kind)] = slot
            offset += -(-slot.nbytes // _ALIGN) * _ALIGN
    return slots, offset


def image_bytes(width: int, height: int, kinds) -> int:
    """The frame block's bytes for one camera of *width* x *height* drawing the images *kinds*."""
    return sum(
        int(width)
        * int(height)
        * int(np.prod(IMAGE_FORMATS[k][0], dtype=np.int64))
        * IMAGE_FORMATS[k][1].itemsize
        for k in kinds
        if k in IMAGE_FORMATS
    )


def _shared_block(name: str, size: int) -> shared_memory.SharedMemory:
    """A new block of *size* bytes with its pages reserved, or a :class:`RenderError` saying how to
    give a container more."""
    shm = None
    try:
        shm = shared_memory.SharedMemory(create=True, size=size)
        # A tmpfs grants a block of any size and fails only the first write to a page it cannot
        # back, with SIGBUS: the pages are reserved here, where a failure is an error.
        os.posix_fallocate(shm._fd, 0, size)  # noqa: SLF001
    except OSError as err:
        if shm is not None:
            shm.close()
            shm.unlink()
        raise RenderError(
            f"renderer {name!r}: no {size:,} bytes of shared memory for its process ({err}); give "
            "the container a larger /dev/shm (docker --shm-size, a memory-backed volume at "
            "/dev/shm) or set sim.render.process: false"
        ) from err
    return shm


def _attach(name: str) -> shared_memory.SharedMemory:
    """The child's handle on a block the parent owns, which its resource tracker must not unlink
    at exit."""
    shm = shared_memory.SharedMemory(name=name)
    resource_tracker.unregister(shm._name, "shared_memory")  # noqa: SLF001
    return shm


def _close(shm: shared_memory.SharedMemory | None, *, unlink: bool) -> None:
    if shm is None:
        return
    shm.close()
    if unlink:
        with contextlib.suppress(FileNotFoundError):
            shm.unlink()


def _views(fields: Sequence[Field], buf) -> dict[str, np.ndarray]:
    return {
        f.name: np.ndarray(f.shape, dtype=np.dtype(f.dtype), buffer=buf, offset=f.offset)
        for f in fields
    }


class ModelFile:
    """The compiled model, written once as ``.mjb`` where every child process loads it from.

    In the temporary directory (``TMPDIR``), not ``/dev/shm``: a container's ``/dev/shm`` is small
    by default, and a baked model's textures do not fit it; each child reads the file once, at
    open. Removed by :meth:`remove`, which the service calls when it closes, and else when the
    object is collected or the interpreter exits, so an engine never shut down leaves no file.
    """

    def __init__(self, model: mujoco.MjModel) -> None:
        self._model = model
        self._lock = threading.Lock()
        self._dir: str | None = None
        self._cleanup: weakref.finalize | None = None
        self.path: str | None = None

    def get(self) -> str:
        with self._lock:
            if self.path is None:
                directory = tempfile.mkdtemp(prefix="roqsim-model-")
                self._cleanup = weakref.finalize(self, shutil.rmtree, directory, True)
                self._dir = directory
                path = os.path.join(directory, "model.mjb")
                mujoco.mj_saveModel(self._model, path, None)
                # MuJoCo does not say when a write falls short (a full disk): a child would only
                # fail to load what it finds.
                size, written = mujoco.mj_sizeModel(self._model), os.path.getsize(path)
                if written != size:
                    self._remove()
                    raise RenderError(
                        f"the model for the render processes: {written} of {size} bytes written "
                        f"to {directory} (is its disk full?); set TMPDIR to a directory with room, "
                        "or sim.render.process: false"
                    )
                self.path = path
            return self.path

    def remove(self) -> None:
        with self._lock:
            self._remove()

    def _remove(self) -> None:
        if self._cleanup is not None:
            self._cleanup()
        self._cleanup = None
        self._dir = self.path = None


#: What the child runs: this module's :func:`main`, in a fresh interpreter that imports nothing of
#: the script that started roqsim.
_CHILD = "from roqsim.render_process import main; main()"


def class_address(cls: type) -> tuple[str, str, str | None] | None:
    """Where a fresh interpreter finds *cls*: its module's name, its qualified name and the module's
    file, which a module loaded from a path (a ``file.py:Class`` renderer) needs. ``None`` for a
    class no other interpreter can import: one of ``__main__``, or one defined in a function."""
    if cls.__module__ == "__main__" or "<locals>" in cls.__qualname__:
        return None
    return (
        cls.__module__,
        cls.__qualname__,
        getattr(sys.modules.get(cls.__module__), "__file__", None),
    )


def load_class(address: tuple[str, str, str | None], path: Sequence[str]) -> type:
    """The class at *address* (:func:`class_address`), imported with the parent's module search
    *path*, or loaded from its module's file where its module's name imports nothing."""
    module_name, qualname, file = address
    sys.path[:0] = [entry for entry in path if entry not in sys.path]
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as err:
        if file is None or err.name != module_name:
            raise
        spec = importlib.util.spec_from_file_location(module_name, file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    obj = module
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def process_capabilities(caps: RendererCapabilities) -> RendererCapabilities:
    """What a renderer can give when it draws in a process of its own: all it can in roqsim's,
    except decorations, which are callables of the caller's process."""
    return dataclasses.replace(caps, decorations=False, in_process=False)


class ProcessRenderer(Renderer):
    """The client of one instance of renderer *name* drawing in a child process.

    Constructed by the render service in ``process`` mode in place of the renderer, with the
    renderer's class and validated settings; opened and called on the service's worker thread,
    which waits on the child's answer with the GIL released.
    """

    def __init__(
        self,
        name: str,
        cls: type[Renderer],
        settings: Mapping | None,
        model_file: ModelFile,
        model_fields: Sequence[str],
        timeout_s: float,
        raster_threads: int | None = None,
    ) -> None:
        super().__init__(None)
        self.name = name
        self.cls = cls
        self.settings = dict(settings or {})
        self.capabilities = process_capabilities(cls.capabilities_for(self.settings))
        self._model_file = model_file
        self._model_fields = tuple(model_fields)
        self._timeout_s = float(timeout_s)
        #: ``LP_NUM_THREADS`` of the child, where roqsim chose it: a software rasteriser's share of
        #: the CPUs, so that the instances together start no more threads than there are CPUs.
        self._raster_threads = raster_threads
        self._process: subprocess.Popen | None = None
        self._conn = None
        self._shm: shared_memory.SharedMemory | None = None
        self._views: dict[str, np.ndarray] = {}
        self._fields: list[Field] = []
        #: The block the child writes the images into, grown to the largest batch yet.
        self._frames: shared_memory.SharedMemory | None = None

    def open(self, scene: SceneDescription) -> None:
        address = class_address(self.cls)
        if address is None:
            raise RenderError(
                f"renderer {self.name!r}: its class {self.cls.__qualname__} is defined in the "
                "script or a function, where a process of its own cannot import it; move it to a "
                "module or set sim.render.process: false"
            )
        path = self._model_file.get()
        self._fields, size = state_layout(scene.model, self._model_fields)
        self._shm = _shared_block(self.name, size)
        self._views = _views(self._fields, self._shm.buf)
        meta = {
            "moving": scene.moving,
            "cameras": scene.cameras,
            "settings": scene.settings,
            "base_dir": scene.base_dir,
            "body_names": scene.body_names,
        }
        env = dict(os.environ)
        # The child imports roqsim before anything else: from where this process does.
        env["PYTHONPATH"] = os.pathsep.join(entry for entry in sys.path if entry)
        if self._raster_threads is not None:
            env["LP_NUM_THREADS"] = str(self._raster_threads)
        ours, theirs = socket.socketpair()
        with theirs:
            self._process = subprocess.Popen(  # noqa: S603 -- this interpreter, this module
                # -P: the working directory is not searched first, so its files shadow nothing.
                [sys.executable, "-P", "-c", _CHILD, str(theirs.fileno())],
                pass_fds=(theirs.fileno(),),
                env=env,
                # Out of roqsim's process group: a Ctrl-C or SIGTERM to the group asks roqsim to
                # stop cleanly, and roqsim closes its children; they end at its socket's EOF.
                start_new_session=True,
            )
        self._conn = Connection(ours.detach())
        self._conn.send(
            (
                __file__,
                gl.chosen_backend(),
                address,
                sys.path,
                self.settings,
                meta,
                path,
                self._shm.name,
                self._fields,
            )
        )
        from .rendering import note_gl  # noqa: PLC0415 -- rendering imports this module

        for row in self._answer("opened", max(OPEN_TIMEOUT_S, self._timeout_s)):
            note_gl(row)

    def render(self, snapshot: StateSnapshot, requests: Sequence[CameraRequest]) -> list[Frame]:
        if self._conn is None:
            raise RenderError(f"renderer {self.name!r}: its process was used before open()")
        for request in requests:
            if request.decorate is not None:
                raise RenderError(
                    f"view {request.id!r}: decorations are drawn in roqsim's process only, and "
                    f"renderer {self.name!r} draws in a process of its own (sim.render.process)"
                )
        data = snapshot.data
        for f in self._fields:
            if f.name.startswith("model/"):
                np.copyto(self._views[f.name], snapshot.model_values[f.name[len("model/") :]])
            else:
                np.copyto(self._views[f.name], getattr(data, f.name))
        slots, size = frame_layout(requests)
        grown = None
        if size and (self._frames is None or self._frames.size < size):
            _close(self._frames, unlink=True)
            self._frames = None
            self._frames = _shared_block(self.name, size)
            grown = self._frames.name
        try:
            self._conn.send(
                (
                    "render",
                    float(data.time),
                    snapshot.sim_time,
                    snapshot.step,
                    requests,
                    slots,
                    grown,
                )
            )
        except OSError as err:
            raise RenderError(
                f"renderer {self.name!r}: its process ended (exit code {self._process.poll()}) "
                "before this batch"
            ) from err
        frames, placed = self._answer("frames", self._timeout_s)
        for i, kind in placed:
            slot = slots[(frames[i].id, kind)]
            # A copy: the next batch writes the block again while this frame is still read.
            image = np.ndarray(
                slot.shape, dtype=np.dtype(slot.dtype), buffer=self._frames.buf, offset=slot.offset
            ).copy()
            frames[i] = dataclasses.replace(frames[i], **{kind: image})
        return frames

    def _answer(self, expected: str, timeout: float):
        deadline = time.monotonic() + timeout
        while not self._conn.poll(0.5):
            if self._process.poll() is not None:
                raise RenderError(
                    f"renderer {self.name!r}: its process ended (exit code "
                    f"{self._process.returncode}) without answering"
                )
            if time.monotonic() > deadline:
                raise RenderError(
                    f"renderer {self.name!r}: its process did not answer within {timeout:g} s"
                )
        try:
            kind, value = self._conn.recv()
        except (EOFError, OSError) as err:
            raise RenderError(f"renderer {self.name!r}: its process closed the pipe") from err
        if kind == "gl refused":
            from .rendering import GLBackendError  # noqa: PLC0415 -- rendering imports this module

            raise GLBackendError(value)
        if kind == "error":
            raise RenderError(f"renderer {self.name!r} failed in its process:\n{value}")
        if kind != expected:
            raise RenderError(f"renderer {self.name!r}: its process answered {kind!r}")
        return value

    def close(self) -> None:
        conn, self._conn = self._conn, None
        process, self._process = self._process, None
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.send(("close",))
                if conn.poll(10.0):
                    conn.recv()
            conn.close()
        if process is not None:
            try:
                process.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5.0)
        shm, self._shm = self._shm, None
        frames, self._frames = self._frames, None
        self._views = {}
        _close(shm, unlink=True)
        _close(frames, unlink=True)


def place_images(frames: list[Frame], slots: Mapping[tuple[str, str], Field], buf) -> list:
    """Write each image of *frames* that fits its slot (:func:`frame_layout`) into *buf* and take
    it out of its frame, in place; returns ``[(frame index, kind)]`` of those written.

    An image of another size or format, or a second one for the same slot, stays in its frame and
    goes through the pipe as it is, for the service to name what is wrong with it.
    """
    placed = []
    used = set()
    for i, frame in enumerate(frames):
        for kind in IMAGES:
            image = getattr(frame, kind, None)
            key = (getattr(frame, "id", None), kind)
            slot = slots.get(key)
            if (
                slot is None
                or key in used
                or not isinstance(image, np.ndarray)
                or image.shape != slot.shape
                or image.dtype != np.dtype(slot.dtype)
            ):
                continue
            target = np.ndarray(slot.shape, dtype=image.dtype, buffer=buf, offset=slot.offset)
            np.copyto(target, image)
            frames[i] = frame = dataclasses.replace(frame, **{kind: None})
            placed.append((i, kind))
            used.add(key)
    return placed


def serve(conn, cls, settings, meta, model_path, shm_name, fields) -> None:
    """The child: load the model, open the renderer, then draw each batch the pipe brings."""
    from .rendering import GLBackendError, bound_gl_record  # noqa: PLC0415 -- imports this module

    renderer = None
    shm = None
    frames_shm = None
    try:
        model = mujoco.MjModel.from_binary_path(model_path)
        data = mujoco.MjData(model)
        shm = _attach(shm_name)
        views = _views(fields, shm.buf)
        renderer = cls(settings)
        renderer.open(SceneDescription(model=model, private_model=True, **meta))
        conn.send(("opened", bound_gl_record()))
        while True:
            message = conn.recv()
            if message[0] == "close":
                break
            _, data_time, sim_time, step, requests, slots, grown = message
            if grown is not None:
                _close(frames_shm, unlink=False)
                frames_shm = None
                frames_shm = _attach(grown)
            values = {}
            for f in fields:
                if f.name.startswith("model/"):
                    values[f.name[len("model/") :]] = views[f.name]
                else:
                    np.copyto(getattr(data, f.name), views[f.name])
            data.time = data_time
            snapshot = StateSnapshot(
                sim_time=sim_time,
                step=step,
                xpos=data.xpos,
                xquat=data.xquat,
                model_values=values,
                data=data,
            )
            frames = list(renderer.render(snapshot, requests))
            placed = place_images(frames, slots, frames_shm.buf if frames_shm else None)
            conn.send(("frames", (frames, placed)))
    except (EOFError, KeyboardInterrupt):
        pass
    except GLBackendError as err:  # the parent raises it as its own: its type is an exit status
        with contextlib.suppress(Exception):
            conn.send(("gl refused", str(err)))
    except BaseException:  # noqa: BLE001 -- the parent raises it, naming the renderer
        with contextlib.suppress(Exception):
            conn.send(("error", traceback.format_exc()))
    finally:
        if renderer is not None:
            with contextlib.suppress(Exception):
                renderer.close()
        _close(shm, unlink=False)
        _close(frames_shm, unlink=False)
        with contextlib.suppress(Exception):
            conn.send(("closed", None))
        conn.close()


# -- sim.render.workers: auto --------------------------------------------------------------------


#: What a child holds besides the model: the interpreter, MuJoCo, NumPy and the GL driver.
CHILD_BASE_BYTES = 640 << 20


def model_bytes(model: mujoco.MjModel) -> int:
    """What one instance holds of the model: its textures and meshes, which a renderer uploads."""
    return int(model.tex_data.nbytes + model.mesh_vert.nbytes * 3 + model.mesh_face.nbytes)


def child_bytes(model: mujoco.MjModel, *, software: bool) -> int:
    """The host memory one child takes: the model it loads, once more where a software rasteriser
    keeps the uploaded textures in host memory too, and :data:`CHILD_BASE_BYTES`."""
    return model_bytes(model) * (2 if software else 1) + CHILD_BASE_BYTES


#: Where a cgroup states this process's memory limit and use: v2, then v1.
_CGROUP_MEMORY = (
    ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
    ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
)


def _cgroup_memory_free() -> int | None:
    """What this process's cgroup still lets it take, or ``None`` without a limit.

    Its use is what cannot be reclaimed (``anon`` and ``shmem`` of ``memory.stat``), not
    ``memory.current``, which counts the page cache of every file just read and so moves with it.
    """
    for limit_path, used_path in _CGROUP_MEMORY:
        with contextlib.suppress(OSError, ValueError):
            limit = Path(limit_path).read_text().strip()
            if limit == "max" or int(limit) >= 1 << 60:  # v1 states no limit as a huge number
                return None
            used = _cgroup_unreclaimable(Path(limit_path).with_name("memory.stat"))
            if used is None:
                used = int(Path(used_path).read_text().strip())
            return max(0, int(limit) - used)
    return None


def _cgroup_unreclaimable(stat: Path) -> int | None:
    """``anon`` + ``shmem`` of a v2 ``memory.stat`` (``total_rss`` + ``total_shmem`` in v1)."""
    with contextlib.suppress(OSError, ValueError):
        values = dict(line.split() for line in stat.read_text().splitlines() if line.strip())
        for keys in (("anon", "shmem"), ("total_rss", "total_shmem")):
            if all(k in values for k in keys):
                return sum(int(values[k]) for k in keys)
    return None


def _available_memory() -> int | None:
    """The memory this process can still take: the host's available memory, or less where its
    cgroup's limit leaves less (a container's)."""
    host = None
    with contextlib.suppress(OSError, ValueError):
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                host = int(line.split()[1]) * 1024
    group = _cgroup_memory_free()
    known = [v for v in (host, group) if v is not None]
    return min(known) if known else None


def _free_shm() -> int | None:
    """The free space of ``/dev/shm``, where :class:`ProcessRenderer` puts each instance's state."""
    with contextlib.suppress(OSError):
        st = os.statvfs("/dev/shm")  # noqa: S108
        return st.f_bavail * st.f_frsize
    return None


def _free_gpu_memory() -> int | None:
    """The free memory of the GPU with the least free, from ``nvidia-smi``; ``None`` where there is
    none to ask."""

    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    with contextlib.suppress(OSError, subprocess.SubprocessError, ValueError):
        out = subprocess.run(  # noqa: S603
            [exe, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
        free = [int(v) * 1024 * 1024 for v in out.split() if v.strip()]
        return min(free) if free else None
    return None


def auto_workers(
    groups: int,
    per_instance: int,
    *,
    cores: int | None = None,
    memory: int | None = None,
    gpu_memory: int | None = None,
    state_bytes: int = 0,
    frame_bytes: int = 0,
    shm: int | None = None,
) -> tuple[int, str]:
    """How many instances ``sim.render.workers: auto`` draws with, and why.

    One per camera group (one camera's views go together), but no more than the cores left after
    the physics thread's (:data:`CORES_KEPT`) of those this process may use (its affinity and its
    cgroup's quota, :func:`roqsim.gl.cpu_budget`), nor than :data:`MEMORY_SHARE` of the free host memory
    (within its cgroup's limit) and of the free GPU memory holds, an instance taking *per_instance*
    bytes of each (:func:`child_bytes`).
    Where each instance draws in a process, its state block of *state_bytes* must fit
    :data:`MEMORY_SHARE` of the free ``/dev/shm`` too, which a container keeps small, beside the
    frame blocks, which together hold *frame_bytes*, the images of every camera once.
    A figure that cannot be read bounds nothing, and the reason says so.
    """
    if groups <= 1:
        return 1, f"{groups} camera group"
    bounds = {"camera groups": groups}
    unknown = []
    cores = gl.cpu_budget() if cores is None else cores
    if cores:
        bounds["cores"] = max(1, cores - CORES_KEPT)
    else:
        unknown.append("cores")
    per_instance = max(int(per_instance), 1)
    for label, free in (
        ("host memory", _available_memory() if memory is None else memory),
        ("GPU memory", _free_gpu_memory() if gpu_memory is None else gpu_memory),
    ):
        if free is None:
            unknown.append(label)
        else:
            bounds[label] = max(1, int(free * MEMORY_SHARE // per_instance))
    if state_bytes > 0:
        free = _free_shm() if shm is None else shm
        if free is None:
            unknown.append("/dev/shm")
        else:
            room = free * MEMORY_SHARE - frame_bytes
            bounds["/dev/shm"] = max(1, int(room // state_bytes))
    n = min(bounds.values())
    reason = "the least of " + ", ".join(f"{k} {v}" for k, v in bounds.items())
    if unknown:
        reason += f" ({', '.join(unknown)} not known, so not bounding)"
    return n, reason


def main(argv: Sequence[str] | None = None) -> None:
    """The child's entry: the parent's end of the socket is the one argument, and its first message
    says what to draw."""
    argv = sys.argv if argv is None else argv
    conn = Connection(int(argv[1]))
    try:
        parent_file, backend, address, path, *args = conn.recv()
    except EOFError:
        return
    try:
        if Path(parent_file).resolve() != Path(__file__).resolve():
            raise RuntimeError(
                f"the render process runs roqsim from {Path(__file__).parent}, roqsim's process "
                f"from {Path(parent_file).parent}: one roqsim must be importable to both"
            )
        gl.adopt_choice(backend)
        cls = load_class(address, path)
    except Exception:  # noqa: BLE001 -- reported to the parent, which raises it
        conn.send(("error", traceback.format_exc()))
        return
    serve(conn, cls, *args)
