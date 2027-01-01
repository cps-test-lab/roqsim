# Copyright (C) 2026 Frederik Pasch
# SPDX-License-Identifier: Apache-2.0
"""Renderer instances in processes of their own (``sim.render.process``), and ``workers: auto``.

A frame drawn in a child process is the frame MuJoCo's renderer draws in roqsim's process from the
same state, pixel for pixel; a tick in ``sync`` mode waits for every instance; a child that dies
fails the next tick naming its renderer; and ``auto`` says how many instances it chose and why.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import signal
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from roqsim import render_process, rendering
from roqsim.config import load_config_from_dict
from roqsim.engine import Engine
from roqsim.plugin import Plugin
from roqsim.render_api import RenderError
from roqsim.render_process import ProcessRenderer, auto_workers, state_layout
from roqsim.rendering import RUNTIME_MODEL_FIELDS

GL = pytest.mark.skipif(
    os.environ.get("MUJOCO_GL", "egl") not in ("egl", "osmesa"), reason="needs an offscreen GL"
)


class Scene(Plugin):
    """A lit floor, four boxes, one of them moving, and four cameras looking at them."""

    def build(self, spec, ctx):
        spec.visual.quality.offsamples = 0  # MSAA is not bit-reproducible on every GPU
        spec.worldbody.add_light(pos=[0, 0, 3], castshadow=True)
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1])
        for i in range(3):
            spec.worldbody.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.1] * 3,
                pos=[0.5 * i, 0, 0.1],
                rgba=[0.2 * i, 0.5, 0.8, 1],
            )
        body = spec.worldbody.add_body(name="mover", pos=[0, 0.6, 0.3])
        body.add_freejoint()
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.1], rgba=[1, 0, 0, 1])
        for i in range(4):
            spec.worldbody.add_camera(
                name=f"c{i}",
                pos=[2.0 * np.cos(i), 2.0 * np.sin(i), 1.0],
                mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
                targetbody="mover",
            )

    def configure(self, ctx):
        self.views = [
            ctx.render.view(
                f"cam{i}",
                camera=f"c{i}",
                width=64,
                height=48,
                images=("rgb", "depth"),
                wants=lambda: ("rgb", "depth"),
            )
            for i in range(4)
        ]


def _engine(**render) -> Engine:
    cfg = load_config_from_dict(
        {"sim": {"render": render}, "components": [{f"{__name__}:Scene": {}}]}
    )
    engine = Engine(cfg)
    engine.ctx.seed = 1
    engine.setup()
    engine.reset()
    return engine


def _frames(engine: Engine, steps: int = 30) -> dict:
    """Each camera's colour and depth after *steps* steps, with every tick's frames waited for."""
    try:
        for _ in range(steps):
            engine.step()
        plugin = next(p for p in engine.plugins if isinstance(p, Scene))
        return {
            v.id: (v.frame.sim_time, v.frame.rgb.copy(), v.frame.depth.copy()) for v in plugin.views
        }
    finally:
        engine.shutdown()


@GL
def test_a_frame_drawn_in_a_process_is_the_frame_drawn_here():
    here = _frames(_engine(mode="sync", workers=1, process=False))
    there = _frames(_engine(mode="sync", workers=2, process=True))
    assert here.keys() == there.keys()
    for key in here:
        assert here[key][0] == there[key][0], key  # sync: the same tick's frame
        np.testing.assert_array_equal(here[key][1], there[key][1], err_msg=key)
        np.testing.assert_array_equal(here[key][2], there[key][2], err_msg=key)


@GL
def test_sync_waits_for_every_instance_and_deals_the_cameras_to_them():
    engine = _engine(mode="sync", workers=2, process=True)
    try:
        engine.step()
        service = engine.ctx.render
        assert service.process and service.workers == 2
        assert {v.shard for v in service.views} == {0, 1}
        renderers = [w.renderer for w in service._workers.values()]
        assert len(renderers) == 2 and all(isinstance(r, ProcessRenderer) for r in renderers)
        plugin = next(p for p in engine.plugins if isinstance(p, Scene))
        # Drawn before the tick returned: the frame is of this very step.
        assert all(
            v.frame is not None and v.frame.sim_time == engine.ctx.sim_time for v in plugin.views
        )
    finally:
        engine.shutdown()


@GL
def test_a_child_that_dies_fails_the_next_tick_naming_its_renderer():
    engine = _engine(mode="sync", workers=2, process=True)
    try:
        engine.step()
        renderer = next(iter(engine.ctx.render._workers.values())).renderer
        os.kill(renderer._process.pid, signal.SIGKILL)
        renderer._process.wait(10)
        with pytest.raises(RenderError, match="mujoco"):
            for _ in range(5):
                engine.step()
    finally:
        engine.shutdown()


def test_auto_is_one_instance_where_it_would_share_a_process(caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger="roqsim")
    monkeypatch.setattr(rendering, "PROCESS_MIN_GEOMS", 0)
    engine = _engine(mode="sync")
    try:
        engine.ctx.render._settle()
        service = engine.ctx.render
        # As many as this machine allows, up to the four cameras; in processes only if more than one.
        assert 1 <= service.workers <= 4 and service.process == (service.workers > 1)
    finally:
        engine.shutdown()
    assert "render service:" in caplog.text and "camera groups 4" in caplog.text


@pytest.mark.parametrize("software", [False, True])
def test_auto_keeps_a_world_of_few_geoms_in_one_process_on_a_gpu(caplog, monkeypatch, software):
    """Below PROCESS_MIN_GEOMS drawn geoms one instance here outdraws instances in processes on a
    GPU; a software rasteriser spreads any world."""
    caplog.set_level(logging.INFO, logger="roqsim")
    monkeypatch.setattr(rendering.gl, "software_rendering", lambda: software)
    monkeypatch.setattr(
        rendering, "auto_workers", lambda *a, **k: (4, "the least of camera groups 4")
    )
    engine = _engine(mode="sync")  # a floor, four boxes and a sphere: well below the threshold
    try:
        engine.ctx.render._settle()
        service = engine.ctx.render
        if software:
            assert (service.workers, service.process) == (4, True)
        else:
            assert (service.workers, service.process) == (1, False)
            assert "drawn geoms, fewer than the 500" in caplog.text
    finally:
        engine.shutdown()


def test_auto_takes_the_least_of_groups_cores_and_memory_and_says_so(monkeypatch):
    gb = 1 << 30
    assert auto_workers(6, gb, cores=20, memory=64 * gb, gpu_memory=6 * gb) == (
        3,
        "the least of camera groups 6, cores 18, host memory 32, GPU memory 3",
    )
    monkeypatch.setattr(render_process, "_available_memory", lambda: None)
    monkeypatch.setattr(render_process, "_free_gpu_memory", lambda: None)
    n, why = auto_workers(6, gb, cores=4)
    assert n == 2
    assert "not known, so not bounding" in why
    assert auto_workers(1, gb, cores=20, memory=64 * gb, gpu_memory=6 * gb)[0] == 1
    # Memory too small for even one more instance still draws with one.
    assert auto_workers(6, 64 * gb, cores=20, memory=gb, gpu_memory=gb)[0] == 1


def test_the_shared_state_holds_every_fixed_array_and_the_runtime_model_values():
    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><geom size='1'/></worldbody></mujoco>"
    )
    fields, size = state_layout(model, RUNTIME_MODEL_FIELDS)
    names = {f.name for f in fields}
    assert {"xpos", "xquat", "xmat", "geom_xpos", "geom_xmat"} <= names
    assert {f"model/{n}" for n in RUNTIME_MODEL_FIELDS if getattr(model, n).size} <= names
    assert not any(n.startswith("efc_") for n in names)
    assert all(f.offset % 64 == 0 for f in fields) and size >= max(
        f.offset + f.nbytes for f in fields
    )


def test_process_true_refuses_a_camera_with_decorations():
    engine = _engine(mode="sync", workers=2, process=True)
    try:
        view = engine.ctx.render.views[0]
        view.spec = dataclasses.replace(view.spec, decorated=True)
        with pytest.raises(RenderError, match="decorations"):
            engine.ctx.render._settle()
    finally:
        engine.shutdown()


@GL
def test_a_signal_to_roqsims_process_group_does_not_reach_its_render_processes():
    """A Ctrl-C or SIGTERM to the group is roqsim's to answer by stopping cleanly; a child it
    reached would end mid-tick and fail the run."""
    engine = _engine(mode="sync", workers=2, process=True)
    try:
        engine.step()
        children = [w.renderer._process for w in engine.ctx.render._workers.values()]
        assert len(children) == 2
        assert all(os.getpgid(c.pid) != os.getpgid(0) for c in children)
    finally:
        engine.shutdown()


def test_a_view_through_an_mjvcamera_object_keeps_the_world_in_one_process():
    """A free camera object lives in roqsim's process and cannot cross to a child: ``auto`` keeps
    the world here, and ``process: true`` refuses it by the view's name."""

    def free_camera(engine):
        view = engine.ctx.render.views[0]
        view.spec = dataclasses.replace(view.spec, mujoco_camera=mujoco.MjvCamera())
        return view.id

    engine = _engine(mode="sync")
    try:
        free_camera(engine)
        engine.ctx.render._settle()
        assert (engine.ctx.render.workers, engine.ctx.render.process) == (1, False)
    finally:
        engine.shutdown()
    engine = _engine(mode="sync", workers=2, process=True)
    try:
        name = free_camera(engine)
        with pytest.raises(RenderError, match=f"{name}.*MjvCamera"):
            engine.ctx.render._settle()
    finally:
        engine.shutdown()


@GL
def test_a_roqsim_in_the_working_directory_is_not_the_one_a_render_process_runs(
    tmp_path, monkeypatch
):
    decoy = tmp_path / "roqsim"
    decoy.mkdir()
    (decoy / "__init__.py").write_text("raise ImportError('the decoy in the working directory')\n")
    monkeypatch.chdir(tmp_path)
    engine = _engine(mode="sync", workers=2, process=True)
    try:
        engine.step()
        assert all(view.frame is not None for view in engine.plugins[0].views)
    finally:
        engine.shutdown()


@GL
def test_a_script_without_a_main_guard_draws_in_processes(tmp_path):
    """The child is a fresh interpreter: it never imports the script that started roqsim, so a
    script that builds its engine at import level is not started a second time."""
    script = tmp_path / "unguarded.py"
    script.write_text(
        "from roqsim.config import load_config_from_dict\n"
        "from roqsim.engine import Engine\n"
        "cfg = load_config_from_dict({'sim': {'render': {'workers': 2, 'process': True}},\n"
        f"    'components': [{{'{Path(__file__)}:Scene': {{}}}}]}})\n"
        "engine = Engine(cfg)\n"
        "engine.setup()\n"
        "engine.reset()\n"
        "for _ in range(3):\n"
        "    engine.step()\n"
        "assert engine.ctx.render.process\n"
        "engine.shutdown()\n"
        "print('drawn')\n"
    )
    out = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=300, check=False
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().endswith("drawn")


def test_a_containers_limits_bound_auto(monkeypatch, tmp_path):
    """In a container the cgroup's CPU quota, its memory limit and a small /dev/shm bound the
    instances, not the node's cores and memory."""
    gb = 1 << 30
    limit, used = tmp_path / "memory.max", tmp_path / "memory.current"
    limit.write_text(str(4 * gb))
    used.write_text(str(gb))
    monkeypatch.setattr(render_process, "_CGROUP_MEMORY", ((str(limit), str(used)),))
    assert render_process._available_memory() <= 3 * gb
    monkeypatch.setattr(render_process, "_available_memory", lambda: 3 * gb)
    monkeypatch.setattr(render_process, "_free_gpu_memory", lambda: None)
    monkeypatch.setattr(render_process.gl, "cpu_budget", lambda: 4)
    n, why = auto_workers(8, gb // 4)
    assert n == 2 and "cores 2" in why  # four CPUs of the quota, two kept
    n, why = auto_workers(8, gb // 4, cores=16, state_bytes=8 << 20, shm=64 << 20)
    assert n == 4 and "/dev/shm 4" in why  # half of a 64 MB /dev/shm, 8 MB a block


def test_no_shared_memory_is_refused_with_what_to_do(monkeypatch):
    """A tmpfs grants a block of any size; reserving its pages is where a full one fails."""

    def full(fd, offset, length):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(render_process.os, "posix_fallocate", full)
    engine = _engine(mode="sync", workers=2, process=True)
    try:
        with pytest.raises(RenderError, match="shm-size"):
            engine.step()
    finally:
        engine.shutdown()


@GL
def test_a_renderer_from_a_file_draws_in_its_own_process(tmp_path):
    (tmp_path / "my_renderer.py").write_text(
        "from roqsim.rendering import MujocoRenderer\n\n\nclass Mine(MujocoRenderer):\n    pass\n"
    )
    cfg = load_config_from_dict(
        {
            "sim": {
                "renderer": f"{tmp_path / 'my_renderer.py'}:Mine",
                "render": {"mode": "sync", "workers": 2, "process": True},
            },
            "components": [{f"{__name__}:Scene": {}}],
        }
    )
    engine = Engine(cfg)
    engine.ctx.seed = 1
    engine.setup()
    engine.reset()
    try:
        engine.step()
        assert engine.ctx.render.process
        assert all(view.frame is not None for view in engine.plugins[0].views)
    finally:
        engine.shutdown()


def test_a_renderer_no_other_interpreter_imports_stays_in_roqsims_process(monkeypatch):
    def local():
        class Mine:
            pass

        return Mine

    assert render_process.class_address(local()) is None
    monkeypatch.setattr(rendering, "class_address", lambda cls: None)
    engine = _engine(mode="sync")
    try:
        engine.ctx.render._settle()
        assert (engine.ctx.render.workers, engine.ctx.render.process) == (1, False)
    finally:
        engine.shutdown()
    engine = _engine(mode="sync", process=True)
    try:
        with pytest.raises(RenderError, match="cannot import"):
            engine.ctx.render._settle()
    finally:
        engine.shutdown()


def test_a_software_rasterisers_threads_are_shared_out(monkeypatch):
    """Where roqsim chose LP_NUM_THREADS, the instances together start no more threads than it."""
    monkeypatch.setattr(render_process.gl, "chosen_raster_threads", lambda: 8)
    engine = _engine(mode="sync", workers=4, process=True)
    try:
        engine.ctx.render._settle()
        renderer = engine.ctx.render._construct("mujoco")
        assert renderer._raster_threads == 2
    finally:
        engine.shutdown()
    monkeypatch.setattr(render_process.gl, "chosen_raster_threads", lambda: None)
    engine = _engine(mode="sync", workers=4, process=True)
    try:
        engine.ctx.render._settle()
        assert engine.ctx.render._construct("mujoco")._raster_threads is None  # the user's own
    finally:
        engine.shutdown()


def test_a_cgroup_counts_what_it_cannot_reclaim_not_its_page_cache(monkeypatch, tmp_path):
    gb = 1 << 30
    (tmp_path / "memory.max").write_text(str(8 * gb))
    (tmp_path / "memory.current").write_text(str(7 * gb))  # most of it page cache
    (tmp_path / "memory.stat").write_text(f"anon {2 * gb}\nfile {5 * gb}\nshmem {gb}\n")
    monkeypatch.setattr(
        render_process,
        "_CGROUP_MEMORY",
        ((str(tmp_path / "memory.max"), str(tmp_path / "memory.current")),),
    )
    assert render_process._cgroup_memory_free() == 5 * gb
    (tmp_path / "memory.max").write_text("max")
    assert render_process._cgroup_memory_free() is None


def test_a_child_on_a_software_rasteriser_holds_the_model_twice():
    model = mujoco.MjModel.from_xml_string(
        "<mujoco><asset><texture name='t' type='2d' builtin='checker' width='512' height='512'/>"
        "</asset><worldbody><geom size='1'/></worldbody></mujoco>"
    )
    base = render_process.CHILD_BASE_BYTES
    gpu = render_process.child_bytes(model, software=False)
    cpu = render_process.child_bytes(model, software=True)
    assert gpu - base == render_process.model_bytes(model) > 0
    assert cpu - base == 2 * (gpu - base)


def test_a_model_written_short_is_refused_and_leaves_nothing(monkeypatch):
    """A full disk cuts the .mjb short without an error from MuJoCo: the service names it."""
    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><geom size='1'/></worldbody></mujoco>"
    )
    real = mujoco.mj_saveModel

    def short(m, path, buffer):
        real(m, path, buffer)
        with open(path, "r+b") as fh:
            fh.truncate(16)

    monkeypatch.setattr(render_process.mujoco, "mj_saveModel", short)
    file = render_process.ModelFile(model)
    with pytest.raises(RenderError, match="disk full"):
        file.get()
    assert file.path is None and file._dir is None


def test_a_model_file_never_removed_goes_with_its_owner():
    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><geom size='1'/></worldbody></mujoco>"
    )
    file = render_process.ModelFile(model)
    directory = Path(file.get()).parent
    assert directory.is_dir()
    del file
    import gc

    gc.collect()
    assert not directory.exists()


def test_a_render_process_running_another_roqsim_refuses_to_draw(tmp_path):
    """The child imports roqsim from where roqsim's process does; were it another copy, it would
    draw with other code, so it says so instead."""
    import socket
    import threading
    from multiprocessing.connection import Connection

    ours, theirs = socket.socketpair()
    conn = Connection(ours.detach())
    child = threading.Thread(target=render_process.main, args=(["-c", str(theirs.detach())],))
    child.start()
    try:
        conn.send((str(tmp_path / "render_process.py"), None, [], {}, {}, "", "", []))
        kind, message = conn.recv()
    finally:
        child.join(10)
        conn.close()
    assert kind == "error" and "one roqsim must be importable to both" in message


class _Undeclared(rendering.MujocoRenderer):
    """MuJoCo's renderer, as a renderer that does not declare it may draw in processes."""

    capabilities = dataclasses.replace(rendering.MujocoRenderer.capabilities, processes=False)


def _undeclared_engine(**render) -> Engine:
    cfg = load_config_from_dict(
        {
            "sim": {"renderer": f"{__name__}:_Undeclared", "render": render},
            "components": [{f"{__name__}:Scene": {}}],
        }
    )
    engine = Engine(cfg)
    engine.ctx.seed = 1
    engine.setup()
    engine.reset()
    return engine


def test_a_renderer_that_does_not_declare_processes_keeps_one_instance_here():
    """What one instance of another renderer costs is its own to say, so ``auto`` multiplies only a
    renderer that declares it may draw in processes; ``process: true`` refuses the rest by name."""
    engine = _undeclared_engine(mode="sync")
    try:
        engine.ctx.render._settle()
        assert (engine.ctx.render.workers, engine.ctx.render.process) == (1, False)
    finally:
        engine.shutdown()
    engine = _undeclared_engine(mode="sync", workers=2, process=True)
    try:
        with pytest.raises(RenderError, match="RendererCapabilities.processes"):
            engine.ctx.render._settle()
    finally:
        engine.shutdown()


@GL
def test_images_come_back_through_shared_memory_not_the_pipe(monkeypatch):
    """The pipe carries frames without their images, and each image comes out of the frame block
    as a copy that the next batch does not overwrite."""
    piped = []
    answer = ProcessRenderer._answer

    def spy(self, expected, timeout):
        value = answer(self, expected, timeout)
        if expected == "frames":  # as it came through the pipe, before render() fills it in
            frames, placed = value
            piped.append(([(f.rgb, f.depth) for f in frames], list(placed)))
        return value

    monkeypatch.setattr(ProcessRenderer, "_answer", spy)
    engine = _engine(mode="sync", workers=2, process=True)
    try:
        engine.step()
        plugin = next(p for p in engine.plugins if isinstance(p, Scene))
        first = {v.id: (v.frame, v.frame.rgb.copy(), v.frame.depth.copy()) for v in plugin.views}
        for _ in range(10):
            engine.step()
        for view in plugin.views:
            frame, rgb, depth = first[view.id]
            assert view.frame is not frame  # a newer batch came through the same block
            np.testing.assert_array_equal(frame.rgb, rgb, err_msg=view.id)
            np.testing.assert_array_equal(frame.depth, depth, err_msg=view.id)
    finally:
        engine.shutdown()
    assert piped
    for images, placed in piped:
        assert len(placed) == 2 * len(images)
        assert all(rgb is None and depth is None for rgb, depth in images)


def test_an_image_that_does_not_fit_its_slot_stays_in_its_frame():
    """A wrong size or dtype, an image nobody asked for and a second frame for the same view go
    through the pipe as they are, so the service names what is wrong with them."""
    camera = rendering.CameraSpec(id="a", width=4, height=3)
    request = rendering.CameraRequest(
        camera=camera,
        images=frozenset({"rgb", "depth"}),
        pos=np.zeros(3),
        quat=np.array([1.0, 0, 0, 0]),
        fovy=45.0,
    )
    slots, size = render_process.frame_layout([request])
    assert size == 128  # 36 bytes of colour and 48 of depth, each in 64-byte blocks
    buf = bytearray(size)
    rgb = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    frames = [
        rendering.Frame("a", 0.0, 0, rgb=rgb, depth=np.zeros((3, 4), np.float64)),
        rendering.Frame("a", 0.0, 0, rgb=rgb + 1),
        rendering.Frame("b", 0.0, 0, rgb=rgb),
        rendering.Frame("a", 0.0, 0, segmentation=np.zeros((3, 4, 2), np.int32)),
    ]
    placed = render_process.place_images(frames, slots, buf)
    assert placed == [(0, "rgb")]
    slot = slots[("a", "rgb")]
    np.testing.assert_array_equal(
        np.ndarray(slot.shape, dtype=slot.dtype, buffer=buf, offset=slot.offset), rgb
    )
    assert frames[0].rgb is None and frames[0].depth.dtype == np.float64
    assert frames[1].rgb is not None and frames[2].rgb is not None
    assert frames[3].segmentation is not None


def test_the_frame_blocks_bound_auto_beside_the_state_blocks():
    gb = 1 << 30
    n, why = auto_workers(
        8,
        1,
        cores=16,
        memory=8 * gb,
        gpu_memory=None,
        state_bytes=8 << 20,
        shm=64 << 20,
        frame_bytes=16 << 20,
    )
    assert n == 2 and "/dev/shm 2" in why  # (32 MB - 16 MB of images) / 8 MB a state block


@GL
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_an_engine_dropped_without_shutdown_ends_its_render_processes(monkeypatch, mode):
    """The worker threads do not keep the service alive: collecting it closes the children and
    frees their shared memory, as shutdown() would."""
    import gc  # noqa: PLC0415
    import time  # noqa: PLC0415

    started = []
    popen = render_process.subprocess.Popen

    def record(*args, **kwargs):
        started.append(popen(*args, **kwargs))
        return started[-1]

    monkeypatch.setattr(render_process.subprocess, "Popen", record)
    engine = _engine(mode=mode, workers=2, process=True)
    workers = engine.ctx.render._workers
    deadline = time.monotonic() + 30
    # async steps on without waiting: step until every worker has drawn a batch, which makes its
    # image block.
    while time.monotonic() < deadline and not (
        len(workers) == 2 and all(w.renderer and w.renderer._frames for w in workers.values())
    ):
        engine.step()
    blocks = [
        name
        for worker in engine.ctx.render._workers.values()
        for name in (worker.renderer._shm.name, worker.renderer._frames.name)
    ]
    assert len(started) == 2 and len(blocks) == 4
    del engine
    # An async worker may still be drawing the last batch, holding the service until it returns:
    # the cycle collector, which runs on its own as a program allocates, collects it after that.
    deadline = time.monotonic() + 30
    while any(p.poll() is None for p in started) and time.monotonic() < deadline:
        gc.collect()
        time.sleep(0.1)
    assert all(p.poll() is not None for p in started)
    assert not [b for b in blocks if Path("/dev/shm", b.lstrip("/")).exists()]


_GPU_WITHOUT_GRAPHICS = """
from roqsim import gl, rendering


class Unlucky(rendering.MujocoRenderer):
    def open(self, scene):
        gl._NVIDIA_CONTROL, gl._RENDER_NODE_DIR = __file__, "/nonexistent"
        super().open(scene)
"""


@GL
@pytest.mark.parametrize("fell_back", [True, False])
def test_a_child_refuses_the_software_fallback_its_parent_would(monkeypatch, tmp_path, fell_back):
    """On a machine given a GPU without its GL driver, a backend roqsim fell back to is refused and
    one the user set is honoured, whichever process draws."""
    (tmp_path / "unlucky.py").write_text(_GPU_WITHOUT_GRAPHICS)
    monkeypatch.setattr(render_process.gl, "_chosen", "osmesa" if fell_back else None)
    cfg = load_config_from_dict(
        {
            "sim": {
                "renderer": f"{tmp_path / 'unlucky.py'}:Unlucky",
                "render": {"workers": 2, "process": True},
            },
            "components": [{f"{__name__}:Scene": {}}],
        }
    )
    engine = Engine(cfg)
    try:
        if fell_back:
            with pytest.raises(rendering.GLBackendError, match="graphics"):
                engine.setup()
                engine.reset()
                engine.step()
        else:
            engine.setup()
            engine.reset()
            engine.step()
    finally:
        engine.shutdown()


@GL
def test_the_contexts_children_bound_are_recorded_and_logged(monkeypatch, caplog):
    monkeypatch.setattr(rendering, "_gl_bound", [])
    monkeypatch.setattr(rendering, "_gl_logged", False)
    caplog.set_level(logging.INFO, logger="roqsim")
    _frames(_engine(mode="sync", workers=2, process=True), steps=2)
    there = rendering.bound_gl_record()
    assert len(there) == 1 and there[0]["backend"] == rendering.bound_gl_backend()
    assert [r.message for r in caplog.records if r.message.startswith("offscreen GL")] == [
        f"offscreen GL: {there[0]['backend']}"
        + (f" -- {there[0]['device']}" if there[0]["device"] else "")
    ]
    rendering._gl_bound.clear()
    _frames(_engine(mode="sync", workers=1, process=False), steps=2)
    here = rendering.bound_gl_record()
    assert [{**r, "threads": None} for r in here] == [{**r, "threads": None} for r in there]


class _Tendons(Scene):
    """The scene with a tendon of each kind: over sites (drawn) and over a joint (not drawn)."""

    spatial_limited = True

    def build(self, spec, ctx):
        super().build(spec, ctx)
        spec.worldbody.add_site(name="fixed", pos=[0, 0.6, 1.0])
        spec.body("mover").add_site(name="moved")
        arm = spec.worldbody.add_body(name="arm", pos=[1, 1, 0.5])
        arm.add_joint(name="hinge")
        arm.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.05])
        limits = mujoco.mjtLimited
        rope = spec.add_tendon(
            name="rope",
            limited=limits.mjLIMITED_TRUE if self.spatial_limited else limits.mjLIMITED_FALSE,
            range=[0, 0.5],
        )
        rope.wrap_site("fixed")
        rope.wrap_site("moved")
        spec.add_tendon(name="joints", limited=limits.mjLIMITED_TRUE, range=[-1, 1]).wrap_joint(
            "hinge", 1.0
        )


class _FreeRope(_Tendons):
    spatial_limited = False


def _tendon_engine(plugin: type, **render) -> Engine:
    engine = Engine(
        load_config_from_dict(
            {"sim": {"render": render}, "components": [{f"{__name__}:{plugin.__name__}": {}}]}
        )
    )
    engine.setup()
    engine.reset()
    return engine


def test_a_tendon_coloured_by_its_limits_force_is_drawn_in_roqsims_process():
    engine = _tendon_engine(_Tendons, workers=2)
    try:
        engine.ctx.render._settle()
        assert not engine.ctx.render.process
    finally:
        engine.shutdown()
    engine = _tendon_engine(_Tendons, workers=2, process=True)
    try:
        with pytest.raises(RenderError, match="tendon 'rope'"):
            engine.ctx.render._settle()
    finally:
        engine.shutdown()
    engine = _tendon_engine(_FreeRope, workers=2)
    try:
        engine.ctx.render._settle()
        assert engine.ctx.render.process
    finally:
        engine.shutdown()
