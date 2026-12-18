"""Standalone driver: owns the loop, pacing, and the optional interactive viewer.

    roqsim sim world.yaml                   # windowed, real-time
    roqsim sim scene.xml                    # a baked MJCF scene, run as the world
    roqsim sim roqsim_assets:industrial_table  # show one model on the floor of an empty room
    roqsim sim world.yaml --headless --pacing asap --steps 1000 --profile
    roqsim sim world.yaml --right-ui        # open MuJoCo's control panel
    roqsim sim world.yaml --manual-control  # ... and drive the robot with its sliders
    roqsim sim world.yaml --set components.floorplan.size=4.0   # override world values
    roqsim sim world.yaml --record run.mcap                 # record state for later rendering
    roqsim sim world.yaml --video run.webm                  # ... and render it when the run ends
    roqsim sim world.yaml --control tcp://:5555              # serve the control socket on TCP

The positional argument is the thing to run, dispatched by shape (see :func:`config_for_input`):
a ``.yaml`` world, a ``.xml`` MJCF scene, or a model reference (``<pkg>:<name>``, a bundled model
name, or a path) shown on its own in an empty room.

This is one of two drivers (the other is :mod:`roqsim.scenario_adapter`); both wrap the same
:class:`Engine`.

Recording is the driver's own: ``--record`` samples MuJoCo state into one ``.mcap`` file (see
:class:`roqsim.capture.StateRecorder`), and every image is rendered *afterwards* from that file by
``roqsim render``. Capture is a session concern, not an experiment one — the same footing as the panel
switches below — so it is a run-level flag and deliberately not world-YAML config. A render costs 41
physics steps and a state sample a fiftieth of one, which is why nothing is drawn while the loop runs.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import signal
import sys
import time
from pathlib import Path

from . import control as ctl
from . import env, exit_status, ipc, logging_setup
from .capture import (
    DEFAULT_FPS,
    RECORD_EXCLUDE_VAR,
    RECORD_TICKS_VAR,
    RECORD_TRACKS_VAR,
    CaptureError,
    RecordingError,
    RecordToggle,
    StateRecorder,
    TakeRecorder,
    parse_fps,
    record_ticks_from,
    snap_fps,
)
from .clock import Pacer
from .conditions import write_run_file as write_conditions_file
from .config import (
    drop_transport,
    load_config,
    load_config_from_dict,
    with_control,
    with_transport,
)
from .engine import Engine
from .gl import select_offscreen_gl
from .mcap_format import RECORDING_SUFFIX, recording_path
from .models import ModelError
from .override_options import add_override_options, add_renderer_option, overrides_from_options
from .plugin import PluginError
from .rendering import GLBackendError, RenderLimitError, check_render_limits
from .replay import is_recording
from .runs import RUN_ENV, RunNames, check_run
from .seed import resolve_seed
from .splash import LoadingStatus, clear_loading_overlay, show_loading_overlay
from .view_save import SaveViewKey, save_current_view
from .viewer import (
    GL_HELP,
    DisplayError,
    FrameSync,
    ViewError,
    apply_viewer_keys,
    close_viewer,
    has_display,
    launch_viewer,
    prepare_viewer_gl,
    setup_camera,
)
from .window_branding import brand_window_async
from .world import resolve_world_yaml_ref

log = logging.getLogger(__name__)

#: Mesh extensions we deliberately refuse: roqsim runs worlds/scenes/models, not raw geometry.
#: Finalizing a mesh into a model (``roqsim assets finalize-mujoco``) is a separate step.
_MESH_EXT = (".obj", ".stl", ".glb", ".gltf", ".fbx", ".dae", ".ply")

#: Interactive-viewer render rate (Hz), decoupled from the physics step rate. High-rate worlds step
#: at e.g. 500 Hz; syncing the viewer every step makes the scene update dominate the loop and run
#: below real-time. Rendering at a fixed display rate keeps physics real-time and the view smooth.
_RENDER_HZ = 60.0

#: Where ``--record`` writes when given no path.
_DEFAULT_RECORD = "run.mcap"

#: Where ``--video`` writes when given no path. Its recording lands beside it as ``run.mcap``.
_DEFAULT_VIDEO = "run.webm"

#: Environment anchors for a relative session output path, most specific first. A campaign runner sets
#: these to the directories it collects results from, so a relative ``ROQSIM_RECORD`` lands beside
#: the run's other artifacts rather than wherever the launch happened to leave the working directory.
#:
#: The order is the whole point, and getting it wrong is not visibly wrong: ``SCENARIO_OUTPUT_DIR`` is
#: the *campaign* root (every run's results live in subdirectories of it), so anchoring there writes
#: one shared path that each run of a sweep overwrites in turn. It is deliberately not in this list --
#: a per-run artifact has no business at the campaign root, and falling back to the working directory
#: is at least obviously local rather than quietly shared.
_OUTPUT_DIR_VARS = ("RUN_OUTPUT_DIR", "OUTPUT_DIR")


def _session_path(value: str) -> Path:
    """Resolve a session output path from the environment: absolute wins, relative gets anchored.

    Mirrors what the scenario adapter does with the ``output_dir`` scenario-execution hands it. The
    adapter is told; a launch-file run has to ask, because nothing passes it down.
    """
    path = Path(value)
    if path.is_absolute():
        return path
    for var in _OUTPUT_DIR_VARS:
        base = os.environ.get(var)
        if base:
            return Path(base) / path
    return path


@contextlib.contextmanager
def _graceful_stop(control: ctl.RunControl, logger: logging.Logger):
    """Turn the first stop signal into a clean QUITTING request instead of a raised exception.

    A KeyboardInterrupt unwinding through ``launch_passive``'s live native GL render thread
    segfaults; flipping run-control lets the loop exit and the viewer tear down in order. A
    second signal restores default handling and forces the interrupt. No-op off the main thread.

    SIGTERM is handled alongside SIGINT because that is how a *supervised* run ends: a container
    teardown, ``docker stop``, a scheduler eviction and a supervisor's timeout all send TERM, whose
    default action kills the process outright — no ``finally``, so the recording's open chunk and
    its summary are lost. Under a campaign that is the common exit, not the exceptional one; only SIGKILL
    can still take the artifacts with it.

    Escalation is counted **per signal**, which matters as soon as TERM is handled: a supervisor
    routinely delivers INT *and* TERM for one stop (ros2 launch forwards both), and on a shared counter
    the second of the pair reads as "the user is insisting" and raises ``KeyboardInterrupt`` in the
    middle of the teardown, where no ``except Exception`` can catch a ``BaseException``. Two
    different signals are one request; only a repeat of the *same* one is somebody insisting.
    """
    prev: dict[int, object] = {}
    hits: dict[int, int] = {}

    def handler(signum, frame):
        hits[signum] = hits.get(signum, 0) + 1
        name = "Ctrl+C" if signum == signal.SIGINT else signal.Signals(signum).name
        if hits[signum] == 1:
            logger.info("%s: shutting down (%s again to force)", name, name)
            control.set_state(ctl.QUITTING)
        else:
            _restore(signum, prev[signum])
            raise KeyboardInterrupt

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            prev[sig] = signal.signal(sig, handler)
        except ValueError:
            # signal.signal only works on the main thread; leave the caller's handling in place.
            break
    try:
        yield
    finally:
        for sig, previous in prev.items():
            _restore(sig, previous)


def _restore(signum: int, previous) -> None:
    """Put a signal's previous handler back, tolerating one that Python cannot reinstall.

    ``getsignal``/``signal`` return ``None`` for a handler installed from C — which a process
    embedding rclpy and MuJoCo may well have — and passing that back raises ``TypeError``. This runs
    in the driver's teardown, so raising here would mask the run's own outcome and cost the recording
    that the rest of this function exists to save. Leaving our handler installed is the lesser harm,
    and the process is on its way out in every case that matters.
    """
    if previous is None:
        return
    signal.signal(signum, previous)


@contextlib.contextmanager
def _deaf_to_stop_signals(logger: logging.Logger):
    """Ignore INT/TERM while a run's artifacts are being written.

    The escalation counter in :func:`_graceful_stop` is per signal, so one supervisor's INT-then-TERM
    pair reads as a single request. That is not enough when a run has **two** supervisors, which is
    the normal case for a campaign whose simulator is a launch subprocess: ``ros2 launch`` forwards
    the stop to its children *and* the scenario's own cleanup signals the process group, so the
    simulator receives the same signal twice and the second one is, by every available measure,
    somebody insisting.

    The cost: a ``KeyboardInterrupt`` raised in the teardown is a ``BaseException``, which no
    ``except Exception`` there catches. It unwinds the whole teardown -- taking the recording's
    summary and ``engine.shutdown()``, and with it the CSV a scoring plugin writes there. The run
    reports success and leaves no verdict.

    So the teardown is deaf rather than merely defensive: it is short, bounded, and the last thing
    that happens before the process exits, and everything a run is judged by is written inside it.
    A supervisor that wants this process gone regardless still has SIGKILL, which no handler sees.
    """
    previous: dict[int, object] = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            previous[sig] = signal.signal(sig, signal.SIG_IGN)
        except ValueError:
            # Off the main thread there is nothing to install; the caller's handling stands.
            break
    try:
        yield
    finally:
        for sig, prev in previous.items():
            _restore(sig, prev)
        if previous:
            logger.debug("teardown complete; stop signals handled normally again")


def _tick(engine: Engine, pacer: Pacer) -> bool:
    """Honor run-control; return True if a physics step was taken this iteration."""
    c = engine.ctx.control
    request = c.take_reset()
    if request is not None:
        engine.reset(run=request.run)
        pacer.reset()
    if c.state == ctl.QUITTING:
        return False
    if c.should_step():
        pacer.wait()
        engine.step()
        return True
    engine.idle()  # posted commands still run while paused; time does not advance
    # The next step is paced from when it is taken, so a pause is not counted as falling behind.
    pacer.reset()
    time.sleep(0.005)
    return None  # paused, not quitting


def _run_headless(
    engine: Engine, pacer: Pacer, max_steps: int | None, recorder: StateRecorder | None = None
) -> None:
    step = 0
    while max_steps is None or step < max_steps:
        if engine.ctx.stop_requested:
            break
        took = _tick(engine, pacer)
        if took is False:
            break
        if took:
            step += 1
            if recorder is not None:
                recorder.sample(engine.ctx)


def open_loading_viewer(
    *,
    name: str | None = None,
    left_ui: bool = False,
    right_ui: bool = False,
    key_callback=None,
    key_sources=(),
):
    """Open the viewer on an empty placeholder and draw the splash overlay immediately.

    An empty model compiles and opens in ~1 ms (no meshes/textures to build), so the window and the
    splash come up as fast as MuJoCo can create the GL context -- *before* the real world compiles,
    so the splash covers the whole load. The real world is swapped into this same window later by
    :func:`adopt_world`; the splash (full-bleed navy art) stays up until then.

    The window is branded here too, not only in :func:`adopt_world`: a world that takes half a minute
    to compile is half a minute of taskbar and title bar, and the placeholder carries MuJoCo's name
    and no icon at all.

    Returns ``(handle, open_seconds)``, or ``(None, 0.0)`` if the window could not be opened -- the
    caller then falls back to opening on the real model, where the GL error is reported properly.
    """
    import mujoco

    started = time.perf_counter()
    try:
        model = mujoco.MjSpec().compile()  # empty world (worldbody only); compiles in ~1 ms
        data = mujoco.MjData(model)
        handle = launch_viewer(
            model,
            data,
            left_ui=left_ui,
            right_ui=right_ui,
            key_callback=key_callback,
            key_sources=key_sources,
        )
    except Exception as err:  # noqa: BLE001 — no pre-window is fine; the real launch reports GL errors
        log.debug("loading window skipped: %s", err)
        return None, 0.0
    show_loading_overlay(handle)
    brand_window_async(model, name=name)
    return handle, time.perf_counter() - started


def adopt_world(viewer, engine: Engine, *, name: str | None = None) -> float:
    """Load the compiled world into the already-open loading window. Returns the swap duration (s).

    ``sim.load`` blocks until the world is renderable (mesh/texture upload done), so the splash stays
    up and correct throughout -- the caller clears it exactly once, after framing the camera.
    """
    import mujoco

    sim = viewer._get_sim()  # noqa: SLF001 — the only route to MuJoCo's in-place model load
    if sim is None:
        raise DisplayError("the viewer window was closed before the world finished loading")
    # Before the window's own thread meets a model its renderer cannot hold.
    check_render_limits(engine.ctx.model)
    started = time.perf_counter()
    sim.load(engine.ctx.model, engine.ctx.data, "")
    mujoco.mj_forward(engine.ctx.model, engine.ctx.data)
    brand_window_async(engine.ctx.model, name=name)
    return time.perf_counter() - started


def _run_windowed(
    engine: Engine,
    pacer: Pacer,
    max_steps: int | None,
    view: dict | None = None,
    *,
    name: str | None = None,
    viewer=None,
    profile: bool = False,
    left_ui: bool = False,
    right_ui: bool = False,
    preview: bool = False,
    recorder=None,
    toggle: RecordToggle | None = None,
    saver: SaveViewKey | None = None,
    world_yaml: Path | None = None,
) -> None:
    # ``loading`` is True when the window is already up showing the splash (from open_loading_viewer):
    # the world is swapped in below and the splash is cleared once, after the camera is framed. The
    # fallback (no pre-opened window) opens on the real model with no overlay -- the model is already
    # loaded by then, so an overlay could only flash.
    loading = viewer is not None
    if not loading:
        # glad/GLFW/EGL failures surface here as native errors; translate them into one actionable
        # message instead of a deep traceback.
        try:
            viewer = launch_viewer(
                engine.ctx.model,
                engine.ctx.data,
                left_ui=left_ui,
                right_ui=right_ui,
                key_callback=_key_callback(toggle, saver),
                key_sources=(toggle, saver),
            )
        except RenderLimitError:
            raise
        except Exception as err:  # noqa: BLE001 — any GL init failure maps to the same guidance
            raise DisplayError(GL_HELP.format(err=err)) from err

    # Not ``with viewer:`` -- ``Handle.__exit__`` only *requests* the window's exit, which leaves the
    # teardown racing the process exit (see close_viewer). Everything that can raise with the window
    # already open (the world swap-in, camera setup) belongs inside, so it is always closed in order.
    try:
        if loading:
            swap_s = adopt_world(viewer, engine, name=name)
            log.debug("loading window: world swap-in took %.3fs", swap_s)
            if profile:
                print(f"[loading] world swap-in: {swap_s * 1e3:.0f} ms", file=sys.stderr)
        else:
            brand_window_async(engine.ctx.model, name=name)
        camera = setup_camera(viewer, view, engine.ctx, preview=preview)
        if loading:
            # Scene loaded and camera framed under the splash: reveal it in one clean cut.
            clear_loading_overlay(viewer)
        step = 0
        render_period = 1.0 / _RENDER_HZ
        last_render = 0.0
        frame_sync = FrameSync(engine.ctx.model)
        while viewer.is_running() and (max_steps is None or step < max_steps):
            if engine.ctx.stop_requested:
                break
            took = _tick(engine, pacer)
            if took is False:
                break
            # F9 and F8 are acted on here, on the physics thread: the UI-thread callbacks only set a
            # flag. That is also what makes the F8 dialog safe to open -- it blocks this loop, so the
            # pose being saved cannot move while the question is on screen.
            if toggle is not None and toggle.take_pending():
                recorder.toggle()
                brand_window_async(engine.ctx.model, name=_rec_name(name, recorder.recording))
            if saver is not None and saver.take_pending():
                save_current_view(
                    _live_camera(viewer),
                    world_yaml,
                    view,
                    azimuth_offset=camera.azimuth_offset if camera is not None else None,
                    logger=engine.logger or log,
                )
            if took:
                step += 1
                if recorder is not None:
                    # Gated on sim time inside sample(); the live viewer camera goes in alongside the
                    # state so a render can reproduce what the person was actually looking at.
                    recorder.sample(engine.ctx, cam=_live_camera(viewer))
            # Render on a fixed wall-clock cadence, not every physics step: at 500 Hz physics a
            # per-step sync dominates the loop and drags it below real-time. Sync even when paused
            # (took is None) so the window stays responsive for camera drag.
            now = time.perf_counter()
            if now - last_render >= render_period:
                if camera is not None:
                    camera.update(viewer)
                apply_viewer_keys(viewer)  # arrow-key travel and the F1 list, per rendered frame
                frame_sync(viewer)
                last_render = now
    finally:
        close_viewer(viewer)


def _hotkeys(*, can_save_view: bool = True) -> tuple[RecordToggle, SaveViewKey]:
    """roqsim's own viewer hotkeys, chained: F9 starts/stops a recording take, F8 saves the camera view.

    ``launch_passive`` accepts exactly one key callback, so each handler takes a ``chain`` it forwards
    the raw keycode to before looking at it. Built here, together, because the order is a property of
    the set rather than of any one handler; :class:`roqsim.viewer.WalkKeys` then chains onto the
    outermost of them (:func:`_key_callback`).
    """
    toggle = RecordToggle()
    return toggle, SaveViewKey(chain=toggle.key_callback, savable=can_save_view)


def _key_callback(toggle: RecordToggle | None, saver: SaveViewKey | None):
    """The outermost handler of the chain built by :func:`_hotkeys` -- or ``None`` for a mute window."""
    if saver is not None:
        return saver.key_callback  # forwards into the toggle it was built with
    return toggle.key_callback if toggle is not None else None


def _rec_name(name: str | None, recording: bool) -> str | None:
    """Append a recording marker to the window title, so the state is visible where the person looks.

    A toggle you cannot see is a toggle you will get wrong -- and the window title is the one piece of
    chrome roqsim already owns (:mod:`roqsim.window_branding` sets title and icon through ctypes libX11).
    """
    base = name or ""
    return f"{base} [REC]" if recording else base or None


def _live_camera(viewer):
    """A snapshot of the window's current camera, or ``None`` if there is no window.

    ``mujoco.viewer`` hands ``handle.cam`` to its C++ ``Simulate`` by reference -- the same fact
    :func:`roqsim.viewer.apply_view` and :meth:`roqsim.viewer.WalkKeys.apply` already rely on -- so reading it
    is reading what the person is looking at, mouse drags and arrow-key flight included. Read under the
    viewer's lock because MuJoCo's render thread reads the same struct while rasterising; the copy is a
    handful of field reads and never a render.
    """
    if viewer is None:
        return None
    try:
        with viewer.lock():
            return _copy_camera(viewer.cam)
    except Exception:  # noqa: BLE001 - a closing window must not take the recording down
        return None


def _copy_camera(cam):
    import mujoco

    out = mujoco.MjvCamera()
    out.type, out.fixedcamid, out.trackbodyid = cam.type, cam.fixedcamid, cam.trackbodyid
    out.lookat[:] = cam.lookat
    out.distance, out.azimuth, out.elevation = cam.distance, cam.azimuth, cam.elevation
    return out


def is_model_ref(target: str) -> bool:
    """True when ``target`` names a single model/robot shown by itself (not a world YAML or scene).

    This is exactly the branch :func:`config_for_input` welds into the empty room, so the windowed
    viewers can ask "should I frame on the one model?" without re-deriving the dispatch. A raw mesh
    is not a model ref -- it is refused by :func:`config_for_input` before it ever reaches a viewer.
    Kept in step with :func:`config_for_input`: a ``<pkg>:<world>`` ref that resolves to a registered
    world is a world, not a model (else a viewless world would be framed as if it were one prop).
    """
    if Path(target).suffix.lower() in {".yaml", ".yml", ".xml", *_MESH_EXT}:
        return False
    if ":" in target and not Path(target).exists():
        try:
            if resolve_world_yaml_ref(target) is not None:
                return False  # names a world -> not a model ref
        except FileNotFoundError:
            pass  # provider exists but has no such world -> a model ref
    return True


def world_yaml_path(target: str) -> Path | None:
    """The world YAML file ``target`` is *defined by*, or ``None`` when it has none.

    The inverse question to :func:`config_for_input`: not "what does this run?" but "which file did
    this run come out of?" -- what a caller wanting to write back into the world needs (the viewer's
    F8 view save, :mod:`roqsim.view_save`). An MJCF scene and a model reference genuinely have no such
    file, and ``None`` says so rather than nominating a plausible one.

    Kept in step with :func:`config_for_input` and :func:`is_model_ref`, which make the same dispatch:
    a ``<pkg>:<world>`` ref that resolves to a registered world is a world, anything else is not. The
    *leaf* YAML is the answer even when it ``extends`` another -- that is the file whose ``sim`` block
    wins, so it is the one a write must land in.
    """
    if Path(target).suffix.lower() in (".yaml", ".yml"):
        path = Path(target).resolve()
        return path if path.is_file() else None
    if ":" in target and not Path(target).exists():
        try:
            resolved = resolve_world_yaml_ref(target)
        except FileNotFoundError:
            return None  # a worlds provider with no such world -> a model ref, not a world
        if resolved is not None:
            return Path(resolved).resolve()
    return None


def config_for_input(target: str, overrides: dict | None = None, transport: dict | None = None):
    """Build a :class:`SimConfig` from whatever the positional argument names, dispatched by shape.

    - ``*.yaml`` / ``*.yml`` — a world config (the full plugin/pacing/view surface).
    - ``*.xml`` — a baked MJCF scene, run as ``sim.world``.
    - a ``<pkg>:<world>`` ref that names a registered ``roqsim.worlds`` world — that world YAML
      (so ``roqsim_scenes:depot`` runs the world, not a model named ``depot``).
    - anything else — a model reference (``<pkg>:<name>``, a bundled model name, or a file path) shown
      by itself: welded into the default ``empty_room`` via the ``spawn_model`` plugin, so it stands on
      a lit floor with walls to judge its placement against (see :func:`is_model_ref`).

    Raw meshes are refused with an actionable message — they must be finalized into a model first.
    """
    suffix = Path(target).suffix.lower()
    if suffix in (".yaml", ".yml"):
        return load_config(target, overrides, transport)
    if suffix in _MESH_EXT:
        raise PluginError(
            f"{target}: roqsim runs worlds, scenes and models, not raw meshes. Finalize it with "
            f"`roqsim assets finalize-mujoco` and pass the resulting <name>.xml (or the model)."
        )
    if suffix == ".xml":
        raw = {"sim": {"world": str(Path(target).resolve())}}
        base_dir = Path(target).resolve().parent
    else:
        # A ``<pkg>:<name>`` ref names a world YAML before it names a model: resolve it against the
        # registered ``roqsim.worlds`` providers first, so a world runs as a world. ``None`` (the
        # left side is no worlds provider) and ``FileNotFoundError`` (it is, but has no such world)
        # both mean "not a world" -> fall through to the model-reference branch.
        if ":" in target and not Path(target).exists():
            try:
                world_yaml = resolve_world_yaml_ref(target)
            except FileNotFoundError:
                world_yaml = None
            if world_yaml is not None:
                return load_config(world_yaml, overrides, transport)
        # A model reference: let spawn_model resolve it and place it in the empty room.
        raw = {"components": [{"spawn_model": {"model": target}}]}
        base_dir = Path.cwd()
    if transport:
        raw = with_transport(raw, **transport)
    return load_config_from_dict(raw, base_dir=base_dir, overrides=overrides)


def _warn_no_transport(dropped: list[str]) -> None:
    """Say what ``--no-communication`` cost, in terms of what the run no longer does.

    Naming the dropped plugins is not enough: someone reaching for the flag wants a window to open,
    and a line reading "dropped ros2_bridge" reads like bookkeeping rather than like the run having
    gone silent. So the warning is about the consequence -- nothing published, nothing received --
    and it fires on every such run, because that is the one fact separating this from a normal one.
    """
    if not dropped:
        log.warning(
            "--no-communication: this world declares no transport plugin, so nothing was dropped. "
            "The run was already mute; the flag changed nothing."
        )
        return
    log.warning(
        "--no-communication: dropped %s -- THIS RUN COMMUNICATES WITH NOTHING. Nothing is published "
        "(no clock, no TF, no sensor topics, no odometry) and no command is received (no cmd_vel, "
        "no goal, no service). Anything outside this process -- a nav2 stack, a scenario, a "
        "recording node -- sees a simulator that was never started, and a robot it would have "
        "driven stands still. Use it to look at the world, not to run its experiment. (The "
        "control socket, which only reaches this process, stays; --control none removes it.)",
        ", ".join(dropped),
    )


def _run_name(value: str) -> str:
    """``--run``'s value as a run name, or the reason it cannot be one."""
    try:
        return check_run(value)
    except ValueError as err:
        raise argparse.ArgumentTypeError(str(err)) from None


def run(
    target: str,
    *,
    headless: bool = False,
    pacing=None,
    max_steps: int | None = None,
    seconds: float | None = None,
    profile: bool = False,
    left_ui: bool = False,
    right_ui: bool = False,
    manual_control: bool = False,
    overrides: dict | None = None,
    record: str | None = None,
    capture_fps=DEFAULT_FPS,
    record_tracks: str | None = None,
    record_exclude: str | None = None,
    record_ticks: bool | None = None,
    video: str | None = None,
    video_size: str = "960x540",
    seed: int | None = None,
    run_name: str | None = None,
    transport: dict | None = None,
    no_transport: bool = False,
    control: str | None = None,
    logger: logging.Logger | None = None,
) -> Engine:
    """Load ``target``, run the loop, and return the (shut-down) engine. Programmatic entry point.

    A scene the run ended before is in the returned engine's ``ctx.unfinished``
    (:meth:`roqsim.context.SimContext.report_unfinished`), already logged; :func:`main` exits
    :data:`roqsim.exit_status.UNFINISHED` on it.

    ``target`` is a world YAML, an MJCF scene, or a model reference — see :func:`config_for_input`.
    ``overrides`` is a nested dict deep-merged into the resulting world before it is built (see
    :func:`roqsim.config.apply_overrides`).

    ``left_ui`` / ``right_ui`` show the viewer's Simulate side panels, and ``manual_control`` hands
    ``data.ctrl`` to the right panel's sliders instead of the world's controller plugins (see
    :attr:`roqsim.context.SimContext.manual_control`). All three are windowed-only run-level
    switches, deliberately not expressible in the world YAML.

    ``record`` writes a state recording to that path, sampled ``capture_fps`` times per *simulated*
    second (snapped onto the world's physics grid -- see :func:`roqsim.capture.snap_fps`). It is on the
    same footing as those switches: a session concern, not part of the experiment. Render it afterwards
    with ``roqsim render --state``.

    ``record_tracks`` and ``record_exclude`` narrow which bodies and joints the recording's decoded
    ``poses`` and ``joints`` channels carry (comma-separated ``<entity>/<name>`` patterns, see
    :func:`roqsim.capture.select_tracks`); the state itself is always whole.

    ``video`` implies ``record`` and renders that recording **after the loop has finished**, so the
    video exists when the process exits without a single frame having been drawn while physics was
    stepping. There is deliberately no fps or speed argument here: the file is encoded at
    ``capture_fps``, which makes one second of file exactly one second of sim time whatever pacing the
    run used -- a *record*, comparable with another run's. Deliberate other speeds are a presentation
    choice, and belong to ``roqsim render --state --speed``.

    ``no_transport`` is the opposite of ``transport``: it strips the bridge a world declares (see
    :func:`roqsim.config.drop_transport`) so a ``*_ros`` world can be *watched* without its middleware
    installed. The run is then mute -- it publishes and receives nothing -- which the loop says out
    loud, because a mute simulation is a different experiment rather than a quieter one.

    ``run_name`` names the first run (:mod:`roqsim.runs`): with the seed, the key of every draw it
    makes, so the same seed and name repeat a run made anywhere else, by any driver. Without it,
    ``ROQSIM_RUN`` names it, and without that it is ``#0``; a reset over the control socket may name
    the run it starts.

    ``control`` is a control URI (:mod:`roqsim.ipc`): the run serves every endpoint there, with
    pause/resume/step/reset as ``sim/run_control/*`` and entity placement and presence as
    ``sim/entities/set_state`` / ``set_presence``, and prints ``control: <uri>`` once it does.
    ``no_transport`` does not remove it -- the control socket is how this process is reached, not a
    middleware the experiment publishes on.
    """
    if video and not record:
        # A recording is how a video is made, so --video needs one; put it beside the video by default
        # rather than inventing a second convention for where it lives.
        record = str(Path(video).with_suffix(RECORDING_SUFFIX))

    # Session defaults from the environment, for a run nobody launched by hand. A campaign starts this
    # world through a ROS launch file (roqsim_ros_bridge.run_bridge -> here), so there is no command line
    # to add --record to without editing a launch file that two backends share. Recording is a session
    # concern -- the same footing as `--headless`, which a world YAML has no key for -- so the
    # environment is the right channel, and it is the one the scenario adapter already uses.
    # An explicit flag always wins.
    if record is None:
        record = env.get("ROQSIM_RECORD") or None
        if record:
            record = str(_session_path(record))
    if record:
        # Before the world compiles: a target that cannot be a recording is a wrong input.
        record = str(recording_path(record))
    if capture_fps == DEFAULT_FPS and env.get("ROQSIM_CAPTURE_FPS"):
        capture_fps = parse_fps(env.get("ROQSIM_CAPTURE_FPS"))
    # Which bodies and joints the decoded channels carry: the flag, else the environment, else all.
    if record_tracks is None:
        record_tracks = env.get(RECORD_TRACKS_VAR) or None
    if record_exclude is None:
        record_exclude = env.get(RECORD_EXCLUDE_VAR) or None
    # The extra state samples at each rebuilt sensor's tick: the flag, else the environment, else on.
    if record_ticks is None:
        record_ticks = record_ticks_from(env.get(RECORD_TICKS_VAR))
    # The run's name, checked here with the other inputs: a name that cannot be one fails before
    # the world compiles. The flag, else the deployment's, as for the seed.
    runs = RunNames(first=run_name if run_name is not None else (env.get(RUN_ENV) or None))

    # Parse the world before any GL: a bad target (missing YAML, unknown model ref, a schema error) is
    # a millisecond away and must fail as a plain message, not behind a window that then has to be torn
    # down again. The splash exists to cover the *world compile*, which is what follows.
    cfg = config_for_input(target, overrides, transport)
    if no_transport:
        _warn_no_transport(drop_transport(cfg))
    if control:
        control = with_control(cfg, control, world=target)

    # Open the viewer on an empty placeholder first, so the roqsim logo is on screen while the
    # (slow) world compiles; the compiled world is swapped into this same window below. Windowed
    # runs only; if it can't open we get None and fall back to opening on the real model.
    # Built before the window, because the window opens on an empty placeholder *before* the world
    # compiles -- so the key callback has to exist first. Both are pointed at their targets below: the
    # toggle at the recorder, the saver at the world YAML this run came out of.
    # Windowed only, both of them: the hotkeys are the window's, and the world YAML is resolved here
    # only to answer whether F8 has anywhere to save to. A headless run has neither question.
    world_yaml = world_yaml_path(target) if not headless else None
    toggle, saver = _hotkeys(can_save_view=world_yaml is not None) if not headless else (None, None)

    loading_view, open_s = (None, 0.0)
    if not headless and has_display():
        loading_view, open_s = open_loading_viewer(
            name=cfg.name,
            left_ui=left_ui,
            right_ui=right_ui,
            key_callback=_key_callback(toggle, saver),
            key_sources=(toggle, saver),
        )
        if open_s:
            log.debug("loading window: opened in %.3fs", open_s)
            if profile:
                print(f"[loading] placeholder window open: {open_s * 1e3:.0f} ms", file=sys.stderr)

    # The engine is shut down on every way out of this block; the loading window only on a failure
    # before the loop, which otherwise takes it over.
    with contextlib.ExitStack() as stack:
        try:
            engine = Engine(cfg, logger=logger, profile=profile)
            # Before setup(): configure() may read it, and pre_step certainly does.
            engine.ctx.manual_control = manual_control
            # Drawn rather than defaulted to 0, so an unseeded run is still varied -- but *reported*
            # and recorded, so it can be repeated. A seed nothing sets and nothing reports is the case
            # where a noisy run cannot be reproduced at all.
            engine.ctx.seed = resolve_seed(
                seed, logger or log, config_seed=getattr(cfg, "seed", None)
            )
            engine.runs = runs
            if loading_view is not None:
                # The splash says what the load is doing, so a long one does not look stuck.
                engine.ctx.progress = LoadingStatus(loading_view)
            stack.enter_context(engine)
            engine.ctx.progress = None
            # How the world loaded, beside the run's other artifacts, where a campaign collects them.
            write_conditions_file(engine.ctx.conditions)
            if control:
                # Once the socket is bound: a client started on this line finds it.
                print(f"control: {control}", flush=True)
            if profile:
                print(engine.format_load_report(), file=sys.stderr)
            engine.reset()
            # Beside the seed it is reported with: the two values that repeat this run.
            (logger or log).info("run: %s", engine.ctx.run)

            dt = engine.dt
            pacer = Pacer.from_config(pacing if pacing is not None else cfg.pacing, dt)
            pacer.reset()

            if seconds is not None:
                steps_from_seconds = int(round(seconds / dt))
                max_steps = (
                    steps_from_seconds if max_steps is None else min(max_steps, steps_from_seconds)
                )

            # The rate is checked against the *compiled* timestep, which is the only authority: a world can
            # inherit it from a baked MJCF rather than declaring it in `sim:`.
            rate = snap_fps(capture_fps, dt)
            if record or not headless:
                rate.report(engine.logger or log)

            # NB: ``toggle``/``saver`` are the ones built above and already wired into the window's key
            # callback -- do not rebind them here. Re-initialising ``toggle = None`` at this point silently
            # kills F9: the window goes on setting the flag on an object the loop no longer holds.
            recorder = None
            if headless:
                if record:
                    recorder = StateRecorder(
                        engine.ctx,
                        record,
                        rate,
                        world=target,
                        overrides=overrides,
                        config=engine.config,
                        camera=False,
                        tracks=record_tracks,
                        exclude=record_exclude,
                        ticks=record_ticks,
                        logger=engine.logger or log,
                    )
            else:
                # Windowed: always build the take recorder, even without --record, so F9 works in any windowed
                # run. It costs nothing until a take starts -- recording is a memcpy.
                recorder = TakeRecorder(
                    engine.ctx,
                    record or _DEFAULT_RECORD,
                    rate,
                    world=target,
                    overrides=overrides,
                    config=engine.config,
                    camera=True,
                    tracks=record_tracks,
                    exclude=record_exclude,
                    ticks=record_ticks,
                    logger=engine.logger or log,
                )
                if record:
                    recorder.start()
        except BaseException:
            if loading_view is not None:
                close_viewer(loading_view)
            raise

        # The handlers stay installed across the teardown, not just the loop: the flush is the part that must
        # survive a signal, and restoring the defaults first would mean a SIGTERM arriving during
        # recorder.close() -- which is exactly when a supervisor sends it -- killing the process mid-write.
        with _graceful_stop(engine.ctx.control, engine.logger):
            try:
                if headless:
                    _run_headless(engine, pacer, max_steps, recorder)
                else:
                    _run_windowed(
                        engine,
                        pacer,
                        max_steps,
                        cfg.view,
                        name=cfg.name,
                        viewer=loading_view,
                        profile=profile,
                        left_ui=left_ui,
                        right_ui=right_ui,
                        preview=is_model_ref(target),
                        recorder=recorder,
                        toggle=toggle,
                        saver=saver,
                        world_yaml=world_yaml,
                    )
            finally:
                # Every stop that matters reaches here: a closed window ends the loop normally, and Ctrl+C or
                # a supervisor's SIGTERM is turned into QUITTING by _graceful_stop rather than raising through
                # the render thread. The recording is finished *first* -- it is the primary artifact --
                # and before engine.shutdown().
                #
                # All of it runs deaf to further stop signals. Two supervisors mean two of the same
                # signal, which the escalation counter reads as insisting -- and an interrupt raised in
                # here does not end a run early, it ends it *without its results*: the recording's
                # summary, and the CSV a scoring plugin writes in shutdown(), are both produced below
                # this line.
                #
                # The shutdown is a `finally` of its own, so a recording that cannot be written still
                # leaves the plugins shut down and their shutdown output written; and it is called
                # here rather than left to the `with`, so that it too runs deaf.
                with _deaf_to_stop_signals(engine.logger or log):
                    try:
                        written = recorder.close() if recorder is not None else None
                        # Once, here, because every stop that matters reaches this block and because the
                        # fact is about the whole run. Silent unless the run genuinely failed its rate:
                        # the line's presence is the signal, so it must not appear on healthy runs.
                        _pacing = pacer.report_line()
                        if _pacing:
                            (engine.logger or log).warning("%s", _pacing)
                        if profile:
                            print(engine.format_timing(), file=sys.stderr)
                    finally:
                        engine.shutdown()

    # After the loop and after shutdown: the render is outside the measurement window entirely, which is
    # what lets --video cost the run nothing. Not in the finally, so an exception that ended the run is
    # never masked by a rendering problem on the way out.
    if video and written:
        takes = written if isinstance(written, list) else [written]
        for index, take in enumerate(takes, start=1):
            out = video if len(takes) == 1 else _numbered(video, index)
            _render_at_exit(take, out, video_size, engine.logger or log)
    return engine


def _numbered(path: str, index: int) -> str:
    """``run.webm`` -> ``run-2.webm`` for the second take, matching the recordings' own numbering."""
    p = Path(path)
    return str(p) if index == 1 else str(p.with_name(f"{p.stem}-{index}{p.suffix}"))


def _render_at_exit(recording: Path, video: str, size: str, logger: logging.Logger) -> None:
    """Render a just-finished recording to ``video``. Reported, never fatal.

    The run itself already succeeded and its recording is on disk, so a rendering failure must not turn
    a good run into a failed command -- the recording can always be rendered again by hand. Progress is
    printed because a silent multi-second pause at exit reads as a hang.
    """
    from .render import render_target

    # Printed *before* the pause, because a silent multi-second wait at exit reads as a hang. The
    # completion line is render_target's own, so it is not repeated here.
    logger.info("video: rendering %s -> %s ...", recording, video)
    try:
        render_target(None, video, size=size, state=recording)
    except Exception as err:  # noqa: BLE001 - deliberately broad: see the docstring
        logger.error(
            "video: could not render %s (%s: %s). The recording is intact -- retry with "
            "`roqsim render --state %s --out %s`.",
            video,
            type(err).__name__,
            err,
            recording,
            video,
        )


#: World-ish extensions an optional-value flag must not be given. `roqsim sim --record world.yaml` makes
#: `--record` swallow the target, and argparse then reports a *missing positional* -- true but useless,
#: and the kind of thing that survives in a checked-in Makefile for months.
_WORLDISH = (".yaml", ".yml", ".xml")


def _refuse_swallowed_target(argv: list[str]) -> None:
    """Refuse `--record <world>` before argparse can turn it into a confusing missing-target error."""
    for flag in ("--record", "--video"):
        if flag in argv:
            i = argv.index(flag)
            if i + 1 < len(argv) and Path(argv[i + 1]).suffix.lower() in _WORLDISH:
                print(
                    f"roqsim sim: {flag} takes an output path, not {argv[i + 1]!r}. Put the world first:\n"
                    f"    roqsim sim {argv[i + 1]} {flag} <file>",
                    file=sys.stderr,
                )
                raise SystemExit(exit_status.BAD_INPUT)


def _replay(args, parser) -> int:
    """Play a recording back, refusing the flags that only a live run can honour.

    Refused by name rather than ignored: a flag that silently does nothing is how a wrong command
    line survives in a checked-in script.
    """
    from .replay import run_replay

    # Compared against the parser's own defaults rather than truthiness: an option whose default is
    # a number (--capture-fps) would otherwise report itself as stated on every replay.
    live_only = {
        "--headless": "headless",
        "--record": "record",
        "--video": "video",
        "--capture-fps": "capture_fps",
        "--record-tracks": "record_tracks",
        "--record-exclude": "record_exclude",
        "--no-record-ticks": "no_record_ticks",
        "--steps": "steps",
        "--seconds": "seconds",
        "--pacing": "pacing",
        "--seed": "seed",
        "--run": "run_name",
        "--manual-control": "manual_control",
        "--ros": "ros",
        "--sim-control": "sim_control",
        "--tf-namespace": "tf_namespace",
        "--no-communication": "no_communication",
        "--control": "control",
    }
    stated = sorted(
        flag for flag, dest in live_only.items() if getattr(args, dest) != parser.get_default(dest)
    )
    if stated:
        parser.error(
            f"{', '.join(stated)}: {args.target} is a recording, which is replayed rather than run. "
            "Those options drive a live simulation and have nothing to act on here."
        )
    overrides = overrides_from_options(args)
    try:
        return run_replay(
            args.target,
            at=args.at,
            view=(overrides.get("sim") or {}).get("view"),
            shots=args.shots,
            project=args.project,
            png_dir=args.png_dir,
            render_size=args.render_size,
            no_ceiling=False,
            transport_window=not args.no_transport_window,
            left_ui=args.left_ui,
            right_ui=args.right_ui,
            world=args.world,
        )
    except (
        DisplayError,
        GLBackendError,
        RenderLimitError,
        ViewError,
        PluginError,
        ModelError,
        CaptureError,
        RecordingError,
    ) as err:
        return exit_status.fail("roqsim sim", err)


def _control_uri(value: str | None) -> str | None:
    """The control URI this run serves, from ``--control`` / ``ROQSIM_CONTROL`` / the default.

    Asked for by name, a control socket that cannot be served is an error (the bridge raises
    naming the extra). The default is served only where pyzmq is installed, and a run without it
    says so, rather than failing every simulation in an environment without the extra.
    """
    import importlib.util

    uri = ipc.bind_uri(value, log)
    asked = value is not None or bool(env.get(ipc.ENV))
    if uri is not None and not asked and importlib.util.find_spec("zmq") is None:
        log.warning(
            "control: not served -- pyzmq is not installed, so this run has no control socket "
            "(pip install 'roqsim[ipc]'; --control none silences this)"
        )
        return None
    return uri


def main(argv: list | None = None) -> int:
    # Opening a window: default the offscreen backend to egl and preload libGLEW (re-exec'ing once
    # if needed), before anything loads GL, to dodge MuJoCo's "gladLoadGL error" on camera worlds.
    # Done before argparse so the re-exec'd process, not this one, does the real work. No-op headless
    # or without a display; both defaults are overridable (MUJOCO_GL / ROQSIM_NO_GL_PRELOAD).
    _cli = sys.argv[1:] if argv is None else argv
    # Printing help opens no window, and the preload re-execs the process -- which on a help call is
    # pure noise (and doubles the time the command tree takes to answer a question about itself).
    _asking_for_help = bool({"-h", "--help"} & set(_cli))
    if "--headless" not in _cli and not _asking_for_help and has_display():
        prepare_viewer_gl()
    elif not _asking_for_help:
        # Headless (or no display): pick an offscreen backend that exists on *this*
        # machine. Left to MuJoCo's own default, a CPU-only node fails at import with a
        # message about a broken GL install -- the wrong diagnosis for a node that
        # simply has no GPU.
        #
        # Normally already done, and it has to be: mujoco is imported by this module's own
        # imports, long before this line runs, so a selection made HERE is made too late to bind
        # anything. `import roqsim` is what actually decides it (see roqsim.gl). Kept anyway --
        # it is idempotent, and it keeps the CLI correct if the package __init__ ever stops.
        select_offscreen_gl()

    _refuse_swallowed_target(_cli)

    parser = argparse.ArgumentParser(
        prog="roqsim sim",
        description=__doc__.split("\n")[0],
        epilog=exit_status.epilog(
            exit_status.BAD_INPUT,
            exit_status.NO_GL,
            exit_status.RECORDING,
            exit_status.UNFINISHED,
            note="4 is a recording given as the target that cannot be replayed. 6 is a run that "
            "it stopped (--seconds, --steps, a signal, the closed window, a plugin or a quit asking) "
            "before its scene ended.",
        ),
    )
    parser.add_argument(
        "target",
        help="what to run: a world YAML, an MJCF scene (.xml), or a model reference "
        "(<pkg>:<name>, a bundled model name, or a path) shown alone in an empty room",
    )
    parser.add_argument(
        "--headless", action="store_true", help="no viewer window (for CI and containers)"
    )
    replaying = parser.add_argument_group(
        "replaying a recording",
        "for a run.mcap target: the run is played back rather than simulated, and moments of it are "
        "written to a shots file that `roqsim render` draws later",
    )
    replaying.add_argument(
        "--at", type=float, default=None, metavar="T", help="open at this sim time"
    )
    replaying.add_argument(
        "--shots",
        default=None,
        metavar="PATH",
        help="shots file to append to (default: beside the recording)",
    )
    replaying.add_argument(
        "--project",
        default=None,
        metavar="DIR",
        help="directory a render of these shots runs in (default: here)",
    )
    replaying.add_argument("--png-dir", default=None, metavar="DIR", help="where a shot's PNG goes")
    replaying.add_argument(
        "--render-size",
        default="1920x1080",
        metavar="WxH",
        help="size a shot states for its render",
    )
    replaying.add_argument(
        "--no-transport-window",
        action="store_true",
        help="no slider window: scrub with the keys the F1 list names",
    )
    replaying.add_argument(
        "--world",
        default=None,
        metavar="PATH",
        help="rebuild from this world instead of the recording's own provenance: for a run whose "
        "world loaded files from beside itself that are not beside the recording",
    )
    parser.add_argument(
        "--ros",
        action="store_true",
        help="publish this world over ROS 2: appends the ros2_bridge plugin at load time. "
        "A checked-in world stays ROS-free so it runs standalone in a pip-only environment "
        "(where the bridge, a colcon package, is not registered) -- transport is how a run is "
        "deployed, not part of the experiment.",
    )
    parser.add_argument(
        "--tf-namespace",
        default=None,
        metavar="NS",
        help="publish /<NS>/tf and /<NS>/tf_static instead of the global topics (frames are "
        "unchanged). What Nav2's standard /tf->tf remap expects; without it a namespaced stack "
        "hangs waiting for a transform that is being published somewhere else. Implies --ros.",
    )
    parser.add_argument(
        "--sim-control",
        action="store_true",
        help="also serve the simulation_interfaces control plane (sim_interfaces), which a "
        "scenario's osc.sim actions are clients of. Off by default: only a scenario that "
        "touches entities needs it. Implies --ros.",
    )
    parser.add_argument(
        "--no-communication",
        action="store_true",
        help="run a world that declares a transport WITHOUT it: every transport plugin is dropped at "
        "load time (the ROS bridge is the usual one, but any transport goes), so a *_ros world opens "
        "in the viewer on a machine with no middleware installed. THE RUN THEN HAS NO COMMUNICATION: "
        "it publishes nothing (no clock, no TF, no sensor topics) and receives nothing (no cmd_vel, "
        "no goals), so an external stack sees no simulator at all and a robot it would have driven "
        "just stands there. For looking at the world; not for running its experiment. Only plugins "
        "identifiable as transport go -- an unresolvable ref that is not one still fails loudly, "
        "because there it would be a typo. The control socket (--control) stays.",
    )
    parser.add_argument(
        "--control",
        default=None,
        metavar="URI",
        help="where this run serves its endpoints and run control (pause/resume/step): ipc://<path> "
        "or tcp://[host]:<port> (tcp://:<port> binds 127.0.0.1), or 'none'. Default: "
        f"${ipc.ENV}, else ipc://<runtime dir>/<pid>.sock. Clients: `roqsim ls`, "
        "`roqsim endpoints`, roqsim.control_client.",
    )
    parser.add_argument(
        "--pacing", default=None, help="'realtime' | 'asap' | a float factor (e.g. 4.0)"
    )
    parser.add_argument("--steps", type=int, default=None, help="stop after N steps")
    parser.add_argument("--seconds", type=float, default=None, help="stop after N sim seconds")
    parser.add_argument(
        "--profile",
        action="store_true",
        help="print load-phase timing after setup, and the physics step's and per-plugin hook "
        "timing at exit (timing is only collected with this flag)",
    )
    parser.add_argument(
        "--left-ui", action="store_true", help="show MuJoCo's left side panel at launch"
    )
    parser.add_argument(
        "--right-ui",
        action="store_true",
        help="show MuJoCo's right side panel -- the joint/actuator controls -- at launch",
    )
    parser.add_argument(
        "--manual-control",
        action="store_true",
        help="drive the robot by hand: every controller plugin stops writing data.ctrl and the "
        "viewer's control sliders take over (implies --right-ui, where the sliders live)",
    )
    parser.add_argument(
        "--record",
        metavar="PATH",
        help="record MuJoCo state to this .mcap file, for later rendering with `roqsim render --state`. "
        "A path is required rather than defaulted: a recording is an artifact you will name again "
        "later, and a default would quietly overwrite the previous run's.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        metavar="N",
        help="seed the sensor noise, making the run reproducible (default: drawn and reported)",
    )
    parser.add_argument(
        "--run",
        dest="run_name",
        type=_run_name,
        default=None,
        metavar="NAME",
        help="name the run: with the seed it keys every draw, so the same seed and name repeat a "
        "run made by any driver (default: $ROQSIM_RUN, else #0)",
    )
    parser.add_argument(
        "--video",
        nargs="?",
        const=_DEFAULT_VIDEO,
        default=None,
        metavar="PATH",
        help=f"implies --record, and renders the recording when the run ends (default: "
        f"{_DEFAULT_VIDEO}). Encoded at --capture-fps, so 1 s of file is 1 s of sim time; other "
        "speeds are `roqsim render --state --speed`.",
    )
    parser.add_argument(
        "--video-size", default="960x540", metavar="WxH", help="video frame size (default: 960x540)"
    )
    parser.add_argument(
        "--capture-fps",
        default=DEFAULT_FPS,
        metavar="N",
        help=f"samples per SIMULATED second (default: {DEFAULT_FPS}); accepts a fraction like 500/17. "
        "Snapped onto the world's physics step grid.",
    )
    parser.add_argument(
        "--record-tracks",
        default=None,
        metavar="PATTERNS",
        help="narrow the recording's poses and joints channels to these bodies and joints: "
        "comma-separated <entity>/<body-or-joint> patterns (** for everything of an entity, * for "
        "one name segment) or bare names (default: every named body and joint; "
        f"${RECORD_TRACKS_VAR} when unset)",
    )
    parser.add_argument(
        "--record-exclude",
        default=None,
        metavar="PATTERNS",
        help="remove these bodies and joints from the poses and joints channels, same grammar as "
        f"--record-tracks; an exclude wins over an include (${RECORD_EXCLUDE_VAR} when unset)",
    )
    parser.add_argument(
        "--no-record-ticks",
        action="store_true",
        help="leave out the extra state samples a recording keeps at every tick of a rebuilt "
        "sensor (a camera), which a rebuild needs to give each frame at the moment the run drew "
        f"it (${RECORD_TICKS_VAR}=0 when unset)",
    )
    add_override_options(parser)
    add_renderer_option(parser)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    # A ROQSIM_* variable nothing reads would be ignored, and the run would look configured.
    try:
        env.check()
    except env.UnknownEnvironmentError as err:
        return exit_status.fail("roqsim sim", err)

    logging_setup.configure(verbose=args.verbose)

    # A recording is replayed, not simulated. The target's extension selects that, the way it already
    # selects a mesh here and a still or a video for `roqsim render`: nothing else hands `roqsim sim`
    # an .mcap, and one that is not a roqsim recording is refused by name when it is opened.
    if is_recording(args.target):
        return _replay(args, parser)

    pacing = args.pacing
    if pacing is not None and pacing not in ("realtime", "asap"):
        try:
            pacing = {"factor": float(pacing)}
        except ValueError:
            parser.error(f"invalid --pacing {pacing!r}")

    # Manual control needs the sliders, which live in the right panel and only exist in a window.
    # Headless would silently leave the robot with nobody driving it, so refuse rather than run it.
    if args.manual_control and args.headless:
        parser.error("--manual-control needs the viewer's control sliders; it can't run --headless")

    # --tf-namespace / --sim-control only mean anything with a bridge, so they imply one
    # rather than being silently ignored next to a world that publishes nothing.
    ros = args.ros or bool(args.tf_namespace) or args.sim_control
    transport = (
        {"ros": True, "tf_namespace": args.tf_namespace, "control": args.sim_control}
        if ros
        else None
    )

    # Adding a bridge and stripping one are opposite intents, and the order they would resolve in is
    # an implementation detail nobody should have to know. Refuse rather than pick a winner.
    if args.no_communication and ros:
        parser.error(
            "--no-communication contradicts --ros/--tf-namespace/--sim-control: pass one or the other"
        )

    try:
        control = _control_uri(args.control)
    except ValueError as err:
        parser.error(f"--control: {err}")

    try:
        engine = run(
            args.target,
            headless=args.headless,
            pacing=pacing,
            max_steps=args.steps,
            seconds=args.seconds,
            profile=args.profile,
            left_ui=args.left_ui,
            # The sliders live in the right panel, so manual control is useless without it.
            right_ui=args.right_ui or args.manual_control,
            manual_control=args.manual_control,
            # Files first, --set last (roqsim.override_options): the one merge every command
            # that answers about this run's world uses.
            overrides=overrides_from_options(args),
            record=args.record,
            capture_fps=args.capture_fps,
            record_tracks=args.record_tracks,
            record_exclude=args.record_exclude,
            record_ticks=False if args.no_record_ticks else None,
            video=args.video,
            video_size=args.video_size,
            seed=args.seed,
            run_name=args.run_name,
            transport=transport,
            no_transport=args.no_communication,
            control=control,
        )
    except (
        DisplayError,
        GLBackendError,
        RenderLimitError,
        ViewError,
        PluginError,
        ModelError,
        CaptureError,
        RecordingError,
    ) as err:
        return exit_status.fail("roqsim sim", err)
    # Said once already, by report_unfinished; the status is what a script reads.
    return exit_status.UNFINISHED if engine.ctx.unfinished else exit_status.OK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
