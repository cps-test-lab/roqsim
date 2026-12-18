"""Render a world, scene, model or mesh to an image, headless.

This is the *tool*; the rendering library it drives is :mod:`roqsim.rendering` (``FrameRenderer`` and the
camera maths). Same relationship ``roqsim.export_gltf`` has with ``roqsim export gltf``.

    roqsim render world.yaml --out top.png --view elevation=-85 distance=45
    roqsim render roqsim_assets:industrial_table --out table.png        # one model, auto-framed
    roqsim render roqsim_scenes:depot --no-ceiling --out room.png
    roqsim render tiago_pick:tiago_pick --focus parcel --out parcel.png
    roqsim render prop.obj --out prop.png                        # a raw mesh, pre-finalization
    roqsim render --state run.mcap --from onset --out clip.mp4    # a run, the whole scene from above
    roqsim render --state run.mcap --camera-path orbit.yaml --overlay clock --out clip.mp4
    roqsim render world.yaml --views views.yaml --images rgb,depth --out views/   # real cameras

``--views FILE`` draws a list of cameras, each a pose and pinhole intrinsics (a views file,
:mod:`roqsim.views`; ``roqsim views describe`` prints its conventions), into ``--out DIR``: per view
``<name>.png``, ``<name>.depth.npy`` and ``<name>.seg.png`` as ``--images`` asks (colour by default),
and one ``manifest.json``. It is a second camera grammar beside ``sim.view`` on purpose: a file of
fixed cameras with roll and a principal point, which ``sim.view`` cannot state. With ``--check`` it
says per view, on stderr, how it read the file, and draws nothing.

The positional argument takes the *same* shapes as ``roqsim sim`` (see :func:`roqsim.runner.config_for_input`)
plus one more: a raw mesh. ``roqsim sim`` refuses meshes on purpose -- loose geometry is not something you
can meaningfully simulate -- but rendering one is both harmless and useful, so it is accepted here and
wrapped in a preview scene (floor, light, its own baseColor texture).

Output type follows ``--out``'s extension, so stills and video need no mutually exclusive flags:
``.png``/``.jpg`` is one frame, ``.webm``/``.mp4``/``.mkv`` is video. Video needs a recording to animate
(``--state``), because a world on its own has exactly one frame.

With ``--state`` the world target becomes **optional** -- the recording's provenance names it, so a
caller need not repeat what the file already knows. Where the camera is comes from ``--camera``,
``--focus``/``--view`` or the camera the run was watched through, else the whole scene from above
(:class:`_VideoCamera`); ``--camera-path`` moves it along keyframes (:mod:`roqsim.camera_path`) and
``--overlay`` paints insets on the frames (:mod:`roqsim.render_overlays`).

``--set`` and ``--override`` are ``roqsim sim``'s own options (:mod:`roqsim.override_options`), so a
world is rendered as the run with those overrides would build it. With ``--state`` they may set only
``sim.view``, ``sim.renderer`` and ``sim.renderers``: the recorded world is rebuilt from its provenance,
and any other key is refused.

**Stdout is exactly one line of JSON** and nothing else, so a caller parses rather than scrapes. Progress
and diagnostics go to stderr.

Exit status (``roqsim.exit_status``): ``0`` rendered (or, with ``--check``, would render); ``2`` the
request is wrong -- a bad flag or value, a target or ``--state`` recording that does not resolve or
load, a camera or entity the world does not have; ``3`` no offscreen GL context, and the message names
the ``MUJOCO_GL`` backend to set; ``4`` the ``--state`` recording exists and cannot be read, or its
world cannot be rebuilt from its provenance. Every non-zero status comes with one
``roqsim render: ...`` line on stderr.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

from . import exit_status, logging_setup
from .capture import CaptureError
from .conditions import of_model as conditions_of_model
from .config import _VIEW_KEYS, PluginError, assignments_from_mapping, overrides_from_dotlist
from .exit_status import NO_GL
from .models import ModelError
from .override_options import add_override_options, add_renderer_option, overrides_from_options
from .presence import entity_root_ids
from .recording import RecordingError
from .render_api import RenderError as RendererError
from .rendering import (
    DEFAULT_RENDERER,
    FrameRenderer,
    GLBackendError,
    RenderLimitError,
    check_gl_backend,
    draws_with_gl,
    focus_camera,
)
from .viewer import GL_HELP, DisplayError, ViewError

log = logging.getLogger(__name__)

#: Extensions this tool writes a single frame to. A video extension needs ``--state``: a world on its
#: own has exactly one frame, so asking for a video of it is a mistake worth naming.
_IMAGE_EXT = (".png", ".jpg", ".jpeg")
_VIDEO_EXT = (".webm", ".mp4", ".mkv")

#: What ``--from`` accepts instead of a number: start where the run first moves. Resolved against
#: the recording by :func:`roqsim.motion.motion_onset`, because a run recorded from a live stack
#: opens with the robot standing still while its nodes come up.
ONSET = "onset"

_DEFAULT_OUT = "render.png"
_DEFAULT_SIZE = "960x540"

#: Container -> ffmpeg encoder arguments. Measured on 250 frames at 960x540 of rendered-scene-like
#: content, and the result contradicts the usual assumption: **VP9 at ``-deadline realtime -cpu-used 8``
#: costs 3.2x less CPU than VP8** (1.34 s vs 4.26 s) because libvpx's VP8 realtime path parallelises
#: poorly, while VP8 actually compresses slightly *better* at those settings (0.31 vs 0.44 MB). VP9's
#: compression edge only appears at ``-deadline good``, which costs 4.4x the CPU -- the wrong trade.
#: x264 is both fastest and smallest (0.36 s, 0.09 MB) and gets a fragmented MP4 so a killed encode
#: still leaves a playable prefix.
_ENCODERS = {
    ".webm": [
        "-c:v",
        "libvpx-vp9",
        "-crf",
        "34",
        "-b:v",
        "0",
        "-deadline",
        "realtime",
        "-cpu-used",
        "8",
    ],
    ".mp4": [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "26",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+frag_keyframe+empty_moov",
    ],
    ".mkv": ["-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p"],
}


class RenderError(RuntimeError):
    """``roqsim render`` cannot produce the image it was asked for (see the message)."""


class RenderGLError(RenderError):
    """No GL context to render with: the message names the ``MUJOCO_GL`` backend to set."""

    exit_status = NO_GL


def parse_size(text: str) -> tuple[int, int]:
    """``"960x540"`` -> ``(960, 540)``. Even in both dimensions, because ``yuv420p`` needs it.

    Rounding up rather than refusing an odd size: the caller asked for a picture, not for a lecture
    about chroma subsampling, and a one-pixel difference is not what they were expressing.
    """
    try:
        w_text, h_text = text.lower().split("x")
        width, height = int(w_text), int(h_text)
    except ValueError as err:
        raise RenderError(f"--size {text!r}: expected WxH, e.g. 960x540") from err
    if width < 16 or height < 16:
        raise RenderError(f"--size {text!r}: both dimensions must be at least 16")
    return width + (width & 1), height + (height & 1)


def _is_number(token: str) -> bool:
    """True when ``token`` is a bare number, which in a ``--view`` list can only be a vector element."""
    try:
        float(token)
    except ValueError:
        return False
    return True


def _rejoin_split_vectors(pairs: list[str]) -> list[str]:
    """Fold a bare number back onto the pair before it: ``["lookat=-3.2", "-1.3", "1.9"]`` -> one pair.

    ``--view lookat=-3.2 -1.3 1.9`` is a natural way to write a three-vector, and the shell hands it to
    argparse as three tokens (the negative ones arrive at all only because argparse lets number-shaped
    tokens be values rather than flags). A bare *non*-number token is left alone, so it still reaches the
    KEY=VALUE error below -- that one is the greedy-nargs-ate-the-target case, a different mistake with a
    different fix.
    """
    joined: list[str] = []
    for token in pairs:
        if joined and "=" not in token and _is_number(token):
            joined[-1] += f" {token}"
        else:
            joined.append(token)
    return joined


def view_overrides(pairs: list[str] | None) -> dict:
    """Turn ``["azimuth=90", "lookat=1,2,0"]`` into ``{"sim": {"view": {...}}}``.

    A vector value may be written comma-separated (``lookat=1,2,0``) or space-separated (MJCF's
    spelling, ``lookat="1 2 0"``, split by the shell or not); both end up as three numbers.

    Deliberately sugar over the same override path ``--set`` uses, so ``sim.view`` has exactly one
    validator and one vocabulary: unknown keys are rejected by :func:`roqsim.config.load_config` with the
    identical message a world YAML gets, and there is no second camera grammar to keep in step. Keys are
    checked here too, before any file is opened, so a typo fails in a millisecond rather than after a
    world compiles.
    """
    if not pairs:
        return {}
    pairs = _rejoin_split_vectors(pairs)
    unknown = sorted({p.split("=", 1)[0].strip() for p in pairs if "=" in p} - set(_VIEW_KEYS))
    if unknown:
        raise RenderError(
            f"--view: unknown key(s) {', '.join(unknown)}; --view sets the camera only "
            f"({', '.join(sorted(_VIEW_KEYS))}), the same keys a world's sim.view accepts."
        )
    bad = [p for p in pairs if "=" not in p]
    if bad:
        # The likely cause is a greedy --view eating the positional target, so name that rather than
        # only restating the grammar.
        raise RenderError(
            f"--view {bad[0]!r}: expected KEY=VALUE, e.g. --view azimuth=90. If that was meant to be "
            "the thing to render, put it before the flag: roqsim render <target> --view ..."
        )
    view = overrides_from_dotlist(pairs)
    if isinstance(lookat := view.get("lookat"), str):
        # A three-vector arrives written either way: `lookat=1,2,0` is how it goes on a command line and
        # what the world YAML's own `[0, 0.4, 0.9]` suggests, while `lookat="-3.2 -1.3 1.9"` is MJCF's
        # spelling and the one a caller reaches for after reading a pose off a previous render. YAML
        # reads both as a single scalar string, so both are re-read as numbers here, in the sugar layer,
        # and the value arriving at sim.view is the list it was meant to be. Anything still malformed is
        # left alone for the single sim.view validator to reject, which quotes the text as it was typed.
        with contextlib.suppress(ValueError):
            view["lookat"] = [float(n) for n in lookat.strip(" []").replace(",", " ").split()]
    return {"sim": {"view": view}}


def is_mesh(target: str) -> bool:
    """True when ``target`` names a raw mesh file, which needs the preview-scene branch."""
    from .runner import _MESH_EXT

    return Path(target).suffix.lower() in _MESH_EXT


def mesh_scene(mesh_path: str) -> tuple[mujoco.MjModel, mujoco.MjvCamera]:
    """Compile a raw mesh into a lit, grounded preview scene and frame a 3/4 camera on it.

    Delegates the scene build to :func:`roqsim.mesh_preview.build_mesh_scene`, which owns the parts that
    are not obvious: shell inertia (a decimated import can have flipped faces, giving a near-zero
    volume that fails the default volume-based inertia) and wiring the sibling ``.mtl``'s ``map_Kd``
    baseColor PNG, since MuJoCo never reads textures from an OBJ/MTL itself.
    """
    from .mesh_preview import build_mesh_scene

    model = build_mesh_scene(mesh_path)
    mid = model.mesh("prop").id
    adr, num = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
    verts = model.mesh_vert[adr : adr + num]
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = ((lo + hi) / 2).tolist()
    cam.distance = float(np.linalg.norm(hi - lo)) * 1.6 + 0.5
    cam.azimuth, cam.elevation = 45.0, -20.0
    return model, cam


def tilt_preview_light(model, data) -> int:
    """Tilt a straight-down light off vertical for a MODEL PREVIEW. Returns how many were moved.

    A model shown by itself is welded into ``empty_room``, whose single ceiling light points straight
    down -- which is the worst case for shadow-mapped rendering of a robot, because a robot's outer
    walls are vertical and therefore parallel to the light. MuJoCo's shadow bias is fixed, and a thin
    closed visual shell (a bumper, a body cover) is thinner than one shadow texel once the shadow map
    is stretched over a room, so the shell's far face shadows its own near face: the surface comes out
    combed with dark streaks that read as a defect in the mesh.

    Measured, so the cheaper-looking knobs are not tried again: ``shadowclip`` changes nothing (it
    clips depth, not the footprint) and resolution barely helps -- at ``shadowsize`` 16384, a 1 GB
    depth texture, the streaks are still there. Tilting keeps the contact shadow that tells a viewer
    whether a part is floating, and lights form better than a top-down lamp does.

    It is HALF the fix, not all of it: the tilt removes the streaks that run down a shell's flank, but
    the shadow map still combs the terminator itself, where the surface turns away from the light and
    no fixed bias can cover a texel's depth spread. :func:`fill_preview_self_shadows` handles that
    half, so this one does not claim to remove the artefact outright.

    PREVIEWS ONLY. In a world, that light is the world's own lighting and a campaign's images depend
    on it; this is why the fix lives here and not in the world definition.
    """
    tilted = 0
    for i in range(model.nlight):
        direction = np.asarray(model.light_dir[i], dtype=float)
        norm = float(np.linalg.norm(direction))
        # Within ~8 degrees of straight down. A light the world aimed deliberately is left alone.
        if norm == 0.0 or -direction[2] / norm < 0.99:
            continue
        height = float(model.light_pos[i][2])
        offset = 0.8 * height  # ~40 deg above the horizon, still inside the room's walls
        model.light_pos[i] = [offset, -offset, height]
        aim = -np.asarray(model.light_pos[i], dtype=float)
        model.light_dir[i] = aim / np.linalg.norm(aim)
        tilted += 1
    if tilted:
        mujoco.mj_forward(model, data)  # the renderer reads data.light_xpos/xdir, not the model's
    return tilted


#: Preview lighting split (see :func:`fill_preview_self_shadows`). The shadow-casting room light keeps
#: enough diffuse to cast a readable contact shadow; the headlight carries the modelling light. Public
#: because the thumbnail renderer builds its own preview scene and must light it the same way -- a
#: thumbnail and `roqsim render` are supposed to be the same picture.
PREVIEW_HEADLIGHT_DIFFUSE = 0.85
PREVIEW_HEADLIGHT_AMBIENT = 0.20
PREVIEW_LIGHT_DIFFUSE = 0.35
PREVIEW_LIGHT_AMBIENT = 0.30


def fill_preview_self_shadows(model) -> None:
    """Move a MODEL PREVIEW's modelling light into the headlight, leaving the room light to cast.

    The second half of the preview shadow fix (:func:`tilt_preview_light` is the first). Where a robot's
    surface turns away from the tilted room light, the shadow map combs the terminator into a ragged
    white/grey border that reads as two meshes intersecting. It is not the meshes: hiding a robot's
    visual geometry and rendering only its primitive collision capsules reproduces the same border, and
    the border disappears entirely with ``castshadow`` off.

    MuJoCo 3.11 exposes no shadow bias, and the knobs it does expose do not reach this: ``shadowclip``
    is inert, ``shadowsize`` 16384 only thins the comb, and ``shadowscale``, the spot cutoff and the
    light distance each trade the comb for a blockier or dimmer shadow. What works is denying the
    shadow map the contrast it needs to show: the headlight is attached to the camera and casts no
    shadow, so lighting the model with it and leaving the room light only strong enough to darken the
    floor puts the acne band on an already-lit surface. Measured on xarm7, terminator contrast 0.72 ->
    0.28, with the contact shadow intact.

    Worst on a matte pure-white robot (xarm7, m1013), where the lit side saturates and the shadowed
    side has nothing but ambient to fall back on.

    PREVIEWS ONLY, and only for lights :func:`tilt_preview_light` recognised as the built-in room's --
    a world that aimed its own lights owns its own look.
    """
    model.vis.headlight.diffuse = [PREVIEW_HEADLIGHT_DIFFUSE] * 3
    model.vis.headlight.ambient = [PREVIEW_HEADLIGHT_AMBIENT] * 3
    for i in range(model.nlight):
        if not model.light_castshadow[i]:
            continue
        model.light_diffuse[i] = [PREVIEW_LIGHT_DIFFUSE] * 3
        model.light_ambient[i] = [PREVIEW_LIGHT_AMBIENT] * 3


def reset_to_home(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Pose ``data`` at the model's ``home`` keyframe when it has one, else ``qpos0``; then forward.

    For an articulated robot the two are very different and ``qpos0`` is often not a pose anyone would
    recognise -- the TIAGo Pro's arms stick straight out in front of it at ``qpos0``. Rendering what the
    model actually spawns as is what a person expects, and it is what ``make thumbnails`` already does,
    so sharing this keeps a model's thumbnail and its ``roqsim render`` output identical.
    """
    home = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if home >= 0:
        mujoco.mj_resetDataKeyframe(model, data, home)
    mujoco.mj_forward(model, data)


def _entity_bodies(model: mujoco.MjModel, ctx, names: list[str]) -> list[int]:
    """Body ids for ``--focus`` names, resolved as an entity first and then as a plain body name.

    An entity gives each of its root bodies (:func:`roqsim.presence.entity_root_ids`), so a walker
    is framed limbs and all."""
    ids: list[int] = []
    missing: list[str] = []
    for name in names:
        entity = ctx.entities.get(name) if ctx is not None else None
        if entity is not None and entity.body:
            try:
                ids.extend(entity_root_ids(model, entity))
            except RuntimeError:  # it names a body this model lacks
                missing.append(name)
            continue
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            missing.append(name)
        else:
            ids.append(bid)
    if missing:
        known = sorted(ctx.entities.names()) if ctx is not None else []
        hint = f" Known entities: {', '.join(known)}." if known else ""
        raise RenderError(f"--focus: no entity or body named {', '.join(missing)}.{hint}")
    return ids


def resolve_camera(
    model, data, ctx, view: dict | None, focus: list[str] | None, aspect: float, *, preview: bool
):
    """The camera for one frame: ``--focus`` search, else whatever the viewer would have used.

    A still's version of :func:`_resolve_camera`: the tracking state is brought current once and
    then dropped, so a chase camera's still shows the same angle behind the robot its video would.
    """
    cam, tracking, shim = _resolve_camera(model, data, ctx, view, focus, aspect, preview=preview)
    if tracking is not None:
        tracking.update(shim)
    return cam


def _resolve_camera(
    model, data, ctx, view: dict | None, focus: list[str] | None, aspect: float, *, preview: bool
):
    """``(camera, tracking, shim)``: the camera, and the per-frame state a tracked view needs.

    The no-focus branch hands a :class:`_CamShim` to :func:`roqsim.viewer.setup_camera`, so this inherits
    the *whole* ``sim.view`` surface -- a ``track`` target, ``follow_heading``, and the single-model
    preview framing -- rather than reimplementing any of it. A second implementation of ``sim.view`` is
    the drift the frozen key set exists to prevent.

    ``tracking`` is the :class:`roqsim.viewer.TrackingCamera` behind a ``track`` view, or ``None``. A
    caller drawing frames calls its ``update(shim)`` after each sample is posed, exactly as the live
    loop does; that is what turns ``follow_heading`` from a flag into a camera that rides behind the
    robot. Without it a tracked render would follow the robot's position but never its heading.

    With ``--focus``, the occlusion search picks the base camera and the world's stated keys are then
    applied on top, which is what makes ``--view`` win per key with no precedence logic of its own.
    """
    from .viewer import apply_view, setup_camera

    shim = _CamShim(_default_free(model))
    if focus:
        shim.cam = focus_camera(model, data, _entity_bodies(model, ctx, focus), aspect=aspect)
        apply_view(shim, view)
        return shim.cam, None, shim
    if ctx is None:  # a mesh preview has no engine context, so no sim.view to honour
        apply_view(shim, view)
        return shim.cam, None, shim
    tracking = setup_camera(shim, view, ctx, preview=preview)
    return shim.cam, tracking, shim


def _default_free(model: mujoco.MjModel) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    return cam


class _CamShim:
    """The three members :func:`roqsim.viewer.apply_view` touches, backed by a plain ``MjvCamera``.

    Lets the headless path reuse the viewer's own ``sim.view`` handling -- including ``track``, which
    ``mjv_updateScene`` honours on the struct -- instead of reimplementing it here. A second
    implementation of ``sim.view`` is exactly the kind of drift the frozen key set exists to prevent.
    """

    def __init__(self, cam: mujoco.MjvCamera) -> None:
        self.cam = cam

    def lock(self):
        import contextlib

        return contextlib.nullcontext()

    def sync(self) -> None:
        pass


def _disable_ceiling(cfg) -> bool:
    """Turn off the world's ``ceiling`` plugin if it has one. Returns whether anything changed.

    Applied to the *parsed* config rather than as a ``--set`` override, because an override that
    matches no component is refused -- correct for ``--set`` (a typo there would otherwise be a
    silent no-op) but wrong for a convenience flag whose intent a ceiling-less world already
    satisfies. Failing there also produced a genuinely hostile message: the refusal lists what the
    document has, which for a populated scene is several hundred names.

    Sets the plugin's own ``keep``, not the reserved ``enabled:`` sibling: this plugin opens the roof
    by *removing* geometry, so turning the component off would leave the ceiling standing.
    """
    changed = False
    for spec in cfg.plugins:
        if spec.ref == "ceiling" or spec.name == "ceiling":
            spec.config["keep"] = False
            changed = True
    return changed


def _preflight(out: Path, size: tuple[int, int], *, check: bool = False) -> None:
    """Refuse now, before any world compiles, what would otherwise fail minutes later.

    ``check`` keeps this side-effect-free: a dry run must not create the output directory it was only
    asked to validate.
    """
    suffix = out.suffix.lower()
    if suffix not in _IMAGE_EXT + _VIDEO_EXT:
        raise RenderError(
            f"--out {out.name}: unknown extension {suffix or '(none)'}. Images: "
            f"{', '.join(_IMAGE_EXT)}; video: {', '.join(_VIDEO_EXT)}."
        )
    parent = out.parent if str(out.parent) else Path()
    if not check:
        parent.mkdir(parents=True, exist_ok=True)
    elif not parent.exists():
        return  # nothing more to check about a directory a real run would create
    if not os.access(parent, os.W_OK):
        raise RenderError(f"--out {out}: {parent} is not writable")
    if suffix in _VIDEO_EXT and shutil.which("ffmpeg") is None:
        raise RenderError(
            f"--out {out.name} is a video and ffmpeg is not on PATH. Install it "
            "(apt install ffmpeg), or render a still to a .png."
        )
    # Asked of the backend mujoco actually bound, not of DISPLAY. The two are unrelated -- a
    # container image can export DISPLAY=:0 with no X server behind it, which is exactly how a
    # `not has_display()` check lets a doomed render through -- and MUJOCO_GL cannot be
    # trusted either, since it is read once during `import mujoco` and may have been set after.
    try:
        check_gl_backend()
    except GLBackendError as err:
        raise RenderGLError(
            f"{err}\n  (Set MUJOCO_GL=egl for a GPU, or MUJOCO_GL=osmesa for CPU-only.)"
        ) from err
    if size[0] < 16 or size[1] < 16:  # pragma: no cover - parse_size already refuses this
        raise RenderError(f"--size {size[0]}x{size[1]}: too small to render")


def build_target(
    target: str,
    overrides: dict | None,
    *,
    no_ceiling: bool = False,
    skip_unloadable: bool = True,
    world_model: dict | None = None,
):
    """Compile ``target`` and return ``(model, data, ctx, view, camera_or_None)``.

    A mesh short-circuits to the preview scene (no engine, no plugins, no ``sim.view``); everything else
    goes through the same dispatch and the same plugin build as ``roqsim sim``, minus the transport
    plugins a preview engine leaves out, so a world renders exactly as it simulates.

    ``skip_unloadable`` also leaves out any ref this environment cannot resolve, with a warning naming
    it (see :class:`roqsim.engine.Engine`), so a world renders without its third-party transport
    installed. Pass ``skip_unloadable=False`` to refuse such a ref instead.

    The engine is returned set up, as ``ctx.engine``, and the caller shuts it down; a failure before
    the return shuts it down here.

    ``world_model`` is a recording's resolved component tree (:meth:`roqsim.config.SimConfig.as_record`).
    When given, the config is READ from it rather than resolved from ``target`` and ``overrides`` --
    so a recording renders the components that ran, whatever has happened to the override grammar
    since. ``target`` is still used for the assets those components name.
    """
    if is_mesh(target):
        model, cam = mesh_scene(target)
        data = mujoco.MjData(model)
        reset_to_home(model, data)
        return model, data, None, None, cam

    from .engine import Engine
    from .runner import config_for_input

    if world_model is not None:
        from .config import SimConfig

        cfg = SimConfig.from_record(world_model)
    else:
        cfg = config_for_input(target, overrides)
    if no_ceiling:
        _disable_ceiling(cfg)
    from .runner import is_model_ref

    engine = Engine(cfg, preview=True, skip_unloadable=skip_unloadable)
    with contextlib.ExitStack() as stack:
        stack.enter_context(engine)
        engine.reset()
        reset_to_home(engine.ctx.model, engine.ctx.data)
        if is_model_ref(target) and tilt_preview_light(engine.ctx.model, engine.ctx.data):
            # Only when the tilt recognised the built-in room's light: a world that aimed its own
            # keeps them.
            fill_preview_self_shadows(engine.ctx.model)
        # Keep the engine reachable: a sensor replay has to run the plugins' post_step, and
        # rebuilding the world a second time to get at them would be both slow and a chance for the
        # two to diverge.
        engine.ctx.engine = engine
        stack.pop_all()
    return engine.ctx.model, engine.ctx.data, engine.ctx, cfg.view, None


def render_target(
    target: str | None = None,
    out: str | Path = _DEFAULT_OUT,
    *,
    size: str | tuple[int, int] = _DEFAULT_SIZE,
    view: list[str] | None = None,
    focus: list[str] | None = None,
    camera: str | None = None,
    no_ceiling: bool = False,
    overrides: dict | None = None,
    check: bool = False,
    state: str | Path | None = None,
    at: float | None = None,
    start: float | None = None,
    stop: float | None = None,
    fps: str | None = None,
    speed: float | None = None,
    geomgroup: list[int] | None = None,
    camera_path=None,
    overlays: list | None = None,
) -> dict:
    """Render ``target`` (or a recording) to ``out`` and return the result record the CLI prints.

    The one entry point every caller shares -- the CLI, the MCP tool (via a subprocess) and
    ``render_thumbnails`` -- so a model looks the same however it was asked for.

    ``at``/``start``/``stop`` take seconds or a named moment (``"onset"``, ``"onset+2.5"``);
    ``camera_path`` a :class:`roqsim.camera_path.CameraPath` or what ``--camera-path`` takes;
    ``overlays`` a list of overlay specs as ``--overlay`` takes them (see :mod:`roqsim.render_overlays`).
    """
    from .camera_path import CameraPath, CameraPathError, parse_moment
    from .render_overlays import OverlayError, build_overlays

    out = Path(out)
    width, height = parse_size(size) if isinstance(size, str) else size
    _preflight(out, (width, height), check=check)
    video = out.suffix.lower() in _VIDEO_EXT
    if video and not state:
        raise RenderError(
            f"--out {out.name} is a video, which needs a recording to animate: pass "
            "--state run.mcap. A world on its own has exactly one frame."
        )
    if not state and not target:
        raise RenderError(
            "nothing to render: give a world/scene/model/mesh, or --state a recording."
        )
    if not state and (at is not None or start is not None or stop is not None):
        raise RenderError("--at/--from/--to select a moment in a recording, so they need --state.")
    if at is not None and (start is not None or stop is not None):
        raise RenderError(
            "--at picks one moment and --from/--to pick a range; use one or the other."
        )
    if camera and (view or focus):
        raise RenderError(
            "--camera renders through a fixed MJCF camera, which owns its own pose, so it cannot be "
            "combined with --view or --focus."
        )
    try:
        at, start, stop = (parse_moment(m) if m is not None else None for m in (at, start, stop))
        if camera_path is not None and not isinstance(camera_path, CameraPath):
            camera_path = CameraPath.from_arg(str(camera_path))
    except CameraPathError as err:
        raise RenderError(str(err)) from None
    if camera_path is not None:
        if not state:
            raise RenderError(
                "--camera-path moves the camera through a recording, so it needs --state."
            )
        if camera:
            raise RenderError(
                "--camera renders through a fixed MJCF camera, which owns its own pose, so a "
                "--camera-path cannot move it. Use --view or --focus for the base camera."
            )
    if state and overrides:
        # A recording's model is the one its provenance names, so only how it is drawn can be
        # changed over it -- the camera, and the renderer and its settings (see
        # _render_recording). Anything else would be accepted and do nothing.
        ignored = sorted(
            ".".join(a.path)
            for a in assignments_from_mapping(overrides)
            if a.path[:2] not in DRAWING_OVERRIDES
        )
        if ignored:
            raise RenderError(
                f"--state rebuilds the recorded world from its provenance, so an override other "
                f"than how it is drawn ({', '.join('.'.join(p) for p in DRAWING_OVERRIDES)}) "
                f"cannot change it: {', '.join(ignored)}."
            )
    # Built before any world compiles: a misspelt overlay fails in milliseconds, not after the build.
    try:
        overlays = build_overlays(overlays, width, height, state=state)
    except OverlayError as err:
        raise RenderError(str(err)) from None

    merged = dict(overrides or {})
    for key, value in view_overrides(view).items():
        merged[key] = {**merged.get(key, {}), **value} if isinstance(value, dict) else value

    if state:
        from .recording import open_recording

        with open_recording(state) as rec:
            return _render_recording(
                rec,
                target,
                out,
                (width, height),
                merged,
                view,
                focus,
                camera,
                no_ceiling,
                check,
                at,
                start,
                stop,
                fps,
                speed,
                video,
                geomgroup,
                camera_path=camera_path,
                overlays=overlays,
            )

    with contextlib.ExitStack() as stack:
        # --no-ceiling is applied to the parsed config, not merged in here; see _disable_ceiling.
        model, data, ctx, world_view, fixed_cam = build_target(
            target, merged or None, no_ceiling=no_ceiling
        )
        if ctx is not None:
            stack.callback(ctx.engine.shutdown)
        cam = _pick_camera(
            model, data, ctx, world_view, focus, camera, fixed_cam, target, width, height
        )

        record = _base_record(out, width, height, model, cam)
        if overlays:
            record["overlays"] = [o.name for o in overlays]
        if check:
            record["rendered"] = False
            return record
        _render_one(
            model,
            data,
            cam,
            width,
            height,
            out,
            geomgroup,
            overlays=overlays,
            choice=renderer_choice(ctx),
        )
        record["rendered"] = True
        return record


def _pick_camera(model, data, ctx, world_view, focus, camera, fixed_cam, target, width, height):
    if camera:
        return _fixed_camera(model, camera)
    if fixed_cam is not None:
        return fixed_cam
    from .runner import is_model_ref

    return resolve_camera(
        model,
        data,
        ctx,
        world_view,
        focus,
        width / height,
        preview=bool(target) and is_model_ref(target),
    )


def _base_record(out: Path, width: int, height: int, model, cam) -> dict:
    return {
        "path": str(out.resolve()),
        "width": width,
        "height": height,
        "nbody": int(model.nbody),
        "ngeom": int(model.ngeom),
        "camera": _camera_record(cam),
        # How the world loaded (an unbaked world drawn without its bake, say), read from the model
        # it was drawn from, so the image's record says it (roqsim.conditions).
        "conditions": conditions_of_model(model),
    }


#: The ``sim`` keys an override may set over a recording: how it is drawn, never what it holds.
DRAWING_OVERRIDES = (("sim", "view"), ("sim", "renderer"), ("sim", "renderers"))


def _clip_planes(camera_path) -> dict:
    """The renderer's own near plane where a camera path states one (``near:``)."""
    near = getattr(camera_path, "near", None)
    return {} if near is None else {"near": near}


def renderer_choice(ctx, overrides: dict | None = None) -> dict:
    """The renderer the world chose (``sim.renderer`` and its block), as FrameRenderer takes it.

    A render draws through the world's renderer, as its cameras do; a bare mesh or model, which has
    no world, through MuJoCo's. *overrides* (``--renderer``, ``--set sim.renderers...``) are laid
    over the world's choice: a recording is rebuilt from its own world, which never saw them.
    """
    sim = (overrides or {}).get("sim") or {}
    service = getattr(ctx, "render", None)
    if service is None and not sim:
        return {}
    name = sim.get("renderer") or (service.default_renderer if service else DEFAULT_RENDERER)
    settings = dict(service.settings.get(name, {})) if service else {}
    settings.update((sim.get("renderers") or {}).get(name) or {})
    # The world's directory, which a file its renderer's settings name is resolved against.
    base_dir = getattr(service, "base_dir", None) if service else None
    return {"renderer": name, "settings": settings, "base_dir": base_dir}


def open_frame_renderer(model, width: int, height: int, **kwargs) -> FrameRenderer:
    """A :class:`FrameRenderer`, its failure to open told in its renderer's terms.

    MuJoCo's renderer failing to open is a GL failure (no context, a wrong backend), and gets the
    guidance for that; any other renderer's failure -- a socket server that never answered -- is
    its own, and says so.
    """
    name = kwargs.get("renderer") or DEFAULT_RENDERER
    try:
        return FrameRenderer(model, width, height, **kwargs)
    except RenderLimitError:
        raise
    except Exception as err:  # noqa: BLE001 - any GL init failure maps to the same guidance
        if draws_with_gl(name):
            raise RenderGLError(GL_HELP.format(err=err)) from err
        raise RenderError(f"renderer {name!r} could not open: {err}") from err


def _render_one(
    model,
    data,
    cam,
    width: int,
    height: int,
    out: Path,
    geomgroup=None,
    *,
    overlays=None,
    sim_time: float = 0.0,
    choice: dict | None = None,
) -> None:
    frame = open_frame_renderer(
        model, width, height, camera=cam, geomgroup=geomgroup, **(choice or {})
    )
    try:
        from PIL import Image

        pixels = frame.render(data)
        if overlays:
            from .render_overlays import apply_all

            pixels = apply_all(overlays, pixels, sim_time)
        Image.fromarray(pixels).save(out)
    finally:
        frame.close()


def _render_recording(
    rec,
    target,
    out,
    size,
    merged,
    view,
    focus,
    camera,
    no_ceiling,
    check,
    at,
    start,
    stop,
    fps,
    speed,
    video,
    geomgroup=None,
    *,
    camera_path=None,
    overlays=None,
):
    """Render one moment, or a range, from the recording *rec*; its world is its provenance's."""
    from .camera_path import CameraPathError, Moment

    width, height = size
    stated_view = (merged or {}).get("sim", {}).get("view")
    # The default view of a run is the whole scene from above, which a roof would hide. So a
    # recording rendered with no camera of its own -- none stated here, none recorded with it --
    # loses its ceiling. A stated camera keeps the world as it is: whoever aimed it can add
    # --no-ceiling, and a view from inside the room wants the roof there.
    framed = bool(camera or focus or view or stated_view or rec.has_camera)
    if not framed:
        log.info(
            "no camera stated and none recorded: the whole scene from above%s "
            "(--view/--focus/--camera frame it otherwise)",
            ", ceiling removed" if rec.has_ceiling and not no_ceiling else "",
        )
        no_ceiling = no_ceiling or rec.has_ceiling
    model, ctx = rec.build(target, no_ceiling=no_ceiling)
    # The world's own sim.view is the baseline a stated --view merges over, so `--view azimuth=10`
    # on a world that tracks its robot still tracks. --camera/--focus win over it; with nothing
    # stated at all the scene default above applies instead (see _VideoCamera).
    world_view = rec.view
    # A live render gets --view through the world config, which is loaded with `merged`. A recording
    # rebuilds its world from its own provenance instead and never sees those overrides, so they are
    # applied to the baseline here -- without this the flag is accepted and silently does nothing.
    # Only the camera keys are taken: a recording's model must stay the one its provenance names.
    if stated_view:
        world_view = {**(world_view or {}), **stated_view}

    # Every named moment -- `--from onset`, `--at onset+5`, a keyframe at `onset-1` -- resolves
    # against the one table, so the onset is found once however many places ask for it.
    wanted = {m.name for m in (at, start, stop) if isinstance(m, Moment)}
    if camera_path is not None:
        wanted |= camera_path.moments
    moments = {}
    onset = None
    if ONSET in wanted:
        from .motion import MotionError, motion_onset

        try:
            onset = motion_onset(rec, model=model)
        except MotionError as err:
            raise RenderError(f"onset: {err}") from None
        if not onset.moved:
            raise RenderError(
                f"onset: nothing in {rec.path} ever moves. Its fastest {onset.kind} motion "
                f"peaks at {max(onset.peaks.values(), default=0.0):.4g}, under the "
                f"{min(onset.thresholds.values(), default=0.0):.4g} it would have to sustain. "
                "Use a time instead, or pick a run that moved."
            )
        moments[ONSET] = onset.time
        log.info(
            "onset: first %s motion at t=%.3f s (%s); '%s' is %.3f s",
            onset.kind,
            onset.detected,
            onset.channel,
            ONSET,
            onset.time,
        )
    try:
        at, start, stop = (
            m.resolve(moments) if isinstance(m, Moment) else m for m in (at, start, stop)
        )
        if camera_path is not None and not camera_path.anchored:
            camera_path = camera_path.anchor(moments)
    except CameraPathError as err:
        raise RenderError(str(err)) from None

    if check:
        record = rec.describe()
        record.update(
            {"out": str(out.resolve()), "width": width, "height": height, "rendered": False}
        )
        if onset is not None:
            record["onset"] = onset.as_record()
        if camera_path is not None:
            record["camera_path"] = camera_path.describe()
        if overlays:
            record["overlays"] = [o.name for o in overlays]
        return record

    if video:
        record = _render_video(
            rec,
            model,
            ctx,
            out,
            size,
            view,
            focus,
            camera,
            start,
            stop,
            fps,
            speed,
            world_view,
            geomgroup,
            camera_path=camera_path,
            overlays=overlays,
            scene=not framed,
            choice={**renderer_choice(ctx, merged), **_clip_planes(camera_path)},
        )
        if onset is not None:
            record["onset"] = onset.as_record()
        return record

    sample = rec.at(at)
    if at is None:
        # Say which moment this is: "the last sample" is a choice the caller did not make, and they would
        # otherwise have to infer it from the JSON. Stderr, so stdout stays a clean machine contract.
        _t0, t1 = rec.span
        log.info(
            "rendering the LAST of %d samples (t=%.3f s of %.3f); use --at T for another moment",
            len(rec),
            sample.sim_time,
            t1,
        )
    cam = _VideoCamera(
        model,
        ctx,
        world_view,
        view,
        focus,
        camera,
        width,
        height,
        path=camera_path,
        scene=not framed,
    ).for_sample(sample)
    record = _base_record(out, width, height, model, cam)
    record.update(rec.at_record(at, sample))
    _render_one(
        model,
        sample.data,
        cam,
        width,
        height,
        out,
        geomgroup,
        overlays=overlays,
        sim_time=sample.sim_time,
        choice={**renderer_choice(ctx, merged), **_clip_planes(camera_path)},
    )
    record["rendered"] = True
    if onset is not None:
        record["onset"] = onset.as_record()
    if camera_path is not None:
        record["camera_path"] = camera_path.describe()
    if overlays:
        record["overlays"] = [o.name for o in overlays]
    return record


class _VideoCamera:
    """The camera for each sample of a recording: chosen once, kept current per frame.

    The choice is the same for a still and a video: ``--camera`` (a fixed MJCF camera), else
    ``--focus``/``--view``, else the camera the run was watched through. Following the recorded
    camera is what makes a replay show *what the person was looking at*, mouse drags and arrow-key
    flight included -- something no live encoder could offer, since it could only ever have captured
    one camera.

    With none of those (``scene``), a recording gets the **whole scene from above**
    (:func:`roqsim.rendering.scene_camera`): everything in the world, as close as the field of view
    allows, at MuJoCo's default orbit. Not the world's ``sim.view``,
    which is the windowed runner's opening camera -- framed for a person about to fly it, and the
    worlds that state one say so -- rather than for a clip of the run.

    What is per frame: a ``track`` view's :class:`roqsim.viewer.TrackingCamera` is built once and its
    ``update`` runs after every sample is posed, so ``follow_heading`` rides behind the robot as it
    does in the window; and a :class:`roqsim.camera_path.CameraPath`, if given, writes its keys for
    the sample's time on top of whichever base was chosen.
    """

    def __init__(
        self,
        model,
        ctx,
        world_view,
        view,
        focus,
        camera,
        width,
        height,
        path=None,
        *,
        scene: bool = False,
    ):
        self.model, self.ctx, self.world_view = model, ctx, world_view
        self.view, self.focus = view, focus
        self.aspect = width / height
        self.path = path
        self.scene = scene
        self.fixed = _fixed_camera(model, camera) if camera else None
        self.cam = self.tracking = self.shim = None

    @property
    def explicit(self) -> bool:
        return bool(self.focus or self.view)

    def for_sample(self, sample):
        if self.fixed is not None:
            return self.fixed
        if not self.explicit and sample.camera is not None:
            cam = sample.camera  # a fresh struct per sample: the recorded flight
            if self.path is not None:
                self.path.apply(cam, sample.sim_time)
            return cam
        if self.cam is None and self.scene:
            from .rendering import scene_camera

            self.cam = scene_camera(self.model, sample.data, aspect=self.aspect)
        elif self.cam is None:
            self.cam, self.tracking, self.shim = _resolve_camera(
                self.model,
                sample.data,
                self.ctx,
                self.world_view,
                self.focus,
                self.aspect,
                preview=False,
            )
        if self.path is not None:
            self.path.apply(self.cam, sample.sim_time, tracking=self.tracking)
        if self.tracking is not None:
            self.tracking.update(self.shim)
        return self.cam


def _render_video(
    rec,
    model,
    ctx,
    out,
    size,
    view,
    focus,
    camera,
    start,
    stop,
    fps,
    speed,
    world_view=None,
    geomgroup=None,
    *,
    camera_path=None,
    overlays=None,
    scene=False,
    choice=None,
):
    """Render every sample in range and pipe it to ffmpeg. One sample is always exactly one frame.

    ``--fps``/``--speed`` change only the *declared* rate, never which samples are used, so no frame is
    ever duplicated, decimated or interpolated: every frame in the file is a state the simulation
    actually had.
    """
    from fractions import Fraction

    from .render_overlays import apply_all

    width, height = size
    rate = rec.fps
    if fps is not None:
        from .capture import parse_fps

        rate = parse_fps(fps)
    elif speed is not None:
        rate = rec.fps * Fraction(str(speed))
    declared = f"{rate.numerator}/{rate.denominator}"

    renderer = None
    count = 0
    progress = _Progress(_frames_in_range(rec, start, stop), f"rendering {out.name}", log)
    cameras = _VideoCamera(
        model, ctx, world_view, view, focus, camera, width, height, path=camera_path, scene=scene
    )

    def frames():
        nonlocal renderer, count
        for sample in rec.range(start, stop):
            cam = cameras.for_sample(sample)
            if renderer is None:
                renderer = open_frame_renderer(
                    model,
                    width,
                    height,
                    camera=cam,
                    geomgroup=geomgroup,
                    **(choice if choice is not None else renderer_choice(ctx)),
                )
            else:
                renderer.camera = cam
            count += 1
            progress.tick()
            frame = renderer.render(sample.data)
            if overlays:
                frame = apply_all(overlays, frame, sample.sim_time)
            yield frame

    try:
        encode_frames(frames(), out, declared, size)
    finally:
        progress.done()
        if renderer is not None:
            renderer.close()

    record = rec.describe()
    record.update(
        {
            "path": str(out.resolve()),
            "width": width,
            "height": height,
            "frames": count,
            "declared_fps": float(rate),
            "speed": round(float(rate / rec.fps), 4),
            "rendered": True,
        }
    )
    if camera_path is not None:
        record["camera_path"] = camera_path.describe()
    if overlays:
        record["overlays"] = [o.name for o in overlays]
    log.info(
        "video: %d frames at %s fps (%.2fx sim time) -> %s",
        count,
        float(rate),
        float(rate / rec.fps),
        out,
    )
    return record


def _fixed_camera(model, name: str):
    """Resolve ``--camera NAME`` to a fixed MJCF ``<camera>``, or say what the world does offer.

    ``FrameRenderer`` accepts a camera name directly, so this only has to validate -- but validating is
    the point: an unknown name would otherwise render through MuJoCo's default camera and look like a
    working answer to the wrong question.
    """
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name) < 0:
        known = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(model.ncam)]
        have = ", ".join(n for n in known if n) or "none"
        raise RenderError(f"--camera {name!r}: this world declares no such camera. It has: {have}.")
    return name


class _Progress:
    """Report a long render's progress without filling a log with it.

    Two audiences that want opposite things. A person at a terminal wants to watch it move: one line,
    rewritten in place with ``\r``, costing no scrollback. A log file wants a handful of durable lines,
    not a thousand -- so when stderr is not a TTY this emits at most one line per :data:`_LOG_EVERY` of
    the work. That keeps a campaign's captured output readable while still showing something is happening.
    """

    #: Fraction of the work between log lines when nobody is watching a terminal.
    _LOG_EVERY = 0.25

    def __init__(self, total: int | None, label: str, logger: logging.Logger) -> None:
        self.total = total
        self.label = label
        self.log = logger
        self.count = 0
        self._next_log = self._LOG_EVERY
        self._tty = sys.stderr.isatty()

    def tick(self) -> None:
        self.count += 1
        if self._tty:
            if self.total:
                pct = 100.0 * self.count / self.total
                sys.stderr.write(f"\r{self.label}: {self.count}/{self.total} frames ({pct:.0f}%)")
            else:
                sys.stderr.write(f"\r{self.label}: {self.count} frames")
            sys.stderr.flush()
        elif self.total and self.count / self.total >= self._next_log:
            self.log.info("%s: %d/%d frames", self.label, self.count, self.total)
            self._next_log += self._LOG_EVERY

    def done(self) -> None:
        if self._tty:
            # Clear the in-place line so it cannot collide with whatever is printed next.
            sys.stderr.write("\r" + " " * 70 + "\r")
            sys.stderr.flush()


def _frames_in_range(rec, start, stop) -> int | None:
    """How many samples a range covers, so progress can show a percentage rather than a bare count."""
    try:
        lo = 0 if start is None else rec.index_at(start)
        hi = len(rec) - 1 if stop is None else rec.index_at(stop)
        return abs(hi - lo) + 1
    except Exception:  # noqa: BLE001 - a count is a nicety; a render must not fail for want of one
        return None


def encode_frames(frames, out: Path, fps: str, size: tuple[int, int]) -> None:
    """Pipe raw RGB frames to ffmpeg. ``fps`` is an exact rational string, e.g. ``500/17``.

    A rational rather than a rounded decimal because the samples are spaced ``1/(k*dt)`` apart: declaring
    ``-r 29.41`` on a stream whose real spacing is ``500/17`` drifts, which is the whole point of the
    capture-rate machinery.

    Raw ``rgb24`` in, not JPEG: ``FrameRenderer.render`` already returns a C-contiguous uint8 array, so
    there is nothing to gain by encoding twice.
    """
    argv = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{size[0]}x{size[1]}",
        "-r",
        fps,
        "-i",
        "pipe:0",
        "-an",
        *_ENCODERS[out.suffix.lower()],
        str(out),
    ]
    proc = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
        argv, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    written = 0
    try:
        for frame in frames:
            proc.stdin.write(frame.tobytes())
            written += 1
    except BrokenPipeError as err:
        tail = (proc.stderr.read() or b"").decode(errors="replace").strip()[-2000:]
        raise RenderError(f"ffmpeg stopped after {written} frames: {tail or err}") from err
    finally:
        with contextlib.suppress(BrokenPipeError):
            proc.stdin.close()
    code = proc.wait()
    tail = (proc.stderr.read() or b"").decode(errors="replace").strip()[-2000:]
    if code != 0:
        raise RenderError(f"ffmpeg failed writing {out} (exit {code}): {tail}")
    if not written:
        raise RenderError(
            f"no frames were rendered, so {out} is not a video. Check --from/--to against the "
            "recording's span."
        )


def _camera_record(cam) -> dict:
    """The camera as plain JSON, in the same vocabulary ``--view`` accepts, so it can be fed back."""
    if not isinstance(cam, mujoco.MjvCamera):  # a fixed MJCF camera, named or by id
        return {"fixed": cam if isinstance(cam, str) else int(cam)}
    return {
        "lookat": [round(float(v), 4) for v in cam.lookat],
        "distance": round(float(cam.distance), 4),
        "azimuth": round(float(cam.azimuth), 2),
        "elevation": round(float(cam.elevation), 2),
    }


def _open_in_viewer(path: Path) -> None:
    """Best-effort ``xdg-open``. A failure to *show* a file must not fail the render that produced it."""
    opener = shutil.which("xdg-open") or shutil.which("open")
    if opener is None:
        log.warning("--show: no xdg-open/open on PATH; the file is at %s", path)
        return
    try:
        subprocess.Popen(  # noqa: S603 - a fixed opener on a path we just wrote
            [opener, str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
    except OSError as err:  # pragma: no cover
        log.warning("--show: could not open %s: %s", path, err)


def _parse_geomgroup(parser, value: str | None) -> list[int] | None:
    """``"2,3"`` -> ``[2, 3]``. Refuses a group MuJoCo has no slot for, rather than masking nothing."""
    if value is None:
        return None
    try:
        groups = [int(part) for part in value.replace(",", " ").split()]
    except ValueError:
        parser.error(f"--geomgroup wants integers, got {value!r}")
    if not groups or any(not 0 <= g < mujoco.mjNGROUP for g in groups):
        parser.error(f"--geomgroup takes group numbers 0..{mujoco.mjNGROUP - 1}, got {value!r}")
    return groups


def _moment(text: str):
    """``--at``/``--from``/``--to``: seconds, or a named moment such as ``onset`` or ``onset+2.5``."""
    from .camera_path import CameraPathError, parse_moment

    try:
        return parse_moment(text)
    except CameraPathError as err:
        raise argparse.ArgumentTypeError(str(err)) from None


#: What ``--views`` cannot be combined with, and why.
_NOT_WITH_VIEWS = {
    "size": "each view states its own size",
    "view": "each view states its own pose",
    "focus": "each view states its own pose",
    "camera": "each view states its own pose",
    "camera_path": "a views file is one moment of fixed cameras",
    "overlay": "the images are written as drawn, without loss",
    "start": "a views file is drawn at one moment (--at)",
    "stop": "a views file is drawn at one moment (--at)",
    "fps": "a views file is drawn into images, not a video",
    "speed": "a views file is drawn into images, not a video",
    "show": "a views file is drawn into a directory of images",
}


def parse_images(text: str | None) -> tuple[str, ...]:
    """``--images rgb,depth`` -> ``("rgb", "depth")``; colour alone when none are named."""
    from .render_api import IMAGES

    if text is None:
        return ("rgb",)
    names = tuple(dict.fromkeys(p for p in text.replace(",", " ").split() if p))
    unknown = [n for n in names if n not in IMAGES]
    if not names or unknown:
        raise RenderError(f"--images {text!r}: some of {', '.join(IMAGES)}, comma-separated")
    return names


def _renderer_asked(overrides: dict | None) -> str | None:
    sim = (overrides or {}).get("sim") or {}
    return sim.get("renderer")


def render_views_target(
    target: str | None,
    views: str | Path,
    out: str | Path,
    *,
    images: tuple[str, ...] = ("rgb",),
    overrides: dict | None = None,
    check: bool = False,
    state: str | Path | None = None,
    at=None,
    geomgroup: list[int] | None = None,
    no_ceiling: bool = False,
) -> dict:
    """``roqsim render --views``: draw a views file of *target* (or of a recording at *at*) into the
    directory *out*, through :func:`roqsim.views.render_views`, and return the record it prints.

    With *check*, nothing is drawn or written: the file is read, the world built, every view held to
    the renderer's capabilities, and the record carries how each view was read (``reading``).
    """
    from .registry import resolve_renderer
    from .views import ViewsError, check_files, load_views, render_views, write_views

    out = Path(out)
    if out.suffix.lower() in _IMAGE_EXT + _VIDEO_EXT:
        raise RenderError(
            f"--out {out}: with --views, --out is a directory the views are written into, one "
            "file per view and image"
        )
    if not state and not target:
        raise RenderError(
            "nothing to render: give a world/scene/model/mesh, or --state a recording."
        )
    if not state and at is not None:
        raise RenderError("--at selects a moment in a recording, so it needs --state.")
    try:
        views_file = load_views(views)
        check_files(views_file.views, images)
    except ViewsError as err:
        raise RenderError(str(err)) from None
    asked = _renderer_asked(overrides)
    if asked:
        # Before any world compiles: an image the chosen renderer does not give.
        try:
            caps = resolve_renderer(asked).capabilities_for(
                ((overrides or {}).get("sim", {}).get("renderers") or {}).get(asked) or {}
            )
        except PluginError as err:
            raise RenderError(str(err)) from None
        lacking = [i for i in images if i not in caps.images]
        if lacking:
            raise RenderError(
                f"renderer {asked!r} does not give image {', '.join(map(repr, lacking))}; it gives "
                f"{', '.join(sorted(caps.images))}"
            )
        if not caps.posed:
            raise RenderError(f"renderer {asked!r} cannot give a camera at a given pose")
    if not check:
        out.mkdir(parents=True, exist_ok=True)
        if not os.access(out, os.W_OK):
            raise RenderError(f"--out {out} is not writable")
    try:
        check_gl_backend()
    except GLBackendError as err:
        raise RenderGLError(
            f"{err}\n  (Set MUJOCO_GL=egl for a GPU, or MUJOCO_GL=osmesa for CPU-only.)"
        ) from err
    record: dict = {
        "out": str(out.resolve()),
        "views_file": str(Path(views).resolve()),
        "convention": views_file.convention.as_record(),
        "views": len(views_file),
        "images": list(images),
    }
    readings = [v.describe() for v in views_file]
    if check:
        # How each view was read, in plain words, before a picture is drawn: a wrong convention
        # shows here as a camera looking the wrong way or standing upside down.
        for reading in readings:
            print(reading["text"], file=sys.stderr)
    extra = {
        "target": target,
        "views_file": {"path": record["views_file"], "sha256": views_file.sha256},
        "convention": record["convention"],
    }
    with contextlib.ExitStack() as stack:
        if state:
            from .recording import open_recording

            rec = stack.enter_context(open_recording(state))
            model, ctx = rec.build(target, no_ceiling=no_ceiling)
            at = _resolve_at(rec, model, at)
            sample = rec.at(at)
            if at is None:
                log.info(
                    "drawing the LAST sample (t=%.3f s); use --at T for another", sample.sim_time
                )
            choice = renderer_choice(ctx, overrides)
            source = (model, sample.data)
            extra.update({"state": str(state), **rec.at_record(at, sample)})
            rendered = render_views(
                source,
                views_file,
                images=images,
                renderer=choice.get("renderer"),
                settings=choice.get("settings"),
                base_dir=choice.get("base_dir"),
                geomgroup=geomgroup,
            )
            rendered.ctx = ctx
        else:
            rendered = render_views(
                target,
                views_file,
                images=images,
                overrides=overrides,
                geomgroup=geomgroup,
                no_ceiling=no_ceiling,
            )
        stack.callback(rendered.close)
        record["renderer"] = rendered.renderer
        record["conditions"] = conditions_of_model(rendered.model)
        if check:
            record["reading"] = readings
            record["rendered"] = False
            return record
        manifest = write_views(out, rendered, extra)
    record["manifest"] = str((out / "manifest.json").resolve())
    record["rendered"] = True
    record["files"] = sum(len(v["files"]) for v in manifest["views"])
    return record


def _resolve_at(rec, model, at):
    """``--at`` in seconds, a named moment resolved against the recording."""
    from .camera_path import CameraPathError, Moment

    if not isinstance(at, Moment):
        return at
    from .motion import MotionError, motion_onset

    try:
        onset = motion_onset(rec, model=model)
        return at.resolve({ONSET: onset.time})
    except (MotionError, CameraPathError) as err:
        raise RenderError(f"--at {at}: {err}") from None


def _views_help() -> str:
    """``--views``' help: one line per preset, from :data:`roqsim.views.PRESETS`."""
    from .views import DESCRIBE, preset_lines

    return "\n".join(
        [
            "draw a list of camera views (a JSON/YAML views file) into --out DIR; the file names",
            "its convention, a preset or the keys axes/rotation/pixel_origin:",
            *preset_lines("  "),
            f"`{DESCRIBE}` prints the conventions and an example file",
        ]
    )


class _HelpFormatter(argparse.HelpFormatter):
    """Rewraps help as argparse does, except a help of several lines, which keeps its lines."""

    def _split_lines(self, text, width):
        if "\n" in text:
            return text.splitlines()
        return super()._split_lines(text, width)


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="roqsim render",
        description=__doc__.split("\n")[0],
        formatter_class=_HelpFormatter,
        epilog=exit_status.epilog(
            exit_status.BAD_INPUT,
            exit_status.NO_GL,
            exit_status.RECORDING,
            note="Stdout is one JSON line on success; every failure is one line on stderr. A world "
            "drawn flat, or whose shadows look wrong, is lit by the classic renderer's few lamps: "
            "its baked_lighting component (roqsim bake) draws bounced light and soft shadows, and "
            "the JSON line's `conditions` say whether an image was drawn baked.",
        ),
    )
    parser.add_argument(
        "target",
        nargs="?",
        help="what to render: a world YAML, an MJCF scene (.xml), a model reference "
        "(<pkg>:<name> or a bundled model name), or a raw mesh (.obj/.stl). Optional with --state, "
        "which names its own world; giving one anyway overrides it and is still checked.",
    )
    parser.add_argument(
        "--out", default=_DEFAULT_OUT, help=f"output file (default: {_DEFAULT_OUT})"
    )
    parser.add_argument("--size", default=None, help=f"WxH (default: {_DEFAULT_SIZE})")
    parser.add_argument("--views", metavar="FILE", help=_views_help())
    parser.add_argument(
        "--images",
        metavar="LIST",
        help="with --views: the images written per view, some of rgb,depth,segmentation "
        "(default: rgb); a renderer that does not give one is refused",
    )
    # nargs="+" so several keys can share one flag (`--view azimuth=90 distance=30`), which is how a
    # camera is naturally written; repeating the flag works too. A greedy nargs can swallow the
    # positional target, so view_overrides refuses a token with no "=" and says why.
    parser.add_argument(
        "--view",
        action="extend",
        nargs="+",
        metavar="KEY=VALUE",
        help="override the world's sim.view, key by key: lookat (three numbers, comma- or "
        "space-separated), distance, azimuth, elevation, track, follow_heading",
    )
    parser.add_argument(
        "--focus",
        action="extend",
        nargs="+",
        metavar="NAME",
        help="frame on an entity or body, searching for an angle with a clear line of sight; "
        "--view wins for any key it sets",
    )
    parser.add_argument(
        "--no-ceiling",
        action="store_true",
        help="shorthand for --set components.ceiling.keep=false, to look into a roofed world",
    )
    # `roqsim sim`'s own --set/--override, so the picture is of the world that run would build.
    add_override_options(parser)
    add_renderer_option(parser)
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate and report what would be rendered, without rendering it",
    )
    parser.add_argument(
        "--geomgroup",
        metavar="N[,N...]",
        help="draw only these geom groups. A model separates what it SHOWS (group 2, the visual "
        "meshes) from what it COLLIDES (group 3, the primitives physics uses), and MuJoCo's default "
        "draws neither 3 nor above -- so a collision model is invisible until it is asked for. "
        "`--geomgroup 3` is the collider alone; `--geomgroup 2,3` is the collider over the mesh",
    )
    parser.add_argument(
        "--camera",
        metavar="NAME",
        help="render through a fixed MJCF <camera> instead of a free camera; owns its own pose, so it "
        "cannot be combined with --view/--focus",
    )
    recording = parser.add_argument_group(
        "from a recording",
        "Render a run recorded with `roqsim sim --record`. A video extension needs one of these.",
    )
    recording.add_argument(
        "--state", metavar="PATH", help="a recording written by `roqsim sim --record`"
    )
    recording.add_argument(
        "--at",
        type=_moment,
        metavar="T",
        help="one moment, in simulated seconds; snaps to the nearest sample and reports which "
        f"(default with --state: the last sample). Also '{ONSET}' or '{ONSET}+2.5', so a camera "
        "path can be checked at the moments it names",
    )
    recording.add_argument(
        "--from",
        dest="start",
        type=_moment,
        metavar="T",
        help=f"range start (s), or '{ONSET}' to start where the run first moves ('{ONSET}-1' too)",
    )
    recording.add_argument(
        "--to", dest="stop", type=_moment, metavar="T", help=f"range end (s), or '{ONSET}+N'"
    )
    recording.add_argument(
        "--camera-path",
        metavar="FILE|JSON",
        help="move the camera along keyframes over the clip: a YAML/JSON file, or the document "
        "inline as JSON. {keyframes: [{t, lookat|eye+target, distance, azimuth, elevation}, ...], "
        "ease: linear|smoothstep, wrap: true}. Each key interpolates between the keyframes that "
        f"state it and holds outside them; t is seconds, '{ONSET}' or '{ONSET}+N'. Rides on top "
        "of --view/--focus (an azimuth-only path orbits a tracked robot); not with --camera",
    )
    parser.add_argument(
        "--overlay",
        action="append",
        metavar="NAME|JSON",
        help="draw an inset on every frame: a name ('clock'), or {\"name\": {options}} as JSON. "
        "Common options: anchor (top-right, bottom-left, ...), width (fraction of the frame), "
        "margin. Repeatable; drawn in order. Installed packages add their own (see "
        "`roqsim render --overlay list`)",
    )
    recording.add_argument(
        "--fps",
        metavar="N",
        help="the video's declared rate (default: the recording's own, i.e. 1x sim time). Changes only "
        "the declared rate -- one sample is always exactly one frame.",
    )
    recording.add_argument(
        "--speed", type=float, metavar="X", help="shorthand for --fps = X * the recording's rate"
    )
    parser.add_argument("--show", action="store_true", help="open the result when it is written")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging_setup.configure(
        verbose=args.verbose, stream=sys.stderr
    )  # stdout is the JSON record and nothing else

    # `roqsim render --out x.png world.yaml` lets --out swallow nothing, but `roqsim render --view a=1 w.yaml`
    # cannot happen (--view takes exactly one value); the trap is a world passed *to* a value-taking
    # flag, which argparse reports as a missing target. Catch the common shape with a better message.
    if args.target and Path(args.target).suffix.lower() in (".png", ".jpg", ".jpeg", *_VIDEO_EXT):
        parser.error(
            f"{args.target!r} looks like an output file, not something to render; "
            "put the world/model first: roqsim render <target> --out <file>"
        )
    if args.views:
        given = [k for k in _NOT_WITH_VIEWS if getattr(args, k, None)]
        if given:
            k = given[0]
            flag = next(a.option_strings[0] for a in parser._actions if a.dest == k)
            parser.error(f"--views with {flag}: {_NOT_WITH_VIEWS[k]}")
        try:
            record = render_views_target(
                args.target,
                args.views,
                args.out,
                images=parse_images(args.images),
                overrides=overrides_from_options(args),
                check=args.check,
                state=args.state,
                at=args.at,
                geomgroup=_parse_geomgroup(parser, args.geomgroup),
                no_ceiling=args.no_ceiling,
            )
        except (
            RenderError,
            RenderLimitError,
            RendererError,
            RecordingError,
            PluginError,
            ModelError,
            CaptureError,
        ) as err:
            return exit_status.fail("roqsim render", err)
        print(json.dumps(record))
        return 0
    if args.images:
        parser.error("--images chooses the images of --views; a still is colour")
    if args.size is None:
        args.size = _DEFAULT_SIZE
    if args.overlay and "list" in args.overlay:
        from .render_overlays import available

        print(json.dumps({"overlays": available()}))
        return 0

    try:
        record = render_target(
            args.target,
            args.out,
            size=args.size,
            view=args.view,
            focus=args.focus,
            camera=args.camera,
            no_ceiling=args.no_ceiling,
            overrides=overrides_from_options(args),
            check=args.check,
            state=args.state,
            at=args.at,
            start=args.start,
            stop=args.stop,
            fps=args.fps,
            speed=args.speed,
            geomgroup=_parse_geomgroup(parser, args.geomgroup),
            camera_path=args.camera_path,
            overlays=args.overlay,
        )
    except (
        RenderError,
        RenderLimitError,
        RecordingError,
        DisplayError,
        ViewError,
        PluginError,
        ModelError,
        CaptureError,
    ) as err:
        return exit_status.fail("roqsim render", err)

    print(json.dumps(record))
    if args.show and record.get("rendered"):
        _open_in_viewer(Path(record["path"]))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
