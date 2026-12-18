"""Shared camera base for RGB(-D) sensor plugins, drawn through roqsim's render service.

Both ``oakd_camera`` and ``realsense_d435`` render from a named MuJoCo ``<camera>`` and publish an
``image`` + ``camera_info`` output endpoint the same way, so that plumbing lives here once:

* :func:`intrinsics_from_model` -- pinhole intrinsics from the MJCF camera's own ``resolution``/
  ``fovy`` (falling back to plugin config, then a per-sensor default), so the camera's optics are
  described once, in the model, not duplicated into plugin config.
* :class:`CameraPlugin` -- resolves the camera, registers a view of it with the render service
  (``ctx.render``, :class:`roqsim.rendering.RenderService`), throttles capture to ``rate_hz``, asks for
  no frame when no endpoint the render feeds reports a subscriber (see
  ``roqsim.context.Endpoint.has_subscribers``), and declares the endpoints. Subclasses set
  class-level defaults, may override ``_configure_extra``/``_capture_extra`` to add more outputs
  (e.g. depth) and ``_passes`` to say which images those need, and declare those outputs' endpoints
  on their own methods.

A camera renders nothing itself. Each tick the engine asks every view whether it is due -- this
camera's rate gate and lazy check -- and draws the due ones as one batch per renderer, between the
physics step and ``post_step``; the camera's ``post_step`` then turns its frame into its streams. A
frame is stamped with the sim time of the state it was drawn from, which in the render service's
``async`` mode is a tick or more before the one that publishes it.

The colour frame goes out in the encoding the camera's driver publishes (``color_encoding``): ``rgb8``
by default, ``bgr8`` for a driver that decodes through OpenCV, ``mono8`` for a greyscale imager.
The render is always RGB; it is converted after the lens and before the blur and the noise, so the
noise is in the published encoding's own levels (a ``mono8`` frame gets grey-level noise), and every
consumer of the frame -- the raw image, the compressed one, a recording -- reads the same pixels.

Colour is published in both wire formats a real driver offers: a raw ``sensor_msgs/Image`` and a
``sensor_msgs/CompressedImage`` on ``<image topic>/compressed`` (``image_transport``'s convention).
Both read the *same* array -- the bridge's converter owns the codec, so nothing here imports one --
and both are ``lazy``, so an unsubscribed stream costs neither a render nor an encode. That is what
makes offering the second stream by default free: ``compressed: false`` opts out, ``jpeg_quality``
sets the quality.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy as np

from roqsim import endpoint
from roqsim.context import Endpoint, SimContext
from roqsim.plugin import Plugin, PluginError
from roqsim.rates import on_tick
from roqsim.render_api import Frame, RenderError
from roqsim.rendering import RenderService, RenderView, camera_intrinsics
from roqsim.scene_content import SensorCamera
from roqsim.types import CameraInfo, Image

# image_transport's own default, and what real camera drivers ship with. Stated here rather than
# imported from the bridge: a sensor package must not depend on a transport backend, so the two
# defaults agree by both citing image_transport, not by sharing a symbol.
DEFAULT_JPEG_QUALITY = 95

#: The near plane in metres every camera pass renders with unless a world sets ``render_near``: a
#: physical distance nearer than any device's working range, independent of the world's size.
DEFAULT_RENDER_NEAR = 0.01

#: The colour encodings a camera publishes, as ROS spells them.
COLOR_ENCODINGS = ("rgb8", "bgr8", "mono8")

#: ITU-R BT.601 luma weights for R, G, B: what OpenCV's ``COLOR_RGB2GRAY`` and so ``cv_bridge``
#: compute, so a ``mono8`` frame here is the one a driver converting a colour imager would publish.
LUMA_BT601 = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def encode_color(rgb: np.ndarray, encoding: str) -> np.ndarray:
    """An ``(H, W, 3)`` RGB render as the pixels of *encoding* (one of :data:`COLOR_ENCODINGS`)."""
    if encoding == "rgb8":
        return rgb
    if encoding == "bgr8":
        return np.ascontiguousarray(rgb[..., ::-1])
    if encoding == "mono8":
        return np.rint(rgb.astype(np.float32) @ LUMA_BT601).clip(0, 255).astype(np.uint8)
    raise ValueError(f"unknown colour encoding {encoding!r}; expected one of {COLOR_ENCODINGS}")


@dataclass
class Intrinsics:
    """Pinhole camera intrinsics, shaped like a ``sensor_msgs/CameraInfo`` payload.

    ``d`` is the ``plumb_bob`` distortion vector the bridge publishes verbatim. It defaults to zeros
    because a MuJoCo render IS an ideal pinhole: a non-zero ``d`` here is a claim about the pixels,
    and is only true when :class:`CameraPlugin` was configured with ``distortion:`` and warped them
    to match. Never set it to a real camera's coefficients over an unwarped render -- that tells
    every consumer to undistort an image that was never distorted.
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    d: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)


#: The name suffix of a device model's depth camera: the second MuJoCo camera of a device that images
#: depth through its own optics, beside the colour camera on the same body (a RealSense's
#: ``d435_depth`` beside ``d435_color``). It is a stream of that one device, not another viewpoint,
#: so what counts or draws a device's view -- ``spawn_sensor``'s ``show_fov`` frustums and the lens
#: ``intrinsics:`` it defaults to, ``sensor_coverage_probe``'s ``sensors: auto`` -- skips it.
DEPTH_CAMERA_SUFFIX = "_depth"


def depth_stream_cameras(model) -> set[int]:
    """Ids of the depth cameras (:data:`DEPTH_CAMERA_SUFFIX`) that share a body with another camera."""
    by_body: dict[int, list[int]] = {}
    for cid in range(model.ncam):
        by_body.setdefault(int(model.cam_bodyid[cid]), []).append(cid)
    return {
        cid
        for cids in by_body.values()
        if len(cids) > 1
        for cid in cids
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, cid) or "").endswith(
            DEPTH_CAMERA_SUFFIX
        )
    }


def intrinsics_from_model(
    model,
    cam_id: int,
    *,
    width: int | None = None,
    height: int | None = None,
    fovy: float | None = None,
    fx: float | None = None,
    fy: float | None = None,
    cx: float | None = None,
    cy: float | None = None,
    d: Sequence[float] | None = None,
    default_width: int = 640,
    default_height: int = 480,
) -> Intrinsics:
    """Pinhole intrinsics for MuJoCo camera ``cam_id``.

    Resolution comes from the MJCF ``resolution="w h"`` attribute (MuJoCo's "unset" sentinel is
    ``(1, 1)``) and can be overridden by plugin config.

    Two ways to get the rest, in precedence order:

    1. **The MJCF's own pinhole intrinsics** -- ``sensorsize`` + ``focalpixel``/``focal`` +
       ``principalpixel``/``principal``, which MuJoCo exposes as ``cam_sensorsize`` and
       ``cam_intrinsic`` and, crucially, RENDERS WITH. Used whenever ``sensorsize`` is set (its
       "unset" value is 0), because then the model describes a real lens: ``fx != fy`` and an
       off-centre principal point are both expressible, and the projection matrix already honours
       them.
    2. **``fovy``** -- the default. One angle cannot express a
       non-central principal point, so ``cx, cy`` land at the image centre and ``fx == fy``.

    Plugin config overrides either, per field, and is applied last -- that is how a world states a
    measured calibration without editing a model other worlds share. Note the asymmetry this
    creates, and it is deliberate: ``fx``/``fy``/``cx``/``cy`` from config change the PUBLISHED
    intrinsics but not what MuJoCo rendered, so overriding them beyond what the model was built with
    makes ``camera_info`` disagree with the pixels. A world that wants a genuinely off-centre
    principal point must put it in the MJCF (path 1); config overrides are for stating what the
    model already renders.
    """
    mw, mh = (int(v) for v in model.cam_resolution[cam_id])
    if width is None and height is None and mw > 1 and mh > 1:
        width, height = mw, mh
    width = int(width) if width else default_width
    height = int(height) if height else default_height

    # What MuJoCo draws at this plugin's resolution, which need not be the MJCF's own. A stated fovy
    # describes no lens of the model's, so it is the symmetric pinhole a camera of -1 gives.
    m_fx, m_fy, m_cx, m_cy = (
        camera_intrinsics(model, cam_id, width, height, float(model.cam_fovy[cam_id]))
        if fovy is None
        else camera_intrinsics(model, -1, width, height, float(fovy))
    )

    return Intrinsics(
        width=width,
        height=height,
        fx=float(fx) if fx is not None else m_fx,
        fy=float(fy) if fy is not None else m_fy,
        cx=float(cx) if cx is not None else m_cx,
        cy=float(cy) if cy is not None else m_cy,
        d=tuple(float(v) for v in d) if d is not None else (0.0,) * 5,
    )


def _cv2_import_error() -> str | None:
    """``None`` when OpenCV imports, else the reason it does not.

    OpenCV is an optional extra here (a lidar-only world must not need it), so the distortion path
    checks for it rather than importing at module scope.
    """
    try:
        import cv2  # noqa: F401
    except Exception as exc:  # pragma: no cover - exercised by the missing-extra path
        return str(exc)
    return None


def _build_distortion_map(intr: Intrinsics) -> tuple[np.ndarray, np.ndarray]:
    """The forward-distortion remap for ``intr``: ideal render -> what that lens would have imaged.

    THE DIRECTION IS THE WHOLE POINT, and it is the opposite of the familiar one. ``cv2.remap``
    samples the source at ``map[dst]``, so this must answer, for every pixel of the DISTORTED output,
    where that ray landed in the IDEAL render. That is :func:`cv2.undistortPoints` over the pixel
    grid -- *not* :func:`cv2.initUndistortRectifyMap`, which builds the inverse (it maps an
    undistorted destination back into a distorted source, because its job is rectifying a real
    image). Getting this backwards does not look wrong on a rendered frame; it silently doubles the
    error, which is why ``test_cameras.py`` checks it by undistorting the result rather than by eye.

    Built once, at configure: on a 1920x1080 frame this takes ~95 ms, against ~0.5 ms for the remap
    it saves per frame.
    """
    import cv2

    w, h = intr.width, intr.height
    k = np.array(
        [[intr.fx, 0.0, intr.cx], [0.0, intr.fy, intr.cy], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    grid = np.stack((u, v), axis=-1).reshape(-1, 1, 2)
    m = cv2.undistortPoints(grid, k, np.asarray(intr.d, dtype=np.float64), P=k).reshape(h, w, 2)
    # .copy() because cv2.remap wants each map contiguous, and these are strided views of `m`.
    return m[..., 0].copy(), m[..., 1].copy()


def camera_info_of(intr: Intrinsics) -> CameraInfo:
    """The ``camera_info`` payload of *intr*."""
    return CameraInfo(intr.width, intr.height, intr.fx, intr.fy, intr.cx, intr.cy, list(intr.d))


def join_topic(*parts: str) -> str:
    return "/".join(p for p in parts if p)


class CameraPlugin(Plugin):
    """Base for a ``post_step`` RGB(-D) camera rendered from a named MuJoCo ``<camera>``.

    Config -- a component of the entry that spawns the robot or sensor mount it rides
    on, since ownership is where the entry sits rather than a config key::

        <plugin short name>:
          namespace: ""          # transport scope (default: inherited from spawn_robot's namespace)
          camera: <DEFAULT_CAMERA>
          width: null            # override the MJCF's resolution
          height: null
          fovy: null             # override the MJCF's fovy (degrees)
          fx: null               # state the published focal length / principal point directly,
          fy: null               #   for a model whose MJCF already renders them (see
          cx: null               #   intrinsics_from_model); null means "take the model's"
          cy: null
          distortion: null       # [k1, k2, p1, p2, k3] -- WARPS the render and publishes these
                                 #   coefficients, so camera_info keeps describing its own pixels
          noise: null            # {gaussian_sigma: grey levels, blur_sigma: px}: the colour image's
                                 #   blur, then additive noise from ctx.rng_for (after `distortion`)
          render_near: 0.01      # m, > 0; the near plane every pass renders with -- see below
          renderer: null         # the renderer this camera draws through (a `roqsim renderers` name,
                                 #   or module:Class); null: the world's sim.renderer
          on_demand: false       # render only for a consumer that asks -- a transport subscriber or
                                 #   an in-process claim (Endpoint.claim); without a transport, a
                                 #   stepped run then renders nothing until a plugin claims a frame
          rate_hz: <DEFAULT_RATE_HZ>
          frame_id: <DEFAULT_FRAME_ID>
          color: true            # publish the colour stream at all -- see PUBLISHES_COLOR
          color_encoding: rgb8   # rgb8 | bgr8 | mono8: the colour stream's pixels on the wire
          compressed: true       # also publish <image topic>/compressed (CompressedImage)
          jpeg_quality: 95       # image_transport's default; only read when compressed is on
          topics: {}             # optional: hardwire absolute topics, e.g.
                                 #   {image: /camera/color/image_raw, camera_info: /camera/color/camera_info}
                                 # (overrides namespace+default; see Plugin.topic_override)
                                 # `image_compressed` follows `image` unless hardwired itself.

    **Render planes.** Every pass of a camera -- colour, depth, registered depth, labels -- is drawn
    between ``render_near`` and the model's own far plane (``visual/map zfar`` times its extent).
    The near plane is a physical distance rather than the model's, which ``visual/map znear`` times
    the extent puts tens of centimetres out in a large world, so what a camera sees does not depend
    on the world's size. The planes are set in the camera's own renderer's scene
    (:class:`roqsim.rendering.MujocoRenderer`), so the model, the viewer, an export and every other
    camera keep theirs. What a depth camera *senses* is a separate range, applied after the render
    (``depth_camera``).
    """

    parallel_safe = False  # reads frames the render service delivers on the physics thread
    # A frame is the render of the state at its stamp plus noise keyed on (seed, sim time), so a
    # recording can rebuild every stream off this camera (roqsim.rebuild).
    rebuild_cost = "render"

    #: Whether this camera's colour stream is worth publishing by default. A device that images
    #: something other than colour -- a label camera, whose colour frame duplicates whatever RGB
    #: sensor already looks through the same MJCF camera -- sets this False, and a world turns the
    #: stream back on with ``color: true``. It decides whether anyone is offered the stream, not
    #: whether the colour view is drawn: that follows what is asked for (``_passes``).
    PUBLISHES_COLOR = True

    DEFAULT_CAMERA = "camera"
    DEFAULT_FRAME_ID = "camera_optical_frame"
    DEFAULT_TOPIC_PREFIX = ""
    #: The colour image's topic under the prefix, and the compressed companion's (a template over
    #: the image topic, after a world's rename): image_transport's names unless a driver uses others.
    IMAGE_LEAF = "image_raw"
    COMPRESSED_TOPIC = "{image}/compressed"
    #: The QoS the device's own driver publishes its streams with, as a
    #: :func:`roqsim.endpoint.qos_profile` spec; ``None`` leaves the transport's default. It reaches
    #: the endpoints whose hints are built through :meth:`_ros2` (this class's and
    #: ``DepthCameraPlugin``'s). A world's ``qos:`` still wins.
    ROS2_QOS: dict | str | None = None
    DEFAULT_RATE_HZ = 30.0
    DEFAULT_COLOR_ENCODING = "rgb8"
    DEFAULT_WIDTH = 640
    DEFAULT_HEIGHT = 480

    def __init__(self, config=None, *, name=None, entity=None, label=None):
        super().__init__(config, name=name, entity=entity, label=label)
        # The mount entity: whatever entry this camera is nested under -- a ``spawn_sensor`` on a
        # tripod, a ``spawn_robot``, or the ``spawn_arm`` an eye-in-hand camera arrives with from a
        # manifest. Ownership is where the entry sits, so a camera reads it rather than naming a
        # mount in its own config, and one attribute covers all three mounts.
        self.robot = self.entity
        self.camera = self.config.get("camera", self.DEFAULT_CAMERA)
        #: The prefix the device's topics share; a subclass whose layout depends on its config sets it.
        self.topic_prefix = self.DEFAULT_TOPIC_PREFIX
        self.rate_hz = float(self.config.get("rate_hz", self.DEFAULT_RATE_HZ))
        self.frame_id = self.config.get("frame_id", self.DEFAULT_FRAME_ID)
        # A compressed companion to `image`, on by default: real camera drivers advertise both, and an
        # idle publisher costs nothing here because the endpoint is lazy (see configure()).
        self.color = bool(self.config.get("color", self.PUBLISHES_COLOR))
        self.color_encoding = str(self.config.get("color_encoding", self.DEFAULT_COLOR_ENCODING))
        self.compressed = bool(self.config.get("compressed", True))
        self.jpeg_quality = int(self.config.get("jpeg_quality", DEFAULT_JPEG_QUALITY))
        self._width_cfg = self.config.get("width")
        self._height_cfg = self.config.get("height")
        self._fovy_cfg = self.config.get("fovy")
        self._intr_cfg = {k: self.config.get(k) for k in ("fx", "fy", "cx", "cy")}
        self._distortion_cfg = self.config.get("distortion")
        self.on_demand = bool(self.config.get("on_demand", False))
        self.render_near = float(self.config.get("render_near", DEFAULT_RENDER_NEAR))
        #: This camera's renderer when it names its own; else the world's ``sim.renderer``.
        self.renderer = self.config.get("renderer")
        #: The (near, far) planes in metres every pass renders with, resolved in configure().
        self._planes: tuple[float, float] | None = None
        noise = self.config.get("noise") or {}
        self._noise_sigma = float(noise.get("gaussian_sigma", 0.0))
        self._blur_sigma = float(noise.get("blur_sigma", 0.0))
        self._stamp: float | None = None
        # The forward-distortion remap, built once in configure() -- see _build_distortion_map().
        self._dist_map: tuple[np.ndarray, np.ndarray] | None = None
        self._prefix = ""
        self._cam_id = -1
        self._intr: Intrinsics | None = None
        #: This camera's views, by pass: ``color`` always, a subclass may add more (``depth``).
        self._views: dict[str, RenderView] = {}
        #: The last consumed snapshot's frames, by pass.
        self._frames: dict[str, Passes] = {}
        #: The images each view was asked for at the last due tick, and that tick's sim time.
        self._plan: dict[str, frozenset[str]] = {}
        self._plan_at: float | None = None
        #: The colour frame of the last capture, in ``color_encoding``.
        self._color_frame: np.ndarray | None = None
        self._last_capture = float("-inf")
        # The output endpoints fed by the render pass (colour, and a subclass's depth, point cloud or
        # labels), which gate the renderer -- see _gate_endpoints().
        self._rendered: list[Endpoint] = []

    def validate_config(self, config: dict) -> list[str]:
        errors = self.validate_topics(config)
        if float(config.get("rate_hz", self.DEFAULT_RATE_HZ)) <= 0:
            errors.append("'rate_hz' must be > 0")
        for key in ("width", "height"):
            if config.get(key) is not None and int(config[key]) <= 0:
                errors.append(f"'{key}' must be > 0")
        encoding = config.get("color_encoding", self.DEFAULT_COLOR_ENCODING)
        if encoding not in COLOR_ENCODINGS:
            errors.append(
                f"'color_encoding' must be one of {', '.join(COLOR_ENCODINGS)}, got {encoding!r}"
            )
        if not 1 <= int(config.get("jpeg_quality", DEFAULT_JPEG_QUALITY)) <= 100:
            errors.append("'jpeg_quality' must be between 1 and 100")
        renderer = config.get("renderer")
        if renderer is not None:
            if not isinstance(renderer, str) or not renderer:
                errors.append(f"'renderer' must be a renderer name, got {renderer!r}")
            else:
                from roqsim.registry import resolve_renderer  # noqa: PLC0415 -- only when named

                try:
                    resolve_renderer(renderer)
                except PluginError as err:
                    errors.append(f"'renderer': {err}")
        render_near = float(config.get("render_near", DEFAULT_RENDER_NEAR))
        if not (math.isfinite(render_near) and render_near > 0):
            errors.append("'render_near' must be a distance > 0 m")
        for key in ("fx", "fy"):
            if config.get(key) is not None and float(config[key]) <= 0:
                errors.append(f"'{key}' must be > 0")
        noise = config.get("noise")
        if noise is not None:
            if not isinstance(noise, dict) or set(noise) - {"gaussian_sigma", "blur_sigma"}:
                errors.append("'noise' is {gaussian_sigma: <grey levels>, blur_sigma: <pixels>}")
            else:
                for k, v in noise.items():
                    if float(v) < 0:
                        errors.append(f"'noise.{k}' must be >= 0")
                if float(noise.get("blur_sigma", 0) or 0) > 0 and _cv2_import_error() is not None:
                    errors.append(
                        f"'noise.blur_sigma' needs OpenCV, which is not installed ({_cv2_import_error()})"
                    )
        distortion = config.get("distortion")
        if distortion is not None:
            if not isinstance(distortion, (list, tuple)) or len(distortion) != 5:
                errors.append(
                    "'distortion' must be a list of 5 plumb_bob coefficients [k1,k2,p1,p2,k3]"
                )
            elif _cv2_import_error() is not None:
                # Loud, and at validate time rather than at the first frame: silently skipping the
                # warp would publish real coefficients over an unwarped render, which is the exact
                # inversion this feature exists to prevent.
                errors.append(
                    "'distortion' needs OpenCV, which is not installed "
                    f"({_cv2_import_error()}); install roqsim_sensors[distortion]"
                )
        return errors

    def _render_planes(self, model) -> tuple[float, float]:
        """The (near, far) planes in metres every pass renders with.

        Near is ``render_near``, a physical distance; far is the model's own far plane. Neither
        follows the model's near plane, which grows with the world.
        """
        return self.render_near, float(model.vis.map.zfar) * float(model.stat.extent)

    def configure(self, ctx: SimContext) -> None:
        entity = ctx.entities.get(self.robot)
        prefix = entity.meta.get("prefix", "") if entity else ""
        m = ctx.model
        self._prefix = prefix
        self._cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, prefix + self.camera)
        if self._cam_id < 0:
            raise RuntimeError(f"{type(self).__name__}: camera {prefix + self.camera!r} not found")
        self._intr = intrinsics_from_model(
            m,
            self._cam_id,
            width=self._width_cfg,
            height=self._height_cfg,
            fovy=self._fovy_cfg,
            d=self._distortion_cfg,
            default_width=self.DEFAULT_WIDTH,
            default_height=self.DEFAULT_HEIGHT,
            **{k: v for k, v in self._intr_cfg.items() if v is not None},
        )
        if self._distortion_cfg is not None:
            self._dist_map = _build_distortion_map(self._intr)
        near, far = self._render_planes(m)
        if far <= near:
            # A config error, raised here because only the compiled model knows its far plane.
            raise PluginError(
                f"{self.address}: 'render_near' ({near:g} m) must be nearer than the model's far "
                f"plane ({far:g} m, visual/map zfar times its extent)"
            )
        self._planes = (near, far)

        self._configure_extra(ctx, prefix)
        self._register_views(ctx)

    def _view_cameras(self) -> dict[str, tuple[int, Intrinsics]]:
        """The MuJoCo camera and intrinsics of each pass: the colour camera; a subclass adds its own."""
        return {"color": (self._cam_id, self._intr)}

    def _passes(self, ctx: SimContext | None) -> dict[str, set[str]]:
        """The images each pass draws at this tick; with no *ctx*, every image it may ever ask for.

        The colour view is always drawn, since its frame stamps the tick; a subclass whose extra
        output comes off that view may leave its colour image out while nobody asks for it.
        """
        return {"color": {"rgb"}}

    def _register_views(self, ctx: SimContext) -> None:
        """One view per pass with the render service; nothing renders until the view is due."""
        service = RenderService.of(ctx)
        near, far = self._planes
        declared = self._passes(None)
        for key, (cam_id, intr) in self._view_cameras().items():
            self._views[key] = service.view(
                f"{self.address}/{key}",
                camera=cam_id,
                width=intr.width,
                height=intr.height,
                near=near,
                far=far,
                images=sorted(declared.get(key, ())),
                renderer=self.renderer,
                wants=self._wants(ctx, key),
                group=self.address,
            )

    def _wants(self, ctx: SimContext, key: str):
        """The gate the render service asks of view *key* each tick: its images, or nothing."""

        def wants():
            if key == "color":
                # The colour view is registered first, so it decides for every pass of this tick.
                if not self._due(ctx):
                    return None
                self._last_capture = ctx.sim_time
                self._plan = {k: frozenset(v) for k, v in self._passes(ctx).items() if v}
                self._plan_at = ctx.sim_time
            if self._plan_at != ctx.sim_time:
                return None
            return self._plan.get(key)

        return wants

    def scene_cameras(self, ctx: SimContext) -> list[SensorCamera]:
        """The colour image, through the camera it is rendered from; nothing without one."""
        if not self.color:
            return []
        return [self._scene_camera("rgb", self._cam_id, self._intr)]

    def _scene_camera(self, kind: str, cam_id: int, intr: Intrinsics) -> SensorCamera:
        near, far = self._planes
        return SensorCamera(
            self.address, cam_id, kind, intr.width, intr.height, intr.fx, intr.fy, near, far
        )

    #: Endpoints this camera declares that need no render: a lone subscriber to one of them (an
    #: rviz panel on camera_info, say) must not switch the renderer on.
    RENDER_FREE = frozenset({"camera_info", "depth_camera_info"})

    def register_endpoints(self, ctx: SimContext) -> list[Endpoint]:
        endpoints = super().register_endpoints(ctx)
        self._rendered = [
            ep for ep in endpoints if ep.direction == "out" and ep.name not in self.RENDER_FREE
        ]
        return endpoints

    # The colour stream. A full raw frame is the most expensive thing this plugin can put on the wire
    # (2.8 MB at 1280x720), so it is not serialised while nothing is listening.
    @endpoint.out(
        rate="rate_hz",
        lazy=True,
        when="color",
        ros2=lambda self: self._ros2(
            topic=join_topic(self.topic_prefix, self.IMAGE_LEAF), frame_id=self.frame_id
        ),
    )
    def image(self) -> Image | None:
        """The colour frame; nothing before the first capture of a trial."""
        if self._color_frame is None:
            return None
        return Image(self._color_frame, self.color_encoding, self._stamp)

    # Same payload as `image` -- one array, two wire formats. The bridge's converter owns the codec,
    # so this plugin never imports one, and `lazy` means the encode is paid only while something
    # subscribes to THIS topic (a raw-image consumer must not trigger it). `<image topic>/compressed`
    # is image_transport's convention, which is what makes a driver-shaped consumer find it, and it
    # follows a world's rename of `image`.
    @endpoint.out(
        rate="rate_hz",
        lazy=True,
        when=lambda self: self.color and self.compressed,
        ros2=lambda self: self._ros2(
            type="sensor_msgs.msg.CompressedImage",
            topic=self.COMPRESSED_TOPIC,
            frame_id=self.frame_id,
            format="jpeg",
            quality=self.jpeg_quality,
        ),
    )
    def image_compressed(self) -> Image | None:
        """The colour frame, JPEG-compressed on the wire."""
        return self.image()

    # It describes every stream off this camera, so a label-only camera publishes it too.
    @endpoint.out(
        rate="rate_hz",
        ros2=lambda self: self._ros2(
            topic=join_topic(self.topic_prefix, "camera_info"), frame_id=self.frame_id
        ),
    )
    def camera_info(self) -> CameraInfo:
        """The pinhole intrinsics of the published frame."""
        return camera_info_of(self._intr)

    def _ros2(self, **hints) -> dict:
        """An endpoint's ROS 2 hints, with the device's :attr:`ROS2_QOS` where it states one."""
        return hints if self.ROS2_QOS is None else {"qos": self.ROS2_QOS, **hints}

    def _configure_extra(self, ctx: SimContext, prefix: str) -> None:
        """Hook for subclasses to resolve what their additional outputs need (e.g. depth)."""

    def _gate_endpoints(self) -> list[Endpoint]:
        """The output endpoints whose subscribers justify a render.

        Every one that CARRIES A RENDER PASS, not just the colour image: a subclass's depth or point
        cloud is produced by ``_capture_extra`` off the same render, so gating on the colour endpoint
        alone means a consumer that wants only depth gets an endless stream of nothing. MoveIt's
        octomap updater, for one, subscribes to the point cloud and never to the colour image.

        ``camera_info`` is deliberately NOT here: it needs no render, so a lone info subscriber (an
        rviz panel, say) must not switch the renderer on.
        """
        return self._rendered

    def capture_due(self, ctx: SimContext) -> bool:
        """Whether this step is one of the camera's ticks: the first step after the reset, then
        every ``k`` steps at its rate on the physics grid (:func:`roqsim.rates.on_tick`), whether or
        not anyone wants a frame there. A frame is only ever drawn on a tick, so a recording that
        keeps the state at each tick rebuilds every frame the run drew."""
        return on_tick(ctx.sim_time, ctx.dt, self.rate_hz)

    def _due(self, ctx: SimContext) -> bool:
        if not self.capture_due(ctx):
            return False
        return any(self._asked_for(ep) for ep in self._gate_endpoints())

    def _asked_for(self, ep: Endpoint) -> bool:
        """Whether a consumer wants *ep* rendered now, under this camera's ``on_demand``."""
        if self.on_demand:
            # Only for a consumer that asks: an in-process claim, or a transport subscriber. With no
            # transport able to tell, nothing renders until something claims a frame.
            return ep.claims > 0 or (ep.has_subscribers is not None and ep.has_subscribers())
        # `wanted()`: an in-process claim, a transport subscriber, or no transport able to tell
        # (`has_subscribers is None`) -- then render, because the alternative is a sensor that never
        # produces anything.
        return ep.wanted()

    def output_cost(self, endpoint) -> str | None:
        """``render`` for a stream the render pass feeds; nothing for the intrinsics."""
        return self.rebuild_cost if endpoint in self._rendered else None

    def post_step(self, ctx: SimContext) -> None:
        frames = self._take()
        if frames is None and self._due(ctx) and self._plan_at != ctx.sim_time:
            # Nothing ticked this camera's views at this state -- a harness driving plugins by hand
            # rather than an engine -- so render now, through the same service, as a tick would
            # have. A state the tick planned has its frame on the way (a step or more later under
            # `sim.render.mode: async`); drawing it here too would draw it twice and wait for it.
            self.capture(ctx)
            return
        if frames is not None:
            self._consume(ctx, frames)

    def _take(self) -> dict[str, Frame] | None:
        """This camera's frames delivered since the last take, every pass of one snapshot."""
        if not self._views:
            return None
        keys = list(self._views)
        # At once: the passes of one snapshot are delivered together, and read together.
        taken = dict(
            zip(keys, self._views["color"].service.take(list(self._views.values())), strict=True)
        )
        colour = taken["color"]
        if colour is None:
            return None
        return {
            key: frame
            for key, frame in taken.items()
            if frame is not None and frame.sim_time == colour.sim_time
        }

    def capture(self, ctx: SimContext) -> None:
        """Render every pass of this camera for the state ``ctx.data`` holds, now."""
        self._last_capture = ctx.sim_time
        plan = {k: frozenset(v) for k, v in self._passes(ctx).items() if v}
        views = [(self._views[k], images) for k, images in plan.items()]
        drawn = ctx.render.render_now(views, ctx.data)
        for view, _ in views:
            view.take()  # consumed here, not by the next post_step
        self._consume(ctx, {k: f for k, f in zip(plan, drawn, strict=True)})

    def _asks_beyond(self, ctx: SimContext, names: frozenset[str]) -> bool:
        """Whether a consumer asks, now, for a rendered endpoint of this camera outside *names*.

        What decides whether a pass is drawn: a pass is skipped only while every endpoint asked for
        is one that needs nothing of it. An endpoint a subclass adds is outside every such set, so
        it keeps every pass drawn until it says otherwise.
        """
        return any(self._asked_for(ep) for ep in self._rendered if ep.name not in names)

    def _consume(self, ctx: SimContext, frames: dict[str, Frame]) -> None:
        """Turn one snapshot's frames into this camera's streams."""
        colour = frames["color"]
        self._stamp = float(colour.sim_time)
        self._frames = {k: Passes(f) for k, f in frames.items()}
        if not self._frames["color"].drawn("rgb"):
            # Nobody asked for colour this tick (a depth camera's _passes): no colour frame, so a
            # colour endpoint answers "nothing" rather than an earlier tick's pixels.
            self._color_frame = None
            self._capture_extra(ctx, self._frames["color"])
            return
        rgb = self._frames["color"].render(ctx.data)
        if self._dist_map is not None:
            # Here, not in the endpoint's read(): `image` and `image_compressed` are two lazy
            # views of the SAME array, so warping downstream would either pay twice or warp
            # twice. The depth camera's own depth stream is deliberately untouched -- a real
            # RealSense publishes it already rectified, with D = 0, so distorting it would move
            # the sim AWAY from the sensor. Registered depth shares this lens and is warped
            # with it (depth_camera.py).
            import cv2

            rgb = cv2.remap(
                rgb,
                self._dist_map[0],
                self._dist_map[1],
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )
        frame = encode_color(rgb, self.color_encoding)
        if self._blur_sigma > 0 or self._noise_sigma > 0:
            frame = self._degrade(ctx, frame)
        self._color_frame = frame
        self._capture_extra(ctx, self._frames["color"])

    def _degrade(self, ctx: SimContext, frame: np.ndarray) -> np.ndarray:
        """Blur, then additive Gaussian noise: the colour stream's own errors, after the lens.

        Drawn from ``ctx.rng_for`` keyed on this camera instance (:meth:`draw_key`), so a frame's
        noise is a function of the world (seed, sim time, sensor) and a replay reproduces it.
        """
        out = frame
        if self._blur_sigma > 0:
            # OpenCV is an extra and only the blur needs it; validate_config refuses a blur without.
            import cv2

            out = cv2.GaussianBlur(out, (0, 0), self._blur_sigma)
        if self._noise_sigma > 0:
            # Keyed on the frame's own stamp, the snapshot it was drawn from.
            rng = ctx.rng_for(self.draw_key("noise"), at=self._stamp)
            out = np.clip(
                out.astype(np.float32) + rng.normal(0.0, self._noise_sigma, out.shape), 0, 255
            ).astype(np.uint8)
        return out

    def _capture_extra(self, ctx: SimContext, frames: Passes) -> None:
        """Hook for subclasses to capture additional passes (e.g. depth) off the same snapshot.

        *frames* is the colour view's frame; every image in it was drawn with this camera's planes.
        """

    def on_reset(self, ctx: SimContext) -> None:
        """Clear the capture gate and the payloads, because a reset restarts ``sim_time`` at 0.

        Without this the gate holds the previous trial's capture time, which is now in the FUTURE:
        ``_due`` stays false until sim time passes where the last trial ended, so a trial shorter
        than its predecessor renders nothing at all. Nothing fails while that happens -- the
        endpoints keep answering, with the previous trial's final frame, so the run publishes a
        frozen image and a frozen depth map under this trial's timestamps. One process serving
        several repetitions is the ordinary case, so this is every camera in every repetition after
        the first. The ray-casting sensors clear their own gate for exactly this reason.

        The payloads go with the gate: an endpoint read before the first capture of a new trial must
        answer "nothing yet" rather than the last trial's pixels.
        """
        self._last_capture = float("-inf")
        self._color_frame = None
        self._stamp = None
        self._plan, self._plan_at = {}, None
        self._frames = {}
        self._reset_extra(ctx)

    def _reset_extra(self, ctx: SimContext) -> None:
        """Hook for subclasses to clear the payloads ``_capture_extra`` produces."""

    def shutdown(self, ctx: SimContext) -> None:
        # The views are the render service's; it closes with the engine.
        self._views = {}
        self._frames = {}


class Passes:
    """One view's frame, offered to a camera's processing pass by pass.

    ``render``/``render_depth``/``render_segmentation`` answer with a copy of the image the render
    service drew for this tick, so a hook may modify what it is given. An image the camera's
    :meth:`CameraPlugin._passes` did not ask for this tick was not drawn, and asking for it raises.
    """

    def __init__(self, frame: Frame) -> None:
        self.frame = frame

    def drawn(self, kind: str) -> bool:
        """Whether the *kind* image was drawn for this tick."""
        return self.frame.image(kind) is not None

    def _image(self, kind: str) -> np.ndarray:
        image = self.frame.image(kind)
        if image is None:
            raise RenderError(
                f"{self.frame.id}: no {kind} image was drawn for this tick; the camera's _passes "
                f"must ask for it"
            )
        # A C-contiguous copy of its own: a frame's colour may be a view of the batch's atlas.
        return np.array(image, order="C")

    def render(self, data=None, decorate=None) -> np.ndarray:
        return self._image("rgb")

    def render_depth(self, data=None) -> np.ndarray:
        return self._image("depth")

    def render_segmentation(self, data=None, scene_option=None) -> np.ndarray:
        return self._image("segmentation")
