"""Sensor plugin: Intel RealSense D435(i) colour + depth + point cloud, drawn through the render service.

Topic/frame naming follows ``realsense-ros``'s conventions, so a world can point an unmodified
RealSense-based stack at it:

===============  ==========================================  =============================
output           topic                                       frame
===============  ==========================================  =============================
colour           ``<ns>/camera/color/image_raw``              ``camera_color_optical_frame``
colour info      ``<ns>/camera/color/camera_info``            ``camera_color_optical_frame``
depth            ``<ns>/camera/depth/image_rect_raw``         ``camera_depth_optical_frame``
depth info       ``<ns>/camera/depth/camera_info``            ``camera_depth_optical_frame``
point cloud      ``<ns>/camera/depth/color/points``           ``camera_depth_optical_frame``
IMU (D435i)      ``<ns>/camera/imu``                          ``camera_imu_optical_frame``
===============  ==========================================  =============================

The IMU is not this plugin's: the D435i's inertial module is a separate device inside the same
housing, so it is an ``imu`` component in ``realsense_d435.manifest.yaml`` (at the vendor's gyro
optical frame) rather than another stream rendered here. It arrives with ``spawn_sensor: {model:
realsense_d435}`` and is switched off
per world with ``enabled: false``; the row is listed because a consumer looking for the device's
topics should find all of them in one table.

Depth and the cloud are both **opt-in** (``depth:``/``points:``), and ``points`` implies ``depth``.
The reason the cloud is not free: it reprojects every valid pixel, so a 640x480 frame is up to 307k
points per capture. A consumer that only wants an occupancy map often does better subscribing to the
depth image directly (MoveIt's ``DepthImageOctomapUpdater``); the cloud exists for the pipeline shape
the OM-X palm-harvesting benchmark reconstructs, which is D435 -> PCL cloud -> OctoMap.

Reference frames. Colour is rendered from ``camera`` (``d435_color``, at the vendor colour optical
frame) and depth, its ``camera_info`` and the cloud from ``depth_camera`` (``d435_depth``, at the
vendor depth optical frame, 15 mm along the baseline from the colour one), each through its own
optics -- so a depth pixel reprojected in ``camera_depth_optical_frame`` lands where the surface is in
TF. The cloud is emitted in the **ROS optical convention** -- x right, y down, z along the view
direction -- because that is what ``realsense-ros`` publishes and what every depth-image consumer
assumes. A MuJoCo camera looks down its own ``-z`` with ``+y`` up, so the two conventions differ by a
fixed rotation. This plugin publishes no TF: a ``spawn_sensor`` mount of the ``realsense_d435`` model
publishes the vendor chain (``camera_bottom_screw_frame`` -> ``camera_link`` ->
``camera_color_optical_frame``, ``camera_depth_optical_frame``, ...), and a robot whose own MJCF
carries the camera publishes its own.

Config (also inherits ``camera_common.CameraPlugin``'s own fields, undocumented here)::

    realsense_d435:
      depth: true         # publish the depth image (default: false)
      points: true        # publish a PointCloud2 -- implies depth (default: false)
      clip_near: 0.28     # m; the D435's minimum-Z. Outside [clip_near, clip_far] reads "no return"
      clip_far: 3.0       # m; the datasheet's usable range at default settings
      depth_camera: d435_depth  # the MuJoCo camera depth is rendered from (see depth_camera.py)
      depth_frame_id: camera_depth_optical_frame
      depth_encoding: 32FC1  # or 16UC1 -- millimetres, 0 for invalid, as realsense-ros publishes it

References:

* https://github.com/IntelRealSense/realsense-ros -- topic layout, frame names, ``CameraInfo`` shape.
* https://www.intelrealsense.com/depth-camera-d435i/ -- D435i data sheet. Colour FOV 69.4 x 42.5 deg;
  DEPTH FOV 87 x 58 deg; min-Z ~0.28 m at 848x480; usable range ~0.3-3 m.

Note on FOV. A real D435 images colour and depth through different optics, so the bundled
``realsense_d435`` model has one MuJoCo camera per stream, each with its data-sheet FOV and
resolution: ``fovy``/``width``/``height`` size the colour camera and ``depth_width``/``depth_height``
the depth one. A robot MJCF that carries a single ``d435_color`` camera (the OpenMANIPULATOR-X's
eye-in-hand one, at the depth FOV its experiment consumes) renders depth through it with
``depth_camera: d435_color``.
"""

from __future__ import annotations

import numpy as np

from roqsim import endpoint
from roqsim.context import SimContext
from roqsim.types import PointCloud

from .camera_common import CameraPlugin, join_topic
from .depth_camera import DepthCameraPlugin

#: realsense-ros publishes depth and the coloured cloud under `depth/`, and colour under `color/`,
#: so the two share no prefix -- the base class's single DEFAULT_TOPIC_PREFIX cannot express that.
DEPTH_PREFIX = "camera/depth"


class RealsenseD435Plugin(DepthCameraPlugin):
    DEFAULT_CAMERA = "d435_color"
    DEFAULT_FRAME_ID = "camera_color_optical_frame"
    DEFAULT_TOPIC_PREFIX = "camera/color"
    DEFAULT_RATE_HZ = 30.0
    DEFAULT_WIDTH = 640
    DEFAULT_HEIGHT = 480
    DEFAULT_DEPTH_FRAME_ID = "camera_depth_optical_frame"
    DEFAULT_DEPTH_CAMERA = "d435_depth"
    # The D435's own working range: min-Z ~0.28 m, usable to ~3 m. A wrong clip_far is not cosmetic
    # here -- it is what decides whether the wall behind the subject ends up in the occupancy map
    # as an obstacle.
    DEFAULT_CLIP_NEAR = 0.28
    DEFAULT_CLIP_FAR = 3.0

    def __init__(self, config=None, *, name=None, entity=None, label=None):
        super().__init__(config, name=name, entity=entity, label=label)
        self.points = bool(self.config.get("points", False))
        # `points` implies `depth`: the cloud IS the depth render, reprojected.
        self.depth = bool(self.config.get("depth", False)) or self.points
        self.depth_frame_id = self.config.get("depth_frame_id", self.DEFAULT_DEPTH_FRAME_ID)
        self._cloud: PointCloud | None = None
        self._uv: tuple[np.ndarray, np.ndarray] | None = None

    def validate_config(self, config: dict) -> list[str]:
        errors = super().validate_config(config)
        if config.get("registered_depth") and not (config.get("depth") or config.get("points")):
            errors.append("'registered_depth' needs the depth stream on: set 'depth: true'")
        return errors

    def _configure_extra(self, ctx: SimContext, prefix: str) -> None:
        if self.depth:
            # realsense-ros publishes depth aligned to colour (`align_depth.enable`) here.
            self._add_depth_endpoints(
                ctx,
                join_topic(DEPTH_PREFIX, "image_rect_raw"),
                self.depth_frame_id,
                registered_topic="camera/aligned_depth_to_color/image_raw",
            )

    # As expensive to serialise as the colour frame; see camera_common's `image`.
    @endpoint.out(
        name="points",
        rate="rate_hz",
        lazy=True,
        when="points",
        ros2=lambda self: {
            "topic": join_topic(DEPTH_PREFIX, "color/points"),
            "frame_id": self.depth_frame_id,
        },
    )
    def point_cloud(self) -> PointCloud | None:
        """The depth frame reprojected to points in the depth optical frame."""
        return self._cloud

    def _view_cameras(self):
        if not self.depth:
            return CameraPlugin._view_cameras(self)
        return super()._view_cameras()

    def _passes(self, ctx):
        if not self.depth:
            return CameraPlugin._passes(self, ctx)
        return super()._passes(ctx)

    def _capture_extra(self, ctx: SimContext, frames) -> None:
        if not self.depth:
            return
        super()._capture_extra(ctx, frames)
        if self.points:
            # No depth drawn this tick (only colour asked for): no cloud, never the last tick's.
            self._cloud = (
                None if self._depth is None else PointCloud(points=self._reproject(self._depth))
            )

    def _reset_extra(self, ctx: SimContext) -> None:
        super()._reset_extra(ctx)
        self._cloud = None

    def _reproject(self, depth: np.ndarray) -> np.ndarray:
        """Depth image -> (N, 3) float32 XYZ in the ROS optical frame (x right, y down, z forward).

        The depth pass gives the distance along the view direction (a z-buffer in
        metres, not a radial range), which is exactly the ``z`` a pinhole reprojection wants. Rows go
        DOWN the image while the MuJoCo camera's ``+y`` points up, so image ``v`` already runs along
        the optical frame's ``+y`` -- no sign flip beyond the intrinsics' principal point.

        ``inf`` marks "no return" (see ``clip_near``/``clip_far``); those pixels are dropped rather
        than emitted at some sentinel range, so an occupancy map never carves free space out of a
        pixel the sensor could not see.
        """
        intr = self._depth_intr
        h, w = depth.shape
        if self._uv is None or self._uv[0].shape != depth.shape:
            v, u = np.meshgrid(
                np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij"
            )
            self._uv = ((u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy)
        ux, vy = self._uv
        valid = np.isfinite(depth)
        z = depth[valid]
        return np.stack((ux[valid] * z, vy[valid] * z, z), axis=1).astype(np.float32, copy=False)
