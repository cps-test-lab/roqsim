"""``image``: the five body-camera stations, three sources each, as the robot names them.

Each enabled station (``spot_body_camera``, nested in the robot's entry under the station's name)
offers ``<station>_fisheye_image`` (greyscale, or colour on a station set to ``bgr8``),
``<station>_depth`` (``DEPTH_U16`` in millimetres, ``depth_scale`` 1000) and
``<station>_depth_in_visual_frame`` (depth in the fisheye image's frame and size), with size and
pinhole intrinsics from the station's own ``camera_info``. A station switched off is not listed.

``GetImage`` claims the station's stream (the stations render on demand), waits for the next frame
of its 15 Hz grid (a reset in between ends the wait), releases it, and answers with that frame: JPEG by default for a visual source and
RAW for depth, as the SDK's ``build_image_request`` describes the robot's choice; ``quality_percent``
and ``resize_ratio`` in (0, 1] apply. The shot carries the frame's acquisition time in robot time,
its sensor frame (``<station>_fisheye`` for the image and the registered depth, ``<station>`` for
depth) and a snapshot from ``body`` to it, with ``odom`` and ``vision``.

Refused per image, with the status the SDK reads: an unknown source ``STATUS_UNKNOWN_CAMERA``; a pixel
format the source does not offer (after ``fallback_formats``)
``STATUS_UNSUPPORTED_PIXEL_FORMAT_REQUESTED``; RLE, or JPEG depth,
``STATUS_UNSUPPORTED_IMAGE_FORMAT_REQUESTED``; a ratio outside (0, 1]
``STATUS_UNSUPPORTED_RESIZE_RATIO_REQUESTED``; no frame within ``FRAME_TIMEOUT`` s of wall time -- a
paused run, a camera that cannot render -- ``STATUS_SOURCE_DATA_ERROR``.
"""

from __future__ import annotations

import io
import threading
from dataclasses import dataclass, field

import mujoco
import numpy as np
from bosdyn.api import image_pb2, image_service_pb2, image_service_pb2_grpc

from ..kinematics import add_edge, quat_mat
from ..server import Robot, Service, rpc

IMG = image_pb2.Image
SRC = image_pb2.ImageSource
STATUS = image_pb2.ImageResponse
STATIONS = ("frontleft", "frontright", "left", "right", "back")
FRAME_TIMEOUT = 3.0
DEFAULT_QUALITY = 75.0


@dataclass
class Source:
    name: str
    station: str
    stream: object  # the Endpoint of the frames
    info: object  # the Endpoint of its CameraInfo
    depth: bool
    sensor_frame: str
    proto: image_pb2.ImageSource = field(default_factory=image_pb2.ImageSource)


def find_sources(entity: str, ctx) -> dict[str, Source]:
    """The image sources of the stations nested under ``entity`` (physics thread)."""
    eps = {}
    for ep in ctx.interface.all():
        parts = ep.producer.split(".")
        if len(parts) >= 3 and parts[0] == entity and parts[-2] in STATIONS:
            eps[(parts[-2], ep.name)] = ep
    sources = {}
    for station in STATIONS:
        for suffix, stream, info, depth, frame in (
            ("fisheye_image", "image", "camera_info", False, f"{station}_fisheye"),
            ("depth", "depth", "depth_camera_info", True, station),
            (
                "depth_in_visual_frame",
                "registered_depth",
                "registered_depth_camera_info",
                True,
                f"{station}_fisheye",
            ),
        ):
            if (station, stream) in eps and (station, info) in eps:
                name = f"{station}_{suffix}"
                source = Source(
                    name, station, eps[(station, stream)], eps[(station, info)], depth, frame
                )
                _fill_source(source)
                sources[name] = source
    return sources


def _fill_source(source: Source) -> None:
    info = source.info.read()
    p = source.proto
    p.name = source.name
    p.cols, p.rows = int(info.width), int(info.height)
    intr = p.pinhole.intrinsics
    intr.focal_length.x, intr.focal_length.y = float(info.fx), float(info.fy)
    intr.principal_point.x, intr.principal_point.y = float(info.cx), float(info.cy)
    if source.depth:
        p.depth_scale = 1000.0
        p.image_type = SRC.IMAGE_TYPE_DEPTH
        p.pixel_formats[:] = [IMG.PIXEL_FORMAT_DEPTH_U16]
        p.image_formats[:] = [IMG.FORMAT_RAW]
    else:
        p.image_type = SRC.IMAGE_TYPE_VISUAL
        p.pixel_formats[:] = [IMG.PIXEL_FORMAT_GREYSCALE_U8, IMG.PIXEL_FORMAT_RGB_U8]
        p.image_formats[:] = [IMG.FORMAT_JPEG, IMG.FORMAT_RAW]


def _site_pose(ctx, name_suffix: str, base_body: int):
    """The pose in the base body of the model's site whose name ends with ``name_suffix``."""
    m, d = ctx.model, ctx.data
    for i in range(m.nsite):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, i) or ""
        if name == name_suffix or name.endswith("_" + name_suffix):
            rb = quat_mat(d.xquat[base_body])
            rs = d.site_xmat[i].reshape(3, 3)
            return rb.T @ (d.site_xpos[i] - d.xpos[base_body]), rb.T @ rs
    return None


@dataclass
class Pending:
    sources: list[Source]
    since: float  # sim time the claim was made at
    frames: dict = field(default_factory=dict)  # source name -> (Image, snapshot proto)
    done: threading.Event = field(default_factory=threading.Event)


class Images:
    def __init__(self, robot: Robot):
        self.robot = robot
        self.sources: dict[str, Source] | None = None
        self._pending: list[Pending] = []
        robot.post_step_hooks.append(self._collect)
        robot.reset_hooks.append(self._reset)

    def ensure_sources(self, ctx) -> dict[str, Source]:
        if self.sources is None:
            self.sources = find_sources(self.robot.entity, ctx)
        return self.sources

    def claim(self, pending: Pending, ctx) -> None:
        for ep in {id(s.stream): s.stream for s in pending.sources}.values():
            ep.claim()
        pending.since = ctx.sim_time
        self._pending.append(pending)

    def drop(self, pending: Pending, ctx) -> None:
        if pending in self._pending:
            self._pending.remove(pending)
            self._release(pending)

    def _reset(self, ctx) -> None:
        """A reset ends every wait: its claims are released, and what it lacks is a data error."""
        for pending in self._pending:
            self._release(pending)
            pending.done.set()
        self._pending.clear()

    def _release(self, pending: Pending) -> None:
        for ep in {id(s.stream): s.stream for s in pending.sources}.values():
            ep.release()

    def _collect(self, ctx) -> None:
        if not self._pending:
            return
        for pending in list(self._pending):
            for source in pending.sources:
                if source.name in pending.frames:
                    continue
                frame = source.stream.read()
                if frame is None or frame.stamp is None or frame.stamp < pending.since - 1e-9:
                    continue
                pending.frames[source.name] = (frame, self._snapshot(ctx, source))
            if len(pending.frames) == len(pending.sources):
                self._pending.remove(pending)
                self._release(pending)
                pending.done.set()

    def _snapshot(self, ctx, source: Source):
        snap = image_pb2.ImageCapture().transforms_snapshot
        self.robot.frames.fill_snapshot(snap, ctx.data)
        station = _site_pose(ctx, source.station, self.robot.spot.base_body)
        if station is not None:
            add_edge(snap, source.station, "body", station[0], station[1])
            fisheye = _site_pose(ctx, f"{source.station}_fisheye", self.robot.spot.base_body)
            if fisheye is not None:
                rel_rot = station[1].T @ fisheye[1]
                rel_pos = station[1].T @ (fisheye[0] - station[0])
                add_edge(snap, f"{source.station}_fisheye", source.station, rel_pos, rel_rot)
        return snap


def _encode(request, source: Source, frame) -> tuple[int, bytes, int, int, int, int]:
    """``(status, data, cols, rows, format, pixel_format)`` for one request and its frame."""
    data = np.asarray(frame.data)
    ratio = request.resize_ratio or 1.0
    if not 0.0 < ratio <= 1.0:
        return STATUS.STATUS_UNSUPPORTED_RESIZE_RATIO_REQUESTED, b"", 0, 0, 0, 0
    wanted = [request.pixel_format] if request.pixel_format else []
    wanted += list(request.fallback_formats)
    offered = list(source.proto.pixel_formats)
    if wanted:
        chosen = next((p for p in wanted if p in offered), None)
        if chosen is None:
            return STATUS.STATUS_UNSUPPORTED_PIXEL_FORMAT_REQUESTED, b"", 0, 0, 0, 0
    else:
        chosen = offered[0] if source.depth or data.ndim == 2 else IMG.PIXEL_FORMAT_RGB_U8
    fmt = request.image_format or (IMG.FORMAT_RAW if source.depth else IMG.FORMAT_JPEG)
    if fmt not in source.proto.image_formats:
        return STATUS.STATUS_UNSUPPORTED_IMAGE_FORMAT_REQUESTED, b"", 0, 0, 0, 0

    from PIL import Image as PILImage

    if source.depth:
        if frame.encoding == "32FC1":  # metres, inf or nan for no return: millimetres, 0 for none
            mm = np.where(np.isfinite(data) & (data > 0), np.rint(data * 1000.0), 0.0)
            pixels = np.clip(mm, 0, np.iinfo(np.uint16).max).astype(np.uint16)
        else:
            pixels = data.astype(np.uint16)
    elif chosen == IMG.PIXEL_FORMAT_GREYSCALE_U8:
        if data.ndim == 3:
            rgb = data[..., ::-1] if frame.encoding == "bgr8" else data
            pixels = np.asarray(PILImage.fromarray(np.ascontiguousarray(rgb)).convert("L"))
        else:
            pixels = data
    else:
        if data.ndim == 2:
            pixels = np.repeat(data[..., None], 3, axis=2)
        else:
            pixels = data[..., ::-1] if frame.encoding == "bgr8" else data
    pixels = np.ascontiguousarray(pixels)
    rows, cols = pixels.shape[:2]
    if ratio < 1.0:
        full_rows, full_cols = rows, cols
        cols, rows = max(1, round(cols * ratio)), max(1, round(rows * ratio))
        if source.depth:
            # Nearest neighbour, so no depth is blended across an edge; in NumPy, since Pillow has
            # no 16-bit mode to resize a depth image in.
            ys = (np.arange(rows) * full_rows) // rows
            xs = (np.arange(cols) * full_cols) // cols
            pixels = np.ascontiguousarray(pixels[ys[:, None], xs[None, :]])
        else:
            img = PILImage.fromarray(pixels).resize((cols, rows), PILImage.BILINEAR)
            pixels = np.asarray(img, dtype=np.uint8)
    if fmt == IMG.FORMAT_JPEG:
        buf = io.BytesIO()
        quality = int(round(request.quality_percent or DEFAULT_QUALITY))
        PILImage.fromarray(pixels).save(buf, "JPEG", quality=max(1, min(100, quality)))
        payload = buf.getvalue()
    else:
        payload = pixels.astype("<u2" if source.depth else np.uint8).tobytes()
    return STATUS.STATUS_OK, payload, cols, rows, fmt, chosen


class ImageServicer(image_service_pb2_grpc.ImageServiceServicer):
    def __init__(self, robot: Robot):
        self.robot = robot
        self.images = Images(robot)

    def _sources(self) -> dict[str, Source]:
        if self.images.sources is None:
            self.robot.on_physics(self.images.ensure_sources)
        return self.images.sources

    @rpc(image_pb2.ListImageSourcesResponse)
    def ListImageSources(self, request, response, context):
        for source in self._sources().values():
            response.image_sources.add().CopyFrom(source.proto)

    @rpc(image_pb2.GetImageResponse)
    def GetImage(self, request, response, context):
        sources = self._sources()
        known = [r for r in request.image_requests if r.image_source_name in sources]
        pending = Pending(
            list({r.image_source_name: sources[r.image_source_name] for r in known}.values()), 0.0
        )
        if pending.sources:
            self.robot.on_physics(lambda ctx: self.images.claim(pending, ctx))
            if not pending.done.wait(FRAME_TIMEOUT):
                self.robot.ctx.post(lambda ctx: self.images.drop(pending, ctx))
        for req in request.image_requests:
            out = response.image_responses.add()
            source = sources.get(req.image_source_name)
            if source is None:
                out.status = STATUS.STATUS_UNKNOWN_CAMERA
                continue
            out.source.CopyFrom(source.proto)
            captured = pending.frames.get(source.name)
            if captured is None:
                out.status = STATUS.STATUS_SOURCE_DATA_ERROR
                continue
            frame, snapshot = captured
            status, payload, cols, rows, fmt, pixel = _encode(req, source, frame)
            out.status = status
            if status != STATUS.STATUS_OK:
                continue
            shot = out.shot
            self.robot.timestamp(shot.acquisition_time, self.robot.clock.robot_ns_of(frame.stamp))
            shot.transforms_snapshot.CopyFrom(snapshot)
            shot.frame_name_image_sensor = source.sensor_frame
            shot.image.cols, shot.image.rows = cols, rows
            shot.image.data = payload
            shot.image.format = fmt
            shot.image.pixel_format = pixel


def service(robot: Robot) -> Service:
    return Service(
        name="image",
        type=image_service_pb2.DESCRIPTOR.services_by_name["ImageService"].full_name,
        authority="image.spot.robot",
        add=image_service_pb2_grpc.add_ImageServiceServicer_to_server,
        servicer=ImageServicer(robot),
    )
