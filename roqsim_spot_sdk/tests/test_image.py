"""The image service: fifteen sources from the five stations, an image from each, and every refused
request with the status the SDK reads."""

from __future__ import annotations

import io

import numpy as np
import pytest
from harness import RunningWorld, sdk_robot, world

pytest.importorskip("bosdyn.client")

STATIONS = ("frontleft", "frontright", "left", "right", "back")
SUFFIXES = ("fisheye_image", "depth", "depth_in_visual_frame")


@pytest.fixture(scope="module")
def images():
    """An image client against a world with the stations on; skipped where nothing can render."""
    from bosdyn.client.image import ImageClient

    running = RunningWorld(world({"start": "standing"}, cameras=True))
    try:
        client = sdk_robot(running).ensure_client(ImageClient.default_service_name)
        probe = client.get_image_from_sources(["back_depth"])[0]
        from bosdyn.api import image_pb2

        if probe.status == image_pb2.ImageResponse.STATUS_SOURCE_DATA_ERROR:
            pytest.skip("the cameras render nothing here (no offscreen GL)")
        yield running, client
    finally:
        running.close()


def test_fifteen_sources_with_the_stations_intrinsics(images):
    running, client = images
    from bosdyn.api import image_pb2

    sources = {s.name: s for s in client.list_image_sources()}
    assert set(sources) == {f"{s}_{x}" for s in STATIONS for x in SUFFIXES}
    fisheye = sources["frontleft_fisheye_image"]
    assert (fisheye.cols, fisheye.rows) == (640, 480)
    assert fisheye.pinhole.intrinsics.focal_length.x == pytest.approx(330.27)  # spot_body_camera.xml
    depth = sources["frontleft_depth"]
    assert (depth.cols, depth.rows, depth.depth_scale) == (424, 240, 1000.0)
    assert depth.image_type == image_pb2.ImageSource.IMAGE_TYPE_DEPTH
    registered = sources["frontleft_depth_in_visual_frame"]
    assert (registered.cols, registered.rows) == (640, 480)


def test_an_image_from_each_station(images):
    running, client = images
    from bosdyn.api import image_pb2
    from bosdyn.client.frame_helpers import get_a_tform_b
    from PIL import Image

    names = [f"{s}_{x}" for s in STATIONS for x in SUFFIXES]
    responses = client.get_image_from_sources(names)
    assert [r.source.name for r in responses] == names
    for r in responses:
        assert r.status == image_pb2.ImageResponse.STATUS_OK, r.source.name
        shot = r.shot
        if r.source.image_type == image_pb2.ImageSource.IMAGE_TYPE_DEPTH:
            assert shot.image.format == image_pb2.Image.FORMAT_RAW
            assert shot.image.pixel_format == image_pb2.Image.PIXEL_FORMAT_DEPTH_U16
            depth = np.frombuffer(shot.image.data, dtype="<u2")
            assert depth.size == shot.image.cols * shot.image.rows
        else:
            assert shot.image.format == image_pb2.Image.FORMAT_JPEG
            assert shot.image.pixel_format == image_pb2.Image.PIXEL_FORMAT_GREYSCALE_U8
            img = Image.open(io.BytesIO(shot.image.data))
            assert img.size == (640, 480) and img.mode == "L"
        # the sensor frame hangs from body in the shot's snapshot
        tf = get_a_tform_b(shot.transforms_snapshot, "body", shot.frame_name_image_sensor)
        assert tf is not None and abs(tf.x) < 0.6


def test_formats_and_resizing(images):
    running, client = images
    from bosdyn.api import image_pb2
    from bosdyn.client.image import build_image_request

    raw = build_image_request(
        "left_fisheye_image",
        image_format=image_pb2.Image.FORMAT_RAW,
        pixel_format=image_pb2.Image.PIXEL_FORMAT_RGB_U8,
        resize_ratio=0.5,
    )
    (r,) = client.get_image([raw])
    assert r.status == image_pb2.ImageResponse.STATUS_OK
    assert (r.shot.image.cols, r.shot.image.rows) == (320, 240)
    assert len(r.shot.image.data) == 320 * 240 * 3


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"image_source_name": "hand_color_image"}, "UnknownImageSourceError"),
        (
            {"image_source_name": "back_depth", "image_format": "FORMAT_JPEG"},
            "UnsupportedImageFormatRequestedError",
        ),
        (
            {"image_source_name": "back_fisheye_image", "image_format": "FORMAT_RLE"},
            "UnsupportedImageFormatRequestedError",
        ),
        (
            {"image_source_name": "back_depth", "pixel_format": "PIXEL_FORMAT_RGB_U8"},
            "UnsupportedPixelFormatRequestedError",
        ),
        (
            {"image_source_name": "back_fisheye_image", "resize_ratio": 2.0},
            "UnsupportedResizeRatioRequestedError",
        ),
    ],
)
def test_refused_requests(images, kwargs, error):
    running, client = images
    from bosdyn.api import image_pb2
    from bosdyn.client import image as sdk_image

    with pytest.raises(getattr(sdk_image, error)):
        client.get_image([image_pb2.ImageRequest(**kwargs)])


def test_no_frame_while_paused_is_a_source_data_error(images):
    running, client = images
    from bosdyn.client.image import SourceDataError

    running.pause()
    try:
        with pytest.raises(SourceDataError):
            client.get_image_from_sources(["right_depth"])
    finally:
        running.resume()


def test_a_reset_ends_a_wait_for_a_frame_and_releases_its_claim(images):
    import threading
    import time

    running, client = images
    from bosdyn.client.image import SourceDataError

    errors = []

    def fetch():
        try:
            client.get_image_from_sources(["left_depth"])
        except SourceDataError as exc:
            errors.append(exc)

    running.pause()  # no frame comes while paused
    try:
        thread = threading.Thread(target=fetch)
        thread.start()
        time.sleep(0.5)
        started = time.monotonic()
        running.reset()
        thread.join(5)
        assert errors and time.monotonic() - started < 2.0  # ended by the reset, not the 3 s wait
        claims = running.on_physics(
            lambda ctx: sum(
                ep.claims for ep in ctx.interface.all() if ep.producer.startswith("robot.left.")
            )
        )
        assert claims == 0
    finally:
        running.resume()


def test_float_depth_in_metres_is_served_in_millimetres():
    from types import SimpleNamespace

    from bosdyn.api import image_pb2

    from roqsim_spot_sdk.services.image import _encode

    img = image_pb2.Image
    source = SimpleNamespace(
        depth=True,
        proto=SimpleNamespace(
            pixel_formats=[img.PIXEL_FORMAT_DEPTH_U16], image_formats=[img.FORMAT_RAW]
        ),
    )
    metres = np.array([[0.353, 1.5, 4.0], [np.inf, np.nan, 0.0]], dtype=np.float32)
    frame = SimpleNamespace(data=metres, encoding="32FC1")
    status, payload, cols, rows, _fmt, _pix = _encode(image_pb2.ImageRequest(), source, frame)
    assert status == image_pb2.ImageResponse.STATUS_OK
    served = np.frombuffer(payload, dtype="<u2").reshape(rows, cols)
    assert served.tolist() == [[353, 1500, 4000], [0, 0, 0]]


@pytest.mark.parametrize("encoding", ["16UC1", "32FC1"])
def test_a_depth_image_is_resized_without_blending(encoding):
    from types import SimpleNamespace

    from bosdyn.api import image_pb2

    from roqsim_spot_sdk.services.image import _encode

    img = image_pb2.Image
    source = SimpleNamespace(
        depth=True,
        proto=SimpleNamespace(
            pixel_formats=[img.PIXEL_FORMAT_DEPTH_U16], image_formats=[img.FORMAT_RAW]
        ),
    )
    millimetres = np.arange(48, dtype=np.uint16).reshape(6, 8) * 100
    data = millimetres.astype(np.float32) / 1000.0 if encoding == "32FC1" else millimetres
    frame = SimpleNamespace(data=data, encoding=encoding)
    request = image_pb2.ImageRequest(resize_ratio=0.5)
    status, payload, cols, rows, _fmt, _pix = _encode(request, source, frame)
    assert status == image_pb2.ImageResponse.STATUS_OK
    assert (cols, rows) == (4, 3)
    served = np.frombuffer(payload, dtype="<u2").reshape(rows, cols)
    assert served.tolist() == millimetres[::2, ::2].tolist()
