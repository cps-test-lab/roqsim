"""Rebuilding a camera's and a lidar's streams from a recording (``roqsim.rebuild``).

The claim under test is that a rebuilt frame IS the sensor's frame: the same pixels, depth and scan
the sensor produces at that state with that seed, noise included -- not a look-alike from a generic
renderer -- and that every way of asking for something the recording cannot give is refused.
"""

from __future__ import annotations

import json

import mujoco
import numpy as np
import pytest
import yaml

from roqsim.capture import StateRecorder, snap_fps
from roqsim.check import check_world
from roqsim.config import load_config
from roqsim.engine import Engine
from roqsim.mcap_format import RecordingError
from roqsim.rebuild import META_REBUILD, RebuildError, main, open_streams, write_mcap
from roqsim.types import Image

_SCENE = """
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <geom type="plane" size="5 5 .1" rgba=".3 .3 .3 1"/>
    <body name="box" pos="2 0 1">
      <freejoint/>
      <geom type="box" size=".3 .3 .3" rgba=".8 .1 .1 1"/>
    </body>
    <body name="base" pos="0 0 .3">
      <camera name="cam" pos="0 0 .3" xyaxes="0 -1 0 0 0 1" fovy="45" resolution="64 48"/>
      <site name="scan" pos="0 0 .3"/>
    </body>
  </worldbody>
</mujoco>
"""

OAKD = "roqsim_sensors.plugins.oakd_camera:OakDCameraPlugin"
D435 = "roqsim_sensors.plugins.realsense_d435:RealsenseD435Plugin"


def _world(tmp_path, *, moving=True, **camera):
    scene = tmp_path / "s.xml"
    scene.write_text(_SCENE if moving else _SCENE.replace("<freejoint/>", ""))
    doc = {
        "sim": {"world": str(scene)},
        "components": [
            {
                OAKD: {
                    "camera": "cam",
                    "depth_camera": "cam",
                    "rate_hz": 25,
                    "noise": {"gaussian_sigma": 4},
                    **camera,
                },
                "name": "oakd",
            },
            {"lidar": {"site": "scan", "num_rays": 64, "range_stddev": 0.05}, "name": "front"},
        ],
    }
    path = tmp_path / "w.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path


def _record(world, path, *, steps=300, seed=7, live=None, ticks=True):
    """Run *world* with a recorder; with *live*, store each sample's camera and lidar capture.

    The live capture follows an ``mj_forward``: inside ``post_step`` MuJoCo's body poses are still
    the ones from before the step's integration, while the state and the stamp are after it.
    """
    engine = Engine(load_config(str(world)))
    engine.ctx.seed = seed
    engine.setup()
    engine.reset()
    rec = StateRecorder(
        engine.ctx, path, snap_fps(25, 0.002), world=str(world), config=engine.config, ticks=ticks
    )
    plugins = {p.address: p for p in engine.plugins}
    eps = {(e.producer, e.name): e for e in engine.ctx.interface.all()}
    try:
        for _ in range(steps):
            engine.step()
            if rec.sample(engine.ctx) and live is not None:
                mujoco.mj_forward(engine.ctx.model, engine.ctx.data)
                plugins["oakd"].capture(engine.ctx)
                plugins["front"].capture(engine.ctx)
                t = round(engine.ctx.sim_time, 9)
                live[t] = {
                    "image": eps["oakd", "image"].read().data.copy(),
                    "depth": eps["oakd", "depth"].read().data.copy(),
                    "scan": np.array(eps["front", "scan"].read().ranges, copy=True),
                }
        rec.close()
    finally:
        engine.shutdown()
    return path


@pytest.fixture
def recorded(tmp_path):
    live: dict = {}
    path = _record(_world(tmp_path), tmp_path / "run.mcap", live=live)
    return path, live


def test_a_rebuilt_frame_is_the_sensors_own_at_that_state_and_seed(recorded):
    path, live = recorded
    seen = 0
    with open_streams(path) as streams:
        chosen = streams.select(["oakd/image", "oakd/depth", "front/scan"])
        for frame in streams.frames(chosen, rate=25):
            want = live[round(frame.sim_time, 9)]
            if frame.stream.name == "scan":
                np.testing.assert_array_equal(frame.payload.ranges, want["scan"])
            else:
                np.testing.assert_array_equal(frame.payload.data, want[frame.stream.name])
            seen += 1
    assert seen == 3 * len(live) > 30


def test_on_a_static_scene_it_equals_what_the_live_sensor_published(tmp_path):
    """No mj_forward here: the frames are the ones the camera's own post_step produced live."""
    world = _world(tmp_path, moving=False)
    engine = Engine(load_config(str(world)))
    engine.ctx.seed = 3
    engine.setup()
    engine.reset()
    rec = StateRecorder(
        engine.ctx, tmp_path / "r.mcap", snap_fps(25, 0.002), world=str(world), config=engine.config
    )
    image = next(e for e in engine.ctx.interface.all() if e.name == "image")
    published = {}
    for _ in range(200):
        engine.step()
        rec.sample(engine.ctx)
        frame = image.read()
        published[round(frame.stamp, 9)] = frame.data.copy()
    rec.close()
    engine.shutdown()
    with open_streams(tmp_path / "r.mcap") as streams:
        frames = list(streams.frames(streams.select(["oakd/image"]), rate=25))
    matched = [f for f in frames if round(f.sim_time, 9) in published]
    assert len(matched) == len(frames) > 5
    for f in matched:
        np.testing.assert_array_equal(f.payload.data, published[round(f.sim_time, 9)])


def test_a_moment_is_restored_directly_and_matches_the_range(recorded):
    path, live = recorded
    with open_streams(path) as streams:
        chosen = streams.select(["oakd/image"])
        later = sorted(live)[-3]
        (one,) = streams.frames(chosen, at=[later + 0.001])
        assert one.sim_time == pytest.approx(later)
        np.testing.assert_array_equal(one.payload.data, live[round(one.sim_time, 9)]["image"])


def test_every_stream_of_a_rebuildable_sensor_is_listed_with_its_payload(recorded):
    path, _ = recorded
    with open_streams(path) as streams:
        listed = {s.path: s for s in streams.streams}
        default = [s.path for s in streams.select()]
    assert listed["oakd/image"].payload == "roqsim.types.Image"
    assert listed["oakd/camera_info"].payload == "roqsim.types.CameraInfo"
    assert listed["front/scan"].payload == "roqsim.types.LaserScan"
    assert listed["oakd/camera_info"].cost is None and listed["oakd/image"].cost == "render"
    # A frame is the sensor's payload: the compressed and the raw image are one array, both kept.
    assert {"oakd/image", "oakd/image_compressed", "oakd/depth", "front/scan"} <= set(default)


def test_refusals(recorded, tmp_path):
    path, _ = recorded
    with open_streams(path) as streams:
        with pytest.raises(RebuildError, match="names no rebuildable sensor"):
            streams.select(["nope"])
        chosen = streams.select(["oakd"])
        with pytest.raises(RebuildError, match="above this recording's 25 fps"):
            list(streams.frames(chosen, rate=50))
        with pytest.raises(RebuildError, match="does not divide.*8.33333 and 12.5"):
            list(streams.frames(chosen, rate=10))
        with pytest.raises(RecordingError, match="outside this recording"):
            list(streams.frames(chosen, at=[99.0]))
    other = tmp_path / "other.xml"
    other.write_text(_SCENE.replace("<freejoint/>", ""))
    with pytest.raises(RecordingError, match="does not match this recording"):
        open_streams(path, str(other))


def test_a_recording_without_a_seed_is_refused(tmp_path):
    path = _record(_world(tmp_path), tmp_path / "run.mcap", steps=30)
    import roqsim.rebuild as rebuild

    rec = rebuild.open_recording(path)
    rec.meta["seed"] = None
    with pytest.raises(RebuildError, match="records no seed"):
        rebuild.Streams(rec)


def test_the_default_rate_is_the_sensors_own_at_its_ticks(tmp_path):
    path = _record(_world(tmp_path, rate_hz=10), tmp_path / "run.mcap", steps=200)
    with open_streams(path) as streams:
        manifest = streams.manifest(streams.select(["oakd/image"]))
    (entry,) = manifest["streams"]
    assert entry["rate_hz"] == 10 and entry["rebuilt_rate_hz"] == pytest.approx(10)
    assert entry["moments"] == "ticks" and entry["frames"] == 4  # steps 1, 51, 101, 151


def test_without_the_ticks_the_rate_is_the_highest_the_grid_holds(tmp_path):
    path = _record(_world(tmp_path, rate_hz=10), tmp_path / "run.mcap", steps=200, ticks=False)
    with open_streams(path) as streams:
        manifest = streams.manifest(streams.select(["oakd/image"]))
    (entry,) = manifest["streams"]
    assert entry["moments"] == "samples"
    assert entry["rate_hz"] == 10 and entry["rebuilt_rate_hz"] == pytest.approx(25 / 3)


def test_on_a_moving_scene_every_frame_is_the_one_the_camera_drew_byte_for_byte(tmp_path):
    """The camera draws from the poses before the step's integration, at the step's stamp; the
    tick samples keep exactly that state in float64, so the rebuild is the run's frame, colour and
    depth, every one of them."""
    world = _world(tmp_path, rate_hz=10)
    engine = Engine(load_config(str(world)))
    engine.ctx.seed = 5
    engine.setup()
    engine.reset()
    rec = StateRecorder(
        engine.ctx, tmp_path / "r.mcap", snap_fps(25, 0.002), world=str(world), config=engine.config
    )
    eps = {e.name: e for e in engine.ctx.interface.all() if e.producer == "oakd"}
    for ep in (eps["image"], eps["depth"]):
        ep.claim()  # a consumer from the start, as a bag recording every topic is
    box = mujoco.mj_name2id(engine.ctx.model, mujoco.mjtObj.mjOBJ_BODY, "box")
    published = {}
    for k in range(400):
        engine.ctx.data.xfrc_applied[box, 0] = 40.0  # push the box through the view
        engine.step()
        rec.sample(engine.ctx)
        frame = eps["image"].read()
        if frame is not None and round(frame.stamp, 9) not in published:
            published[round(frame.stamp, 9)] = (
                frame.data.copy(),
                eps["depth"].read().data.copy(),
            )
    rec.close()
    engine.shutdown()
    with open_streams(tmp_path / "r.mcap") as streams:
        frames = list(streams.frames(streams.select(["oakd/image", "oakd/depth"])))
    stamps = sorted({round(f.sim_time, 9) for f in frames})
    assert stamps == sorted(published) and len(stamps) == 8
    for f in frames:
        colour, depth = published[round(f.sim_time, 9)]
        live = colour if f.stream.name == "image" else depth
        assert f.payload.data.tobytes() == live.tobytes(), f"{f.stream.path} at {f.sim_time}"


def test_the_mcap_sink_holds_the_payloads_as_a_recording_stores_an_output(recorded, tmp_path):
    from mcap.reader import make_reader

    from roqsim import payload as P

    path, live = recorded
    out = tmp_path / "sensors.mcap"
    with open_streams(path) as streams:
        chosen = streams.select(["oakd/image", "front/scan"])
        manifest = streams.manifest(chosen, rate=25)
        counts = write_mcap(streams.frames(chosen, rate=25), out, manifest)
    assert manifest["frames"] == sum(counts.values()) == 2 * len(live)
    assert manifest["source"]["seed"] == 7 and len(manifest["source"]["sha256"]) == 64
    assert manifest["message_encoding"] == "cbor"
    with open(out, "rb") as fh:
        reader = make_reader(fh)
        summary = reader.get_summary()
        assert summary.statistics.message_count == manifest["frames"]
        assert summary.chunk_indexes and all(c.compression == "zstd" for c in summary.chunk_indexes)
        topics = {c.topic: summary.schemas[c.schema_id].name for c in summary.channels.values()}
        assert topics["outputs/oakd/image"] == "roqsim.types.Image"
        assert topics["outputs/front/scan"] == "roqsim.types.LaserScan"
        (meta,) = [m for m in reader.iter_metadata() if m.name == META_REBUILD]
        assert json.loads(meta.metadata["json"])["frames"] == manifest["frames"]
        messages = list(reader.iter_messages(topics=["outputs/oakd/image"]))
    assert len(messages) == len(live)
    t = messages[0][2].log_time / 1e9
    image = P.decode_as(messages[0][2].data, Image)
    assert image.data.tobytes() == live[round(t, 9)]["image"].tobytes()


def test_the_command_lists_and_writes(recorded, tmp_path, capsys):
    path, _ = recorded
    assert main(["--state", str(path), "--list"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert "oakd/image_compressed" in {s["path"] for s in listed["streams"]}
    out = tmp_path / "o.mcap"
    assert main(["--state", str(path), "--sensor", "front", "--output", str(out)]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["written"] == {"front/scan": record["frames"]} and out.exists()
    assert record["timing"]["first_frame_s"] is not None
    assert main(["--state", str(path), "--sensor", "nope"]) == 2


def test_check_says_which_endpoints_a_rebuild_produces(tmp_path):
    report = check_world(str(_world(tmp_path)))
    image = next(e for e in report["world"]["endpoints"] if e["name"] == "image")
    info = next(e for e in report["world"]["endpoints"] if e["name"] == "camera_info")
    scan = next(e for e in report["world"]["endpoints"] if e["name"] == "scan")
    assert (image["lazy"], image["cost"], image["rebuildable"]) == (True, "render", True)
    assert (info["lazy"], info["cost"], info["rebuildable"]) == (False, None, True)
    assert (scan["cost"], scan["rebuildable"]) == ("raycast", True)


def test_check_says_how_a_recording_keeps_each_output(tmp_path):
    """The rule (roqsim.endpoint_record): a render is rebuilt, a cheap output stored, a ray cast
    stored within the budget and rebuilt above it."""
    world = _world(tmp_path)
    doc = yaml.safe_load(world.read_text())
    doc["components"].append({"livox_mid360": {"site": "scan"}, "name": "mid"})
    world.write_text(yaml.safe_dump(doc))
    rows = {e["path"]: e for e in check_world(str(world))["world"]["endpoints"]}
    assert rows["oakd/image"]["record"] == "rebuilt"
    assert rows["oakd/depth"]["record"] == "rebuilt"
    assert rows["oakd/camera_info"]["record"] == "stored"
    assert rows["front/scan"]["record"] == "stored"  # 64 rays at 10 Hz: 2.5 KiB/s
    assert rows["mid/cloud"]["record"] == "rebuilt"  # tens of thousands of points
    assert "KiB/s" in rows["mid/cloud"]["record_reason"]


def test_the_recording_and_the_rebuild_say_what_they_drew_on(recorded, capsys):
    from roqsim.recording import open_recording

    path, _ = recorded
    with open_recording(path) as rec:
        run_gl = rec.meta["gl"]
    assert run_gl and {"backend", "device", "software"} <= set(run_gl[0])
    assert main(["--state", str(path), "--sensor", "oakd", "--at", "0.4"]) == 0
    gl = json.loads(capsys.readouterr().out)["gl"]
    # Drawn in the process that drew the run, so on the same device.
    assert gl["run"] == run_gl and gl["rebuild"] and gl["same_device"] is True


def test_a_stream_alone_draws_only_the_pass_it_needs_and_is_the_runs_frame(recorded):
    """Depth alone draws no colour image and colour alone no depth: the OAK-D renders its depth
    through the colour camera, so each pass can be left out, and what is drawn is the run's."""
    path, live = recorded
    with open_streams(path) as streams:
        camera = streams._plugins["oakd"]
        eps = {e.name: e for e in streams._ctx.interface.all() if e.producer == "oakd"}
        for name, other, skipped in (("depth", "image", "rgb"), ("image", "depth", "depth")):
            seen = 0
            for frame in streams.frames(streams.select([f"oakd/{name}"]), rate=25):
                want = live[round(frame.sim_time, 9)][name]
                assert frame.payload.data.tobytes() == want.tobytes()
                assert not camera._frames["color"].drawn(skipped), f"{skipped} drawn for {name}"
                assert eps[other].read() is None
                seen += 1
            assert seen == len(live) > 10
