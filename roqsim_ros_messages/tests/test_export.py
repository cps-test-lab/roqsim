"""roqsim rebuild --format rosbag: a ROS 2 bag of what the run's bridge published, from the run's recording.

The bridge here is a stand-in that binds and records as the ROS 2 bridge does -- the type table's
own resolution, the frame prefix, the TF it derives, the clock -- without rclpy; the ROS 2 bridge's
own record is checked against ROS in its package (``test_record.py``).
"""

from __future__ import annotations

import json

import mujoco
import numpy as np
import pytest
import yaml

from roqsim import endpoint
from roqsim import types as T
from roqsim.bridge import BridgeBase
from roqsim.capture import StateRecorder, snap_fps
from roqsim.config import load_config
from roqsim.engine import Engine
from roqsim.endpoint import path_of
from roqsim.plugin import Plugin
from roqsim.rebuild import main as rebuild_main
from roqsim_ros_messages import fills, typemap
from roqsim_ros_messages import msg as M
from roqsim_ros_messages.export import Export, main, run_export

rosbags = pytest.importorskip("rosbags.highlevel")
typesys = pytest.importorskip("rosbags.typesys")

SCENE = """
<mujoco>
  <option timestep="0.01"/>
  <worldbody>
    <geom type="plane" size="5 5 .1" rgba=".3 .3 .3 1"/>
    <body name="box" pos="2 0 .4"><freejoint/><geom type="box" size=".3 .3 .3" rgba=".8 .1 .1 1"/></body>
    <body name="base" pos="0 0 .3">
      <camera name="cam" pos="0 0 .3" xyaxes="0 -1 0 0 0 1" fovy="45" resolution="64 48"/>
      <site name="scan" pos="0 0 .3"/>
    </body>
  </worldbody>
</mujoco>
"""


class Wheels(Plugin):
    """Odometry that only the stepping knows, with the transform the bridge derives from it."""

    def configure(self, ctx) -> None:
        self._ctx = ctx

    @endpoint.out(rate=50.0, ros2={"emit_tf": True})
    def odom(self) -> T.Odometry:
        """An integral of the run, as a wheel odometry is."""
        t = self._ctx.sim_time
        return T.Odometry.planar(0.1 * t, 0.0, 0.05 * t, 0.1, 0.0, 0.05)

    @endpoint.stream(T.Twist)
    def cmd_vel(self, vx: float = 0.0, wz: float = 0.0) -> None:
        """A command."""


class Legs(Plugin):
    """A robot's moving link, on TF beside the odometry's transform."""

    def configure(self, ctx) -> None:
        self._ctx = ctx

    @endpoint.out(rate=25.0, ros2={"tf": True})
    def links(self) -> T.Transforms:
        """A leg swinging about y."""
        a = 0.5 * self._ctx.sim_time
        return T.Transforms(
            [
                T.Transform(
                    "base_link",
                    "leg",
                    np.array([0.3, 0.0, 0.0]),
                    np.array([np.cos(a), 0.0, np.sin(a), 0.0]),
                )
            ]
        )


class FakeRos2(BridgeBase):
    """Binds as the ROS 2 bridge binds (the type table's resolution, namespaced frames) and records
    what it published the way Ros2Bridge.record() does."""

    BACKEND = "ros2"
    published: dict

    def _setup(self, ctx) -> None:
        self.published = {}
        self.prefix = self.config.get("frame_prefix", "")

    def _hints_for(self, ep):
        binding = typemap.resolve(ep)
        if binding is None or binding.hints is None:
            return None
        return binding.hints

    def _make_output(self, ep, hints):
        binding = typemap.resolve(ep)
        topic = "/" + "/".join(p for p in (ep.namespace, hints["topic"].lstrip("/")) if p)
        self._names[id(ep)] = {"topic": topic, "type": hints["type"], "qos": hints["qos"]}
        return {
            "ep": ep,
            "hints": {**binding.hints, "frame_prefix": self.prefix},
            "fill": binding.fill,
            "emit_tf": bool(binding.hints.get("emit_tf")),
        }

    def _make_input(self, ep, hints, on_payload):
        self._names[id(ep)] = {"topic": "/" + hints["topic"], "type": hints["type"]}

    def _publish(self, handle, payload, stamp):
        ep = handle["ep"]
        mtype = M.canonical(self._names[id(ep)]["type"])
        message = M.new(mtype)
        handle["fill"](message, payload, fills.to_time(stamp), handle["hints"])
        self.published.setdefault(self._names[id(ep)]["topic"], {})[round(stamp, 9)] = M.serialize(
            message, mtype
        )

    def record(self) -> dict:
        out = super().record()
        for o in self._outputs:
            row = out["bindings"][path_of(o.endpoint)]
            row["hints"] = {k: v for k, v in o.handle["hints"].items() if k != "qos"}
            row["emit_tf"] = o.handle["emit_tf"]
            row["static"] = False
        out["ros2"] = {
            "node_namespace": "/",
            "clock": {"topic": "/clock", "every_steps": 1},
            "tf_topic": "/tf",
            "tf_static_topic": "/tf_static",
            "publish_static_tf": False,
            "static_tf": [],
            "merged_joint_states": [],
        }
        return out


def _world(tmp_path, camera=True):
    scene = tmp_path / "s.xml"
    scene.write_text(SCENE)
    camera_entry = {
        "roqsim_sensors.plugins.oakd_camera:OakDCameraPlugin": {
            "camera": "cam",
            "depth_camera": "cam",
            "rate_hz": 10,
            "noise": {"gaussian_sigma": 4},
        },
        "name": "oakd",
    }
    doc = {
        "sim": {"world": str(scene)},
        "components": [camera_entry] * camera
        + [
            {
                "lidar": {"site": "scan", "num_rays": 64, "range_stddev": 0.05, "rate_hz": 5.5},
                "name": "front",
            },
        ],
    }
    path = tmp_path / "w.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path


def _run(tmp_path, *, steps=300, ticks=True, then=0, camera=True, legs=False):
    world = _world(tmp_path, camera)
    cfg = load_config(str(world))
    bridge = FakeRos2({"frame_prefix": "r1"}, name="ros2_bridge")
    engine = Engine(cfg)
    engine.plugins.append(Wheels({}, name="wheels"))
    if legs:
        engine.plugins.append(Legs({}, name="legs"))
    engine.plugins.append(bridge)
    engine.ctx.seed = 9
    engine.setup()
    engine.reset()
    rec = StateRecorder(
        engine.ctx,
        tmp_path / "run.mcap",
        snap_fps(25, 0.01),
        world=str(world),
        config=engine.config,
        ticks=ticks,
    )
    eps = {path_of(e): e for e in engine.ctx.interface.all()}
    for name in ("oakd/image", "oakd/depth") if camera else ():
        eps[name].claim()  # subscribed from the start, as a bag of every topic is
    box = mujoco.mj_name2id(engine.ctx.model, mujoco.mjtObj.mjOBJ_BODY, "box")
    for _ in range(steps):
        engine.ctx.data.xfrc_applied[box, 1] = 30.0
        engine.step()
        rec.sample(engine.ctx)
    if then:
        # A scenario's reset of the world it has: the recorder is told and goes on in the same file.
        engine.reset()
        rec.on_reset()
        for _ in range(then):
            engine.step()
            rec.sample(engine.ctx)
    rec.close()
    engine.shutdown()
    return tmp_path / "run.mcap", bridge.published


def _read(bag):
    store = typesys.get_typestore(typesys.Stores.ROS2_JAZZY)
    out: dict = {}
    with rosbags.AnyReader([bag], default_typestore=store) as reader:
        for conn, t, raw in reader.messages():
            out.setdefault(conn.topic, []).append((t, raw, conn.msgtype))
    return out


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("export")
    state, published = _run(tmp)
    record = run_export(state, tmp / "bag")
    return tmp / "bag", record, published


def test_each_stored_stream_is_the_bridges_message_byte_for_byte(exported):
    bag, record, published = exported
    got = _read(bag)
    for topic in ("/odom", "/scan"):
        live = published[topic]
        messages = {round(t / 1e9, 9): raw for t, raw, _ in got[topic]}
        assert messages.keys() == live.keys(), topic
        assert all(bytes(messages[k]) == live[k] for k in live), topic
    assert not record["refused"]
    # The camera was drawn live and rebuilt in this process: on the same device.
    assert record["gl"]["run"] and record["gl"]["same_device"] is True


def test_the_frames_stamps_and_topics_are_the_runs(exported):
    bag, _, _ = exported
    got = _read(bag)
    store = typesys.get_typestore(typesys.Stores.ROS2_JAZZY)
    t, raw, mtype = got["/odom"][0]
    odom = store.deserialize_cdr(bytes(raw), mtype)
    assert (odom.header.frame_id, odom.child_frame_id) == ("r1/odom", "r1/base_link")
    assert odom.header.stamp.sec * 10**9 + odom.header.stamp.nanosec == t  # log time = the stamp
    tf = [store.deserialize_cdr(bytes(r), m) for _, r, m in got["/tf"]]
    assert len(tf) == len(got["/odom"])
    assert tf[0].transforms[0].header.frame_id == "r1/odom"
    clock = got["/clock"]
    assert len(clock) == 300 and clock[0][0] == 10_000_000  # one per step, from the first


def test_the_cameras_frames_are_the_ones_it_drew_at_its_own_rate(exported):
    bag, _, published = exported
    got = _read(bag)
    for topic in ("/rgbd_camera/image_raw", "/rgbd_camera/depth_image"):
        if topic not in published:
            continue
        live = published[topic]
        messages = {round(t / 1e9, 9): bytes(raw) for t, raw, _ in got[topic]}
        assert messages.keys() == live.keys() and len(live) == 30, topic
        assert all(messages[k] == live[k] for k in live), topic
    assert any(t.startswith("/rgbd_camera") for t in published)


def test_the_messages_are_what_the_bag_holds(exported):
    bag, record, _ = exported
    got = _read(bag)
    with Export(record["source"]["path"]) as export:
        messages = list(export.messages(export.plan()))
    by_topic: dict = {}
    for m in messages:
        by_topic.setdefault(m.topic, []).append((m.log_time, m.data, m.type))
    assert by_topic.keys() == got.keys()
    for topic, written in got.items():
        assert [(t, bytes(raw), mtype) for t, raw, mtype in written] == by_topic[topic], topic
    assert [m.log_time for m in messages] == sorted(m.log_time for m in messages)


def test_the_messages_of_a_window_and_a_selection(exported):
    _, record, _ = exported
    with Export(record["source"]["path"]) as export:
        plans = export.select(export.plan(rebuild=False), ["/odom"])
        window = list(export.messages(plans, start=1.0, stop=2.0))
    assert window and {m.topic for m in window} == {"/odom"}
    assert all(999_999_999 <= m.log_time <= 2_000_000_001 for m in window)


def test_the_bag_is_a_rosbag2_directory(exported):
    bag, record, _ = exported
    meta = yaml.safe_load((bag / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    assert meta["storage_identifier"] == "mcap"
    assert meta["relative_file_paths"] == ["bag_0.mcap"]
    counts = {
        t["topic_metadata"]["name"]: t["message_count"] for t in meta["topics_with_message_count"]
    }
    assert counts["/clock"] == 300
    assert meta["message_count"] == sum(counts.values())


def test_without_the_tick_states_a_camera_is_refused_by_name(tmp_path, capsys):
    state, _ = _run(tmp_path, steps=40, ticks=False)
    status = main(["--state", str(state), "--output", str(tmp_path / "bag")])
    assert status == 4
    record = json.loads(capsys.readouterr().out)
    refused = {r["topic"]: r["why"] for r in record["refused"]}
    assert "tick states" in refused["/rgbd_camera/image_raw"]
    assert any(t["topic"] == "/odom" and t["messages"] > 0 for t in record["topics"])


def test_a_stored_only_export_needs_no_rebuild(tmp_path, capsys):
    state, _ = _run(tmp_path, steps=40)
    assert main(["--state", str(state), "--list", "--no-rebuild"]) == 0
    listed = json.loads(capsys.readouterr().out)
    sources = {t["topic"]: t for t in listed["topics"]}
    assert sources["/odom"]["source"] == "stored" and "refused" not in sources["/odom"]
    assert "--no-rebuild" in sources["/rgbd_camera/image_raw"]["left_out"]
    assert "refused" not in sources["/rgbd_camera/image_raw"]
    bag = tmp_path / "stored_only"
    # As typed: a format of `roqsim rebuild`, its options handed on.
    assert (
        rebuild_main(
            ["--state", str(state), "--format", "rosbag", "--output", str(bag), "--no-rebuild"]
        )
        == 0
    )
    record = json.loads(capsys.readouterr().out)
    assert not record["refused"] and "/odom" in {t["topic"] for t in record["topics"]}
    assert all("rebuilt" not in k for k in record["timing"]["sources_s"])
    assert record["gl"]["rebuild"] == [] and record["gl"]["same_device"] is None


def test_a_bag_ends_at_the_first_reset(tmp_path):
    state, _ = _run(tmp_path, steps=120, then=80)
    record = run_export(state, tmp_path / "bag")
    assert record["source"]["resets"] == 1 and record["source"]["until_reset"] is True
    assert not record["refused"]
    for topic, messages in _read(tmp_path / "bag").items():
        stamps = [t for t, _, _ in messages]
        assert stamps == sorted(stamps), topic
        assert stamps[-1] <= 1_200_000_000, topic  # the first run's last step, 1.2 s
    clock = _read(tmp_path / "bag")["/clock"]
    assert len(clock) == 120


def test_a_recording_with_no_ros_2_bridge_is_refused(tmp_path):
    world = _world(tmp_path)
    engine = Engine(load_config(str(world)))
    engine.ctx.seed = 1
    engine.setup()
    engine.reset()
    rec = StateRecorder(engine.ctx, tmp_path / "r.mcap", snap_fps(25, 0.01), world=str(world))
    for _ in range(5):
        engine.step()
        rec.sample(engine.ctx)
    rec.close()
    engine.shutdown()
    assert main(["--state", str(tmp_path / "r.mcap"), "--list"]) == 2


def test_a_robots_moving_links_share_the_tf_topic_with_the_odometrys_transform(tmp_path):
    state, published = _run(tmp_path, steps=100, camera=False, legs=True)
    run_export(state, tmp_path / "bag")
    got = _read(tmp_path / "bag")
    store = typesys.get_typestore(typesys.Stores.ROS2_JAZZY)
    tf = [store.deserialize_cdr(bytes(r), m) for _, r, m in got["/tf"]]
    pairs = [(t.header.frame_id, t.child_frame_id) for msg in tf for t in msg.transforms]
    # The odometry's transform, and the leg namespaced at both ends; nothing else on /tf.
    assert set(pairs) == {("r1/odom", "r1/base_link"), ("r1/base_link", "r1/leg")}
    assert pairs.count(("r1/odom", "r1/base_link")) == len(got["/odom"])
    in_bag = {(round(t / 1e9, 9), bytes(raw)) for t, raw, _ in got["/tf"]}
    assert {(k, v) for k, v in published["/tf"].items()} <= in_bag  # byte for byte as published
