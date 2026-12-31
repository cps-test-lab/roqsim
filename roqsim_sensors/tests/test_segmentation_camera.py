"""``segmentation_camera``: what the label image says, and what the boxes measure.

A top-down camera over a small scene, so every assertion is about a mask whose expected shape is
obvious: two parcels side by side on the floor, a two-link "robot" beside them, and a plate hanging
over a third parcel that is therefore invisible from above.

The load-bearing checks are the ones a mask metric would silently get wrong: an unlabelled body must
stay background (0), a robot's links must be ONE instance rather than one per link, a box must
measure the VISIBLE extent, and an entity made absent must contribute no pixels -- absence is a geom
group and an alpha, and an id pass does not have to respect either.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
from roqsim_sensors.plugins.segmentation_camera import Boxes2D, SegmentationCameraPlugin

from roqsim.config import load_config_from_dict
from roqsim.context import Entity, SimContext
from roqsim.plugin import Plugin
from roqsim.presence import set_present

#: Big enough that a parcel is hundreds of pixels, small enough to render fast in a test.
WIDTH, HEIGHT = 160, 120


class _Scene(Plugin):
    """Two parcels, a hidden third under a plate, a two-link robot, and a camera looking down."""

    provides_entity = True

    def build(self, spec: mujoco.MjSpec, ctx: SimContext) -> None:
        # Straight down: a MuJoCo camera looks along its own -z, so the default orientation at
        # height is a plan view and the mask's geometry is the scene's own layout.
        cam = spec.worldbody.add_camera(name="camera", pos=[0.0, 0.0, 3.0])
        cam.resolution = [WIDTH, HEIGHT]

        for i, x in enumerate((-0.6, 0.6)):
            body = spec.worldbody.add_body(name=f"parcel_{i}", pos=[x, 0.0, 0.1])
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.2, 0.2, 0.1], mass=1.0)

        # A third parcel with a plate above it: visible to nothing looking down.
        hidden = spec.worldbody.add_body(name="parcel_hidden", pos=[0.0, 1.2, 0.1])
        hidden.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1], mass=1.0)
        plate = spec.worldbody.add_body(name="plate", pos=[0.0, 1.2, 0.5])
        plate.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.3, 0.3, 0.02], mass=1.0)

        # A procedural prop's shape: ONE body carrying its parts as separate named geoms, which
        # is what a shelf or a workbench compiles to and what `bodies:` cannot take apart.
        # In view from above, and the legs stand OUTSIDE the boards' footprint so both parts are
        # visible in a plan view -- a leg tucked under a shelf top is occluded, which would make
        # this fixture test occlusion rather than labelling.
        rack = spec.worldbody.add_body(name="rack", pos=[0.0, 0.7, 0.3])
        for i, z in enumerate((0.0, 0.3)):
            g = rack.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.25, 0.15, 0.02], mass=1.0)
            g.name = f"board_{i}"
            g.pos = [0.0, 0.0, z]
        for i, x in enumerate((-0.4, 0.4)):
            g = rack.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.05, 0.3], mass=1.0)
            g.name = f"leg_{i}"
            g.pos = [x, 0.0, 0.0]

        # The "robot": a base with a child link, to check that a subtree is one instance.
        base = spec.worldbody.add_body(name="base_link", pos=[0.0, -1.2, 0.15])
        base.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.2, 0.15, 0.1], mass=5.0)
        wheel = base.add_body(name="wheel", pos=[0.25, 0.0, -0.05])
        wheel.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.1, 0, 0], mass=1.0)

    def configure(self, ctx: SimContext) -> None:
        ctx.entities.add(
            Entity(
                name=self.name, kind="robot", body="base_link", meta={"prefix": "", "namespace": ""}
            )
        )


PARCELS = {"class_id": 1, "name": "parcel", "bodies": ["parcel_*"]}
ROBOT = {"class_id": 2, "name": "robot", "entities": ["robot"]}


def _engine(*, classes=None, capture=True, scene="_Scene", **config):
    """An engine with the segmentation camera nested under the scene entity, captured once."""
    from roqsim.engine import Engine

    entry = {"segmentation_camera": {"classes": classes or [PARCELS, ROBOT], **config}}
    cfg = load_config_from_dict(
        {
            "sim": {},
            "components": [{f"{__name__}:{scene}": {}, "name": "robot", "components": [entry]}],
        }
    )
    engine = Engine(cfg)
    engine.setup()
    engine.reset()
    if capture:
        engine.step()
    return engine


def _recapture(engine) -> np.ndarray:
    """Step until the camera's rate gate opens again, and return the new class image.

    One step is 2 ms of sim time against a 10 Hz camera, so a single step after a change leaves the
    PREVIOUS frame in place -- which reads exactly like a change that did not take effect.
    """
    plugin = _plugin(engine)
    for _ in range(int(1.0 / plugin.rate_hz / engine.ctx.model.opt.timestep) + 1):
        engine.step()
    return plugin._labels


def _plugin(engine) -> SegmentationCameraPlugin:
    return next(p for p in engine.plugins if isinstance(p, SegmentationCameraPlugin))


def _endpoint(engine, name):
    return next((e for e in engine.ctx.interface.all() if e.name == name), None)


def _body_id(engine, name: str) -> int:
    return mujoco.mj_name2id(engine.ctx.model, mujoco.mjtObj.mjOBJ_BODY, name)


# -- the class image -------------------------------------------------------------------------


def test_the_class_image_labels_only_what_the_world_declared():
    labels = _plugin(_engine())._labels
    assert labels.shape == (HEIGHT, WIDTH) and labels.dtype == np.uint8
    # The floor and the walls of empty_room are in view and were never declared, so they are
    # background -- a mask metric that scored them would score the room.
    assert set(np.unique(labels).tolist()) == {0, 1, 2}
    assert (labels == 1).sum() > 100, "the two parcels should cover a good part of a plan view"
    assert (labels == 2).sum() > 100


def test_an_undeclared_body_stays_background():
    """The plate is in view and unlabelled: 'unlabelled' and 'absent' must look the same here."""
    labels = _plugin(_engine(classes=[PARCELS]))._labels
    assert set(np.unique(labels).tolist()) == {0, 1}


def test_the_first_matching_class_wins():
    """A specific body above a glob keeps its own class -- the reason matching is ordered."""
    classes = [
        {"class_id": 7, "name": "special", "bodies": ["parcel_0"]},
        {"class_id": 1, "name": "parcel", "bodies": ["parcel_*"]},
    ]
    labels = _plugin(_engine(classes=classes))._labels
    assert 7 in np.unique(labels).tolist() and 1 in np.unique(labels).tolist()


def test_a_pattern_that_matches_nothing_is_an_error():
    """Silently it would be an all-background class, i.e. 'the detector never saw it'."""
    with pytest.raises(RuntimeError, match="matches no body"):
        _engine(classes=[{"class_id": 1, "name": "nope", "bodies": ["not_here_*"]}])


# -- instances -------------------------------------------------------------------------------


def test_instance_ids_are_body_ids_and_a_subtree_is_one_instance():
    engine = _engine(instances=True)
    instances = _plugin(engine)._instance_img
    present = set(instances[instances != 0].tolist())
    assert present == {
        _body_id(engine, "parcel_0"),
        _body_id(engine, "parcel_1"),
        _body_id(engine, "base_link"),
    }
    # The wheel is a link of the robot, not an object: its pixels carry the base's id.
    assert _body_id(engine, "wheel") not in present


class _TwoRootScene(_Scene):
    """The scene with an arm that is a root body of its own, owned by the robot through
    ``Entity.bodies`` -- the shape of a walker, whose limbs are bodies of the world."""

    def build(self, spec: mujoco.MjSpec, ctx: SimContext) -> None:
        super().build(spec, ctx)
        arm = spec.worldbody.add_body(name="arm", pos=[-0.45, -1.2, 0.15])
        arm.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1], mass=1.0)

    def configure(self, ctx: SimContext) -> None:
        ctx.entities.add(
            Entity(
                name=self.name,
                kind="robot",
                body="base_link",
                bodies=("arm",),
                meta={"prefix": "", "namespace": ""},
            )
        )


def test_an_entity_class_labels_every_body_of_the_entity_as_one_instance():
    engine = _engine(scene="_TwoRootScene", instances=True)
    plugin = _plugin(engine)
    model = engine.ctx.model
    arm = _body_id(engine, "arm")
    (geom,) = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == arm]
    assert plugin._class_of_geom[geom] == ROBOT["class_id"]
    assert plugin._instance_of_geom[geom] == _body_id(engine, "base_link")
    instances = plugin._instance_img
    assert arm not in set(instances[instances != 0].tolist())


def test_the_instance_image_is_only_published_when_asked_for():
    assert _endpoint(_engine(capture=False), "instances") is None
    ep = _endpoint(_engine(instances=True), "instances")
    assert ep is not None and ep.read().encoding == "16UC1"


def test_a_reset_clears_the_previous_trials_frame():
    """Until the first capture of a trial, every output answers "nothing yet", not the last frame."""
    engine = _engine(instances=True)
    names = ("labels", "instances", "detections")
    assert all(_endpoint(engine, n).read() is not None for n in names)
    engine.reset()
    assert [_endpoint(engine, n).read() for n in names] == [None, None, None]


# -- boxes -----------------------------------------------------------------------------------


def test_boxes_are_measured_from_the_mask():
    engine = _engine(instances=True)
    plugin = _plugin(engine)
    boxes = {instance: (cx, cy, w, h) for _, _, instance, cx, cy, w, h in plugin._boxes}
    instances = plugin._instance_img
    for instance, (cx, cy, w, h) in boxes.items():
        mask = instances == instance
        rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        assert (w, h) == (cols[-1] - cols[0] + 1, rows[-1] - rows[0] + 1)
        assert (cx, cy) == ((cols[0] + cols[-1]) / 2.0, (rows[0] + rows[-1]) / 2.0)
    # Two equal parcels at mirrored positions: same size, centres either side of the image centre.
    p0, p1 = boxes[_body_id(engine, "parcel_0")], boxes[_body_id(engine, "parcel_1")]
    assert p0[2:] == p1[2:]
    assert (p0[0] - WIDTH / 2) == pytest.approx(-(p1[0] - WIDTH / 2), abs=1.0)


def test_an_occluded_object_is_not_detected():
    """The visible extent is the only one a detector could have produced (see the docstring)."""
    engine = _engine()
    detected = {instance for _, _, instance, *_ in _plugin(engine)._boxes}
    assert _body_id(engine, "parcel_hidden") not in detected
    assert _body_id(engine, "parcel_0") in detected


def test_min_pixels_drops_an_instance_that_is_barely_in_frame():
    engine = _engine(instances=True, min_pixels=10**6)
    assert _plugin(engine)._boxes == []
    # The image itself is unaffected: the threshold is about what counts as a detection.
    assert (_plugin(engine)._instance_img != 0).any()


def test_the_detections_carry_the_class_name_and_the_instance():
    engine = _engine()
    by_instance = {instance: (cid, name) for cid, name, instance, *_ in _plugin(engine)._boxes}
    assert by_instance[_body_id(engine, "parcel_0")] == (1, "parcel")
    assert by_instance[_body_id(engine, "base_link")] == (2, "robot")


# -- absence ---------------------------------------------------------------------------------


def test_an_absent_entity_contributes_no_label_pixels():
    """`DeleteEntity` hides geoms by group and alpha; an id pass respects neither for free."""
    engine = _engine()
    ctx = engine.ctx
    robot = ctx.entities.get("robot")
    assert (_plugin(engine)._labels == 2).sum() > 0
    assert set_present(ctx, robot, False) is True
    labels = _recapture(engine)
    assert (labels == 2).sum() == 0, "a deleted robot must not be in the label image"
    # And the parcels are untouched -- absence is per entity, not a global mask.
    assert (labels == 1).sum() > 100
    assert set_present(ctx, robot, True) is True
    assert (_recapture(engine) == 2).sum() > 0


# -- wiring ----------------------------------------------------------------------------------


def test_the_colour_stream_is_off_by_default_and_can_be_turned_on():
    """A label camera shares its MJCF camera with the RGB sensor that already publishes those pixels."""
    engine = _engine(capture=False)
    assert _endpoint(engine, "image") is None
    # camera_info is still published: it describes the label image too.
    assert _endpoint(engine, "camera_info") is not None
    with_color = _engine(color=True, capture=False)
    assert _endpoint(with_color, "image") is not None


def test_the_label_endpoint_gates_the_renderer():
    """A consumer that wants only labels must still get frames (camera_common's depth lesson)."""
    engine = _engine(capture=False)
    gated = {ep.name for ep in _plugin(engine)._gate_endpoints()}
    assert "labels" in gated and "detections" in gated


def test_the_endpoints_advertise_the_topics_and_types_a_consumer_expects():
    engine = _engine(instances=True)
    labels, detections = _endpoint(engine, "labels"), _endpoint(engine, "detections")
    # An Image and a set of 2D boxes: a sensor_msgs/Image and a vision_msgs/Detection2DArray over ROS.
    assert labels.backend["ros2"]["topic"] == "segmentation/class_image"
    assert labels.read().encoding == "mono8"
    assert detections.result.cls is Boxes2D
    assert detections.backend["ros2"]["topic"] == "segmentation/detections"


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({}, "'classes' is required"),
        ({"classes": [{"name": "x", "bodies": ["a"]}]}, "needs a 'class_id'"),
        ({"classes": [{"class_id": 0, "bodies": ["a"]}]}, "0 is reserved"),
        ({"classes": [{"class_id": 300, "bodies": ["a"]}]}, "must be 1..255"),
        (
            {"classes": [{"class_id": 1, "bodies": ["a"]}, {"class_id": 1, "bodies": ["b"]}]},
            "already declared",
        ),
        ({"classes": [{"class_id": 1, "name": "x"}]}, "must name 'bodies'"),
        ({"classes": [{"class_id": 1, "bodies": "a"}]}, "must be a list"),
        ({"classes": [PARCELS], "min_pixels": 0}, "'min_pixels' must be >= 1"),
    ],
)
def test_config_errors_are_reported_by_name(config, expected):
    errors = SegmentationCameraPlugin(config, entity="robot", label="seg").validate_config(config)
    assert any(expected in e for e in errors), errors


# -- geoms: the parts of one body ----------------------------------------------------------------

BOARDS = {"class_id": 3, "name": "board", "geoms": ["board_*"]}
LEGS = {"class_id": 4, "name": "leg", "geoms": ["leg_*"]}


def test_parts_of_one_body_can_carry_different_classes():
    """The capability: a procedural prop is one body, and its parts are the vocabulary.

    A shelf compiles to a single body whose boards and legs are separate geoms, so a body-granular
    class can only ever call the whole rack one thing. An experiment measuring whether a mapper
    separates a surface from its support needs them named apart.
    """
    labels = _plugin(_engine(classes=[BOARDS, LEGS]))._labels

    assert 3 in np.unique(labels), "the boards are their own class"
    assert 4 in np.unique(labels), "and the legs are another"


def test_a_geom_class_does_not_leak_to_the_rest_of_its_body():
    """Selecting a part must label THAT part. Labelling by body would label the whole prop."""
    labels = _plugin(_engine(classes=[BOARDS]))._labels
    values = set(np.unique(labels).tolist())

    assert 3 in values
    assert values <= {0, 3}, "nothing else in the rack's body may take the class"


def test_a_geom_pattern_that_matches_nothing_is_an_error():
    """Loud, on the same terms as a body pattern: a class matching nothing is an all-background
    class, and a metric over it reads as 'the detector never saw it'."""
    with pytest.raises(Exception, match="matches no geom"):
        _engine(classes=[{"class_id": 3, "name": "board", "geoms": ["plank_*"]}])


def test_parts_of_one_body_share_that_body_s_instance():
    """Two boards of one rack are one instance of `board`.

    An instance image is asked "how many racks", not "how many planks" -- and a part has no
    identity of its own, so the body it sits in is the only honest answer.
    """
    plugin = _plugin(_engine(classes=[BOARDS]))
    ids = plugin._instance_of_geom[plugin._class_of_geom == 3]

    assert len(set(ids.tolist())) == 1


def test_a_class_may_name_geoms_beside_bodies():
    """The selectors compose; a vocabulary is not forced to pick one granularity."""
    mixed = {"class_id": 5, "name": "furniture", "bodies": ["plate"], "geoms": ["leg_*"]}
    labels = _plugin(_engine(classes=[mixed]))._labels

    assert 5 in np.unique(labels)


def test_a_class_naming_none_of_the_three_selectors_is_refused():
    with pytest.raises(Exception, match="'geoms'"):
        _engine(classes=[{"class_id": 3, "name": "board"}])


class _BakedScene(_Scene):
    """The scene as baked lighting draws it: ``board_0`` hidden in group 3 and drawn by a visual
    mesh of its own in the window group, recorded as drawing it (``roqsim.bake.compose``)."""

    def build(self, spec: mujoco.MjSpec, ctx: SimContext) -> None:
        import json

        from roqsim.bake.compose import DRAWN_FOR_TEXT
        from roqsim.presence import WINDOW_GEOM_GROUP

        super().build(spec, ctx)
        board = spec.geom("board_0")
        board.group = 3
        visual = spec.body("rack").add_geom(
            name="board_0__baked",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=list(board.size),
            pos=list(board.pos),
            contype=0,
            conaffinity=0,
            group=WINDOW_GEOM_GROUP,
            density=0.0,
        )
        assert visual is not None
        spec.add_text(name=DRAWN_FOR_TEXT, data=json.dumps({"board_0__baked": ["rack", 0]}))


def test_a_geom_class_labels_the_surface_baked_lighting_draws_it_by():
    """Baked, a geom is hidden and drawn by its visual mesh: a class naming the geom labels that."""
    from roqsim.engine import Engine

    entry = {
        "segmentation_camera": {"classes": [{"class_id": 3, "name": "board", "geoms": ["board_0"]}]}
    }
    cfg = load_config_from_dict(
        {
            "sim": {},
            "components": [{f"{__name__}:_BakedScene": {}, "name": "robot", "components": [entry]}],
        }
    )
    engine = Engine(cfg)
    engine.setup()
    engine.reset()
    engine.step()
    plugin = _plugin(engine)
    m = engine.ctx.model
    visual = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "board_0__baked")
    source = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "board_0")
    assert plugin._class_of_geom[visual] == 3
    assert (
        plugin._instance_of_geom[visual]
        == plugin._instance_of_geom[source]
        == _body_id(engine, "rack")
    )
    assert (plugin._labels == 3).sum() > 100


class _MergedScene(_Scene):
    """The scene as baked lighting draws a thing that collides with nothing: the rack's boards
    hidden in group 3 and drawn together by one merged mesh on the rack."""

    def build(self, spec: mujoco.MjSpec, ctx: SimContext) -> None:
        import json

        from roqsim.bake.compose import MERGED_FROM_TEXT
        from roqsim.presence import WINDOW_GEOM_GROUP

        super().build(spec, ctx)
        for name in ("board_0", "board_1"):
            spec.geom(name).group = 3
        spec.body("rack").add_geom(
            name="baked_merged_rack_0_e0",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=list(spec.geom("board_0").size),
            pos=list(spec.geom("board_0").pos),
            contype=0,
            conaffinity=0,
            group=WINDOW_GEOM_GROUP,
            density=0.0,
        )
        spec.add_text(
            name=MERGED_FROM_TEXT,
            data=json.dumps({"baked_merged_rack_0_e0": [["rack", 0], ["rack", 1]]}),
        )


@pytest.mark.parametrize("names", ["geoms", "bodies"])
def test_a_class_of_one_merged_geom_is_refused_and_one_of_its_thing_labels_the_mesh(names):
    """A merged mesh draws a thing's geoms together: a class naming one of them is refused, by
    name, rather than labelling nothing; a class naming the thing labels the mesh."""
    from roqsim.engine import Engine

    target = {"geoms": ["board_0"]} if names == "geoms" else {"bodies": ["rack"]}
    entry = {"segmentation_camera": {"classes": [{"class_id": 3, "name": "rack", **target}]}}
    cfg = load_config_from_dict(
        {
            "sim": {},
            "components": [
                {f"{__name__}:_MergedScene": {}, "name": "robot", "components": [entry]}
            ],
        }
    )
    engine = Engine(cfg)
    try:
        if names == "geoms":
            with pytest.raises(RuntimeError, match="board_0.*merged"):
                engine.setup()
            return
        engine.setup()
        engine.reset()
        engine.step()
        m = engine.ctx.model
        mesh = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "baked_merged_rack_0_e0")
        assert _plugin(engine)._class_of_geom[mesh] == 3
    finally:
        engine.shutdown()
