# Copyright (C) 2026 Frederik Pasch
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions
# and limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""Sensor plugin: per-pixel class and instance labels, and the 2D boxes that fall out of them.

Per-pixel perception ground truth. ``object_detector`` answers *where is the
parcel, in the robot's frame* -- the input a manipulation stack wants. It cannot answer *which pixels
are the parcel*, and that is what a segmentation or detection experiment is measured against: a
labelled frame is what an IoU, a mask AP or a training set is computed from, and it is the one
observable a camera-based perception paper cannot be reconstructed without.

MuJoCo renders it already. With ``mjRND_SEGMENT`` + ``mjRND_IDCOLOR`` a pass returns, per pixel, the
*geom* it hit -- exact, and free of the depth-thresholding a mask reconstructed from a depth image
would need. This plugin is the mapping from that to an experiment's own vocabulary: a world says
which bodies are a ``parcel``, and gets a class image, an instance image, and tight 2D boxes measured
**from the mask** rather than projected from a bounding volume.

**Three selectors, because a label does not always follow a body.** ``bodies`` labels everything a
body carries, and ``entities`` everything an entity is: its root and each of its ``bodies``, with
their subtrees, which is what a parcel or a pedestrian is (a walker's limbs are bodies of the world,
not children of its pelvis, and are labelled with it as one instance). ``geoms`` labels named geoms
directly, which is what the PARTS of one prop are: a procedural shelf is a single body carrying its
boards and its legs as separate geoms, and a workbench its top and its frame, so a body-granular
vocabulary can only ever call the whole thing one class. An experiment that measures whether a mapper separates a surface from its support needs
the parts named apart.

**Finding the names.** A prop's parts are geoms, and
``roqsim scenes describe <world> --overridable '*'`` lists every geom a world carries -- the same
listing, and the same names, that ``model_override``'s ``select:`` is written against. So a part
vocabulary is not guesswork, and it is not a second naming scheme to learn either.

Selectors compose within one class and across classes, first match wins in declaration order, so a
specific ``geoms`` entry above a broad ``bodies`` glob keeps its class -- the same precedence the
body patterns already follow. A geom takes the instance of the body it sits in, so two boards of one
shelf are one instance of ``shelf_board``: an instance image of a rack should say "one rack", not
"five planks".

**Visible extent, not projected extent, and the difference is the measurement.** Gazebo's
bounding-box camera offers a *full* box (the whole object, including the part behind a wall) beside a
*visible* one. Only the visible box is derivable from a mask, and it is the one a detector could ever
have produced -- so it is the only one here, and ``min_pixels`` drops an instance that is barely in
frame instead of reporting a one-pixel detection no real detector would emit. An occluded object
therefore shrinks and eventually disappears, which is the honest behaviour: a trial whose metric is
"was the pedestrian detected" has to see the occlusion.

Config (in addition to ``camera_common.CameraPlugin``'s)::

    segmentation_camera:
      camera: camera            # the MJCF <camera> to render through
      classes:                  # REQUIRED: the experiment's vocabulary, in priority order
        - {class_id: 1, name: parcel, bodies: ["graspable_*"]}
        - {class_id: 2, name: person, entities: [walker_1]}   # the whole entity, limbs and all
        - {class_id: 3, name: shelf_board, geoms: ["board_*"]}   # PARTS of one body
      instances: false          # also publish the instance-id image (16UC1)
      detections: true          # publish 2D boxes derived from the mask
      min_pixels: 16            # an instance with fewer visible pixels is not reported
      color: false              # the colour stream, off by default here (see below)
      rate_hz: 10.0
      frame_id: camera_optical_frame
      topics: {}                # hardwire absolute topics, e.g. {labels: /seg/class_image}

**Endpoints.** ``labels`` (``sensor_msgs/Image``, ``mono8``) is the class image: each pixel is the
``class_id`` of the class owning the geom that pixel hit, ``0`` where nothing labelled was hit.
``instances`` (``16UC1``, off by default) is the instance-id image. ``detections``
(``vision_msgs/Detection2DArray``) carries one entry per visible instance, with the class in
``results[0].hypothesis.class_id`` and the instance in ``Detection2D.id``. ``camera_info`` comes from
the base and describes all of them, since they are one render through one camera.

**Instance ids are body ids**, so they are stable across frames, across a reset, and across two runs
of the same world -- a tracker's association is then a fact about the world rather than about the
order this plugin happened to see things in. They are consequently *not* contiguous, which is why the
detections name them rather than leaving a consumer to infer them from the image.

**Class ids are the world's, and 0 is reserved** for "nothing labelled here": a background class with
an id of its own would be indistinguishable from an unlabelled geom, and a mask metric computed over
it would score the wall. Classes are matched in declaration order and the first match wins, so a
world can put a specific body ahead of the glob that would otherwise swallow it.

**The colour stream is off by default here** (``PUBLISHES_COLOR = False``). A label camera normally
shares its MJCF ``<camera>`` with the RGB sensor that already publishes those pixels, and a second
colour topic off the same optics is a duplicate that costs a serialisation. ``color: true`` turns it
on for the case that wants it: a pixel-aligned image/label pair off one camera, which is what a
training set is.

**An absent entity is absent here too**, and the pass says so rather than inheriting it.
``DeleteEntity`` hides geoms by moving them to :data:`roqsim.presence.ABSENT_GEOM_GROUP` and zeroing
their alpha (:mod:`roqsim.presence`). Measured, MuJoCo's *default* view options already exclude that
group, so a deleted obstacle contributes no label pixels either way -- but "a deleted obstacle is not
in the ground truth" is a contract this sensor owes an experiment, not something to leave resting on
a default in another project that no test of ours would notice changing. So the pass is rendered with
the group explicitly masked, and ``test_segmentation_camera.py`` pins the outcome. Alpha is the other
half of hiding and is no help here: it is a colour, and an id pass need not respect it.
"""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Annotated

import mujoco
import numpy as np

from roqsim import endpoint
from roqsim.context import SimContext
from roqsim.endpoint import Unit
from roqsim.presence import ABSENT_GEOM_GROUP, WINDOW_GEOM_GROUP, entity_bodies, entity_root_ids
from roqsim.types import Image

from .camera_common import CameraPlugin, join_topic

#: Reserved: "no labelled geom here". See the module docstring.
BACKGROUND = 0

#: mono8 carries the class image, so this is the largest class id it can express.
MAX_CLASS_ID = 255

#: 16UC1 carries the instance image, and instance ids are body ids -- a model with more bodies than
#: this cannot be labelled per instance (the class image is unaffected).
MAX_INSTANCE_ID = 65535


Pixels = Annotated[float, Unit("px")]


@dataclass
class Box2D:
    """One visible instance's tight box in the image, measured from the mask.

    Attributes:
        class_id: the class, as the label image carries it
        class_name: the class's declared name
        instance_id: the instance, as the instance image carries it
        cx: box centre, column
        cy: box centre, row
        width: box width, both edge columns included
        height: box height, both edge rows included
    """

    class_id: int
    class_name: str
    instance_id: int
    cx: Pixels
    cy: Pixels
    width: Pixels
    height: Pixels


@dataclass
class Boxes2D:
    """The 2D boxes of every instance visible in one frame.

    Attributes:
        boxes: one per visible instance
    """

    boxes: list[Box2D]


class SegmentationCameraPlugin(CameraPlugin):
    """See the module docstring."""

    PUBLISHES_COLOR = False
    DEFAULT_RATE_HZ = 10.0
    DEFAULT_TOPIC_PREFIX = "segmentation"

    def __init__(self, config=None, *, name=None, entity=None, label=None):
        super().__init__(config, name=name, entity=entity, label=label)
        self.classes = list(self.config.get("classes") or [])
        self.instances = bool(self.config.get("instances", False))
        self.detections = bool(self.config.get("detections", True))
        self.min_pixels = int(self.config.get("min_pixels", 16))
        self._labels: np.ndarray | None = None
        self._instance_img: np.ndarray | None = None
        self._boxes: list | None = None
        #: geom id -> class id / instance id, built once at configure. Indexed by the segmentation
        #: pass's own object id, so a frame costs one gather rather than a lookup per pixel.
        self._class_of_geom: np.ndarray | None = None
        self._instance_of_geom: np.ndarray | None = None
        #: class id -> declared name, for the hypothesis a detection carries.
        self._class_names: dict[int, str] = {}
        #: The scene options the segmentation pass renders with (absent geoms masked out).
        self._seg_opt: mujoco.MjvOption | None = None

    # -- validation ---------------------------------------------------------------------------

    def validate_config(self, config: dict) -> list[str]:
        errors = super().validate_config(config)
        classes = config.get("classes")
        if not classes:
            # A label camera with no vocabulary renders an all-background image, which looks like a
            # working sensor pointed at nothing -- the one failure this must not have.
            errors.append(
                "'classes' is required: a label image is meaningless without the vocabulary it "
                "labels in, e.g. classes: [{class_id: 1, name: parcel, bodies: ['graspable_*']}]"
            )
            return errors
        if not isinstance(classes, list):
            return errors + [
                "'classes' must be a list of {class_id, name, bodies|entities} entries"
            ]
        seen: set[int] = set()
        for i, entry in enumerate(classes):
            where = f"classes[{i}]"
            if not isinstance(entry, dict):
                errors.append(f"{where} must be a mapping with class_id and bodies or entities")
                continue
            if "class_id" not in entry:
                errors.append(f"{where} needs a 'class_id' (1..{MAX_CLASS_ID}; 0 is background)")
            else:
                class_id = int(entry["class_id"])
                if not 1 <= class_id <= MAX_CLASS_ID:
                    errors.append(
                        f"{where}: 'class_id' must be 1..{MAX_CLASS_ID} -- 0 is reserved for "
                        "'nothing labelled here', and the class image is mono8"
                    )
                elif class_id in seen:
                    # Two entries of one id is almost always a copy-paste, and the damage is silent:
                    # the second's bodies join the first's class and its name is never seen again.
                    errors.append(f"{where}: 'class_id' {class_id} is already declared above")
                seen.add(class_id)
            if not any(entry.get(k) for k in ("bodies", "entities", "geoms")):
                errors.append(
                    f"{where} must name 'bodies' (names or globs), 'entities', or 'geoms'"
                )
            for key in ("bodies", "entities", "geoms"):
                if entry.get(key) is not None and not isinstance(entry[key], list):
                    errors.append(f"{where}: '{key}' must be a list")
        if int(config.get("min_pixels", 16)) < 1:
            errors.append("'min_pixels' must be >= 1 (an instance of no pixels is not visible)")
        return errors

    # -- lifecycle ----------------------------------------------------------------------------

    def _configure_extra(self, ctx: SimContext, prefix: str) -> None:
        self._build_lookups(ctx, prefix)

        self._seg_opt = mujoco.MjvOption()
        # The one line that makes absence mean absence in an id pass; see the module docstring.
        self._seg_opt.geomgroup[ABSENT_GEOM_GROUP] = 0
        self._seg_opt.geomgroup[WINDOW_GEOM_GROUP] = 1  # a window is seen, as by every render

    # A full frame on the wire, like the colour image.
    @endpoint.out(
        rate="rate_hz",
        lazy=True,
        ros2=lambda self: {
            "topic": join_topic(self.DEFAULT_TOPIC_PREFIX, "class_image"),
            "frame_id": self.frame_id,
        },
    )
    def labels(self) -> Image | None:
        """The class image: each pixel the class id of what it shows, 0 for nothing labelled."""
        return None if self._labels is None else Image(self._labels, "mono8")

    @endpoint.out(
        name="instances",
        rate="rate_hz",
        lazy=True,
        when="instances",
        ros2=lambda self: {
            "topic": join_topic(self.DEFAULT_TOPIC_PREFIX, "instance_image"),
            "frame_id": self.frame_id,
        },
    )
    def instance_image(self) -> Image | None:
        """The instance image: each pixel the id of the object it shows, 0 for nothing labelled."""
        return None if self._instance_img is None else Image(self._instance_img, "16UC1")

    # Gated on too: the boxes come off the same render, so a consumer that wants only boxes must
    # still get frames -- the rule camera_common's _gate_endpoints states for depth.
    @endpoint.out(
        name="detections",
        rate="rate_hz",
        when="detections",
        ros2=lambda self: {
            "topic": join_topic(self.DEFAULT_TOPIC_PREFIX, "detections"),
            "frame_id": self.frame_id,
        },
    )
    def detection_boxes(self) -> Boxes2D | None:
        """A tight box per visible instance, with its class and instance."""
        if self._boxes is None:
            return None
        return Boxes2D([Box2D(*box) for box in self._boxes])

    def _build_lookups(self, ctx: SimContext, prefix: str) -> None:
        """geom -> (class, instance), resolved once against the compiled model.

        Bodies are matched by name or glob, and an entity contributes every body it owns
        (:func:`roqsim.presence.entity_bodies`) -- a robot means its chassis and its wheels, a
        walker its pelvis and its limbs, exactly as ``contact_monitor`` reads either. The instance
        is the *matched* body, not the geom's own: a robot is one object, so its wheel pixels carry
        the base's id rather than making every link an object of its own, and a walker's limb
        pixels carry its pelvis's.
        """
        m = ctx.model
        self._joined: dict[int, int] = {}
        self._class_of_geom = np.zeros(m.ngeom, dtype=np.uint8)
        self._instance_of_geom = np.zeros(m.ngeom, dtype=np.uint16)
        body_names = [
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(m.nbody)
        ]
        geom_names = [
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(m.ngeom)
        ]

        for entry in self.classes:
            class_id = int(entry["class_id"])
            self._class_names[class_id] = str(entry.get("name") or class_id)
            matched: list[int] = []
            for pattern in entry.get("bodies") or []:
                wanted = f"{prefix}{pattern}"
                hits = [
                    b
                    for b, name in enumerate(body_names)
                    if name and (name == wanted or fnmatchcase(name, wanted))
                ]
                if not hits:
                    # Loud: a pattern matching nothing produces an all-background class, and a
                    # metric computed over it reads as "the detector never saw it".
                    raise RuntimeError(
                        f"segmentation_camera[{self.label}]: class {class_id} pattern {wanted!r} "
                        f"matches no body in this world"
                    )
                matched.extend(hits)
            for name in entry.get("entities") or []:
                matched.extend(self._entity_bodies(ctx, m, name, class_id))

            # Geoms are labelled directly rather than through a body, because the parts of a
            # procedural prop share one: a shelf is a single body carrying its boards and its
            # legs as separate geoms, so `bodies:` can only ever call the whole thing one class.
            # Same first-match-wins rule as below, and the same instance as the body it sits in --
            # two boards of one shelf are one instance of `board`, which is what an instance image
            # of a rack should say.
            for pattern in entry.get("geoms") or []:
                wanted = f"{prefix}{pattern}"
                hits = [
                    g
                    for g, name in enumerate(geom_names)
                    if name and (name == wanted or fnmatchcase(name, wanted))
                ]
                if not hits:
                    raise RuntimeError(
                        f"segmentation_camera[{self.label}]: class {class_id} geom pattern "
                        f"{wanted!r} matches no geom in this world. "
                        f"`roqsim scenes describe <world> --overridable '*'` lists the geom names "
                        f"a world carries, which is where a prop's parts appear."
                    )
                for geom in hits:
                    if self._class_of_geom[geom] != BACKGROUND:
                        continue
                    instance = self._instance_root(
                        m, int(m.geom_bodyid[geom]), matched, self._joined
                    )
                    if instance > MAX_INSTANCE_ID:
                        raise RuntimeError(
                            f"segmentation_camera[{self.label}]: body id {instance} exceeds the "
                            f"{MAX_INSTANCE_ID} an instance image (16UC1) can carry"
                        )
                    self._class_of_geom[geom] = class_id
                    self._instance_of_geom[geom] = instance

            for body in matched:
                instance = self._instance_root(m, body, matched, self._joined)
                if instance > MAX_INSTANCE_ID:
                    raise RuntimeError(
                        f"segmentation_camera[{self.label}]: body id {instance} exceeds the "
                        f"{MAX_INSTANCE_ID} an instance image (16UC1) can carry"
                    )
                start = int(m.body_geomadr[body])
                for geom in range(start, start + int(m.body_geomnum[body])):
                    # First match wins, so a specific body declared above a glob keeps its class.
                    if self._class_of_geom[geom] == BACKGROUND:
                        self._class_of_geom[geom] = class_id
                        self._instance_of_geom[geom] = instance

        # A world drawn with baked lighting draws a baked geom by a visual mesh of its own
        # (``<geom>__baked``) and hides the geom: its drawn surface takes the geom's class and
        # instance, so a class named by the geom's name labels what the camera sees of it.
        from roqsim.bake.compose import baked_sources, merged_sources  # noqa: PLC0415

        for visual, source in baked_sources(m).items():
            if self._class_of_geom[visual] == BACKGROUND:
                self._class_of_geom[visual] = self._class_of_geom[source]
                self._instance_of_geom[visual] = self._instance_of_geom[source]
        # A merged mesh draws the surfaces of one thing's geoms together and takes the class of the
        # body it hangs on: a class that labels one of those geoms otherwise would label nothing.
        for mesh, sources in merged_sources(m).items():
            for source in sources:
                cls = self._class_of_geom[source]
                if cls != BACKGROUND and cls != self._class_of_geom[mesh]:
                    raise RuntimeError(
                        f"segmentation_camera[{self.label}]: class {int(cls)} names geom "
                        f"{geom_names[source]!r}, which the bake draws merged with the rest of "
                        f"its thing ({geom_names[mesh]!r}): name the thing's body or entity, or "
                        "leave the geom unbaked (baked_lighting exclude:)"
                    )

    def _entity_bodies(self, ctx: SimContext, m, name: str, class_id: int) -> list[int]:
        """Every body of entity *name*. Each of its extra roots is joined to its root body in
        ``_joined``, so the whole entity is one instance."""
        entity = ctx.entities.get(name)
        if entity is None or not entity.body:
            raise RuntimeError(
                f"segmentation_camera[{self.label}]: class {class_id} names entity {name!r}, which "
                f"is not registered (list this camera after the entry that spawns it) or which "
                f"registered no base body"
            )
        root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, entity.body)
        if root < 0:
            raise RuntimeError(
                f"segmentation_camera[{self.label}]: entity {name!r} base body "
                f"{entity.body!r} not found"
            )
        for extra in entity_root_ids(m, entity)[1:]:
            self._joined[extra] = root
        return entity_bodies(m, entity)

    @staticmethod
    def _instance_root(m, body: int, matched: list[int], joined: dict[int, int]) -> int:
        """The highest ancestor of *body* this class also matched -- the object it is part of.

        A subtree match brings in every link, and a link is not an object: walking up to the topmost
        matched ancestor makes a robot one instance whether the class named the entity or globbed
        its links. An entity's extra root (*joined*, its ``bodies``) continues the walk at the
        entity's root body, so a walker's limbs are one instance with its pelvis.
        """
        root = body
        while True:
            parent = int(m.body_parentid[root])
            if parent != 0 and parent != root and parent in matched:
                root = parent
            elif joined.get(root, root) != root and joined[root] in matched:
                root = joined[root]
            else:
                return root

    # -- capture ------------------------------------------------------------------------------

    def _passes(self, ctx):
        """The label pass is the colour view's, so labels and colour share one snapshot and planes."""
        passes = super()._passes(ctx)
        passes["color"].add("segmentation")
        return passes

    def _capture_extra(self, ctx: SimContext, frames) -> None:
        # Through the colour view, so the labels are clipped at the planes the colour frame is.
        seg = frames.render_segmentation(ctx.data, self._seg_opt)

        # (H, W, 2) int32: [..., 0] is the object id and [..., 1] its mjtObj type; background is
        # (-1, -1), and a non-geom object (a decor marker) is not something a world can label.
        objid, objtype = seg[..., 0], seg[..., 1]
        is_geom = objtype == int(mujoco.mjtObj.mjOBJ_GEOM)
        # Clipped before the gather so a background pixel's -1 cannot index from the end of the
        # table; `is_geom` is what actually decides, and it is False for exactly those pixels.
        gathered = np.clip(objid, 0, self._class_of_geom.size - 1)
        self._labels = np.where(is_geom, self._class_of_geom[gathered], BACKGROUND).astype(np.uint8)
        instance_img = np.where(is_geom, self._instance_of_geom[gathered], BACKGROUND).astype(
            np.uint16
        )
        self._instance_img = instance_img if self.instances else None
        self._boxes = self._boxes_from(instance_img) if self.detections else None

    def _reset_extra(self, ctx: SimContext) -> None:
        self._labels = None
        self._instance_img = None
        self._boxes = None

    def _boxes_from(self, instance_img: np.ndarray) -> list:
        """Tight 2D boxes per visible instance: ``[(class_id, name, instance, cx, cy, w, h), ...]``.

        Measured from the mask, so a partly occluded object reports the extent that is actually
        visible -- the only extent a detector could have produced. Sizes are in pixels, inclusive of
        both edge rows, so a single-pixel instance is 1x1 rather than 0x0.
        """
        boxes = []
        present, counts = np.unique(instance_img, return_counts=True)
        for instance, count in zip(present.tolist(), counts.tolist(), strict=True):
            if instance == BACKGROUND or count < self.min_pixels:
                continue
            mask = instance_img == instance
            rows = np.flatnonzero(mask.any(axis=1))
            cols = np.flatnonzero(mask.any(axis=0))
            y0, y1 = int(rows[0]), int(rows[-1])
            x0, x1 = int(cols[0]), int(cols[-1])
            # An instance's class is a property of its geoms, so read it off the mask rather than
            # keeping a second table that could disagree with the image being published.
            class_id = int(self._labels[mask][0])
            boxes.append(
                (
                    class_id,
                    self._class_names.get(class_id, str(class_id)),
                    int(instance),
                    (x0 + x1) / 2.0,
                    (y0 + y1) / 2.0,
                    float(x1 - x0 + 1),
                    float(y1 - y0 + 1),
                )
            )
        return boxes
