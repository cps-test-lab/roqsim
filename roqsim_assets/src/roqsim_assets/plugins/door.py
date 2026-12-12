"""Machine: a hinged (swing) door with open and close programs and a ROS-controllable opening angle.

A door is the union of the two existing prop patterns: it is a *parametric* prop like the
``shelf`` (a leaf built to the opening's width/height, either a primitive box or a textured mesh
model) **and** an *articulated, live-controllable* prop like the ``conveyor`` (a hinge joint driven
by a position actuator, whose target is set over ROS). It fills the gap the floorplan generator
leaves -- a door opening is otherwise just a 2 m hole with a lintel, no leaf.

Geometry. The door is placed by its **opening centre** (``pose.position``, like every other prop)
and the wall direction (the pose's yaw). ``hinge_side`` picks which vertical edge of the opening is *fixed* (the
hinge); the leaf spans from there across the opening. A ``hinge`` joint about +Z lets it swing;
``swing`` (+1/-1) chooses which side of the wall it opens toward. ``home: {openness: ...}`` is the
openness fraction it starts at (0 = closed, 1 = fully open at ``max_angle``) -- i.e. *how open* the
door starts, and where a reset puts it.

A machine (:class:`roqsim.machine.MachinePlugin`): opening and closing is the door's own procedure;
a door that opens because someone comes near is a scenario reading a ``zone_trigger`` and starting
the door (``docs/architecture.rst``, "Machines and scenarios").

Actuation. A ``position`` actuator holds the hinge at its target. The programs ``open``, ``close``
and ``move_to(openness)`` (a fraction in ``[0, 1]``, clamped) move that target -- at once, or ramped at
``speed`` (rad/s at the hinge) -- and end when the leaf first arrives: once the target has stopped
moving, the first time the leaf is within 0.02 of the openness. The leaf may still settle by a few
hundredths after that, further on a wider, heavier leaf with the same gains. A leaf stopped inside
that 0.02, against something or not, has arrived. An automatic
door only pushes *gently*: the actuator force is capped, so an obstacle is nudged, never crushed.
A leaf that stays blocked -- behind its commanded target by more than 0.02 and barely moving -- for
``stall_timeout`` seconds holds where it is and the program ends with the error ``stalled at
openness 0.42`` (and a ``stalled`` event), for the caller to decide; a slow ramp is not a stall,
since the leaf keeps up with the target it is given. An idle door pushed off its target gives way
the same way: after ``stall_timeout`` it takes where it stands as its target and stops pressing back
(a ``gave_way`` event), so a robot can push through an automatic door. A **passive** door
(``controllable: false``) holds its ``home`` openness and declares no ROS surface; a scenario in the
same process can still start its programs.

Handle: a :class:`~roqsim.machine.MachineHandle` under ``machine:<name>`` -- ``start("open")``,
``start("move_to", openness=0.5)``, ``status()``, ``busy``, ``ready``, ``cancel()``,
``value("hinge_pos")`` (the hinge *target* in rad -- not the openness, and not where the leaf is).
Its ``start``/``status``/``cancel`` are endpoints too. Every door with a leaf, passive or not, also
publishes its openness reader under ``machine:<name>:openness``: ``() -> (openness, d_openness/dt)``,
the leaf's measured openness as a fraction.

ROS interface (declared only when ``controllable``; wired by the generic ``ros2_bridge``, so no ROS is
imported here). Every endpoint is named for the openness, a fraction in ``[0, 1]`` on every port, as the
conveyor's are for its speed; a command on either ``in`` port replaces what the door was doing
(``move_to``, preempting):

* ``in``  ``<ns>/openness`` -- ``std_msgs/Float64`` set-openness (fire-and-forget; the path an ``.osc``
  ``topic_publish`` drives). A repeated value -- the openness last commanded, by a port or by a
  handle ``start`` not applied yet -- changes nothing while the door moves there or stands there;
  after a stall or a cancel it starts the move again.
* ``out`` ``<ns>/openness_state`` -- ``std_msgs/Float64`` current openness, ~10 Hz.
* ``in``  action ``<ns>/openness_goal`` -- ``control_msgs/action/GripperCommand`` for open/close
  *with feedback* (``goal.command.position`` is the target fraction, the command's ``openness``; the handler reports reached/stalled by watching
  the ``machine:<name>:openness`` state reader on the blackboard -- see ``roqsim_ros_bridge.actions``).
  The door states its own policy in the action's hints: ``reached_goal`` within its arrival band of
  0.02 (``reach_tolerance``), the one its programs end in, so ROS and ``status()`` agree; a goal is
  given a full swing at ``speed``, plus ``stall_timeout``, plus 5 s (``timeout``), and one still
  moving then is aborted (``on_timeout: abort``) -- where an arm's gripper comes back succeeded.

Config::

    door:
      prefix: door_1_        # MJCF name prefix (distinct per door)
      pose:                  # opening CENTRE, a geometry_msgs/Pose in the world (roqsim.pose);
        position: {x: 0.0, y: 0.0}   #   omitted components are 0
        orientation: {yaw: 0.0}      #   yaw aligns the closed leaf along its wall
      width: 0.9             # opening width (m); the leaf's, or both leaves' together
      leaves: 1              # 2 -> a double door: two leaves of width/2, hinged on both jambs
      height: 2.0            # leaf height (m)
      thickness: 0.04        # leaf thickness (m); box leaf only
      floor_gap: 0.01        # clearance above the floor and below the lintel (m), so the leaf
                             #   does not scrape the ground and fight its actuator
      leaf: true             # false -> a cased opening: the casing is welded, no leaf is hung
      model: door            # optional leaf mesh model (door | door_glass | pkg:name); omit -> box
      color: [r, g, b, a]    # repaint the leaf (omit -> the model's own colours); alpha optional
      frame: true            # weld a static jamb/lintel casing around the opening (frame_model)
      frame_model: door_frame  # the static frame model to weld (visual-only)
      frame_color: [r,g,b,a]   # repaint the casing (default: follow `color`)
      mount_offset: 0.06     # hang the leaf this far proud of the wall (m), on the swing side, so it
                             #   clears the reveal and can open past 90 deg
      hinge_side: left       # 'left' | 'right' -- which edge of the opening is fixed (the hinge)
      swing: 1               # +1 / -1 -- which way the leaf opens about +Z
      max_angle: 120         # fully-open hinge angle (deg); a leaf can swing well past 90 in free
                             #   space -- raise/lower per door for what its surroundings allow
      home: {openness: 0.0}  # the openness fraction 0..1 it starts at and a reset puts it at
      speed: 0.8             # hinge speed of open/close/move_to (rad/s); unset: the target jumps
      controllable: true     # expose the ROS endpoints/action; false = passive, held at home
      namespace: ""          # transport scope -> /<ns>/openness, /<ns>/openness_state,
                             #   /<ns>/openness_goal
      kp: 40.0               # position-actuator stiffness
      kv: 30.0               # position-actuator damping (velocity gain); with kp 40 it damps the
                             #   default leaf at zeta 0.54, so a half-open target does not overshoot
      max_torque: 15.0       # actuator force cap (N*m): an obstacle is nudged, never crushed
      stall_timeout: 3.0     # s blocked before the door gives up and holds where it is
      stall_speed: 0.02      # openness fraction/s below which a door short of its target is blocked

The leaf-mesh convention (``model:``) mirrors the rest of the asset library but with one addition: a
door model's origin is its **hinge (fixed) vertical edge** at floor level, the leaf extending along
+X and up +Z, so the plugin can hang it on the hinge with no per-model offset. A box leaf (no
``model``) is built to the same convention procedurally.

Frame. Unless ``frame: false``, a static jamb/lintel casing (the ``frame_model``, default
``door_frame``) is welded around the opening while the leaf hinges inside it. The frame is centred on
the opening and rescaled to width/height like the leaf; it is visual-only (the wall already collides),
so it never narrows the doorway. A frame or leaf model that cannot be resolved is refused.

Double doors. ``leaves: 2`` hangs two leaves of half the width in one casing: the first on the jamb
``hinge_side`` names, the second on the other, both on the face ``swing`` opens toward. One actuator
drives the first and a joint equality turns the second with it, so the door stays one machine with
one openness, one ``open`` and ``close`` and one ROS surface; a leaf held back holds both. The two
leaves meet edge to edge, as a rebated pair does, and do not collide with each other (a contact
exclude between each body of one and each of the other). With a leaf ``model`` the leaf reaching
from the right-hand jamb is the other mirrored, so both stand in the wall's plane; such a model names
every body, states its orientations as ``quat`` and holds no equality, actuator, tendon, flex or
skin, or the door is refused.

Leafless openings. ``leaf: false`` welds the casing but hangs **no leaf** -- a cased opening (German
*Türblatt*-less door): no hinge joint, no actuator, no ROS surface, nothing to command. Use it where a
wall opening should read as a doorway rather than a hole, while staying a ``door`` in the floorplan so the
room loops it belongs to are unchanged. It is still registered as a ``door`` entity (on the casing body),
so anything enumerating the building's doors still finds it. ``leaf: false`` with ``frame: false`` would
place nothing at all and is refused, as is ``controllable: true``, which would have no leaf to command.

Colour. ``color`` repaints the leaf and (unless ``frame_color`` overrides it) the casing, so a world can
match its doors to the rest of its trim without a recoloured copy of the model. Only the leaf's
**colliding** geometry is repainted: in this library a leaf's decoration is non-colliding by convention
(the chrome handle, ``contype``/``conaffinity`` 0), so it keeps its own finish instead of turning into
the door colour. That also means a glazed leaf should be left alone -- painting ``door_glass``'s pane
opaque would defeat it -- and only its ``frame_color`` set.
"""

from __future__ import annotations

import logging
import math

import mujoco

from roqsim import endpoint
from roqsim.context import Entity, SimContext
from roqsim.machine import MachinePlugin, program
from roqsim.models import ModelError, apply_assets, resolve_model
from roqsim.plugin import PluginError
from roqsim.pose import config_pose, config_pose_errors

logger = logging.getLogger("roqsim_assets.door")


# Neutral tan-face colour for a box leaf when no mesh model is given (matches the wooden-door tone).
_LEAF_RGBA = [0.86, 0.82, 0.74, 1.0]

# Authored size (m) of a leaf mesh model (door / door_glass): a leaf runs 0..MESH_W along +X from the
# hinge and 0..MESH_H up +Z. The plugin rescales the loaded mesh to the configured width/height.
_MESH_W = 0.9
_MESH_H = 2.0

# Body name the casing arrives under (the frame model's own body, attached with a "frame_" prefix).
_FRAME_BODY = "frame_frame"


def _mirror_x(spec: mujoco.MjSpec) -> None:
    """Mirror the placement of everything in *spec* across its ``x = 0`` plane: the position and
    orientation of each body (its inertial frame too), frame, geom, site and camera, a light's
    position and direction, a geom's or site's ``fromto``, a body's ``fullinertia`` and each joint's
    position and axis. A mesh's own
    vertices are mirrored by its scale; a primitive (a box rail, a cylinder) is symmetric in
    itself, so its placement is all there is. An orientation stated otherwise than as a quaternion
    is refused: the compiler reads it in place of ``quat``; so is a model holding equalities,
    actuators, tendons, flexes or skins."""

    def mirrored(q):
        # a rotation seen in a mirror: its axis mirrored and negated, its angle kept
        return [q[0], q[1], -q[2], -q[3]]

    # what ties a leaf's parts to points or directions of their own (an equality's anchor, a site
    # actuator's gear, a flex's or skin's vertices) is not mirrored, so a model holding one is refused
    held = [
        what
        for what in ("equalities", "actuators", "tendons", "flexes", "skins")
        if getattr(spec, what)
    ]
    if held:
        raise ValueError(
            f"the leaf model holds {', '.join(held)}, which a double door's mirrored leaf cannot "
            f"carry; give it a leaf model of bodies, geoms, sites, joints, cameras and lights"
        )
    quat = mujoco.mjtOrientation.mjORIENTATION_QUAT
    for el in [*spec.bodies, *spec.frames, *spec.geoms, *spec.sites, *spec.cameras]:
        for alt in (getattr(el, "alt", None), getattr(el, "ialt", None)):
            if alt is not None and alt.type != quat:
                raise ValueError(
                    f"{el.name or 'an unnamed element'} is oriented by {alt.type.name}; a leaf "
                    f"model mirrored for a double door states its orientations as quat"
                )
        el.pos = [-el.pos[0], el.pos[1], el.pos[2]]
        el.quat = mirrored(el.quat)
    for body in spec.bodies:
        body.ipos = [-body.ipos[0], body.ipos[1], body.ipos[2]]
        body.iquat = mirrored(body.iquat)
        i = list(body.fullinertia)
        if not any(math.isnan(v) for v in i):
            # (Ixx, Iyy, Izz, Ixy, Ixz, Iyz): the products with x change sign
            body.fullinertia = [i[0], i[1], i[2], -i[3], -i[4], i[5]]
    for light in spec.lights:
        light.pos = [-light.pos[0], light.pos[1], light.pos[2]]
        light.dir = [-light.dir[0], light.dir[1], light.dir[2]]
    for el in [*spec.geoms, *spec.sites]:
        f = list(el.fromto)
        if not any(math.isnan(v) for v in f):
            el.fromto = [-f[0], f[1], f[2], -f[3], f[4], f[5]]
    for joint in spec.joints:
        joint.pos = [-joint.pos[0], joint.pos[1], joint.pos[2]]
        a = list(joint.axis)
        # a slide moves along a direction, which mirrors; a hinge turns about an axis, which mirrors
        # and turns over
        slide = joint.type == mujoco.mjtJoint.mjJNT_SLIDE
        joint.axis = [-a[0], a[1], a[2]] if slide else [a[0], -a[1], -a[2]]


class DoorPlugin(MachinePlugin):
    #: Registers an entity, so its label names that entity and it may own a
    #: ``components:`` block of sensors, controllers and monitors that attach to it.
    provides_entity = True
    _ROOT_BODY = "door_leaf"
    _SECOND_BODY = "door_leaf_2"
    _JOINT = "hinge"
    _SECOND_JOINT = "hinge_2"
    _ACTUATOR = "hinge_pos"
    ACTUATORS = (_ACTUATOR,)
    HOME_KEYS = {"openness": "fraction"}
    START_KEYS = {"open": "home: {openness: <0..1>}"}
    ENTITY_KIND = "door"

    def __init__(self, config=None, *, name=None, entity=None, label=None):
        super().__init__(config, name=name, entity=entity, label=label)
        self.door_name = self.address
        self.prefix = self.config.get("prefix", "")
        self.pos, self.quat = config_pose(self.config)

        # Geometry. Bad values are tolerated here (kept as the default) so validate_config reports
        # them with a friendly message rather than crashing construction.
        self.width = self._float(self.config.get("width"), 0.9)
        # A double door: two leaves meeting in the middle, one on each jamb, opening together to
        # the same side. One actuator drives the first; a joint equality turns the second with it.
        self.leaves = 2 if self.config.get("leaves") == 2 else 1
        self.height = self._float(self.config.get("height"), 2.0)
        self.thickness = self._float(self.config.get("thickness"), 0.04)
        # A hinged door hangs with a small clearance top and bottom; without a floor gap the leaf
        # scrapes the ground and the contact friction fights the actuator (the door never opens).
        self.floor_gap = self._float(self.config.get("floor_gap"), 0.01)
        # The leaf is hung on the FACE of the frame, proud of the wall by `mount_offset` (m) on the
        # side it swings toward -- not centred in the wall thickness. This is what lets it open well
        # past 90 deg: the leaf sweeps in free space in front of the wall instead of jamming into the
        # reveal. The frame lines the opening behind it. ~0.06 clears a standard 0.1 m wall.
        self.mount_offset = self._float(self.config.get("mount_offset"), 0.06)
        self.model = self.config.get("model")
        # A leafless door is a cased OPENING: casing only, no hinge/actuator/ROS surface.
        self.leaf = bool(self.config.get("leaf", True))
        # Repaint colours (None = keep the model's own). The casing follows the leaf unless given its
        # own colour, so `color` alone repaints the whole door unit.
        self.color = self._rgba(self.config.get("color"))
        self.frame_color = self._rgba(self.config.get("frame_color")) or self.color
        # Static frame (jamb + lintel casing) welded around the opening while the leaf hinges inside
        # it. On by default; `frame: false` leaves the bare opening.
        self.frame = bool(self.config.get("frame", True))
        self.frame_model = self.config.get("frame_model", "door_frame")
        self.hinge_side = str(self.config.get("hinge_side", "left")).lower()
        self.swing = 1 if self._float(self.config.get("swing"), 1.0) >= 0 else -1
        self.max_angle = math.radians(self._float(self.config.get("max_angle"), 120.0))
        home = self.config.get("home")
        home = home if isinstance(home, dict) else {}
        self.open0 = min(max(self._float(home.get("openness"), 0.0), 0.0), 1.0)
        speed = self.config.get("speed")
        self.speed = self._float(speed, 0.0) if speed is not None else None
        self.controllable = bool(self.config.get("controllable", True))
        # The ROS surface needs something to command: a controllable door with a leaf.
        self.commandable = self.leaf and self.controllable
        # A cased opening has nothing to command, so it is no machine: no handle, no endpoints.
        self.is_machine = self.leaf
        self.kp = self._float(self.config.get("kp"), 40.0)
        self.kv = self._float(self.config.get("kv"), 30.0)
        # An automatic door only pushes *gently*: the actuator force is capped, so an obstacle
        # (a robot, a person) is nudged, never crushed. If the door stays blocked -- barely moving
        # while short of its target -- for `stall_timeout` seconds, it gives up and holds where it is
        # until commanded again (a real safety door stops pressing on an obstruction).
        self.max_torque = self._float(self.config.get("max_torque"), 15.0)
        self.stall_timeout = self._float(self.config.get("stall_timeout"), 3.0)
        self.stall_speed = self._float(self.config.get("stall_speed"), 0.02)  # fraction/s

        # Signed fully-open angle (rad); openness fraction maps linearly onto [0, _span].
        self._span = self.swing * self.max_angle
        self.HOME = {self._ACTUATOR: self.open0 * self._span}
        # The openness the last accepted start went for (start_accepted); home's from the first reset.
        self._goal = self.open0
        self._pushed = 0.0  # seconds an idle door has been held off its target
        self._reach_tol = 0.02  # openness within this of the target counts as reached
        # resolved in configure()
        self._aid = -1
        self._jid = -1
        self._qadr = -1
        self._dadr = -1
        self._qadr2 = -1

    @staticmethod
    def _float(value, default: float) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _rgba(value) -> list[float] | None:
        """An ``[r, g, b]`` / ``[r, g, b, a]`` config colour as rgba; ``None`` if unset or malformed.

        Malformed values are dropped here (the model keeps its own colours) and reported by
        :meth:`validate_config`, so a typo never crashes construction.
        """
        if value is None:
            return None
        try:
            rgba = [float(v) for v in value]
        except (TypeError, ValueError):
            return None
        if len(rgba) == 3:
            rgba.append(1.0)
        return rgba if len(rgba) == 4 else None

    @staticmethod
    def _paint(spec: mujoco.MjSpec, rgba: list[float], *, colliding_only: bool) -> None:
        """Repaint ``spec``'s geoms via their materials (a geom without one gets its own rgba).

        ``colliding_only`` skips non-colliding geometry, which is this library's convention for
        decoration (a door's chrome handle) -- it keeps its finish while the panel takes the colour.
        """
        mats = {m.name: m for m in spec.materials}
        for geom in spec.geoms:
            if colliding_only and geom.contype == 0 and geom.conaffinity == 0:
                continue
            mat = mats.get(geom.material)
            if mat is not None:
                mat.rgba = rgba
            else:
                geom.rgba = rgba

    def validate_config(self, config: dict) -> list[str]:
        errors = self.validate_topics(config)
        for key in (
            "width",
            "height",
            "thickness",
            "max_angle",
            "kp",
            "kv",
            "max_torque",
            "stall_timeout",
            "speed",
        ):
            if key not in config:
                continue
            try:
                if float(config[key]) <= 0:
                    errors.append(f"'{key}' must be > 0")
            except (TypeError, ValueError):
                errors.append(f"'{key}' must be a number > 0")
        home = config.get("home")
        if isinstance(home, dict) and "openness" in home:
            value = home["openness"]
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and not 0.0 <= float(value) <= 1.0
            ):
                errors.append("'home: {openness}' must be a fraction in [0, 1]")
        for key in ("color", "frame_color"):
            if key in config and self._rgba(config[key]) is None:
                errors.append(f"'{key}' must be [r, g, b] or [r, g, b, a] numbers")
        if not bool(config.get("leaf", True)) and not bool(config.get("frame", True)):
            errors.append("'leaf: false' with 'frame: false' would place nothing; keep the casing")
        if not bool(config.get("leaf", True)) and config.get("controllable"):
            errors.append(
                "'controllable' on a door with 'leaf: false': there is no leaf to command"
            )
        if "hinge_side" in config and str(config["hinge_side"]).lower() not in ("left", "right"):
            errors.append("'hinge_side' must be 'left' or 'right'")
        if "swing" in config and float(config.get("swing", 1)) == 0:
            errors.append("'swing' must be non-zero (+1 or -1)")
        if "leaves" in config:
            if config["leaves"] not in (1, 2) or isinstance(config["leaves"], bool):
                errors.append("'leaves' must be 1 or 2")
            elif config["leaves"] == 2 and not bool(config.get("leaf", True)):
                errors.append("'leaves: 2' on a door with 'leaf: false': there is no leaf to hang")
        # Resolved here as well as in build(), so `roqsim check` reports a misspelt model with the
        # world's other errors instead of the run stopping at the first one build() meets.
        models = []
        if bool(config.get("frame", True)):
            models.append(("frame model", config.get("frame_model", "door_frame"), "frame_model"))
        if bool(config.get("leaf", True)) and config.get("model"):
            models.append(("leaf model", config["model"], "model"))
        for what, ref, key in models:
            try:
                resolve_model(ref, base_dir=self.dir_for(key))
            except ModelError as exc:
                errors.append(f"{what} {ref!r} could not be resolved ({exc})")
        errors += config_pose_errors(config, "door")
        errors += super().validate_config(config)
        return errors

    def build(self, spec: mujoco.MjSpec, ctx: SimContext) -> None:
        child = mujoco.MjSpec()
        child.compiler.degree = False  # joint range / axis below are in radians

        if not self.leaf:
            # A cased opening: the casing alone, welded. No body/joint/actuator -- there is nothing to
            # swing, so the hinge machinery below would only add an unused DOF to the model.
            self._add_frame(child)
            frame = spec.worldbody.add_frame()
            frame.pos = self.pos
            frame.quat = self.quat
            spec.attach(child, prefix=self.prefix, frame=frame)
            return

        # Hinge is at the fixed edge of the opening; the leaf spans from there to the far edge.
        # 'left'  -> hinge at the -x half-edge, leaf extends +x;
        # 'right' -> hinge at the +x half-edge, leaf extends -x.
        hinge_x = -self.width / 2 if self.hinge_side == "left" else self.width / 2
        leaf_dir = 1.0 if self.hinge_side == "left" else -1.0
        leaf_w = self.width / self.leaves

        body = child.worldbody.add_body()
        body.name = self._ROOT_BODY
        # Hang the leaf on the frame face, proud of the wall on the side it opens toward, so it clears
        # the reveal and can swing past 90 deg. The side it sweeps toward is leaf_dir * swing (a
        # +x leaf rotating +theta goes +y; a -x leaf goes -y), so the mount offset follows that -- not
        # `swing` alone, which would put a right-hinge leaf on the wrong face.
        open_side = leaf_dir * self.swing
        body.pos = [hinge_x, open_side * self.mount_offset, 0.0]

        joint = body.add_joint()
        joint.name = self._JOINT
        joint.type = mujoco.mjtJoint.mjJNT_HINGE
        joint.axis = [0.0, 0.0, 1.0]
        joint.range = sorted([0.0, self._span])
        joint.limited = True

        first_bodies = self._add_leaf(child, body, leaf_dir, leaf_w, "leaf")
        if self.leaves == 2:
            # The second leaf hangs on the other jamb, on the same face, and turns the other way so
            # both open to the same side; the equality ties its hinge to the first one's.
            second = child.worldbody.add_body()
            second.name = self._SECOND_BODY
            second.pos = [-hinge_x, open_side * self.mount_offset, 0.0]
            hinge2 = second.add_joint()
            hinge2.name = self._SECOND_JOINT
            hinge2.type = mujoco.mjtJoint.mjJNT_HINGE
            hinge2.axis = [0.0, 0.0, 1.0]
            hinge2.range = sorted([0.0, -self._span])
            hinge2.limited = True
            second_bodies = self._add_leaf(child, second, -leaf_dir, leaf_w, "leaf_2")
            eq = child.add_equality()
            eq.type = mujoco.mjtEq.mjEQ_JOINT
            eq.name1 = self._SECOND_JOINT
            eq.name2 = self._JOINT
            eq.data[0:5] = [0.0, -1.0, 0.0, 0.0, 0.0]
            # The two leaves meet edge to edge, as a rebated pair does; their square edges would
            # touch and hold each other shut. They keep their contacts with everything else.
            for b1 in first_bodies:
                for b2 in second_bodies:
                    ex = child.add_exclude()
                    ex.bodyname1, ex.bodyname2 = b1, b2
        self._add_frame(child)

        act = child.add_actuator()
        act.name = self._ACTUATOR
        act.set_to_position(self.kp, self.kv)
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.target = self._JOINT
        act.ctrlrange = sorted([0.0, self._span])
        act.ctrllimited = True
        # Gentle push: cap the hinge torque so a blocked door can't force through an obstacle.
        act.forcerange = [-self.max_torque, self.max_torque]
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE

        frame = spec.worldbody.add_frame()
        frame.pos = self.pos
        frame.quat = self.quat
        spec.attach(child, prefix=self.prefix, frame=frame)

    def _add_leaf(
        self, child: mujoco.MjSpec, body, leaf_dir: float, width: float, name: str
    ) -> list[str]:
        """Hang the leaf on the hinge body: a textured mesh model if ``model`` is set, else a box.

        Convention: a door mesh model's origin is its hinge edge at floor level, leaf along +X, up
        +Z. We attach it into the hinge body via a frame; ``leaf_dir < 0`` (a right-hand hinge)
        turns it 180 deg about +Z so it still spans into the opening, except on a double door, whose
        leaf reaching along -X is mirrored instead (:func:`_mirror_x`). A box leaf reproduces the same
        convention procedurally, so both kinds hang identically. Both are lifted by ``floor_gap`` and
        fitted inside ``height`` with the same clearance top and bottom, so the leaf never scrapes.
        ``width`` is this leaf's (half the opening's on a double door), ``name`` its geom/prefix.
        Returns the names of the bodies the leaf's geoms hang on, the hinge body's first.
        """
        leaf_h = max(self.height - 2 * self.floor_gap, 0.01)  # clearance top and bottom
        if self.model:
            try:
                asset = resolve_model(self.model, base_dir=self.dir_for("model"))
            except ModelError as exc:
                raise PluginError(
                    f"door {self.door_name!r}: leaf model {self.model!r} could not be resolved ({exc})"
                ) from exc
            leaf = mujoco.MjSpec.from_file(str(asset.path))
            apply_assets(leaf, asset)
            if self.color:
                self._paint(leaf, self.color, colliding_only=True)
            # Of a double door, the leaf reaching along -X is the other one MIRRORED, not turned: a
            # leaf mesh is not centred on its own plane, and turned about +Z it would stand on the
            # far side of the hinge line from its pair.
            mirrored = self.leaves == 2 and leaf_dir < 0
            # Rescale the authored 0.9 x 2.0 m leaf to this opening (thickness kept native). At the
            # default size the width factor is 1.0, so standard doors are undistorted in X.
            for mesh in leaf.meshes:
                s = list(mesh.scale)
                sx = s[0] * width / _MESH_W
                mesh.scale = [-sx if mirrored else sx, s[1], s[2] * leaf_h / _MESH_H]
            if mirrored:
                try:
                    _mirror_x(leaf)
                except ValueError as exc:
                    raise PluginError(f"door {self.door_name!r}: {exc}") from exc
            bodies = [b.name for b in leaf.bodies if b.name != "world"]
            if self.leaves == 2 and not all(bodies):
                # the two leaves are kept from holding each other shut by an exclude per body pair,
                # and an exclude names its bodies
                raise PluginError(
                    f"door {self.door_name!r}: leaf model {self.model!r} has an unnamed body; a "
                    f"double door's leaves name every body"
                )
            frame = body.add_frame()
            frame.pos = [0.0, 0.0, self.floor_gap]
            # +X points from the hinge toward the far edge; flip for a right-hand hinge.
            turned = leaf_dir < 0 and not mirrored
            frame.quat = [0.0, 0.0, 0.0, 1.0] if turned else [1.0, 0.0, 0.0, 0.0]
            child.attach(leaf, prefix=f"{name}_", frame=frame)
            return [body.name, *(f"{name}_{b}" for b in bodies)]

        if not any(m.name == "door_leaf" for m in child.materials):
            mat = child.add_material()
            mat.name = "door_leaf"
            mat.rgba = self.color or _LEAF_RGBA
        g = body.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [width / 2, self.thickness / 2, leaf_h / 2]
        g.pos = [leaf_dir * width / 2, 0.0, self.floor_gap + leaf_h / 2]
        g.material = "door_leaf"
        return [body.name]

    def _add_frame(self, child: mujoco.MjSpec) -> None:
        """Weld a static frame (jamb + lintel casing) around the opening; the leaf hinges inside it.

        Centred on the opening (its own origin is the opening centre) and rescaled to width/height
        like the leaf, so leaf and frame stay consistent for any opening. Skipped if ``frame`` is off,
        leaving a bare opening; a ``frame_model`` that cannot be resolved is an error, as an
        unresolved leaf ``model`` is. The frame is a separate static body (no joint), so ``attach``
        welds it in place.
        """
        if not self.frame:
            return
        try:
            asset = resolve_model(self.frame_model, base_dir=self.dir_for("frame_model"))
        except ModelError as exc:
            raise PluginError(
                f"door {self.door_name!r}: frame model {self.frame_model!r} could not be resolved "
                f"({exc}); set `frame: false` for a bare opening"
            ) from exc
        fr = mujoco.MjSpec.from_file(str(asset.path))
        apply_assets(fr, asset)
        if self.frame_color:
            # The casing is uniform trim and visual-only (contype 0), so every geom takes the colour.
            self._paint(fr, self.frame_color, colliding_only=False)
        for mesh in fr.meshes:
            s = list(mesh.scale)
            mesh.scale = [s[0] * self.width / _MESH_W, s[1], s[2] * self.height / _MESH_H]
        frame = child.worldbody.add_frame()
        frame.pos = [0.0, 0.0, 0.0]
        child.attach(fr, prefix="frame_", frame=frame)

    def configure(self, ctx: SimContext) -> None:
        self._ctx = ctx
        m = ctx.model
        p = self.prefix
        if not self.leaf:
            # A cased opening still registers as a door -- on the casing body, since there is no leaf --
            # so anything enumerating the building's doors finds it. No handle, no endpoints: there is
            # nothing to command.
            ctx.entities.add(
                Entity(
                    name=self.door_name,
                    kind="door",
                    body=p + _FRAME_BODY,
                    meta={"prefix": p, "leaf": False, "width": self.width, "height": self.height},
                )
            )
            return
        self._jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, p + self._JOINT)
        self._aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, p + self._ACTUATOR)
        if self._jid < 0 or self._aid < 0:
            raise RuntimeError(
                f"door {self.door_name!r}: hinge joint/actuator {p + self._JOINT!r} not found"
            )
        self._qadr = int(m.jnt_qposadr[self._jid])
        self._dadr = int(m.jnt_dofadr[self._jid])
        self._qadr2 = -1
        if self.leaves == 2:
            jid2 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, p + self._SECOND_JOINT)
            self._qadr2 = int(m.jnt_qposadr[jid2])

        self.register_entity(
            ctx,
            body=p + self._ROOT_BODY,
            # the second leaf is a root body of its own, not below the first: the entity owns it too
            bodies=(p + self._SECOND_BODY,) if self.leaves == 2 else (),
            hinge_side=self.hinge_side,
            swing=self.swing,
            max_angle=self.max_angle,
            leaves=self.leaves,
        )
        super().configure(ctx)

        # The openness reader, ``() -> (openness, d_openness/dt)``, for every door with a leaf:
        # in-process callers read it, and the GripperCommand handler of a controllable door watches
        # it (its `state_key`) without the door pretending to be a gripper (roqsim_ros_bridge.actions).
        ctx.blackboard.set(f"machine:{self.door_name}:openness", self.read_state)

    # -- programs ------------------------------------------------------------------------------
    @program
    def open(self):
        """Open fully."""
        yield from self.move_to(1.0)

    @program
    def close(self):
        """Close."""
        yield from self.move_to(0.0)

    @program
    def move_to(self, openness: float):
        """Move to an openness; fail if the leaf stays blocked short of it.

        Args:
            openness: 0 closed to 1 fully open; clamped
        """
        target = min(max(float(openness), 0.0), 1.0)
        angle = target * self._span
        if self.speed:
            self.ramp(self._ACTUATOR, angle, self.speed)
        else:
            self.set(self._ACTUATOR, angle)
        blocked = 0.0
        while True:
            now, rate = self.read_state()
            # Arrived: once the target has stopped moving, the first time the leaf is within reach
            # of it -- moving or not, so a leaf held there short of the servo's own tolerance has
            # arrived too. Outside that reach a leaf barely moving is held back, so every blocked
            # leaf ends: arrived, or in a stall.
            if (
                abs(self.value(self._ACTUATOR) - angle) <= 1e-9
                and abs(now - target) <= self._reach_tol
            ):
                return
            blocked = blocked + self._ctx.dt if self._held_back(now, rate) else 0.0
            if blocked >= self.stall_timeout:
                # Stop pressing on the obstruction: hold where the leaf is (inside its range).
                now = min(max(now, 0.0), 1.0)
                self.set(self._ACTUATOR, now * self._span)
                self.step("stalled", openness=now)
                self.fail(f"stalled at openness {now:.2f}")
            yield

    # -- endpoints, declared only when `commandable` -------------------------------------------
    @endpoint.stream(when="commandable", ros2={"type": "std_msgs.msg.Float64"})
    def openness(self, openness: float) -> None:
        """Target openness, fire-and-forget; applied once per step.

        Args:
            openness: 0 closed to 1 fully open; clamped
        """
        self.set_openness(openness)

    @endpoint.out(rate=10.0, when="commandable")
    def openness_state(self) -> float:
        """Current openness, 0 closed to 1 fully open."""
        return self.read_state()[0]

    # Served by the GripperCommand action, which reports reached or stalled by watching the door's
    # own state reader (`state_key`) rather than a gripper's, grades `reached_goal` on the door's own
    # arrival band, and aborts a goal still moving past the door's own bound.
    @endpoint.command(
        when="commandable",
        ros2=lambda self: {
            "action": "control_msgs.action.GripperCommand",
            "state_key": f"machine:{self.door_name}:openness",
            "timeout": self.action_timeout(),
            "reach_tolerance": self._reach_tol,
            "on_timeout": "abort",
        },
    )
    def openness_goal(self, openness: float) -> None:
        """Move to an openness and report when it is reached or the leaf stalls.

        Args:
            openness: 0 closed to 1 fully open; clamped
        """
        self.set_openness(openness)

    def action_timeout(self) -> float:
        """Sim seconds a door goal may take: a full swing at ``speed``, a stall, and time to settle."""
        swing = abs(self.max_angle) / self.speed if self.speed else 0.0
        return swing + self.stall_timeout + 5.0

    def start_accepted(self, program_name: str, args: dict) -> None:
        """Record the openness a start goes for once it is accepted -- a handle's ``start`` as well
        as a port's command -- so a repeated command is compared with what was commanded last, even
        while a handle's start is still waiting for the physics thread to apply it."""
        if program_name == "open":
            self._goal = 1.0
        elif program_name == "close":
            self._goal = 0.0
        elif program_name == "move_to":
            self._goal = min(max(float(args["openness"]), 0.0), 1.0)

    def set_openness(self, openness: float) -> None:
        """Make ``openness`` the target now, replacing whatever the door was doing (``move_to``).

        For the transport ports, where a command means "this is the target now". A repeated value
        -- the openness of the last start accepted, from a port or the handle, applied or not yet --
        changes nothing while that move is pending, runs or ended without error, so a publisher at
        10 Hz does not restart the move ten times a second; after a stall or a cancel it retries."""
        openness = min(max(float(openness), 0.0), 1.0)
        if openness == self._goal and self.status_now.error == "":
            return  # moving there, or there
        self.preempt("move_to", openness=openness)

    def _held_back(self, openness: float, rate: float) -> bool:
        """Whether the leaf is held back: behind the target it is commanded now -- not the end of a
        ramp, which a slow door is meant to take its time to -- and barely moving."""
        lag = abs(openness - self.value(self._ACTUATOR) / self._span)
        return lag > self._reach_tol and abs(rate) < self.stall_speed

    def post_step(self, ctx: SimContext) -> None:
        super().post_step(ctx)
        if not self.leaf or self.busy or ctx.manual_control:
            self._pushed = 0.0
            return
        # An idle door pushed off its target gives way after stall_timeout rather than pressing back
        # at max_torque for as long as it is pushed.
        now, rate = self.read_state()
        self._pushed = self._pushed + ctx.dt if self._held_back(now, rate) else 0.0
        if self._pushed >= self.stall_timeout:
            self._pushed = 0.0
            now = min(max(now, 0.0), 1.0)
            self.set(self._ACTUATOR, now * self._span)
            with self._lock:
                # A start accepted since the busy check above has recorded its own target, and is
                # applied on the next step.
                if not self._busy():
                    self._goal = now
            self.step("gave_way", openness=now)

    def read_state(self) -> tuple[float, float]:
        """(openness, d_openness/dt) as fractions -- computed on demand on the physics thread, as
        of the instant the step's outputs describe (``ctx.step_start``; its end under rk4), and
        the state the program judges arrival and a stall on (architecture §2)."""
        s = self._ctx.step_start
        if self._span == 0.0:
            return (0.0, 0.0)
        return (float(s.qpos[self._qadr]) / self._span, float(s.qvel[self._dadr]) / self._span)

    def home_targets(self, home: dict[str, float]) -> dict[str, float]:
        """``home: {openness: f}`` as the hinge target it stands at."""
        if "openness" not in home:
            return {}
        return {self._ACTUATOR: min(max(home["openness"], 0.0), 1.0) * self._span}

    def _home_openness(self) -> float:
        """The openness the door's ``home`` stands at."""
        return self.home[self._ACTUATOR] / self._span if self._span else 0.0

    def on_reset(self, ctx: SimContext) -> None:
        super().on_reset(ctx)
        if self._qadr2 >= 0:
            # the second leaf starts where the equality holds it, not shut while the first is open
            ctx.data.qpos[self._qadr2] = -ctx.data.qpos[self._qadr]
        if self.leaf:
            self._goal = self._home_openness()
