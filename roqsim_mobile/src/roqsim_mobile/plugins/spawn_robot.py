"""Scene plugin: attach a robot MJCF into the world and own its base spawn pose.

This plugin only *places* the robot (build + initial pose). Its kinematics/odometry live in a controller plugin
(e.g. :mod:`roqsim_mobile.plugins.diff_drive`), which finds this robot via the entity registry.

Every key is declared in :attr:`SpawnRobotPlugin.CONFIG_SCHEMA`, which is what ``roqsim plugins
describe spawn_robot`` and the plugin catalog publish. ``model`` is required: a bundled model name, a
filename, or an absolute path. ``actuators:`` overrides the law this robot's actuators run under and
their gains (:mod:`roqsim.actuators`), e.g. ``{control: velocity, d: 40, each:
{front_left_wheel_motor: {d: 25}}}``.

**Vendor frames.** A top-level ``frames:`` block in the model's manifest -- plus any in this config,
after it, as ``frames: [{name: cover_link, parent: body_link, pose: {position: {z: 0.05}}}]`` --
names the fixed links the vendor description chains and the MJCF flattens (:mod:`roqsim.frames`).
Each becomes a site ``<prefix><name>`` on its parent's body at build, so a
mounted device can hang from it (``spawn_sensor``'s ``parent_frame``), and is published at configure
as a static transform ``parent -> name`` read from the compiled model, in the robot's namespace.
Where a chain starts at a body other than the robot's root, ``root -> body`` is published with it,
so the chain joins the robot's tree; that body must be welded to the root.

``name:`` is the entry's reserved SIBLING, not a key of this plugin: it labels the entry and names
the entity this spawn registers (default: the plugin ref). Components nested under the entry attach
to that entity by position, and are addressed ``<name>.<label>``.

The plugin registers an ``Entity(kind='robot')`` whose ``meta`` carries ``prefix``, ``model``, and
``initial_pose`` so controller/sensor/bridge plugins can resolve the right (prefixed) names.

``pose:`` is the spawn pose, in the shape ``SpawnEntity.srv`` gives its ``initial_pose`` -- a
``geometry_msgs/PoseStamped``. Its orientation may be a quaternion or Euler angles, so the common
case stays short::

    - spawn_robot: {model: turtlebot4, pose: {position: {x: 1.5, y: 2.0},
                                              orientation: {yaw: 0.785}}}

It is the ONLY way to state one, which is the point: a world declaring where a robot starts and a
``SpawnEntity`` call placing it mid-trial are the same pose, so they are written the same way and
a producer needs no conversion that depends on which door the pose came in at. It also makes the
pose a value a campaign can write per configuration -- one destination, not two keys to split
across -- so a swept start pose is spawned rather than applied after the fact.

Omitting it spawns the robot at the origin, at the model's own resting height. See
:mod:`roqsim.pose` for the shape and the three ways a document may say more than the message can
(a world-frame ``header``, an omitted ``z`` meaning that resting height rather than zero, and the
Euler spelling).

The rotation is a full quaternion, because the service's is: a robot can be spawned tilted. Nothing
here refuses that -- the base has a free joint and MuJoCo holds whatever orientation it is given --
so a rotation that is not a heading is taken at its word.

**Gravity compensation.** A ``position`` or ``impedance`` drive holds up what hangs below it -- a
mobile manipulator's arm, a lift mast, a steered wheel's carrier -- so those bodies get their gravity
term as a torque the drive supplies, clamped by the joint's ``actuatorfrcrange`` (else the drive's
``forcerange`` times gear), and the reaction goes into the base: the wheels carry the whole robot
and a drive too weak for its load sags (:func:`roqsim.actuators.apply_gravity_compensation`). A
model's ``forcerange`` is therefore the drive's total rating, holding torque included: state the
vendor's rated torque or force, never one net of the weight it holds. A one-sided rating (a
single-acting lift cylinder) goes on the joint's ``actuatorfrcrange`` with the ``forcerange`` at
least as wide: the ``forcerange`` clamps the servo before the gravity term is added, so a floor of 0
there leaves the carriage weightless. ``gravity_compensation: false`` leaves every body
uncompensated, for drives that genuinely supply no gravity term (a hobby servo, a backdrivable
joint); each servo then trades position error for holding torque. There is no whole-mechanism form, unlike ``spawn_arm``'s
``true``: it would compensate the base and lift the robot off its wheels.

``present: false`` compiles the robot in and starts it **absent** -- nothing sees or touches it, and
the control plane does not list it -- until ``SpawnEntity`` brings it in at the pose that call
states (see :mod:`roqsim.presence`). The declared value is restored on ``on_reset``, so what one
trial spawned does not carry into the next.

Absence hides the robot's BODY, not its software: its controller and sensor plugins keep running,
so an absent robot still publishes and still responds to a twist -- and being out of the contact
set, a twist drives it through walls. For a start pose decided per run, move the robot with
``SetEntityState`` instead; absence is for a machine that is not meant to be in the trial yet.
"""

from __future__ import annotations

from dataclasses import replace

import mujoco

from roqsim import endpoint
from roqsim.actuators import (
    ACTUATORS,
    apply_gravity_compensation,
    unread_gain_errors,
)
from roqsim.actuators import (
    resolve as resolve_actuators,
)
from roqsim.context import Entity, SimContext
from roqsim.frames import (
    add_frame_sites,
    parse_frames,
    static_transforms,
    static_transforms_of,
)
from roqsim.manifest import expand_manifest, manifest_frames
from roqsim.models import ModelError, apply_assets, resolve_model
from roqsim.plugin import Plugin, PluginError
from roqsim.pose import PoseError, parse_pose, yaw_of
from roqsim.schema import Field
from roqsim.types import Transforms


def _keyframe_base_z(spec: mujoco.MjSpec, base_joint: str) -> float | None:
    """The base's resting height, as the model's own keyframe states it -- or ``None``.

    A wheeled model is authored with ``base_link`` at the origin and its wheels hanging below it, so
    the compiled rest height of the base free joint is 0 and spawning at it buries the robot by a
    wheel radius. What the model actually knows about its own stance is in its ``<key>``: every
    model in this package states one, from a couple of millimetres of tyre squash to the Warthog's
    0.288 m. That height is read here because :func:`_strip_keyframes` is about to discard the rest
    of it, and a robot dropped into the floor is not merely ugly -- it is ejected on the first step,
    so the trial begins with a pose and a velocity nobody asked for.

    The address is resolved by compiling a copy rather than assuming the free joint comes first: a
    keyframe's qpos is the whole robot's, and reading the wrong three numbers out of it would put
    a wheel angle in the z of the spawn.
    """
    if not spec.keys:
        return None
    key = next((k for k in spec.keys if k.name == "home"), spec.keys[0])
    model = spec.copy().compile()
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, base_joint)
    if jid < 0 or model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
        return None
    adr = int(model.jnt_qposadr[jid])
    qpos = list(key.qpos)
    return float(qpos[adr + 2]) if len(qpos) > adr + 2 else None


def _strip_keyframes(spec: mujoco.MjSpec) -> None:
    """Drop a model's keyframes before it is attached into the world.

    A spawned robot's pose is owned by spawn_robot (the base free-joint qpos) and its controller
    (which sets the joint stance in ``on_reset``), never by a baked ``<keyframe>``. MuJoCo cannot
    merge a model-level keyframe on attach and warns ("nkey: parent has 0, child has 1, keeping
    parent value"); the keyframe is also meaningless once the robot is one body among many in a
    composed world (its qpos no longer matches the model layout). Clearing both the key elements and
    the ``<size nkey>`` reservation keeps the attach clean.
    """
    for key in list(spec.keys):
        spec.delete(key)
    spec.nkey = 0


class SpawnRobotPlugin(Plugin):
    #: Registers an entity, so its label names that entity and it may own a
    #: ``components:`` block of sensors, controllers and monitors that attach to it.
    provides_entity = True
    expansion_keys = frozenset({"model", "default_plugins", "prefix"})

    #: Every key this plugin, its ``expand`` and the entity it registers read -- and nothing else,
    #: which is what makes refusing any other key safe. A key outside it is refused rather than carried:
    #: ``robot.lidar.rays`` against a robot whose scanner is a mounted device stops at the robot and
    #: would write a ``lidar`` key here that nothing reads, while the real lidar keeps its value.
    #: The load names that component's address (:mod:`roqsim.config`); the schema refuses the rest.
    CONFIG_SCHEMA = {
        "model": Field(str, required=True, doc="bundled model name, filename, or absolute path"),
        "namespace": Field(str, default="", doc="transport scope the robot's endpoints inherit"),
        "prefix": Field(str, default="", doc="MJCF name prefix; distinct per robot"),
        "pose": Field(dict, doc="spawn pose, as SpawnEntity's initial_pose (roqsim.pose)"),
        "base_joint": Field(str, default="base_free", doc="free joint used to place the base"),
        "actuators": ACTUATORS,
        "gravity_compensation": Field(
            bool, default=True, doc="false: no drive supplies a gravity term (roqsim.actuators)"
        ),
        "present": Field(bool, default=True, doc="false: compiled in, absent until spawned"),
        "frames": Field(list, doc="fixed links beyond the manifest's own (roqsim.frames)"),
        "default_plugins": Field(bool, default=True, doc="inject the model manifest's components"),
    }

    @classmethod
    def expand(cls, spec, world, base_dir):
        """Inject the robot model's default controller/sensor plugins (its ``<model>.manifest.yaml``).

        Keeps robot-intrinsic plugins (diff_drive, lidar) out of the world YAML: they ship with the
        model and become components of this entry, so they attach by position rather than by a
        wiring key. Off with ``default_plugins: false``; a component nested here with the same
        LABEL merges into the injected default rather than running beside it.
        """
        return expand_manifest(spec, world, base_dir=base_dir)

    def __init__(self, config=None, *, name=None, entity=None, label=None):
        super().__init__(config, name=name, entity=entity, label=label)
        settings = self.settings
        self.robot_name = self.address
        self.prefix = settings.prefix
        #: The base orientation as a quaternion ``[w, x, y, z]``: whatever rotation the pose stated,
        #: which is what makes it the same value the spawn service accepts.
        self.quat = [1.0, 0.0, 0.0, 0.0]
        #: The origin at the model's own resting height, for a world that states no pose.
        x, y, z = 0.0, 0.0, None
        if (pose := settings.pose) is not None:
            position, self.quat = parse_pose(pose)
            x, y, z = position
        #: ``(x, y, yaw)``: what the entity's ``meta`` advertises, and what a consumer that can only
        #: act on a heading reads. A tilted spawn keeps its full rotation in :attr:`quat`; this is
        #: the heading part of it.
        self.initial_pose = (x, y, yaw_of(self.quat))
        #: An explicit z, which a world states when the ground under the spawn is not at z=0 -- a
        #: height field, a ramp, a shelf. Without one the model's own rest height is used.
        self.spawn_z = z
        #: Read from the model's keyframe in :meth:`build`; None for a model that states no stance.
        self.rest_z: float | None = None
        self.base_joint = self.prefix + settings.base_joint
        #: Its id in the compiled model, resolved and checked in :meth:`configure`.
        self._base_jid = -1
        #: Every actuator's final law and gains, filled in :meth:`build` and published at
        #: :meth:`configure`. Empty until then, so a plugin built for validation alone has one.
        self.actuator_table: list = []
        #: The manifest's and this config's fixed frames, read in :meth:`build`.
        self.frame_decls: list = []
        #: Their static transforms, and those joining them to the root, read at :meth:`configure`.
        self.frame_links: list[dict] = []

    def validate_config(self, config: dict) -> list[str]:
        # Presence and type are the schema's; what is left is what resolving the values says.
        errors = []
        settings = self.settings_for(config)
        if isinstance(settings.model, str) and settings.model:
            try:
                resolve_model(settings.model, base_dir=self.dir_for("model"))
            except ModelError as exc:
                errors.append(str(exc))
        try:
            parse_frames(settings.frames, "spawn_robot")
        except PluginError as exc:
            errors.append(str(exc))
        errors += unread_gain_errors(config.get("actuators"))
        if settings.pose is not None:
            try:
                parse_pose(settings.pose)
            except PoseError as exc:
                errors.append(str(exc))
        return errors

    def build(self, spec: mujoco.MjSpec, ctx: SimContext) -> None:
        settings = self.settings
        asset = resolve_model(settings.model, base_dir=self.dir_for("model"))
        child = mujoco.MjSpec.from_file(str(asset.path))
        # Resolve mesh/texture refs to absolute paths across the model's asset dirs (own package plus
        # any borrowed via the manifest's `assets:`), so compilation does not depend on CWD.
        apply_assets(child, asset)
        # Nothing is grafted onto a base, so both halves of an override land here: the actuator
        # rewrite, and -- when a joint runs under `impedance` -- the body-level gravity term that
        # makes a soft stiffness hold a pose instead of folding under the robot's own weight.
        # The block as the world wrote it: a key it left out is the model's, not a default.
        self.actuator_table = resolve_actuators(
            child, self.config.get("actuators"), model_name=str(settings.model)
        )
        # Per body, not per spec, because a robot that stands on the ground has both kinds of
        # body: a mobile manipulator's ARM links are held up by its own motors, while the base
        # hangs off nothing and the wheels carry the robot. `apply_gravity_compensation` draws that
        # line from the actuator table, and makes the arm's term a torque its drives supply: the
        # engine hands the reaction to the base (`roqsim.actuators.GravityReaction`), so the wheels
        # carry the whole robot, arm included, and a drive too weak for its load sags.
        #
        # The arm's own sag is small at a real robot's shipped gains (frankie's worst joint holds
        # to 0.4 deg without this) and it is the same defect an arm on a bench has, so it is
        # closed the same way rather than left as the one place a drive carries its own weight
        # and is not modelled doing it.
        if settings.gravity_compensation:
            apply_gravity_compensation(child, self.actuator_table)
        self.rest_z = _keyframe_base_z(child, settings.base_joint)
        _strip_keyframes(child)
        # Geoms the model's contact <pair>s name but do not own: the world's, which the model
        # expects to find by name -- in every model here, the ground, called `floor`.
        own = {g.name for g in child.geoms}
        self._world_pair_geoms = sorted(
            {
                n
                for pair in child.pairs
                for n in (pair.geomname1, pair.geomname2)
                if n and n not in own
            }
        )
        # Added to the MODEL before attach, so each site takes the robot's prefix like every other
        # name in it, and a mount declared after this robot can hang from it.
        where = f"spawn_robot {self.robot_name} ({settings.model})"
        self.frame_decls = parse_frames(
            manifest_frames(asset.path) + list(settings.frames or []), where
        )
        add_frame_sites(child, self.frame_decls, where)
        frame = spec.worldbody.add_frame()
        spec.attach(child, prefix=self.prefix, frame=frame)

    def _refuse_a_missing_pair_geom(self, ctx: SimContext) -> None:
        """Refuse a world that lacks a geom the model's contact pairs name.

        A wheeled model tunes its wheel-ground contact with ``<pair geom2="floor" ...>``. When the
        world's ground has another name MuJoCo compiles the robot WITHOUT those pairs, and says
        nothing: the robot drives on default contact parameters, a different robot from the one the
        model describes.
        """
        missing = [
            n
            for n in self._world_pair_geoms
            if mujoco.mj_name2id(ctx.model, mujoco.mjtObj.mjOBJ_GEOM, n) < 0
        ]
        if missing:
            raise RuntimeError(
                f"spawn_robot ({self.robot_name}): model {self.config['model']!r} tunes its contact "
                f"with the world's geom(s) {missing} through <pair>s, and this world has no geom of "
                f"that name, so MuJoCo would drop those pairs without a word. Name the world's "
                f"ground geom {missing[0]!r} (the built-in world and `floorplan` do)."
            )

    def _resolve_base_body(self, ctx: SimContext) -> str:
        """The robot's root body: ``<prefix>base_link`` if the model has one, else the body owning
        the base joint.

        ``base_link`` is a ROS convention, not a guarantee. The base joint holds whatever a model
        calls its root, so it is the rule that works for every family; where ``base_link`` exists,
        both name the same body. If neither resolves the entity would name a body absent from the
        compiled model, so this raises here rather than at the first use of that name.
        """
        named = self.prefix + "base_link"
        if mujoco.mj_name2id(ctx.model, mujoco.mjtObj.mjOBJ_BODY, named) >= 0:
            return named
        jid = mujoco.mj_name2id(ctx.model, mujoco.mjtObj.mjOBJ_JOINT, self.base_joint)
        if jid >= 0:
            resolved = mujoco.mj_id2name(
                ctx.model, mujoco.mjtObj.mjOBJ_BODY, int(ctx.model.jnt_bodyid[jid])
            )
            if resolved:
                return resolved
        raise RuntimeError(
            f"spawn_robot ({self.robot_name}): cannot resolve a root body -- neither {named!r} nor "
            f"a body owning the base joint {self.base_joint!r} exists in the compiled model"
        )

    def _resolve_base_joint(self, ctx: SimContext) -> int:
        """The id of the free joint the spawn pose is written to; raises if the model has none.

        The pose is seven qpos values, a position and a quaternion, so the joint must be a free
        joint: written to any other joint they land in whatever joints follow it. The entity also
        advertises this joint to every consumer that moves the robot, so a name the model lacks is
        refused here rather than at each of them.
        """
        jid = mujoco.mj_name2id(ctx.model, mujoco.mjtObj.mjOBJ_JOINT, self.base_joint)
        if jid < 0:
            raise RuntimeError(
                f"spawn_robot ({self.robot_name}): model {self.settings.model!r} has no joint "
                f"{self.base_joint!r} to place the base by; name its free joint with `base_joint`"
            )
        if ctx.model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
            raise RuntimeError(
                f"spawn_robot ({self.robot_name}): base joint {self.base_joint!r} of model "
                f"{self.settings.model!r} is not a free joint; the spawn pose is a position and a "
                f"rotation, written to the base's 6-DOF joint"
            )
        return int(jid)

    def configure(self, ctx: SimContext) -> None:
        self._refuse_a_missing_pair_geom(ctx)
        self._base_jid = self._resolve_base_joint(ctx)
        base_body = self._resolve_base_body(ctx)
        ctx.entities.add(
            Entity(
                name=self.robot_name,
                kind="robot",
                body=base_body,
                meta={
                    "prefix": self.prefix,
                    "model": self.settings.model,
                    "initial_pose": self.initial_pose,
                    "base_joint": self.base_joint,
                    # Inherited by the robot's endpoint-producing plugins (diff_drive, lidar), so
                    # the manifest-injected defaults need no namespace plumbing of their own.
                    "namespace": self.settings.namespace,
                },
            )
        )
        # Under the names the compiled model has, so a reader can join the table to `nu`.
        ctx.actuator_tables[self.robot_name] = [
            replace(
                row,
                name=self.prefix + row.name,
                joint=(self.prefix + row.joint) if row.joint else "",
            )
            for row in self.actuator_table
        ]
        if self.frame_decls:
            self.frame_links = static_transforms(
                ctx.model,
                self._root_links(ctx, base_body)
                + [
                    (f.parent, self.prefix + f.parent, f.name, self.prefix + f.name)
                    for f in self.frame_decls
                ],
                f"spawn_robot {self.robot_name}",
            )
        self._apply_initial_pose(ctx)

    @property
    def endpoint_owner(self) -> str:
        """The robot entity this spawn registers."""
        return self.robot_name

    @endpoint.out(when="frame_links", ros2={"static": True})
    def frames(self) -> Transforms:
        """The robot's fixed frames, with bare names, sent once as static transforms."""
        return static_transforms_of(self.frame_links)

    def _root_links(self, ctx: SimContext, base_body: str) -> list[tuple[str, str, str, str]]:
        """``root -> body`` for each body other than the root that a frame chain hangs from.

        A frame is measured from its parent body, and nothing else publishes where that body sits:
        without this link the chain is a TF tree of its own, and a consumer asking for the scan in
        ``base_link`` finds two unconnected trees. The body must be welded to the root, since the
        transform is static; one that a joint moves is refused rather than published at its
        reference pose.
        """
        m = ctx.model
        root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, base_body)
        root_name = base_body.removeprefix(self.prefix)
        declared = {f.name for f in self.frame_decls}
        links: list[tuple[str, str, str, str]] = []
        for frame in self.frame_decls:
            if frame.parent in declared or any(link[2] == frame.parent for link in links):
                continue
            body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, self.prefix + frame.parent)
            walk = body
            while walk != root:
                if walk <= 0:
                    raise RuntimeError(
                        f"spawn_robot {self.robot_name}: frame {frame.name!r} hangs from "
                        f"{frame.parent!r}, which is not a body under the root {root_name!r}"
                    )
                if m.body_jntnum[walk]:
                    moving = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, walk)
                    raise RuntimeError(
                        f"spawn_robot {self.robot_name}: frame {frame.name!r} hangs from "
                        f"{frame.parent!r}, which a joint on {moving!r} moves relative to "
                        f"{root_name!r}. Its transform from the root is not static; hang the frame "
                        f"from a body welded to the root."
                    )
                walk = int(m.body_parentid[walk])
            if body != root:
                links.append((root_name, base_body, frame.parent, self.prefix + frame.parent))
        return links

    def on_reset(self, ctx: SimContext) -> None:
        self._apply_initial_pose(ctx)
        mujoco.mj_forward(ctx.model, ctx.data)

    def _apply_initial_pose(self, ctx: SimContext) -> None:
        x, y, _ = self.initial_pose
        q = ctx.model.jnt_qposadr[self._base_jid]
        ctx.data.qpos[q] = x
        ctx.data.qpos[q + 1] = y
        # z: the world's if it states one, else the model's own stance. Only a model that states
        # neither keeps the compiled qpos0, which for a base_link authored at the origin is 0.
        z = self.spawn_z if self.spawn_z is not None else self.rest_z
        if z is not None:
            ctx.data.qpos[q + 2] = z
        ctx.data.qpos[q + 3 : q + 7] = self.quat
