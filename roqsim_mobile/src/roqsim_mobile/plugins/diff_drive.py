"""Controller plugin: differential-drive kinematics + wheel-encoder odometry.

Consumes a body-frame twist target (set via the published
:class:`RobotHandle` — e.g. by the ROS bridge — or a scripted ``test_cmd`` for standalone demos),
writes wheel velocity-servo targets in ``pre_step``, and integrates encoder odometry in ``post_step``.

Config -- a component of the entry that spawns the base, since ownership is where the entry
sits rather than a config key::

    diff_drive:
      namespace: ""                # transport scope (default: inherited from spawn_robot's namespace)
      wheel_radius: 0.03575
      wheel_separation: 0.233
      max_linear_vel: 0.31
      max_angular_vel: 1.90
      wheel_accel_limit: 0.9       # m/s^2 per wheel; ramps commands (Create 3 default/max 900 mm/s^2)
      left_actuator: left_wheel_motor
      right_actuator: right_wheel_motor
      left_joint: left_wheel_joint
      right_joint: right_wheel_joint
      left_actuators: []           # skid-steer: every left wheel's actuator, instead of left_actuator
      right_actuators: []          #   likewise for the right side (see below)
      left_joints: []              # skid-steer: every left wheel's joint, instead of left_joint
      right_joints: []             #   likewise for the right side
      slip_factor: 1.0             # skid-steer ICR slip compensation (1.0 = ideal diff-drive)
      base_body: ""                # body the wheel axes are expressed in (default: the robot's root)
      odom_child_frame: base_link   # frame the odometry TF points at (see below)
      odom_rate_hz: 50.0           # publish rate of odom (and its TF) and joint_states
      stamped_cmd_vel: false       # true when the stack publishes TwistStamped (see below)
      cmd_vel_timeout: 0.0         # s; > 0 stops the base when no command arrives for this long
      publish_joint_states: true   # false when a joint_state_publisher covers the whole robot
      test_cmd: [0.15, 0.4]        # optional [v, w] applied every tick (standalone demo)
      odom_noise:                  # optional odometry error (see below); omitted = exact odometry
        linear_stddev: 0.0         # m/s, white noise on the reported linear velocity
        angular_stddev: 0.0        # rad/s, white noise on the reported yaw rate
        linear_scale: 1.0          # multiplicative bias (e.g. a wheel radius off by 1 %)
        angular_scale: 1.0         # multiplicative bias on the yaw rate (e.g. an effective track error)

Skid-steer (>1 wheel per side, e.g. Husky A200): give the per-side actuator/joint *lists* instead of
the singular keys; every left wheel gets the same command, every right wheel the same, and odometry
averages each side's wheel velocities. ``slip_factor`` compensates the lateral scrub of a skid-steer
(see below)::

    diff_drive:
      wheel_radius: 0.17775
      wheel_separation: 0.5708      # track width
      slip_factor: 4.0              # ICR slip compensation (1.0 = ideal diff-drive)
      left_actuators:  [front_left_wheel_motor,  rear_left_wheel_motor]
      right_actuators: [front_right_wheel_motor, rear_right_wheel_motor]
      left_joints:  [front_left_wheel_joint,  rear_left_wheel_joint]
      right_joints: [front_right_wheel_joint, rear_right_wheel_joint]

``stamped_cmd_vel`` selects ``geometry_msgs/TwistStamped`` instead of ``geometry_msgs/Twist``
for the velocity command. Which of the two a stack publishes is a property of that stack, not of
the kinematics: Nav2 switches with its own ``enable_stamped_cmd_vel`` (the TurtleBot 4's shipped
configuration sets it), and ROS 2 is moving towards the stamped form. A subscription is one type,
so a mismatch would be not a degradation but silence -- no command arrives and nothing logs it --
which is why the ROS bridge fails the run when a peer of another type sits on one of its topics,
naming the topic, both types and both sides.

``cmd_vel_timeout`` is the watchdog every real base driver has: a command is good for this long
and then the base stops, so a stack that dies mid-run leaves a stationary robot rather than one
driving at its last velocity into a wall. ``ros2_control``'s ``diff_drive_controller`` ships it at
0.5 s and the Create 3's firmware behaves the same. It is off by default here, because an in-process
driver that sets a twist once and steps expects it to hold; a world that runs a real stack sets it
to that stack's value. The stop goes through the same acceleration ramp as any command.

``publish_joint_states`` switches this plugin's own ``joint_states`` (the wheel joints) off, for a
robot whose ``joint_state_publisher`` publishes every joint in one message -- a consumer that needs
a suspension travel in the same message as the wheels must not get two messages on one topic that
each carry half.

``odom_child_frame`` names the link the ``odom ->`` transform points at, and it must be the ROOT
of whatever URDF ``robot_state_publisher`` is running: a robot_state_publisher rooted at
``base_footprint`` (every published TurtleBot 3 description) already gives ``base_link`` a parent,
and a second parent from here leaves the frame with two, which tf2 cannot resolve. Robots whose
description is rooted at ``base_link`` (TurtleBot 4) keep the default.

``slip_factor`` exists because a 4-wheel skid-steer turns by scrubbing its wheels sideways: with
MuJoCo point contacts the base yaws at only ~15% of the ideal differential-drive prediction, which
would leave a planner unable to rotate. The factor inflates the yaw term of the wheel command and is
divided back out of odometry, so commanded yaw is achieved and odometry stays consistent with the
base's real motion. It is a per-robot *calibration* against the model's contact/friction setup --
re-measure it (achieved vs commanded yaw rate) if wheel friction, mass, or the timestep change.

``odom_noise`` makes the odometry wrong the way real wheel odometry is wrong, and leaves the robot's
motion alone. The error is applied to the velocities read off the wheels, before they are integrated,
so the reported pose drifts rather than jitters: a ``linear_scale`` of 1.01 is a wheel radius stated
1 % too small and overstates every metre by a centimetre, and the ``*_stddev`` terms are zero-mean
white noise on each reading, drawn per physics step. A white velocity error integrates to a random
walk, so the pose spread grows with the square root of the distance driven and shrinks with the
timestep; state the stddev together with the world's ``sim.timestep``. Everything downstream that
consumes odometry sees it -- the ``odom`` endpoint, its TF, the ``RobotHandle`` -- and nothing that
reports the truth does: the body's pose, the recording's ``poses`` channel and a ground-truth pose plugin are exact.
Draws come from ``ctx.rng_for`` (``docs/architecture.rst`` §9.1), so a noisy run needs a seed and
reproduces from it; with the block omitted nothing is drawn and the odometry is exact.
"""

from __future__ import annotations

import mujoco
import numpy as np

from roqsim import endpoint
from roqsim.context import RobotHandle, SimContext
from roqsim.frames import entity_body
from roqsim.odometry import CommandWatchdog
from roqsim.plugin import Plugin
from roqsim.types import AngularSpeed, JointState, Odometry, Speed, Twist


class DiffDrivePlugin(Plugin):
    REALISED = (
        ("max_linear_vel", "max_v", "m/s", "a commanded linear speed above it is clipped to it"),
        (
            "max_angular_vel",
            "max_w",
            "rad/s",
            "a commanded angular speed above it is clipped to it",
        ),
    )

    def realised(self) -> list[dict]:
        rows = super().realised()
        noise = self._odom_noise
        rows.append(
            {
                "key": "odom_noise",
                "value": None
                if noise is None
                else dict(
                    zip(
                        ("linear_stddev", "angular_stddev", "linear_scale", "angular_scale"),
                        noise,
                        strict=True,
                    )
                ),
                "unit": None,
                "source": "config" if "odom_noise" in (self.config or {}) else "default",
                "effect": (
                    "odometry is exact: no error is drawn, so wheel odometry never drifts"
                    if noise is None
                    else "odometry error drawn per step"
                ),
            }
        )
        return rows

    #: Drives an entity's actuators, so it cannot function without one: it belongs inside that
    #: entity's ``components:`` block. (A *sensor* may be world-mounted and does not set this.)
    requires_owner = True

    def __init__(self, config=None, *, name=None, entity=None, label=None):
        super().__init__(config, name=name, entity=entity, label=label)
        self.robot = self.entity
        self.r = float(self.config.get("wheel_radius", 0.03575))
        self.L = float(self.config.get("wheel_separation", 0.233))
        self.max_v = float(self.config.get("max_linear_vel", 0.31))
        self.max_w = float(self.config.get("max_angular_vel", 1.90))
        # Skid-steer ICR slip compensation. A 4-wheel skid-steer scrubs laterally when turning, so
        # the base yaws at only a fraction of the ideal differential-drive prediction; `slip_factor`
        # (>1) inflates the yaw term of the wheel command to restore the commanded yaw, and divides
        # it back out of odometry so the two stay consistent. 1.0 = ideal diff-drive (e.g. TB4).
        self.slip = float(self.config.get("slip_factor", 1.0))
        # Wheel linear-acceleration limit: the real Create 3 ramps wheel velocity commands with
        # wheel_accel_limit (defaults to its max settable 900 mm/s^2). Without this the wheels jump
        # to full speed in one step and the robot lurches on the first cmd_vel.
        # https://iroboteducation.github.io/create3_docs/api/safety/
        self.wheel_accel = float(self.config.get("wheel_accel_limit", 0.9))
        # Body the wheel axes are expressed in when deriving their roll signs, as a path within the
        # robot; empty is the root the robot registered (see configure()).
        self.base_body = self.config.get("base_body", "")
        # Link the odometry TF points at: the root of the robot description published alongside,
        # which differs per platform (base_link on a TurtleBot 4, base_footprint on a TurtleBot 3).
        self.odom_child_frame = self.config.get("odom_child_frame", "base_link")
        #: Message type of the velocity command: the stack decides it, not the kinematics.
        self.stamped_cmd_vel = bool(self.config.get("stamped_cmd_vel", False))
        #: ``cmd_vel_timeout``: a command older than this stops the base; 0 holds it forever.
        self.watchdog = CommandWatchdog.from_config(self.config)
        self.odom_rate_hz = float(self.config.get("odom_rate_hz", 50.0))
        self.publish_joint_states = bool(self.config.get("publish_joint_states", True))
        self._ctx: SimContext | None = None
        #: Odometry error: (linear_stddev, angular_stddev, linear_scale, angular_scale), or None.
        noise = self.config.get("odom_noise")
        self._odom_noise = None
        if noise:
            self._odom_noise = (
                float(noise.get("linear_stddev", 0.0)),
                float(noise.get("angular_stddev", 0.0)),
                float(noise.get("linear_scale", 1.0)),
                float(noise.get("angular_scale", 1.0)),
            )
        self._sign_l: list[float] = []
        self._sign_r: list[float] = []
        self._target_v = 0.0
        self._target_w = 0.0
        self._cmd_wl = 0.0  # ramped wheel angular-velocity commands (rad/s)
        self._cmd_wr = 0.0
        self._odom = [0.0, 0.0, 0.0, 0.0, 0.0]  # x, y, yaw, v, w
        # Per-side actuator/joint names: accept singular keys (2-wheel diff-drive) or plural lists
        # (skid-steer, >1 wheel per side). The lists drive the shared kinematics unchanged.
        self._la_names = self._as_list(
            self.config.get("left_actuators"), self.config.get("left_actuator", "left_wheel_motor")
        )
        self._ra_names = self._as_list(
            self.config.get("right_actuators"),
            self.config.get("right_actuator", "right_wheel_motor"),
        )
        self._lj_names = self._as_list(
            self.config.get("left_joints"), self.config.get("left_joint", "left_wheel_joint")
        )
        self._rj_names = self._as_list(
            self.config.get("right_joints"), self.config.get("right_joint", "right_wheel_joint")
        )
        # Wheel joint state, updated in place each post_step (read by the joint_states endpoint).
        self._jnames = self._lj_names + self._rj_names
        self._jpos = np.zeros(len(self._jnames))
        self._jvel = np.zeros(len(self._jnames))
        # resolved in configure()
        self._aid_l: list[int] = []
        self._aid_r: list[int] = []
        self._jid_l: list[int] = []
        self._jid_r: list[int] = []

    @staticmethod
    def _as_list(plural, singular):
        if plural:
            return list(plural)
        return [singular]

    def validate_config(self, config: dict) -> list[str]:
        errors = self.validate_topics(config)
        for key in ("wheel_radius", "wheel_separation", "slip_factor"):
            if key in config and float(config[key]) <= 0:
                errors.append(f"'{key}' must be > 0")
        for side in ("left", "right"):
            acts, joints = config.get(f"{side}_actuators"), config.get(f"{side}_joints")
            if acts is not None and joints is not None and len(acts) != len(joints):
                errors.append(f"'{side}_actuators' and '{side}_joints' must have the same length")
        if "test_cmd" in config and len(config["test_cmd"]) != 2:
            errors.append("'test_cmd' must be [v, w]")
        errors += CommandWatchdog.validate(config)
        if float(config.get("odom_rate_hz", 50.0)) <= 0:
            errors.append("'odom_rate_hz' must be > 0")
        noise = config.get("odom_noise")
        if noise is not None:
            known = ("linear_stddev", "angular_stddev", "linear_scale", "angular_scale")
            if not isinstance(noise, dict):
                errors.append("'odom_noise' must be a mapping of " + ", ".join(known))
            else:
                unknown = sorted(set(noise) - set(known))
                if unknown:
                    errors.append(
                        f"'odom_noise' has unknown keys {unknown}; it takes {list(known)}"
                    )
                for key in ("linear_stddev", "angular_stddev"):
                    if key in noise and float(noise[key]) < 0:
                        errors.append(f"'odom_noise.{key}' must be >= 0")
                for key in ("linear_scale", "angular_scale"):
                    if key in noise and float(noise[key]) <= 0:
                        errors.append(f"'odom_noise.{key}' must be > 0")
        return errors

    def configure(self, ctx: SimContext) -> None:
        self._ctx = ctx
        entity = ctx.entities.get(self.robot)
        prefix = entity.meta.get("prefix", "") if entity else ""
        m = ctx.model

        def act(n):
            return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, prefix + n)

        def jnt(n):
            return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, prefix + n)

        self._aid_l = [act(n) for n in self._la_names]
        self._aid_r = [act(n) for n in self._ra_names]
        self._jid_l = [jnt(n) for n in self._lj_names]
        self._jid_r = [jnt(n) for n in self._rj_names]
        missing = [
            name
            for names, ids in (
                (self._la_names, self._aid_l),
                (self._ra_names, self._aid_r),
                (self._lj_names, self._jid_l),
                (self._rj_names, self._jid_r),
            )
            for name, v in zip(names, ids, strict=True)
            if v < 0
        ]
        if missing:
            raise RuntimeError(f"diff_drive: could not resolve {missing} for robot {self.robot!r}")

        # Per-wheel roll sign, read off the model at the reference pose.
        #
        # A wheel rolling forward without slip has its contact point stationary: with the contact a
        # distance R below the axle, v_contact = v_centre + omega x r = 0 gives omega_y = +V/R. So a
        # wheel carries the base forward when it spins about the base's +y, and sign = +axis_y.
        #
        # Derived rather than assumed, because a source URDF may express the same wheel about either
        # y direction and both are correct: the Neobotix MP-400's are -y. Writing the commanded rate
        # straight to the actuator would silently require +y, and a model that states the other
        # convention then drives backwards -- a fault visible only in the base's motion, which is
        # where it is hardest to attribute to a sign.
        base_b = entity_body(ctx, self.robot, self.base_body, who="diff_drive").index
        self.base_body = m.body(base_b).name.removeprefix(prefix)
        d0 = mujoco.MjData(m)
        mujoco.mj_forward(m, d0)
        rb = d0.xmat[base_b].reshape(3, 3)

        def roll_sign(jid: int) -> float:
            axis_w = d0.xmat[m.jnt_bodyid[jid]].reshape(3, 3) @ m.jnt_axis[jid]
            return 1.0 if float((rb.T @ axis_w)[1]) > 0 else -1.0

        self._sign_l = [roll_sign(j) for j in self._jid_l]
        self._sign_r = [roll_sign(j) for j in self._jid_r]

        # RobotHandle: kept for in-process consumers (teleop, standalone driver).
        ctx.blackboard.set(
            f"robot:{self.robot}",
            RobotHandle(name=self.robot, drive=self.drive, read_odom=self.read_odom),
        )

    # This robot's I/O as backend-neutral endpoints; a bridge carries each by its payload type, under
    # the namespace (own config, else the spawn's) that scopes one robot's topics and frames.
    @endpoint.stream(Twist, ros2=lambda self: {"stamped": self.stamped_cmd_vel})
    def cmd_vel(self, vx: Speed, vy: Speed = 0.0, wz: AngularSpeed = 0.0) -> None:
        """Body-frame velocity command, applied once per step.

        Args:
            vx: forward speed
            vy: sideways speed; a differential drive drops it
            wz: yaw rate
        """
        self.drive(vx, vy, wz)

    def drive(self, vx: float, vy: float, w: float) -> None:
        """Body-frame twist target (vy dropped: differential drive cannot strafe)."""
        self._target_v = float(np.clip(vx, -self.max_v, self.max_v))
        self._target_w = float(np.clip(w, -self.max_w, self.max_w))
        # Physics thread by construction: the cmd_vel stream is applied there, and an in-process
        # driver calls this between steps.
        self.watchdog.stamp(self._ctx)

    @endpoint.out(
        rate="odom_rate_hz",
        ros2=lambda self: {"child_frame_id": self.odom_child_frame, "emit_tf": True},
    )
    def odom(self) -> Odometry:
        """Wheel odometry, integrated from the wheels' own motion."""
        x, y, yaw, v, w = self._odom
        return Odometry.planar(x, y, yaw, v, 0.0, w)

    def read_odom(self) -> tuple[float, float, float, float, float, float]:
        """The latest ``(x, y, yaw, vx, vy, w)``, what the :class:`RobotHandle` reads."""
        x, y, yaw, v, w = self._odom
        return (x, y, yaw, v, 0.0, w)

    @endpoint.out(rate="odom_rate_hz", when="publish_joint_states")
    def joint_states(self) -> JointState:
        """The wheels' positions and velocities."""
        return JointState(self._jnames, self._jpos, self._jvel)

    def on_reset(self, ctx: SimContext) -> None:
        self._target_v = self._target_w = 0.0
        self._cmd_wl = self._cmd_wr = 0.0
        self._odom = [0.0, 0.0, 0.0, 0.0, 0.0]
        self.watchdog.clear()
        # The reset pose, not the previous run's last one, until the first step.
        self._read_joints(ctx.model, ctx.data)

    def _read_joints(self, m, d) -> None:
        """The joint_states payload, written in place so ``joint_states`` is zero-copy."""
        for k, jid in enumerate(self._jid_l + self._jid_r):
            self._jpos[k] = d.qpos[m.jnt_qposadr[jid]]
            self._jvel[k] = d.qvel[m.jnt_dofadr[jid]]

    def pre_step(self, ctx: SimContext) -> None:
        if ctx.manual_control:
            return  # the viewer's sliders own the wheel actuators this run
        if "test_cmd" in self.config:
            v, w = self.config["test_cmd"]
            self.drive(float(v), 0.0, float(w))
        if self.watchdog.expired(ctx):
            # The watchdog: the last command has expired, so the target is a stop. The ramp below
            # still applies, so the base decelerates as it would on any command to zero.
            self._target_v = self._target_w = 0.0
        # differential-drive inverse kinematics -> target wheel angular velocities
        # (slip == 1.0 is the ideal model; > 1.0 compensates skid-steer scrub, see __init__)
        yaw_term = self._target_w * self.slip * self.L / 2.0
        tgt_wl = (self._target_v - yaw_term) / self.r
        tgt_wr = (self._target_v + yaw_term) / self.r
        # Ramp each wheel toward its target, capped at the wheel accel limit (as angular rate).
        dw_max = (self.wheel_accel / self.r) * ctx.dt if self.wheel_accel > 0 else np.inf
        self._cmd_wl += float(np.clip(tgt_wl - self._cmd_wl, -dw_max, dw_max))
        self._cmd_wr += float(np.clip(tgt_wr - self._cmd_wr, -dw_max, dw_max))
        for aid, sign in zip(self._aid_l, self._sign_l, strict=True):
            ctx.data.ctrl[aid] = sign * self._cmd_wl
        for aid, sign in zip(self._aid_r, self._sign_r, strict=True):
            ctx.data.ctrl[aid] = sign * self._cmd_wr

    def post_step(self, ctx: SimContext) -> None:
        # The instant of the step's poses and scan (ctx.step_start: the step's start, its end under
        # rk4); after mj_step, data.qpos/qvel are the step's end (architecture §2). Summing each
        # step's velocity of that instant times dt gives the start pose, as the semi-implicit
        # update of euler/implicit/implicitfast does; under rk4, the end pose to first order.
        m, d = ctx.model, ctx.step_start
        # Per-side wheel angular velocity: average across that side's wheels (>1 for skid-steer).
        # The same roll signs the command used, so odometry reads the wheel the way it was driven.
        wl = float(
            np.mean(
                [
                    s * d.qvel[m.jnt_dofadr[j]]
                    for j, s in zip(self._jid_l, self._sign_l, strict=True)
                ]
            )
        )
        wr = float(
            np.mean(
                [
                    s * d.qvel[m.jnt_dofadr[j]]
                    for j, s in zip(self._jid_r, self._sign_r, strict=True)
                ]
            )
        )
        v = self.r * (wr + wl) / 2.0
        # Invert the same slip model used to command the wheels, so odometry tracks the base's
        # actual yaw rather than the (inflated) ideal-differential prediction.
        w = self.r * (wr - wl) / (self.L * self.slip)
        if self._odom_noise is not None:
            # Wrong the way wheel odometry is wrong: on the readings, before integration, so the pose
            # drifts. One draw per step for both terms, keyed on the time it happens (§9.1) and on
            # this instance's address, so two robots' drives draw independent streams.
            lin_sd, ang_sd, lin_scale, ang_scale = self._odom_noise
            n = ctx.rng_for(self.draw_key("odometry")).standard_normal(2)
            v = v * lin_scale + lin_sd * float(n[0])
            w = w * ang_scale + ang_sd * float(n[1])
        o = self._odom
        o[0] += v * np.cos(o[2]) * ctx.dt
        o[1] += v * np.sin(o[2]) * ctx.dt
        o[2] = (o[2] + w * ctx.dt + np.pi) % (2 * np.pi) - np.pi
        o[3], o[4] = v, w
        self._read_joints(m, d)
