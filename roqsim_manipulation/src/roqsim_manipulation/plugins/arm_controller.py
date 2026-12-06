"""Controller plugin: joint-position hold for a manipulator + joint-state publishing.

The mobile analogue is :mod:`roqsim_mobile.plugins.diff_drive`. This plugin resolves the arm's
(prefixed) position actuators, holds a target joint vector every ``pre_step``, and declares the
arm's I/O as backend-neutral :class:`~roqsim.context.Endpoint`s that any bridge serves: a
``joint_states`` output and a ``follow_joint_trajectory`` action (MoveIt2 execution).

Optionally (``stream_commands: true``) it also declares a high-rate ``<controller>/joint_trajectory``
*topic* input -- the same command interface a ros2_control JointTrajectoryController exposes. This is
the reusable path for streaming controllers (e.g. ``moveit_servo``): each inbound single-point
``JointTrajectory`` just sets the held target, so a fast stream of positions servos the arm. It is
arm-agnostic (any arm using this plugin gets it) and needs no downstream changes -- the sim now
matches what a real driver offers, so one servo/controller config drives sim and hardware alike.

It also registers an :class:`ArmHandle` on the blackboard under ``arm:<name>`` exposing
``joint_names``, ``set_targets(names, positions)`` and ``read_state()`` for in-process consumers;
a scripted ``test_target`` drives the arm standalone.

Config -- a component of the entry that spawns the arm, since ownership is where the entry
sits rather than a config key::

    arm_controller:
      joints: [shoulder_pan_joint, ...]  # optional: the joints this controller owns. Omitted, the
                                 #   plugin claims every joint actuator sharing the entity's prefix,
                                 #   which is right for a standalone arm and wrong for an arm that
                                 #   shares its entity with other actuated parts -- a humanoid's legs,
                                 #   a mobile manipulator's wheels. There the scan claims those too
                                 #   and this plugin then fights their owner, writing position targets
                                 #   into what may be torque actuators. Naming the joints also scopes
                                 #   `joint_states` to this arm, so several controllers can share one
                                 #   topic without each restating the others' joints.
      gripper_actuator: left_gripper  # required WITH `joints:` for a gripper, and the ONLY way to
                                 #   declare one that is a plain joint actuator (the X-Series arms
                                 #   drive their jaws from a `left_finger` slide, which the scan
                                 #   below would otherwise claim as a seventh arm joint). Resolved by
                                 #   ACTUATOR NAME, so it need not be a tendon -- and a tendon one is
                                 #   not inferable anyway once an entity carries two (left/right).
      joint_prefix: ""           # prepended to every joint name this controller REPORTS in
                                 #   `joint_states` and accepts in a trajectory. Empty (the default)
                                 #   reports the model's own names. Set it -- conventionally to the
                                 #   arm's MJCF prefix -- when two arms must appear in ONE robot
                                 #   description: a URDF is a flat namespace, so two `shoulder_pan_joint`
                                 #   cannot coexist there, and MoveIt matches states and trajectory
                                 #   points to the description by name.
      namespace: ur10e           # transport scope (default: inherited from spawn_arm's namespace)
      topics: {joint_states: /joint_states}  # optional: rename an endpoint, here to an absolute
                                 #   name that overrides the namespace (see Plugin.topic_override)
      controller_name: arm_controller   # action at <controller_name>/follow_joint_trajectory
      controller_type: joint_trajectory_controller/JointTrajectoryController
                                 # the type list_controllers reports: this, or a scaled one --
                                 #   ur_controllers/ScaledJointTrajectoryController (the UR driver's)
                                 #   or fanuc_controllers/ScaledJointTrajectoryController (FANUC's) --
                                 #   whose trajectory time runs at the speed scaling (see "Speed
                                 #   scaling" below)
      initial_state: active      # active | inactive -- `inactive` is ros2_control's
                                 #   `spawner --inactive`: registered, but not holding the arm
      joint_state_broadcaster_name: joint_state_broadcaster  # the robot's one broadcaster; a
                                 #   second arm on the entity extends the one the first registered
      goal_tolerance: 0.5        # rad the joints may end from the trajectory's last waypoint before
                                 #   the action reports GOAL_TOLERANCE_VIOLATED instead of success.
                                 #   A scalar applies to every joint; {joint: rad} sets them apart;
                                 #   0 disables the check. Loose on purpose -- it exists to catch an
                                 #   arm that never arrived (blocked, saturated, planned through the
                                 #   furniture), not to grade a servo's steady-state error.
      goal_time_tolerance: 1.0   # s the joints get, after the last waypoint, to reach that; 0 is
                                 #   no limit, ros2_control's convention (the goal waits until the
                                 #   joints are inside its tolerance, or it is cancelled or replaced)
      path_tolerance: 0.25       # optional: rad a joint may trail the trajectory while it runs before
                                 #   the action aborts with PATH_TOLERANCE_VIOLATED, ros2_control's
                                 #   `constraints.<joint>.trajectory`. Scalar or {joint: rad}; 0 or
                                 #   absent is no check.
      allow_partial_joints_goal: true   # false: a goal naming fewer than all of this controller's
                                 #   joints is rejected, as ros2_control's parameter of that name does
      allow_nonzero_velocity_at_trajectory_end: true   # false: a goal whose last point has a
                                 #   velocity is rejected, as ros2_control's parameter of that name does
      state_interfaces: [position, velocity, effort]   # which `joint_states` fields carry values; a
                                 #   robot whose hardware has no effort interface reports none
      joint_state_rate: 50.0     # Hz of `joint_states` (0: every step)
      controller_state_rate: 50.0   # Hz of `<controller_name>/controller_state` (0: every step)
      command_feedforward: none  # none | velocity: add the servo's velocity lag (d * qd / p) to a
                                 #   STREAMED position command, qd estimated from successive commands
                                 #   (a follow_joint_trajectory goal is fed as such a stream). Needs
                                 #   affine position servos. A real drive's own controller does not
                                 #   trail its setpoint; this servo does unless told how fast it moves.
      forward_command_controller: forward_position_controller   # optional: also declare ros2_control's
                                 #   forward_command_controller/ForwardCommandController under this
                                 #   name, claiming the same joints and listed only once
                                 #   `load_controller` names it (a robot that defines it but does not
                                 #   spawn it). Active, it takes `<name>/commands`, a
                                 #   std_msgs/Float64MultiArray of one position per joint.
      dynamic_joint_states: false   # also publish control_msgs/DynamicJointState on
                                 #   `dynamic_joint_states`: every joint's state interfaces, and those
                                 #   a driver interface adds (see "The motion gate" below)
      stream_commands: false     # also expose <controller_name>/joint_trajectory as a high-rate topic
                                 #   input (mirrors ros2_control's JointTrajectoryController): the path
                                 #   moveit_servo streams position targets to. Off by default.
      velocity_commands: false   # also accept JOINT VELOCITIES at <controller_name>/joint_velocity
                                 #   (see "Velocity commands" below). Off by default.
      velocity_timeout_s: 0.5    # watchdog: a velocity command decays to zero if not refreshed within
                                 #   this window, so a dropped stream cannot leave the arm drifting.
      max_velocity: 0.4          # optional: the fastest the held target moves toward a commanded
                                 #   position, in the joint's unit per second (see "Limited joints"
                                 #   below). A scalar applies to every joint; {joint: value} sets
                                 #   them apart, and a joint it does not name is not limited.
      max_acceleration: 1.0      # optional: the same for the rate of that speed, unit per s^2.
      trajectory_feedforward: none   # none | velocity | dynamics: what an in-process trajectory
                                 #   (``ArmHandle.follow_trajectory``) adds to the position target
                                 #   (see "In-process trajectories" below). Needs affine position servos.
      gripper_ctrl: 255.0        # ctrl held on any non-joint (tendon) actuator, e.g. the gripper
      rest: {joint1: 0.0, ...}   # {joint: angle} spawn+hold stance. Seeds BOTH the reset qpos (so the
                                 #   arm spawns in the pose) and the held target (so it stays there).
                                 #   Needed whenever the arm is carried by `spawn_robot`, which sets
                                 #   only the base pose and no joint stance -- see below.
      test_target: [...]         # optional joint vector held every tick (standalone demo)
      gripper_controller_name: gripper_controller   # action at <name>/gripper_cmd (see below)
      gripper_joint: right_driver_joint  # joint whose angle is the reported gripper position
      gripper_open: 0.0          # gripper_joint position with the fingers open
      gripper_close: 0.8         # gripper_joint position with the fingers closed

To pose the arm by hand with the viewer's control sliders instead, run ``roqsim --manual-control``
(a run-level switch; see :attr:`roqsim.context.SimContext.manual_control`).

**Velocity commands** (``velocity_commands: true``). Reactive whole-body controllers -- resolved-rate
or QP redundancy resolution, e.g. Haviland et al.'s holistic mobile manipulation -- emit joint
**velocities**, not positions. This plugin's actuators are
position servos, so a velocity command is integrated into the held target at the physics rate:
``target += qd * dt``, clamped to each joint's range. That is what a real velocity-mode driver does on
top of a position-controlled joint, and it keeps the servo's gravity-compensated hold -- a MuJoCo
``<velocity>`` actuator would sag under gravity whenever the command is zero.

Two consequences worth knowing before using it for a metric:

- **The achieved profile is shaped by the servo, not only by the command.** Integrating and then
  tracking with a stiff PD adds the actuator's own dynamics, so end-effector acceleration is not purely
  the controller's. Where acceleration *is* the measured quantity, verify tracking error and report the
  servo gains as part of the setup.
- **A stream that stops must stop the arm.** ``velocity_timeout_s`` zeroes a stale command; without a
  watchdog an interrupted stream integrates the last velocity forever.

``ArmHandle.set_velocities(names, velocities)`` is the in-process entry point; the transport endpoint is
``<controller_name>/joint_velocity``.

**Limited joints** (``max_velocity`` / ``max_acceleration``). Without them a position command is a
step: the servo is handed the new target at once and the joint gets there as fast as its gains and
force range allow. A hydraulic lift handed a step leaps, and a load standing on it is thrown off.
With a limit, a command sets the joint's *goal*, and every ``pre_step`` moves the held target toward
it no faster than ``max_velocity``, speeding up and slowing down at no more than ``max_acceleration``
and slowing in time to stop exactly on the goal -- a trapezoidal profile, which is what a real
drive's limiter or a proportional valve's flow limit does to a step. Joints without a limit take
each command at once. Nothing is limited by default: an MJCF declares no velocity limit to take one
from, so the values come from the robot's source (a URDF's ``<limit velocity=>``), in its manifest
or the world, and ``null`` lifts a limit a manifest set.

The limiter belongs to the drive, not to any one command path, so every way of commanding the arm
goes through it: a ``follow_joint_trajectory`` waypoint, a streamed ``joint_trajectory`` point,
``ArmHandle.set_targets`` (and with it a Cartesian command source), ``test_target``, and a velocity
command, whose rate is clipped to ``max_velocity`` before it is integrated into the goal. The ``rest``
stance and a reset are not commands: they place the arm and leave nothing in motion.
``controller_state`` reports the held target as its ``reference``.

Consequences worth knowing:

- A single position is a complete "go there" command, which is what a limit is for.
- A goal that keeps moving -- an interpolated trajectory, a stream -- is trailed by
  ``v**2 / (2 * max_acceleration)``, the distance the target needs to be able to stop, and the target
  makes it up once the goal stops. A trajectory faster than the limits arrives late and is graded by
  ``goal_time_tolerance`` like any late arm.
- A cancelled trajectory, which the bridge ends by commanding the measured pose, brakes at
  ``max_acceleration`` and comes back to that pose rather than stopping dead.
- A velocity stream that stops leaves the target to brake onto the integrated goal.

**In-process trajectories** (``ArmHandle.follow_trajectory``). A plugin that plans a motion -- a
time-optimal profile, a strike, a recorded demonstration -- hands the whole trajectory over at once:
times, positions and optionally velocities and accelerations, the fields of a
``trajectory_msgs/JointTrajectory``. Every ``pre_step`` samples it on simulated time
(:class:`roqsim_manipulation.trajectory.JointTrajectory`: quintic between knots that carry
accelerations, cubic with velocities only, linear otherwise, as ros2_control's controller does) and
commands the sample through the drive's limiter like any other command. That is deterministic in a
stepped run, where the bridge's action handler is not: it samples on simulated time too, but from a
ROS thread whose setpoints reach the physics thread through a queue, so which step one lands on
depends on scheduling.

- **Held after the end:** when the last knot is reached, the arm holds it. A new trajectory, a
  ``set_targets``, a velocity command or a command source taking the arm ends the current one.
- **Only while active:** an inactive controller refuses a trajectory, as ros2_control refuses a goal,
  and deactivating the controller ends the one it is executing.

A position servo handed only the trajectory's positions lags it: the servo's damping acts on the
joint's absolute velocity, so at speed the joint trails by ``d * qd / p``, and accelerating the arm
needs an error to produce the force. ``trajectory_feedforward`` folds the missing terms into the
target (:func:`roqsim_manipulation.trajectory.servo_feedforward`):

- ``velocity`` adds ``d * qd / p``;
- ``dynamics`` adds the inverse dynamics as well, less the gravity the model compensates outside
  the servo.

With ``dynamics``, a joint swept at its speed limit tracks to within a hundredth of a degree. Both
need affine position servos on unit-gear joint transmissions, and ``configure`` refuses anything else
rather than adding a wrong term.

**Speed scaling** (``controller_type: ur_controllers/ScaledJointTrajectoryController``). The UR
driver's scaled controller advances a trajectory's time at the robot's speed scaling factor rather
than at one second per second, so at a factor of 0.5 the arm passes through the same path in twice
the time. The factor is read from the blackboard under ``speed_scaling:<entity>``, a
``() -> float`` fraction that ``ur_driver_interface`` publishes from its speed slider; without one
the factor is 1.0, as the driver's scaled controller runs unscaled when the hardware has no scaling
interface. The scaling applies to both trajectory paths: the in-process playback above, and the
bridge's ``follow_joint_trajectory`` handler, which reads it through
``ArmHandle.trajectory_time_scale``. The plain ``JointTrajectoryController`` type always runs at 1.0.
A change of factor during a trajectory takes effect from the step it is seen in; the time already
travelled is kept. ``fanuc_controllers/ScaledJointTrajectoryController`` reads it the same way, from
``fanuc_driver_interface``.

**The motion gate.** A driver interface may close the arm to motion -- a robot controller that has
stopped streaming, a contact stop, a STOP request -- by publishing ``motion_gate:<entity>`` on the
blackboard: a ``() -> str | None`` giving the reason while closed. On the step it closes, the arm
holds where it is, the in-process trajectory ends, and every command is ignored until it opens,
as a real robot controller ignores setpoints while motion is not possible; on opening, the arm
holds where it then is. ``ArmHandle.motion_blocked`` gives the reason, so the bridge aborts a
trajectory goal with it. The same interface may add state interfaces to ``dynamic_joint_states``
under ``state_interfaces:<entity>``: a ``() -> list[(name, {interface: value})]``.

**The ``rest`` stance.** ``spawn_arm`` supplies a per-model ``home`` that this plugin seeds its targets from. ``spawn_robot``
does **not**: a robot spawn sets the base pose only, so an arm carried by a mobile base falls back to
``qpos0`` -- all joints zero. For the Panda that is not a neutral default but an actively bad pose (its
``link5`` and ``hand`` collision geoms overlap by 0.030 m there), so a mobile manipulator must declare
``rest`` in its manifest. It seeds the reset ``qpos`` *and* the held target, by joint name, which is
attach-safe where a model ``<keyframe>`` is not (``spawn_robot`` strips keyframes -- they cannot merge
into a composed world). Mirrors ``agibot_g2_controller``'s ``rest``.

If the arm has a non-joint (tendon) actuator -- a parallel gripper -- it also becomes commandable: the
plugin declares a ``control_msgs/GripperCommand`` action endpoint at
``<gripper_controller_name>/gripper_cmd`` and publishes a ``() -> (position, velocity)`` reader on the
blackboard under ``gripper:<arm>`` (the bridge's GripperCommand handler watches it to report
reached/stalled). The commanded position is the ``gripper_joint``'s position (e.g. 0=open .. 0.8=closed
for a Robotiq 2F-85, 0.057=open .. 0.021=closed for a ViperX 300 finger slide), mapped linearly onto the
actuator's ctrlrange. Which end of the ctrlrange is open is read from the model -- the actuator's gain
and its signed moment on that joint -- so ``gripper_open``/``gripper_close`` are the joint's positions
with the fingers open and closed, the two positions the ctrlrange's ends hold it at, whichever way the
actuator runs. A gripper needs its ``gripper_joint``, driven with a constant moment; configure fails
without one.

**Grip force.** Beside the position the plugin publishes a :class:`GripperEffort` under
``gripper_effort:<arm>``, the key the endpoint's ``effort_key`` hint names. It takes GripperCommand's
``max_effort`` as ros2_control's gripper action controller does: a clamp on the gripper joint's
effort, in that joint's own unit -- newtons for a slide jaw, newton-metres for a knuckle, the unit
``/joint_states`` reports -- which is what that controller's effort adapter applies
(``gripper_controllers/hardware_interface_adapter.hpp``). A goal is never refused for its effort: a
request at or above the model's own limit saturates there, as a drive does, and ``max_effort <= 0``
and every reset restore the model's own force range. The clamp reaches the actuator through the
transmission's constant moment. A gripper actuator without a force limit keeps its range and executes
the position alone, as a position-interface controller does. Its keys are the ``gripper_*`` entries
of the Config block above.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import mujoco
import numpy as np
from numpy.typing import NDArray

from roqsim import endpoint
from roqsim.actuators import joint_effort
from roqsim.context import Endpoint, SimContext
from roqsim.controllers import ACTIVE, INACTIVE, Controller, registry_for
from roqsim.plugin import Plugin
from roqsim.types import JointPositions, JointState

from ..trajectory import FEEDFORWARD, JointTrajectory, affine_servo_gains, servo_feedforward
from ._arm import (
    named_actuators,
    named_joints,
    prefixed_actuators,
    prefixed_joints,
    strip_prefix,
)


def joint_moment(model, actuator_id: int, joint_id: int) -> float:
    """The actuator's length change per unit of ``joint_id``'s position, signed; 0.0 where not constant.

    Read from the model alone, so it holds in every configuration or not at all: an actuator on the
    joint carries its gear, and one on a fixed tendon carries gear times the tendon's coefficient on
    that joint. A spatial tendon, a site transmission, or a joint the transmission does not reach has
    no constant moment, and gets 0.0.
    """
    gear = float(model.actuator_gear[actuator_id][0])
    target = int(model.actuator_trnid[actuator_id][0])
    trn = model.actuator_trntype[actuator_id]
    if trn == mujoco.mjtTrn.mjTRN_JOINT:
        return gear if target == joint_id else 0.0
    if trn != mujoco.mjtTrn.mjTRN_TENDON:
        return 0.0
    first = int(model.tendon_adr[target])
    coef = 0.0
    for wrap in range(first, first + int(model.tendon_num[target])):
        if model.wrap_type[wrap] != mujoco.mjtWrap.mjWRAP_JOINT:
            return 0.0
        if int(model.wrap_objid[wrap]) == joint_id:
            coef = float(model.wrap_prm[wrap])
    return gear * coef


def joint_effort_per_actuator_force(model, actuator_id: int, joint_id: int) -> float:
    """The effort on ``joint_id`` per unit of the actuator's force, or 0.0 where it is not constant.

    The magnitude of :func:`joint_moment`. The unit is the joint's own -- newtons for a slide joint,
    newton-metres for a hinge -- the unit ``/joint_states`` reports its effort in.
    """
    return abs(joint_moment(model, actuator_id, joint_id))


def ctrl_direction_on_joint(model, actuator_id: int, joint_id: int) -> int:
    """+1 if raising the actuator's ctrl moves ``joint_id`` toward larger positions, -1 if smaller.

    0 where the model does not say: no constant moment on the joint, or no gain. A servo settles where
    ``gain * ctrl + bias0 + bias1 * length = 0``, so its length rises with ctrl as ``gain / -bias1``;
    a motor without a position bias pushes its length the way ``gain`` points. The joint then follows
    the length through the transmission's signed moment.
    """
    gain = float(model.actuator_gainprm[actuator_id][0])
    bias = float(model.actuator_biasprm[actuator_id][1])
    along_length = gain / -bias if bias != 0.0 else gain
    slope = along_length * joint_moment(model, actuator_id, joint_id)
    return (slope > 0.0) - (slope < 0.0)


#: Trajectory controller types this plugin can stand for. The UR driver's scaled controller is the
#: plain one with its trajectory time advanced at the speed scaling factor (see "Speed scaling" in
#: the module docstring). The first is the default.
_TRAJECTORY_TYPES = (
    "joint_trajectory_controller/JointTrajectoryController",
    "ur_controllers/ScaledJointTrajectoryController",
    "fanuc_controllers/ScaledJointTrajectoryController",
)
SCALED_TRAJECTORY_TYPE = _TRAJECTORY_TYPES[1]
#: The scaled ones: trajectory time advances at the arm's speed scaling.
SCALED_TRAJECTORY_TYPES = _TRAJECTORY_TYPES[1:]
#: ros2_control's forward position controller, which ``forward_command_controller`` declares.
FORWARD_COMMAND_TYPE = "forward_command_controller/ForwardCommandController"
#: The joint state interfaces ``state_interfaces`` chooses from.
STATE_INTERFACES = ("position", "velocity", "effort")
#: How long a streamed command's velocity estimate survives without a new command, s.
COMMAND_FEEDFORWARD_HOLD_S = 0.02


def motion_gate_key(entity: str) -> str:
    """Blackboard key of an arm's motion gate (see "The motion gate" in the module docstring)."""
    return f"motion_gate:{entity}"


def state_interfaces_key(entity: str) -> str:
    """Blackboard key of the state interfaces a driver adds to ``dynamic_joint_states``."""
    return f"state_interfaces:{entity}"


def speed_scaling_key(entity: str) -> str:
    """The blackboard key under which an entity's speed scaling, a ``() -> float`` fraction, is read."""
    return f"speed_scaling:{entity}"


@dataclass
class JointVelocities:
    """Target velocities for named joints.

    ROS carries it as ``trajectory_msgs/JointTrajectory`` with the velocities in the last point's
    ``positions`` (:mod:`roqsim_manipulation.ros2_types`).

    Attributes:
        names: joint names, in the order of ``velocities``
        velocities: rad/s for a revolute joint, m/s for a prismatic one
    """

    names: list[str]
    velocities: NDArray[np.float64]


@dataclass
class TrajectoryPoint:
    """Joint values at one point of a trajectory controller's loop.

    Attributes:
        positions: rad for a revolute joint, m for a prismatic one
        velocities: rad/s or m/s; empty where the point states none
    """

    positions: list[float]
    velocities: list[float] = field(default_factory=list)


@dataclass
class ControllerState:
    """A trajectory controller's loop: the setpoint it holds against what the joints do.

    Shaped as ``control_msgs/JointTrajectoryControllerState``, so the ROS bridge maps it by field
    name.

    Attributes:
        joint_names: the controlled joints, in actuator order
        reference: the held target
        feedback: the measured positions and velocities
        error: reference - feedback, the sign the message states and ros2_control publishes
    """

    joint_names: list[str]
    reference: TrajectoryPoint
    feedback: TrajectoryPoint
    error: TrajectoryPoint


@dataclass
class GripperEffort:
    """GripperCommand's ``max_effort`` for one gripper: a clamp on its joint's effort.

    Published by :class:`ArmControllerPlugin` beside the gripper's position reader, under the key the
    ``gripper_cmd`` endpoint names in its ``effort_key`` hint. ``limit`` is the most effort the
    gripper joint can carry, in its own unit (N or N*m), and 0.0 where no clamp can be applied.
    ``set_max_effort`` runs on the physics thread; ``read_effort`` returns the joint's effort now, the
    value ``/joint_states`` reports for it.
    """

    limit: float
    set_max_effort: Callable[[float], None]
    read_effort: Callable[[], float]


@dataclass
class ArmHandle:
    """Published by :class:`ArmControllerPlugin`; consumed by in-process drivers (scripts, tests).

    ``set_targets`` accepts (joint names, positions) — unknown names are ignored, so a MoveIt
    trajectory naming a subset of joints works; a joint with a motion limit ramps to its position
    rather than taking it at once. ``read_state`` returns the latest
    ``(names, positions, velocities, efforts)`` for all arm joints — effort included because a real
    driver reports it — at the instant the step's outputs describe (its start, its end under rk4);
    a controller seeding a command from the state about to be stepped passes ``ctx.data``. Both run
    on the physics thread.
    """

    name: str
    joint_names: list[str]  # controllable joints, in actuator order (unprefixed)
    set_targets: Callable[[list[str], list[float]], None]
    read_state: Callable[..., tuple[list[str], list[float], list[float], list[float]]]
    # Joint-velocity command (rad/s), integrated into the held target every tick. Present only when
    # `velocity_commands: true`; None otherwise, so a consumer can detect the capability rather than
    # discovering it by silent no-op.
    set_velocities: Callable[[list[str], list[float]], None] | None = None
    #: Register the one plugin that computes this arm's targets each step (see
    #: :meth:`ArmControllerPlugin.set_command_source`).
    set_command_source: Callable[[Callable[[object], None], str], None] | None = None
    #: Run that source for this step if it has not run yet. Whoever reaches it first triggers it,
    #: so the result does not depend on where either plugin sits in the world file.
    ensure_updated: Callable[[object], None] | None = None
    #: Whether this controller currently holds the arm. An inactive one keeps its last target and
    #: takes no new ones, the way a deactivated ros2_control controller does.
    is_active: Callable[[], bool] | None = None
    set_active: Callable[[bool], None] | None = None
    #: Execute a joint trajectory on simulated time: ``(names, times, positions, velocities=None,
    #: accelerations=None)``, times from now. See "In-process trajectories" in the module docstring.
    follow_trajectory: Callable[..., None] | None = None
    #: Whether a trajectory handed to ``follow_trajectory`` is still being executed.
    trajectory_active: Callable[[], bool] | None = None
    #: Seconds of trajectory time per simulated second: the speed scaling factor for the scaled
    #: controller type, 1.0 for the plain one. An executor outside this plugin advances its own
    #: trajectory clock by it (see "Speed scaling" in the module docstring).
    trajectory_time_scale: Callable[[], float] | None = None
    #: Why the arm may not move now (see "The motion gate"), or ``None`` while it may.
    motion_blocked: Callable[[], str | None] | None = None
    #: Command the gripper to a ``gripper_joint`` position, as a GripperCommand's ``position`` does;
    #: present when the arm has a gripper, ``None`` otherwise.
    set_gripper: Callable[[float], None] | None = None
    #: Clamp the gripper joint's effort, as a GripperCommand's ``max_effort`` does (``<= 0``: the
    #: model's own force range); present when the arm has a gripper.
    set_gripper_max_effort: Callable[[float], None] | None = None


class ArmControllerPlugin(Plugin):
    #: Drives an entity's actuators, so it cannot function without one: it belongs inside that
    #: entity's ``components:`` block. (A *sensor* may be world-mounted and does not set this.)
    requires_owner = True

    def validate_config(self, config: dict) -> list[str]:
        # ``topics:`` renames an endpoint, e.g. ``{joint_states: /joint_states}`` to match
        # external/hardware names; an action's rename is its action name.
        errors = self.validate_topics(config)
        if "joints" in config and not isinstance(config["joints"], list):
            errors.append("arm_controller: `joints` must be a list of joint names")
        if config.get("gripper_actuator") and not config.get("joints"):
            # Without `joints:` the prefix scan already finds tendon actuators, so naming one here
            # would be silently ignored -- and on a two-gripper entity that reads as a working config.
            errors.append(
                "arm_controller: `gripper_actuator` only applies together with `joints`; "
                "without it the prefix scan picks up tendon actuators itself"
            )
        if config.get("controller_type", _TRAJECTORY_TYPES[0]) not in _TRAJECTORY_TYPES:
            errors.append(
                f"arm_controller: `controller_type` is one of {', '.join(_TRAJECTORY_TYPES)} -- the "
                "trajectory controllers whose behaviour this plugin has"
            )
        errors += self._validate_tolerances(config)
        errors += self._validate_limits(config)
        ifaces = config.get("state_interfaces", list(STATE_INTERFACES))
        if (
            not isinstance(ifaces, list)
            or not ifaces
            or any(i not in STATE_INTERFACES for i in ifaces)
        ):
            errors.append(
                f"arm_controller: `state_interfaces` is a non-empty list of {list(STATE_INTERFACES)}, "
                f"got {ifaces!r}"
            )
        elif "position" not in ifaces:
            errors.append("arm_controller: `state_interfaces` must include position")
        for key in ("joint_state_rate", "controller_state_rate"):
            rate = config.get(key, 50.0)
            if isinstance(rate, bool) or not isinstance(rate, int | float) or rate < 0:
                errors.append(f"arm_controller: `{key}` must be a number >= 0 (Hz), got {rate!r}")
        for key in (
            "allow_partial_joints_goal",
            "allow_nonzero_velocity_at_trajectory_end",
            "dynamic_joint_states",
        ):
            if key in config and not isinstance(config[key], bool):
                errors.append(f"arm_controller: `{key}` must be true or false")
        if config.get("command_feedforward", "none") not in ("none", "velocity"):
            errors.append(
                "arm_controller: `command_feedforward` must be none or velocity, got "
                f"{config.get('command_feedforward')!r}"
            )
        fwd = config.get("forward_command_controller")
        if fwd is not None and (not isinstance(fwd, str) or not fwd):
            errors.append("arm_controller: `forward_command_controller` is a controller name")
        ff = config.get("trajectory_feedforward", "none")
        if ff not in FEEDFORWARD:
            errors.append(
                f"arm_controller: `trajectory_feedforward` must be one of {list(FEEDFORWARD)}, got {ff!r}"
            )
        return errors

    @staticmethod
    def _validate_limits(config: dict) -> list[str]:
        """Refuse a motion limit that would not be in force, or would stop the joint dead.

        Zero or a negative limit would hold the joint where it is for ever, and a per-joint limit
        naming a joint this controller does not own would be dropped -- a lift the author believes
        is speed-limited would still leap. As with the tolerances, the owned joints are only
        known here when ``joints:`` lists them.
        """
        errors: list[str] = []
        owned = config.get("joints")
        for key in ("max_velocity", "max_acceleration"):
            value = config.get(key)
            if value is None:
                continue
            items = value.items() if isinstance(value, dict) else [(None, value)]
            for joint, v in items:
                where = f"`{key}`" if joint is None else f"`{key}[{joint}]`"
                if isinstance(v, bool) or not isinstance(v, int | float) or v <= 0.0:
                    errors.append(
                        f"arm_controller: {where} must be a positive number, got {v!r} "
                        "-- leave it out (or null) for no limit"
                    )
            if isinstance(value, dict) and isinstance(owned, list):
                unknown = [j for j in value if j not in owned]
                if unknown:
                    errors.append(
                        f"arm_controller: `{key}` names {unknown}, which `joints` does not list -- "
                        "it would be dropped rather than applied"
                    )
        return errors

    @staticmethod
    def _validate_tolerances(config: dict) -> list[str]:
        """Refuse a goal tolerance that would not do what it says.

        A negative one is meaningless, and a per-joint one naming a joint this controller does not
        own is worse than meaningless: it is silently dropped, so the author reads the config as
        setting a tolerance that was never in force. Only checkable against an explicit ``joints:``
        -- without one the plugin claims joints by prefix scan, which needs the compiled model.
        """
        errors: list[str] = []
        for key in ("goal_tolerance", "goal_time_tolerance", "path_tolerance"):
            value = config.get(key)
            if value is None or isinstance(value, dict):
                continue
            if not isinstance(value, int | float) or value < 0.0:
                errors.append(
                    f"arm_controller: `{key}` must be a non-negative number, got {value!r}"
                )
        for key in ("goal_tolerance", "path_tolerance"):
            tol = config.get(key)
            if not isinstance(tol, dict):
                continue
            for joint, value in tol.items():
                if not isinstance(value, int | float) or value < 0.0:
                    errors.append(
                        f"arm_controller: `{key}[{joint}]` must be a non-negative number, "
                        f"got {value!r}"
                    )
            owned = config.get("joints")
            if isinstance(owned, list):
                unknown = [j for j in tol if j not in owned]
                if unknown:
                    errors.append(
                        f"arm_controller: `{key}` names {unknown}, which `joints` does not "
                        "list -- it would be dropped rather than applied"
                    )
        return errors

    def __init__(self, config=None, *, name=None, entity=None, label=None):
        super().__init__(config, name=name, entity=entity, label=label)
        # Entity name: the spawn this controller is nested under, so one controller serves a
        # standalone arm and an arm carried by a robot without the manifest naming either.
        self.arm = self.entity
        self.gripper_ctrl = float(self.config.get("gripper_ctrl", 255.0))
        self.stream_commands = bool(self.config.get("stream_commands", False))
        self.velocity_commands = bool(self.config.get("velocity_commands", False))
        self.velocity_timeout_s = float(self.config.get("velocity_timeout_s", 0.5))
        self._vel_cmd: dict[str, float] = {}
        # The one plugin that computes this arm's targets, and the step its work last ran
        # for. Pulled from `pre_step`, so declaration order cannot decide whether a command
        # lands this step or the next.
        self._command_source = None
        self._command_source_owner = ""
        self._commanded_step = -1
        self._registered = None
        # Whether this controller holds the arm. Active unless the world says otherwise, so a world
        # that never switches behaves exactly as it always has; `inactive` is what ros2_control's
        # `spawner --inactive` leaves behind.
        self._active = str(self.config.get("initial_state", "active")) != "inactive"
        #: What a reset returns `_active` to: `initial_state`, or inactive once a command source has
        #: claimed the arm at configure.
        self._configured_active = self._active
        self._vel_stamp = -1.0  # sim time of the last velocity command; -1 = never
        # In-process trajectory (see the module docstring): the knots, the joints they name, and the
        # sim time they started at. None when no trajectory is being executed.
        self.trajectory_feedforward = str(self.config.get("trajectory_feedforward", "none"))
        self._traj: JointTrajectory | None = None
        self._traj_names: list[str] = []
        # Trajectory time is `_traj_base + (sim_time - _traj_t0) * _traj_scale`; a change of scale
        # folds the time travelled so far into `_traj_base` and restarts the segment.
        self._traj_t0 = 0.0
        self._traj_base = 0.0
        self._traj_scale = 1.0
        self._scaled = (
            self.config.get("controller_type", _TRAJECTORY_TYPES[0]) in SCALED_TRAJECTORY_TYPES
        )
        self.state_interfaces = list(self.config.get("state_interfaces", list(STATE_INTERFACES)))
        self.joint_state_rate = float(self.config.get("joint_state_rate", 50.0))
        self.controller_state_rate = float(self.config.get("controller_state_rate", 50.0))
        self.command_feedforward = str(self.config.get("command_feedforward", "none"))
        # Streamed commands' velocity estimate: per joint, the last command, when it came, and the
        # speed it implies (see `command_feedforward`).
        self._cmd_last: dict[str, tuple[float, float]] = {}
        self._cmd_vel: dict[str, float] = {}
        self._cmd_stamp = -1.0
        self._forward_name = self.config.get("forward_command_controller")
        #: Declared with `forward_command_controller`, so the forward commands endpoint exists.
        self.has_forward = bool(self._forward_name)
        self._forward_active = False
        self._forward_registered = None
        self.publish_dynamic_joint_states = bool(self.config.get("dynamic_joint_states", False))
        # The motion gate's reason on the last step, None while the arm may move.
        self._blocked: str | None = None
        self._ff_gains: dict[str, tuple[float, float]] = {}
        self._ff_scratch = None
        self._jnt_range: dict[
            str, tuple[float, float]
        ] = {}  # clamp integration to the joint limits
        # Optional explicit ownership (see the module docstring). Absent -> prefix scan, unchanged.
        self.joints = list(self.config.get("joints", []))
        self.gripper_actuator = self.config.get("gripper_actuator")
        self._joint_acts: list[tuple[int, int]] = []  # (actuator_id, joint_id)
        self._aux_acts: list[int] = []
        self._report_jids: list[int] = []
        self._ctrl_names: list[str] = []  # unprefixed, actuator order
        self._report_names: list[str] = []  # unprefixed, all arm joints
        self._target: dict[str, float] = {}
        # Limited joints (see "Limited joints" in the module docstring): what was last commanded, and
        # the speed the held target is moving toward it at. `_target` is what the servo holds.
        self._goal: dict[str, float] = {}
        self._sp_vel: dict[str, float] = {}
        self._vmax: dict[str, float] = {}
        self._amax: dict[str, float] = {}
        self._ctx = None  # set in configure; read_state/read_gripper_state compute from its data
        # Gripper (present iff the arm has a non-joint/tendon actuator). ctrl held on the aux
        # actuator(s); defaults to gripper_ctrl until a GripperCommand goal moves it.
        self._gripper_ctrl_target = self.gripper_ctrl
        self._grip_jid: int | None = None  # joint whose angle is the reported gripper position
        self._grip_qposadr = 0
        self._grip_dofadr = 0
        self._grip_open = float(self.config.get("gripper_open", 0.0))
        self._grip_close = float(self.config.get("gripper_close", 0.8))
        self._grip_ctrl_lo = 0.0
        self._grip_ctrl_hi = 255.0
        # The gripper_joint positions at the ctrlrange's low and high end: gripper_open and
        # gripper_close in the order the actuator runs, set in configure.
        self._grip_q_at_ctrl_lo = self._grip_open
        self._grip_q_at_ctrl_hi = self._grip_close
        self._gripper_key = ""  # set in configure; the reader key the bridge is pointed at
        # Names the endpoints' hints carry, resolved in configure.
        self._controller = ""
        self._gripper_controller = ""
        self._arm_key = ""
        self._effort_key = ""
        #: A non-joint (tendon) actuator makes the hand commandable, with a ``gripper_cmd``.
        self.has_gripper = False
        # Grip force: the model's own force range on the gripper actuator (what a reset restores), the
        # gripper joint's effort per unit of actuator force, and the joint-effort limit that range
        # allows. `_grip_cap_warned` keeps a gripper that cannot take a clamp to one warning.
        self._grip_forcerange: tuple[float, float] | None = None
        self._grip_gain = 0.0
        self._grip_limit = 0.0
        self._grip_cap_warned = False

    def configure(self, ctx: SimContext) -> None:
        self._ctx = (
            ctx  # joint/gripper readbacks compute from ctx.data on demand (bridge reads at rate)
        )
        entity = ctx.entities.get(self.arm)
        prefix = entity.meta.get("prefix", "") if entity else ""
        home = list(entity.meta.get("home", [])) if entity else []
        # Transport scope for this arm's endpoints and controllers: own config wins, else inherited
        # from the spawn (spawn_arm stores its `namespace` on the entity), else unscoped.
        ns = self.endpoint_namespace(ctx)
        m = ctx.model

        if self.joints:
            # Explicit ownership: resolve only the named joints, and only the named aux actuator.
            # Two arms on one entity each need their own gripper actuator, so it cannot be inferred.
            try:
                self._joint_acts, self._aux_acts = named_actuators(
                    m, prefix, self.joints, self.gripper_actuator
                )
            except RuntimeError as exc:
                raise RuntimeError(f"arm_controller[{self.arm}]: {exc}") from exc
        else:
            self._joint_acts, self._aux_acts = prefixed_actuators(m, prefix)
        if not self._joint_acts:
            raise RuntimeError(f"arm_controller: no joint actuators found for arm {self.arm!r}")
        # What this controller CALLS its joints, everywhere it reports or accepts them. The MJCF
        # prefix is stripped so the names are the model's own; `joint_prefix` puts one back, which is
        # what a cell needs when two arms of the same model must appear in ONE robot description --
        # `shoulder_pan_joint` cannot name two joints there, and MoveIt matches joint states and
        # trajectory points to that description BY NAME.
        jp = str(self.config.get("joint_prefix", "") or "")
        self._ctrl_names = [
            jp + strip_prefix(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid), prefix)
            for _, jid in self._joint_acts
        ]
        if self.joints:
            # Report only this arm's joints (plus its gripper joint, which MoveIt needs): with several
            # controllers publishing to one /joint_states topic, a prefix-wide readout would have each
            # of them restating every other subsystem's joints.
            report = list(self.joints)
            if (gjoint := self.config.get("gripper_joint")) and gjoint not in report:
                report.append(gjoint)
            self._report_jids = named_joints(m, prefix, report)
        else:
            self._report_jids = prefixed_joints(m, prefix)
        self._report_names = [
            jp + strip_prefix(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid), prefix)
            for jid in self._report_jids
        ]

        # Joint ranges for velocity integration. A limitless joint (range 0 0 with autolimits off) must
        # not be clamped to zero, so treat an empty range as unbounded.
        for name, (_, jid) in zip(self._ctrl_names, self._joint_acts, strict=True):
            lo, hi = (float(v) for v in m.jnt_range[jid])
            self._jnt_range[name] = (
                (lo, hi) if (hi > lo and bool(m.jnt_limited[jid])) else (-1e9, 1e9)
            )

        # Motion limits, keyed by the names this controller reports (`joint_prefix` included); the
        # config names joints as `joints:` does.
        for key, limits in (("max_velocity", self._vmax), ("max_acceleration", self._amax)):
            value = self.config.get(key)
            if value is None:
                continue
            per_joint = (
                value
                if isinstance(value, dict)
                else dict.fromkeys((n[len(jp) :] for n in self._ctrl_names), value)
            )
            for joint, v in per_joint.items():
                if jp + joint not in self._ctrl_names:
                    raise RuntimeError(
                        f"arm_controller[{self.arm}]: `{key}` names joint {joint!r}, which is not "
                        f"one of this arm's controllable joints "
                        f"{[n[len(jp) :] for n in self._ctrl_names]} (named as `joints:` names "
                        f"them, without `joint_prefix`)"
                    )
                limits[jp + joint] = float(v)

        # Seed targets from the home pose (mapped by joint name), falling back to current qpos.
        home_map = dict(zip(self._report_names, home, strict=False))  # home may be partial/empty
        for name, (_, jid) in zip(self._ctrl_names, self._joint_acts, strict=True):
            self._target[name] = float(home_map.get(name, ctx.data.qpos[m.jnt_qposadr[jid]]))
        self._hold_where_targeted()
        self._apply_rest(ctx)
        if "test_target" in self.config:
            for name, val in zip(self._ctrl_names, self.config["test_target"], strict=False):
                self._command(name, float(val))

        # Blackboard keys. One entity can carry several controllers (a humanoid's two arms), and they
        # would then all publish under `arm:<entity>` / `gripper:<entity>`, each silently overwriting
        # the last -- which is worse than it looks for the gripper: the bridge's GripperCommand handler
        # watches that reader to decide reached/stalled, so both arms' gripper actions would end up
        # reporting the SAME gripper's motion. In explicit-ownership mode the controller name
        # disambiguates; the single-arm default key is untouched.
        controller = self.config.get("controller_name", "arm_controller")
        gripper_controller = self.config.get("gripper_controller_name", "gripper_controller")
        arm_key = f"arm:{self.arm}:{controller}" if self.joints else f"arm:{self.arm}"
        self._controller, self._gripper_controller, self._arm_key = (
            controller,
            gripper_controller,
            arm_key,
        )
        self._gripper_key = (
            f"gripper:{self.arm}:{gripper_controller}" if self.joints else f"gripper:{self.arm}"
        )
        for key in (arm_key, self._gripper_key if self._aux_acts else None):
            if key and ctx.blackboard.get(key) is not None:
                raise RuntimeError(
                    f"arm_controller[{self.arm}]: blackboard key {key!r} is already registered. Two "
                    f"controllers on one entity need distinct `controller_name` / "
                    f"`gripper_controller_name`, else they overwrite each other's handles."
                )

        # This arm's controllers, as ros2_control would list them. The trajectory controller
        # claims the joints it drives; the broadcaster claims nothing and reads them, which is how
        # both are active at once on every real robot.
        registry = registry_for(ctx)
        self._registered = registry.register(
            Controller(
                name=controller,
                type=self.config.get("controller_type", _TRAJECTORY_TYPES[0]),
                claims=tuple(f"{j}/position" for j in self._ctrl_names),
                state=ACTIVE if self._active else INACTIVE,
                namespace=ns,
                owner=self.arm,
                apply=self.set_active,
            )
        )
        if self._forward_name:
            # Declared, claiming the same joints, and unlisted until `load_controller`: a robot whose
            # parameter file defines it but whose launch does not spawn it.
            self._forward_registered = registry.register(
                Controller(
                    name=str(self._forward_name),
                    type=FORWARD_COMMAND_TYPE,
                    claims=tuple(f"{j}/position" for j in self._ctrl_names),
                    state=INACTIVE,
                    namespace=ns,
                    owner=self.arm,
                    apply=self._set_forward_active,
                    listed=False,
                )
            )
        # A robot has ONE joint_state_broadcaster reading every joint, however many arms it has, so
        # a second arm on the same entity extends the broadcaster the first one registered.
        broadcaster = self.config.get("joint_state_broadcaster_name", "joint_state_broadcaster")
        broadcaster_type = "joint_state_broadcaster/JointStateBroadcaster"
        reads = tuple(f"{j}/position" for j in self._ctrl_names)
        shared = next(
            (
                c
                for c in registry.all(ns)
                if c.owner == self.arm and c.name == broadcaster and c.type == broadcaster_type
            ),
            None,
        )
        if shared is not None:
            shared.reads += tuple(r for r in reads if r not in shared.reads)
        else:
            registry.register(
                Controller(
                    name=broadcaster,
                    type=broadcaster_type,
                    reads=reads,
                    state=ACTIVE,
                    namespace=ns,
                    owner=self.arm,
                )
            )

        # ArmHandle: for in-process consumers (scripted drivers, tests) that bypass any transport.
        ctx.blackboard.set(
            arm_key,
            ArmHandle(
                name=self.arm,
                joint_names=list(self._ctrl_names),
                set_targets=self.set_targets,
                read_state=self.read_state,
                set_velocities=self.set_velocities if self.velocity_commands else None,
                set_command_source=self.set_command_source,
                is_active=self.is_active,
                set_active=self.set_active,
                ensure_updated=self.ensure_updated,
                follow_trajectory=self.follow_trajectory,
                trajectory_active=lambda: self._traj is not None,
                trajectory_time_scale=self.trajectory_time_scale,
                motion_blocked=lambda: self._blocked,
                set_gripper=self.set_gripper if self._aux_acts else None,
                set_gripper_max_effort=self.set_gripper_max_effort if self._aux_acts else None,
            ),
        )
        if self.trajectory_feedforward != "none" or self.command_feedforward != "none":
            for name, (aid, _) in zip(self._ctrl_names, self._joint_acts, strict=True):
                gains = affine_servo_gains(m, aid)
                if gains is None:
                    raise RuntimeError(
                        f"arm_controller[{self.name}]: a feed-forward "
                        f"({self.trajectory_feedforward!r} / {self.command_feedforward!r}) needs an "
                        "affine position servo on a unit-gear "
                        f"joint transmission; actuator {m.actuator(aid).name!r} of joint {name!r} is not one"
                    )
                self._ff_gains[name] = gains
            self._ff_scratch = mujoco.MjData(m)

        # Gripper: a non-joint (tendon) actuator makes this arm's hand commandable. Map the tendon's
        # ctrlrange to a commanded gripper position and expose a GripperCommand action + a state reader.
        if self._aux_acts:
            grip = self._aux_acts[0]
            lo, hi = m.actuator_ctrlrange[grip]
            self._grip_ctrl_lo, self._grip_ctrl_hi = float(lo), float(hi)
            gjoint = self.config.get("gripper_joint")
            if not gjoint:
                raise RuntimeError(
                    f"arm_controller[{self.arm}]: the arm has a gripper actuator but no "
                    "`gripper_joint`; name the joint whose position a GripperCommand sets and reports"
                )
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{gjoint}")
            if jid < 0:
                raise RuntimeError(
                    f"arm_controller: gripper_joint {gjoint!r} not found for arm {self.arm!r}"
                )
            self._grip_jid = jid
            self._grip_qposadr = int(m.jnt_qposadr[jid])
            self._grip_dofadr = int(m.jnt_dofadr[jid])
            # Which end of the ctrlrange opens depends on the actuator, not on a convention: a
            # Robotiq tendon closes as its ctrl rises, an Interbotix finger slide opens.
            direction = ctrl_direction_on_joint(m, grip, jid)
            if direction == 0:
                raise RuntimeError(
                    f"arm_controller[{self.arm}]: the gripper actuator has no constant moment on "
                    f"gripper_joint {gjoint!r}, so the direction a command moves it is unknown; "
                    "drive the gripper through that joint or a fixed tendon over it"
                )
            ends = sorted((self._grip_open, self._grip_close))
            if direction < 0:
                ends.reverse()
            self._grip_q_at_ctrl_lo, self._grip_q_at_ctrl_hi = ends
            ctx.blackboard.set(self._gripper_key, self.read_gripper_state)
            self._grip_forcerange = tuple(float(v) for v in m.actuator_forcerange[grip])
            if m.actuator_forcelimited[grip]:
                self._grip_gain = joint_effort_per_actuator_force(m, grip, jid)
            self._grip_limit = min(abs(v) for v in self._grip_forcerange) * self._grip_gain
            self._effort_key = self._gripper_key.replace("gripper:", "gripper_effort:", 1)
            ctx.blackboard.set(
                self._effort_key,
                GripperEffort(
                    limit=self._grip_limit,
                    set_max_effort=self.set_gripper_max_effort,
                    read_effort=self.read_gripper_effort,
                ),
            )
            self.has_gripper = True

        if self.publish_dynamic_joint_states:
            # Hand-built: a DynamicJointState is a list of nested messages, which no by-name mapping
            # fills; the converter is roqsim_manipulation.ros2_types' (a bridge extension).
            ctx.interface.add(
                Endpoint(
                    name="dynamic_joint_states",
                    direction="out",
                    owner=self.arm,
                    namespace=ns,
                    read=self.dynamic_joint_states,
                    rate_hz=self.joint_state_rate,
                    backend={
                        "ros2": {
                            "type": "control_msgs.msg.DynamicJointState",
                            "topic": "dynamic_joint_states",
                        }
                    },
                )
            )

    def dynamic_joint_states(self) -> list[tuple[str, dict[str, float]]]:
        """Every joint's state interfaces, then those the driver interface adds, as
        ``[(name, {interface: value})]`` -- what ros2_control's joint_state_broadcaster publishes."""
        names, pos, vel, eff = self.read_state()
        rows = []
        for i, n in enumerate(names):
            values = {"position": float(pos[i])}
            if "velocity" in self.state_interfaces:
                values["velocity"] = float(vel[i])
            if "effort" in self.state_interfaces:
                values["effort"] = float(eff[i])
            rows.append((n, values))
        extra = self._ctx.blackboard.get(state_interfaces_key(self.arm)) if self._ctx else None
        return rows + (list(extra()) if extra is not None else [])

    # -- endpoints ----------------------------------------------------------------------------
    # Each takes a waypoint's names and positions, the fields of a JointPositions. Joints this
    # controller does not own are ignored, so a message may name a subset. The inputs are commands,
    # not streams: every message is applied, in order, because each merges into the held target and
    # a later one in the same step must not replace an earlier one that named other joints.

    @endpoint.out(rate="joint_state_rate")
    def joint_states(self) -> JointState:
        """Positions, velocities and efforts of the joints this controller reports (the fields
        ``state_interfaces`` names; the others are empty)."""
        names, pos, vel, eff = self.read_state()
        empty = np.array([], dtype=np.float64)
        return JointState(
            names,
            np.array(pos),
            np.array(vel) if "velocity" in self.state_interfaces else empty,
            np.array(eff) if "effort" in self.state_interfaces else empty,
        )

    # Trajectory execution as an action: a bridge with a handler for the type (see
    # roqsim_ros_bridge.actions) runs the goal and feeds each waypoint through this command.
    @endpoint.command(
        JointPositions,
        ros2=lambda self: {
            "action": "control_msgs.action.FollowJointTrajectory",
            "name": f"{self._controller}/follow_joint_trajectory",
            # Which ArmHandle the handler reads back, so its feedback reports measured `actual`
            # against commanded `desired` -- as a real JTC does. Its default (arm:<owner>) cannot
            # tell two arms on one entity apart.
            "arm_state_key": self._arm_key,
            # What "reached the goal" means for THIS arm. The handler grades the result on the
            # joints rather than on the trajectory's clock; a goal may tighten these per joint, and
            # a heavier or softer arm loosens them here.
            "goal_tolerance": self.config.get("goal_tolerance", 0.5),
            "goal_time_tolerance": float(self.config.get("goal_time_tolerance", 1.0)),
            # ros2_control's other constraints, when the robot states them (see the config keys).
            "path_tolerance": self.config.get("path_tolerance", 0.0),
            "allow_partial_joints_goal": bool(self.config.get("allow_partial_joints_goal", True)),
            "allow_nonzero_velocity_at_trajectory_end": bool(
                self.config.get("allow_nonzero_velocity_at_trajectory_end", True)
            ),
            "joint_names": list(self._ctrl_names),
        },
    )
    def follow_joint_trajectory(self, names: list[str], positions: NDArray[np.float64]) -> None:
        """One waypoint of a trajectory goal, held from now.

        Args:
            names: the joints the waypoint names
            positions: one per name
        """
        self.set_targets(names, positions)

    # Controller state, the third interface a ros2_control JointTrajectoryController exposes
    # alongside the action and the command topic (rqt_joint_trajectory_controller and most
    # diagnostics read it).
    @endpoint.out(
        rate="controller_state_rate",
        ros2=lambda self: {
            "type": "control_msgs.msg.JointTrajectoryControllerState",
            "topic": f"{self._controller}/controller_state",
        },
    )
    def controller_state(self) -> ControllerState:
        """The held target against the measured joints, for the joints this controller commands.

        Only those, not everything ``joint_states`` reports: the state describes the control loop,
        and a joint with no actuator (a mimicked finger) has no setpoint to state.
        """
        # The measured joints at the instant of the step's other outputs (ctx.step_start): the
        # state the held target was written against in that step's pre_step, or under rk4 the
        # state that target drove the joints to.
        m, s = self._ctx.model, self._ctx.step_start
        desired = [self._target[n] for n in self._ctrl_names]
        actual = [float(s.qpos[m.jnt_qposadr[jid]]) for _, jid in self._joint_acts]
        vel = [float(s.qvel[m.jnt_dofadr[jid]]) for _, jid in self._joint_acts]
        return ControllerState(
            list(self._ctrl_names),
            TrajectoryPoint(desired),
            TrajectoryPoint(actual, vel),
            TrajectoryPoint([d - a for d, a in zip(desired, actual, strict=True)]),
        )

    # Streaming joint-position command as a *topic* input, mirroring ros2_control's
    # JointTrajectoryController ``<controller>/joint_trajectory`` topic (the real UR driver exposes
    # both that topic and the action). This is the high-rate path moveit_servo drives: each
    # single-point trajectory sets the held target, so a stream of positions servos the arm.
    @endpoint.command(
        JointPositions,
        when="stream_commands",
        ros2=lambda self: {"topic": f"{self._controller}/joint_trajectory"},
    )
    def joint_command(self, names: list[str], positions: NDArray[np.float64]) -> None:
        """A joint-position target, held from now.

        Args:
            names: the joints it names
            positions: one per name
        """
        self.set_targets(names, positions)

    # Joint-VELOCITY command input, for reactive controllers that resolve to joint rates rather
    # than poses (see "Velocity commands" in the module docstring). Integrated in pre_step.
    @endpoint.command(
        JointVelocities,
        when="velocity_commands",
        ros2=lambda self: {"topic": f"{self._controller}/joint_velocity"},
    )
    def joint_velocity(self, names: list[str], velocities: NDArray[np.float64]) -> None:
        """Joint velocities, integrated into the held target each step.

        Args:
            names: the joints it names
            velocities: one per name, rad/s or m/s
        """
        self.set_velocities(names, velocities)

    # ros2_control's forward_command_controller: one position per joint, in joint order, applied
    # while that controller is active and refused (logged, as upstream logs it) otherwise.
    @endpoint.stream(
        when="has_forward",
        ros2=lambda self: {
            "type": "std_msgs.msg.Float64MultiArray",
            "topic": f"{self._forward_name}/commands",
        },
    )
    def forward_commands(self, data: list[float]) -> None:
        """Joint positions for the forward position controller.

        Args:
            data: one position per joint, in the controller's joint order
        """
        if not self._forward_active:
            return
        if len(data) != len(self._ctrl_names):
            self._ctx.logger.warning(
                "%s: command size (%d) does not match number of interfaces (%d)",
                self._forward_name,
                len(data),
                len(self._ctrl_names),
            )
            return
        self.set_targets(self._ctrl_names, data)

    def _set_forward_active(self, active: bool) -> None:
        self._forward_active = bool(active)

    @endpoint.command(
        when="has_gripper",
        ros2=lambda self: {
            "action": "control_msgs.action.GripperCommand",
            "name": f"{self._gripper_controller}/gripper_cmd",
            # Tell the bridge's handler which reader to watch; its default is gripper:<owner>,
            # which cannot distinguish two grippers on one entity.
            "state_key": self._gripper_key,
            # Where the handler finds the gripper's effort clamp (GripperCommand's max_effort), a
            # second command beside the position.
            "effort_key": self._effort_key,
        },
    )
    def gripper_cmd(self, position: float) -> None:
        """The gripper's commanded position.

        Args:
            position: the gripper joint's target (rad, or m for a slide), between gripper_open and
                gripper_close
        """
        self.set_gripper(position)

    def _apply_rest(self, ctx: SimContext) -> None:
        """Overlay the `rest` stance onto data.qpos and the held target, by joint name.

        Runs under configure/on_reset, both on the physics thread, so writing ``data`` obeys the
        single-writer rule. Joints the stance does not name keep whatever they already had.
        """
        rest = self.config.get("rest") or {}
        if not rest:
            return
        m = ctx.model
        by_name = dict(zip(self._ctrl_names, self._joint_acts, strict=True))
        for jn, ang in rest.items():
            if jn not in by_name:
                raise RuntimeError(
                    f"arm_controller[{self.arm}]: rest stance names joint {jn!r}, which is not one of "
                    f"this arm's controllable joints {sorted(by_name)}"
                )
            _, jid = by_name[jn]
            ctx.data.qpos[m.jnt_qposadr[jid]] = float(ang)
            self._target[jn] = float(ang)
            self._goal[jn] = float(ang)
            self._sp_vel[jn] = 0.0
        # The stance is state the hooks after this one read in the same reset -- a Cartesian
        # controller anchors on the tool's pose -- so the kinematics are brought up to date here,
        # not left to the engine's closing forward pass, which runs after every plugin's on_reset.
        mujoco.mj_forward(m, ctx.data)

    def _hold_where_targeted(self) -> None:
        """Make every joint's goal its held target, at rest: nothing is on its way anywhere."""
        for name, value in self._target.items():
            self._goal[name] = value
            self._sp_vel[name] = 0.0

    def _is_limited(self, name: str) -> bool:
        return name in self._vmax or name in self._amax

    def _command(self, name: str, position: float) -> None:
        """Command one joint: a limited joint's goal, which ``pre_step`` moves the held target
        toward; any other joint's held target itself."""
        if not self._is_limited(name):
            self._goal[name] = self._target[name] = position
            return
        # Inside the joint's range, so the ramp ends where the joint can: a goal beyond a limit would
        # leave the target pressing on it, still "moving", and braking from that speed later.
        lo, hi = self._jnt_range[name]
        self._goal[name] = min(max(position, lo), hi)

    def _advance_limited(self, dt: float) -> None:
        """Move each limited joint's held target one step toward its goal (a trapezoidal profile).

        The speed wanted is the most from which the target can still stop at the goal, braking by
        ``a * dt`` a step (``v**2 / (2 a) + v * dt / 2 = |remaining|``), capped at ``max_velocity``;
        the speed then changes toward it by at most ``a * dt``. A joint with no acceleration limit
        instead takes whatever covers the remaining distance in this step. A target that would reach
        or pass the goal this step at a speed it can shed in one is put exactly on it and stopped,
        which is the one step whose change of speed may exceed ``a * dt`` -- by less than half.
        """
        inf = float("inf")
        for name in self._vmax.keys() | self._amax.keys():
            x, goal, v = self._target[name], self._goal[name], self._sp_vel[name]
            vmax, amax = self._vmax.get(name, inf), self._amax.get(name, inf)
            rem = goal - x
            if rem == 0.0 and v == 0.0:
                continue
            step = amax * dt
            if amax < inf:
                half = step / 2.0
                speed = min(vmax, (half * half + 2.0 * amax * abs(rem)) ** 0.5 - half)
            else:
                speed = min(vmax, abs(rem) / dt)
            wanted = speed if rem > 0.0 else -speed
            v = min(max(wanted, v - step), v + step)
            x_next = x + v * dt
            if (goal - x_next) * rem <= 0.0 and abs(v) <= step:
                x_next, v = goal, 0.0  # arrived
            self._target[name] = x_next
            self._sp_vel[name] = v

    def follow_trajectory(
        self, names, times, positions, velocities=None, accelerations=None
    ) -> None:
        """Execute a joint trajectory from now (see "In-process trajectories" in the module docstring).

        ``times`` are seconds from now, ``positions`` one row per time and one column per name; the
        joints it does not name hold where they are. Raises ``ValueError`` for malformed knots or an
        unknown joint, ``RuntimeError`` while the controller is inactive.
        """
        if not self._active:
            raise RuntimeError(f"arm_controller[{self.name}]: inactive, so it takes no trajectory")
        names = list(names)
        unknown = [n for n in names if n not in self._target]
        if unknown:
            raise ValueError(
                f"arm_controller[{self.name}]: the trajectory names unknown joints {unknown}"
            )
        self._traj = JointTrajectory.build(times, positions, velocities, accelerations)
        if self._traj.positions.shape[1] != len(names):
            self._traj = None
            raise ValueError("arm_controller: one position column per named joint")
        self._traj_names = names
        self._traj_t0 = float(self._ctx.sim_time) if self._ctx is not None else 0.0
        self._traj_base = 0.0
        self._traj_scale = self.trajectory_time_scale()
        self._vel_cmd.clear()

    def trajectory_time_scale(self) -> float:
        """Seconds of trajectory time per simulated second (see "Speed scaling" in the module docstring)."""
        if not self._scaled or self._ctx is None:
            return 1.0
        factor = self._ctx.blackboard.get(speed_scaling_key(self.arm))
        return 1.0 if factor is None else float(factor())

    def _trajectory_time(self, now: float) -> float:
        """The trajectory time reached at sim time *now*, advanced at the current speed scaling."""
        scale = self.trajectory_time_scale()
        if scale != self._traj_scale:
            self._traj_base += (now - self._traj_t0) * self._traj_scale
            self._traj_t0, self._traj_scale = now, scale
        return self._traj_base + (now - self._traj_t0) * scale

    def _advance_trajectory(self, ctx) -> None:
        """Command this step's sample of the trajectory, with the feed-forward the config asks for."""
        t = self._trajectory_time(float(ctx.sim_time))
        q, qd, qdd = self._traj.sample(t)
        ff = self.trajectory_feedforward
        if ff != "none":
            m, d = ctx.model, ctx.data
            jids = {n: jid for n, (_, jid) in zip(self._ctrl_names, self._joint_acts, strict=True)}
            qadr = np.array([m.jnt_qposadr[jids[n]] for n in self._traj_names])
            vadr = np.array([m.jnt_dofadr[jids[n]] for n in self._traj_names])
            tau = servo_feedforward(m, self._ff_scratch, d.qpos, qadr, vadr, q, qd, qdd, ff)
            p = np.array([self._ff_gains[n][0] for n in self._traj_names])
            dd = np.array([self._ff_gains[n][1] for n in self._traj_names])
            q = q + (dd * qd + tau) / p
        for n, v in zip(self._traj_names, q, strict=True):
            self._command(n, float(v))
        if t >= self._traj.duration:
            self._traj = None

    def set_targets(self, names, positions) -> None:
        if self._blocked is not None:
            return  # the robot controller ignores setpoints while motion is not possible
        self._traj = None  # a position command supersedes a trajectory being executed
        now = float(self._ctx.data.time) if self._ctx is not None else 0.0
        for n, p in zip(names, positions, strict=False):  # tolerate external/partial input
            if n in self._target:
                self._command(n, float(p))
                if self.command_feedforward != "none":
                    self._estimate_command_velocity(n, float(p), now)
        # A position command supersedes any in-flight velocity command; otherwise the integrator would
        # keep walking away from the pose the caller just asked for.
        self._vel_cmd.clear()

    def _estimate_command_velocity(self, name: str, position: float, now: float) -> None:
        """The streamed setpoint's speed, from this command and the last one at an earlier time."""
        last = self._cmd_last.get(name)
        if last is not None and now > last[1]:
            self._cmd_vel[name] = (position - last[0]) / (now - last[1])
        if last is None or now > last[1]:
            self._cmd_last[name] = (position, now)
        self._cmd_stamp = now

    def _command_offset(self, name: str, now: float) -> float:
        """The servo's lag at the streamed setpoint's speed, ``d * qd / p``; 0 once the stream stops."""
        if self._cmd_stamp < 0.0 or now - self._cmd_stamp > COMMAND_FEEDFORWARD_HOLD_S:
            return 0.0
        p, d = self._ff_gains[name]
        return d * self._cmd_vel.get(name, 0.0) / p

    def set_velocities(self, names, velocities) -> None:
        """Command joint velocities (rad/s), integrated into the held target each tick.

        Only meaningful with ``velocity_commands: true``; unknown joint names are ignored, so a
        controller naming a subset (or a superset, e.g. a whole-body QP that also solves base DOFs)
        works without the caller filtering first.
        """
        if not self.velocity_commands:
            return
        self._traj = None  # a velocity command supersedes a trajectory being executed
        for n, v in zip(names, velocities, strict=False):
            if n in self._target:
                self._vel_cmd[n] = float(v)
        self._vel_stamp = float(self._ctx.data.time) if self._ctx is not None else 0.0

    def _integrate_velocity(self, d) -> None:
        """target += qd*dt, clamped to the joint range; stale commands decay to a hold.

        A limited joint integrates into its goal instead, at a rate clipped to ``max_velocity``, and
        the held target follows the goal on the ramp.
        """
        if not self._vel_cmd:
            return
        if self._vel_stamp >= 0.0 and (d.time - self._vel_stamp) > self.velocity_timeout_s:
            # Watchdog: hold position rather than integrate a command nobody refreshed.
            self._vel_cmd.clear()
            return
        dt = float(self._ctx.model.opt.timestep) if self._ctx is not None else 0.0
        for name, qd in self._vel_cmd.items():
            lo, hi = self._jnt_range[name]
            if not self._is_limited(name):
                self._target[name] = min(max(self._target[name] + qd * dt, lo), hi)
                continue
            vmax = self._vmax.get(name, float("inf"))
            qd = min(max(qd, -vmax), vmax)
            self._command(name, min(max(self._goal[name] + qd * dt, lo), hi))

    def read_state(self, state=None):
        """``(names, positions, velocities, efforts)`` of every reported joint.

        Positions and velocities come from *state*: ``ctx.step_start`` by default, the instant of
        every output of the step just taken -- its start, its end under rk4 (architecture §2, "One
        instant per step"); a controller seeding a command from the state about to be stepped
        passes ``ctx.data``. The effort is the actuator force ``mj_step`` computed with the poses:
        the same instant.
        """
        # Computed on demand: the bridge calls this only at the joint_states rate, not every physics
        # step, so there is no per-step cost. Runs on the physics thread inside the bridge's post_step.
        #
        # Effort is included because a real driver reports it: ros2_control fills the effort interface
        # and the G1's own /lowstate carries per-motor tau_est. ``qfrc_actuator`` is the actuator force
        # already projected onto the joint's DOF, so it is the per-joint effort even for a gripper
        # finger driven through a tendon.
        #
        # A real drive that holds its own weight delivers that torque and its sensor reads it.
        # ``joint_effort`` is ``qfrc_actuator``, which carries the gravity term of a joint whose drive
        # supplies it (``actuatorgravcomp``), plus ``qfrc_gravcomp`` on a joint where MuJoCo applies
        # the term passively -- a finger held through a tendon. Either way the reading is what the
        # joint carries, and it matches an uncompensated arm's reading in the same pose.
        m, d = self._ctx.model, self._ctx.data
        s = self._ctx.step_start if state is None else state
        pos = [float(s.qpos[m.jnt_qposadr[jid]]) for jid in self._report_jids]
        vel = [float(s.qvel[m.jnt_dofadr[jid]]) for jid in self._report_jids]
        eff = [joint_effort(m, d, int(m.jnt_dofadr[jid])) for jid in self._report_jids]
        return (self._report_names, pos, vel, eff)

    def set_gripper(self, position) -> None:
        """Map a commanded gripper position (gripper_joint position) onto the gripper actuator ctrl."""
        span = self._grip_q_at_ctrl_hi - self._grip_q_at_ctrl_lo
        frac = 0.0 if span == 0 else (float(position) - self._grip_q_at_ctrl_lo) / span
        frac = max(0.0, min(1.0, frac))
        self._gripper_ctrl_target = self._grip_ctrl_lo + frac * (
            self._grip_ctrl_hi - self._grip_ctrl_lo
        )

    def set_gripper_max_effort(self, effort: float) -> None:
        """Clamp the gripper joint's effort at GripperCommand's ``max_effort``. Physics thread.

        The unit is the joint's own. ``effort <= 0``, and ``effort`` at or above the model's limit,
        leave the model's own force range: a drive saturates at what it can give. A gripper that cannot
        take a clamp (``limit == 0``) keeps its range and executes the position alone, as a
        position-interface controller does, and says so once.
        """
        grip = self._aux_acts[0]
        if self._grip_limit <= 0.0 and effort > 0.0 and not self._grip_cap_warned:
            self._grip_cap_warned = True
            self._ctx.logger.warning(
                "arm_controller[%s]: the gripper actuator has no force limit, so max_effort cannot "
                "be applied; the position runs with the model's own force range",
                self.arm,
            )
        if effort <= 0.0 or effort >= self._grip_limit:
            self._ctx.model.actuator_forcerange[grip] = self._grip_forcerange
            return
        limit = effort / self._grip_gain
        self._ctx.model.actuator_forcerange[grip] = (-limit, limit)

    def read_gripper_effort(self) -> float:
        """The gripper joint's effort now, as ``/joint_states`` reports it."""
        return joint_effort(self._ctx.model, self._ctx.data, self._grip_dofadr)

    def read_gripper_state(self):
        # Computed on demand, at the instant of the step's outputs (see read_state).
        s = self._ctx.step_start
        return (float(s.qpos[self._grip_qposadr]), float(s.qvel[self._grip_dofadr]))

    def _write_ctrl(self, d) -> None:
        streamed = self.command_feedforward != "none" and self._traj is None
        now = float(d.time)
        for name, (aid, _) in zip(self._ctrl_names, self._joint_acts, strict=True):
            offset = self._command_offset(name, now) if streamed else 0.0
            d.ctrl[aid] = self._target[name] + offset
        for aid in self._aux_acts:
            d.ctrl[aid] = self._gripper_ctrl_target

    def on_reset(self, ctx: SimContext) -> None:
        # A trial's controller switches end with it.
        self._active = self._configured_active
        if self._registered is not None:
            state = ACTIVE if self._active else INACTIVE
            registry_for(ctx).restore(self._registered, state, ctx.sim_time)
        # spawn_arm re-applies the home qpos on reset; resync targets to hold there.
        m = ctx.model
        for name, (_, jid) in zip(self._ctrl_names, self._joint_acts, strict=True):
            self._target[name] = float(ctx.data.qpos[m.jnt_qposadr[jid]])
        self._hold_where_targeted()
        # Then re-seat the `rest` stance, so repeated trials start from an identical arm pose. Order
        # matters: the resync above reads whatever qpos the spawn left, which for spawn_robot (no joint
        # stance) is qpos0 -- `rest` is what makes a mobile manipulator's arm reproducible per trial.
        self._apply_rest(ctx)
        self._vel_cmd.clear()  # a stale velocity command must not survive a reset
        self._traj = None  # nor a trajectory
        self._cmd_last.clear()  # nor a streamed command's speed
        self._cmd_vel.clear()
        self._cmd_stamp = -1.0
        self._blocked = None
        if self._forward_registered is not None:
            registry_for(ctx).restore(self._forward_registered, INACTIVE, ctx.sim_time)
            self._forward_active = False
        self._gripper_ctrl_target = self.gripper_ctrl
        if self._grip_forcerange is not None:
            # A trial's grip force is that trial's: the next one starts from the model's own.
            ctx.model.actuator_forcerange[self._aux_acts[0]] = self._grip_forcerange
        if "test_target" in self.config:
            for name, val in zip(self._ctrl_names, self.config["test_target"], strict=False):
                self._command(name, float(val))
        # The commands that hold this pose, written now rather than at the first step: a reset zeroes
        # every actuator command, so until they are written the physics state is the arm pulled
        # toward zero, and anything read before the first step -- a wrench, a tare -- reads that
        # transient. In manual mode this is also what opens the sliders at the pose; pre_step then
        # leaves ctrl alone for the user to drag.
        self._write_ctrl(ctx.data)

    def set_command_source(self, update, owner: str = "") -> None:
        """Name the plugin that computes this arm's targets, so its work can be PULLED.

        One source per arm: two plugins computing targets for the same joints would each overwrite
        the other's within a step, and which one won would be decided by their order in the world
        file. Refused by naming both, rather than silently letting the later one win.
        """
        if self._command_source is not None and self._command_source_owner != owner:
            raise RuntimeError(
                f"arm_controller[{self.name}]: {owner!r} wants to command arm "
                f"{self.arm!r}, but {self._command_source_owner!r} already does. An arm takes its "
                f"targets from ONE controller; deactivate one, or give them separate `joints:`."
            )
        self._command_source = update
        self._command_source_owner = owner
        self._traj = None
        # A world that declares a Cartesian controller has declared which controller drives the
        # arm. Leaving the trajectory role active as well would come up in a state real
        # ros2_control refuses outright -- two active controllers claiming the same command
        # interfaces -- so it releases them here and a scenario switches back when it wants them.
        self._active = self._configured_active = False
        if self._registered is not None:
            self._registered.state = INACTIVE

    def ensure_updated(self, ctx: SimContext) -> None:
        """Run the command source for this step, once, whoever asks first.

        Pulled rather than ordered. A Cartesian controller can only be DECLARED after the arm --
        its `configure` needs the handle this plugin publishes -- so in `pre_step` order the arm
        wrote `ctrl` first and the controller computed the next targets immediately after, landing
        them a step late, every tick. Stamping the work with the step it ran for makes the order
        irrelevant instead of merely correct, which is the same reason the avoidance solve is
        stamped rather than placed.
        """
        step = round(ctx.sim_time / ctx.dt) if ctx.dt else 0
        if self._command_source is None or step == self._commanded_step:
            return
        self._commanded_step = step
        self._command_source(ctx)

    def is_active(self) -> bool:
        return self._active

    def set_active(self, active: bool) -> None:
        """Take or release the arm's TRAJECTORY role -- not its role as the joint command writer.

        Two things live in this plugin and only one of them is a ros2_control controller. Writing
        `ctrl` from the held target is the hardware: it never stops, or the joints would fall.
        Executing trajectories is the controller, and that is what activates and deactivates -- an
        inactive one rejects goals and integrates no velocity, and the joints stay where they are
        while another controller commands them through `set_targets`.

        """
        self._active = bool(active)
        if not self._active:
            self._traj = None  # deactivation aborts the trajectory, as it aborts a goal

    def _apply_motion_gate(self, ctx: SimContext) -> None:
        """Close or open the arm to motion as its driver's gate says (see "The motion gate")."""
        gate = ctx.blackboard.get(motion_gate_key(self.arm))
        reason = gate() if gate is not None else None
        if (reason is None) == (self._blocked is None):
            self._blocked = reason
            return
        # Either way the arm holds where it is now: stopping, and resuming from where it stopped.
        m, d = ctx.model, ctx.data
        for name, (_, jid) in zip(self._ctrl_names, self._joint_acts, strict=True):
            self._target[name] = float(d.qpos[m.jnt_qposadr[jid]])
        self._hold_where_targeted()
        self._traj = None
        self._vel_cmd.clear()
        self._cmd_stamp = -1.0
        self._blocked = reason

    def pre_step(self, ctx: SimContext) -> None:
        if not ctx.manual_control:
            self._apply_motion_gate(ctx)
            # The command source is a controller in its own right and gates itself, so the pull is
            # not conditioned on the trajectory role. Velocity integration IS that role's, and
            # stops with it.
            self.ensure_updated(ctx)
            if self._active:
                if self._traj is not None:
                    self._advance_trajectory(ctx)
                self._integrate_velocity(ctx.data)
            # The limiter is the drive's, not the trajectory role's: it runs whoever commanded.
            self._advance_limited(float(ctx.model.opt.timestep))
            self._write_ctrl(ctx.data)

    # joint / gripper state are computed on demand in read_state / read_gripper_state (the bridge reads
    # them at endpoint rate), so there is no post_step readout here -- nothing runs every step.
