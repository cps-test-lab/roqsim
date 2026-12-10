"""What ``spot_locomotion`` offers a consumer in the same process: its handle and its posture.

``spot_locomotion`` puts a :class:`SpotHandle` on the blackboard under ``spot:<entity>`` in
``configure``. A consumer resolves that key -- never the plugin class -- and calls it on the physics
thread only (from a plugin hook, or through ``ctx.submit``), as every handle of the framework.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from roqsim.types import Length


@dataclass
class Posture:
    """Spot's motor power and posture, read from the model.

    Attributes:
        motors: whether the leg motors are powered
        mode: what drives the legs: ``limp`` (motors off), ``hold`` (targets held), ``sitting`` and
            ``standing`` (targets ramping to the sit pose or the stance), ``sat`` (holding the sit
            pose), ``stopping`` (a sit bringing the walking body to rest first) or ``walking``
            (the policy)
        standing: the policy has walked for ``STAND_SETTLE_SECONDS`` and the upright body stands
            at least ``STAND_HEIGHT`` above its feet
        sitting: the upright body rests above its feet, no more than ``SIT_HEIGHT``, the sit pose
            held or the motors off; an overturned robot is neither standing nor sitting
        height: the base's height above the soles of its lowest foot
    """

    motors: bool
    mode: str
    standing: bool
    sitting: bool
    height: Length


@dataclass
class LegJoint:
    """One leg joint as the model has it: the MJCF name (unprefixed) and its addresses."""

    name: str
    qpos: int
    dof: int
    actuator: int


@dataclass
class SpotHandle:
    """Spot's controller as a consumer in the same process drives it (key ``spot:<entity>``).

    Every callable runs on the physics thread. ``stand``, ``sit`` and ``motor_power`` raise a
    ``RuntimeError`` saying why when the robot cannot do what is asked (a stand with the motors off).
    """

    name: str
    #: ``drive(vx, vy, wz, until=None)``: a body-frame velocity, zeroed at sim time ``until``.
    drive: Callable[..., None]
    #: ``(x, y, yaw, vx, vy, w, z)`` from the pose at the last reset.
    read_odom: Callable[[], tuple]
    stand: Callable[[], Posture]
    sit: Callable[[], Posture]
    #: ``motor_power(on)``
    motor_power: Callable[[bool], Posture]
    posture: Callable[[], Posture]
    #: ``power_off_sitting()``: sitting on the floor with the motors off, as ``start: powered_off``
    #: places it; for a consumer's ``on_reset``.
    power_off_sitting: Callable[[], None]
    #: The base body id and its free joint's first qpos and dof addresses.
    base_body: int = -1
    base_qpos: int = -1
    base_dof: int = -1
    #: The twelve leg joints in the policy's order.
    joints: list[LegJoint] = field(default_factory=list)
    #: The four foot geoms (front left, front right, hind left, hind right).
    feet: list[int] = field(default_factory=list)
    #: The velocity limits the command is clamped to: (vx, vy, wz).
    max_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
