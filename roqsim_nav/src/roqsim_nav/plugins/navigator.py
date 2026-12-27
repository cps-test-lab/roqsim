"""Controller plugin: move an entity along a route, inside the simulator.

The counterpart of an external nav2 stack, for the movers a trial needs but is not measuring -- a
second robot in the aisle, a cart crossing a junction, a pedestrian, a pallet that goes somewhere
rather than along a fixed polyline. It plans with A* over a grid rasterized from the model's own wall
geoms (no map file, no localisation), follows it with a behaviour tree, and needs no bridge, no ROS
and no external stack -- so the only thing on the wire is the robot under test.

**It builds no geometry.** It moves the entity of the entry it is nested under, and *how* that entity
moves is its ``output``: a wheeled base takes a velocity command through the ``RobotHandle`` its
drive plugin published (so ``diff_drive`` still does its own inverse kinematics, acceleration ramp
and odometry -- the wheels really turn), a mocap prop takes a written pose. Outputs are resolved from
an entry-point group, so nothing here knows what embodiments exist.

It is a component of the entry that provides the entity it moves, since ownership is where the entry
sits rather than a config key. Every key, with its type, unit and default, is
:data:`NavigatorPlugin.CONFIG_SCHEMA`, which ``roqsim plugins describe navigator`` publishes, and a
key it does not name is refused. The nested blocks -- ``avoidance``, ``planner``, ``recovery`` and
``action_names`` -- declare their keys there too, and are published with them. The top-level keys,
grouped by what reads them::

    navigator:
      output: auto            # auto | drive | mocap | ... | module:Class | file.py:Class
      speed: 0.5              # m/s the route is followed at (REQUIRED, > 0)
      goals:                  # the route, world metres
        - [4.0, 3.0]          #   [x, y] or [x, y, yaw]
        - [0.0, 3.0]
      dwell: 0.0              # seconds to stand still at a route point: one number, `[lo, hi]`
                              #   for a random pause, or a list of either -- one per route point,
                              #   the mover's own start first, so it lines up with `goals`
                              #   preceded by where the mover began. The start's entry is a wait
                              #   before it sets off, once a run, and on a loop also the dwell on
                              #   coming back to the start
      route_mode: plan        # plan -> A* between the points; exact -> the points ARE the path,
                              #   and no `avoidance.steer` model may push the mover off it
      tracker: waypoint       # waypoint -> steer at the goal, advance within `arrival_radius`
                              # pure_pursuit -> steer at a carrot `lookahead` along the route and
                              #   advance on crossing a goal; bounds cross-track error by the
                              #   lookahead instead of by the arrival radius, which is what a
                              #   non-holonomic base asked to follow a given path needs
      lookahead: 0.6          # m; pure_pursuit only
      autostart: true         # false -> hold at the first point until started
      loop: false             # cycle the route forever rather than stopping at the last point
      arrival_radius: 0.25

      # -- what it does about what the plan did not contain -----------------------------------
      # `avoidance:` holds three independent capabilities, not a ladder (see AVOIDANCE_KEYS for
      # why), and the probe's tuning.
      radius: 0.3             # m, this mover's disc to the avoidance model (default: measured
                              #   from its footprint) and the planner's inflation (default: 0.3);
                              #   `avoidance.agent_radius`, then what its embodiment declares for
                              #   avoidance, take precedence for the disc
      max_speed: 1.0          # m/s the avoidance model may command it (default: max(1, 2*speed))
      params: {}              # this mover's own keys for the avoidance model, passed to add_agent

      # -- output: drive ---------------------------------------------------------------------
      kinematics: auto        # auto | unicycle | holonomic | ackermann (auto asks the output)
      heading_gain: 2.0       # rad/s of yaw command per rad of heading error
      max_angular_vel: 1.5    # rad/s cap BEFORE the drive plugin's own clip
      turn_in_place: 0.8      # rad of heading error above which a unicycle base pivots instead
      min_speed: 0.15         # m/s an ackermann base is never commanded below (it cannot pivot)
      face: travel            # holonomic only: travel | hold

      # -- output: mocap ---------------------------------------------------------------------
      yaw_rate: 3.0           # rad/s the body is re-faced at (0 = snap)

      # -- planning --------------------------------------------------------------------------
      obstacle_height: [0.1, 1.8]   # z band a geom must span to be a wall FOR THIS MOVER
      resolution: 0.05              # m per planner grid cell
      update_hz: 20.0               # nav pipeline rate; physics steps far faster

``obstacle_height`` is per mover on purpose: a 0.4 m pallet is not stopped by a ceiling beam that
blocks a walker, so "what counts as a wall" is a property of the thing navigating, not of the world.
Movers that agree on it share one rasterized grid (see :mod:`roqsim_nav.grid`).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass

import mujoco
import numpy as np

from roqsim import endpoint
from roqsim.context import SimContext
from roqsim.kinematics import body_twist
from roqsim.plugin import Plugin
from roqsim.schema import Field
from roqsim.types import Length

from .._resolve import RegistryError
from ..avoidance import NO_AGENT, SERVICE_KEY, AvoidanceModel, resolve_model, service_for
from ..avoidance import available as avoidance_models
from ..behavior import NavCore, NavParams, build_tree
from ..caution import _CROSSING, RETIRED, CautionProbe
from ..control import LAWS, STOPPED
from ..grid import DEFAULT_RESOLUTION, build_grid, grid_key
from ..handle import NavHandle, Sequencer
from ..obstacles import holdable_roots
from ..outputs import available, resolve_output
from ..perception import DEFAULTS as PERCEPTION_DEFAULTS
from ..perception import Sight
from ..planner import GridPlanner
from ..state import NavState

logger = logging.getLogger(__name__)

#: Tried in order by ``output: auto``. Cheapest and most specific first: an entity with a drive
#: publishes a handle, and that is a stronger signal than merely having a mocap body.
_AUTO_ORDER = ("drive", "mocap")

ROUTE_MODES = ("plan", "exact")

#: The keys that tune an output rather than the navigation above it. Each output declares which of
#: them it reads (:attr:`NavOutput.config_keys`); one set for an output that does not read it is
#: refused, since it would otherwise be silently ignored.
OUTPUT_KEYS = (
    "kinematics",
    "heading_gain",
    "max_angular_vel",
    "turn_in_place",
    "min_speed",
    "face",
    "yaw_rate",
)

#: The three things a mover can do about what its planner could not know about -- another robot, a
#: pedestrian, a driven prop. They are **independent capabilities, not a ladder**, and each is one
#: question with one answer:
#:
#:   ``stop``     look ahead and hold until the way is clear.
#:   ``steer``    which shared model gives way for it, or ``none`` to never deviate.
#:   ``reroute``  remember what stopped it and plan around it. Needs ``stop`` to have something to
#:                remember, and is the only one of the three that can change the planned path.
#:
#: A ladder was the obvious shape and it does not fit: a walker steers without ever stopping, which
#: is how every existing pedestrian world behaves, and an ordered scale cannot say that. Keeping the
#: three separate also means there is no combination table to learn -- each key stands alone.
#:
#: Not stopping is a decision rather than an oversight. An opponent that must be in the same place
#: at the same time in every repetition should not stop, because stopping for the robot under test
#: makes its trajectory a function of that robot's behaviour. One sharing a corridor should. And a
#: mover that does neither is not thereby harmless: a mocap body has no degrees of freedom, so the
#: solver treats it as immovable and it shoves anything free it touches, however politely that thing
#: stopped for it.
AVOIDANCE_KEYS = ("steer", "stop", "reroute", "params", "sidestep", "agent_radius")

#: Why a `margin` without `decel` is refused: it slows a mover at `decel`, and without one it would
#: be read and do nothing.
_MARGIN_NEEDS_DECEL = (
    "'avoidance.margin' needs 'avoidance.decel' > 0: a crosser is let go first by slowing at "
    "decel, and without it margin would do nothing"
)

#: How fast a thing it meets is taken to come at it when it decides how far to look (m/s): a
#: person's free walking speed, 1.34 m/s, rounded up.
_PACE = 1.5

#: How often (s) a mover looks whether its goal lies inside the body of something standing.
_COVER_EVERY = 0.5

#: How the planned path is turned into motion.
#:
#: ``waypoint`` steers at the active goal and advances when within ``arrival_radius`` -- the
#: pedestrian stack's follower, and the default. A corner is rounded by about that radius,
#: because the mover aims at the *end* of the leg rather than at the path.
#:
#: ``pure_pursuit`` steers at a carrot a fixed ``lookahead`` along the route and advances on arc
#: progress rather than proximity. It exists for a base whose **steering is constrained** -- a car,
#: or a differential base with an acceleration limit -- where aiming at a distant goal overshoots and
#: oscillates, and where a bounded commanded curvature is what keeps the wheels tracking.
#:
#: **It is not an improvement for a pose-written body, and the numbers say so.** Measured on a mocap
#: mover round a right-angle corner, pure pursuit cuts the corner by roughly its lookahead
#: (0.27 m at 0.15, 0.85 m at 1.0) where the waypoint follower cuts by its arrival radius (0.04 m at
#: 0.05), and neither re-converges to a displaced path faster than the other. A body whose pose is
#: written has no steering to constrain, so the simpler follower is already doing the best available
#: thing. Reach for this when the embodiment has wheels, not by default.
TRACKERS = ("waypoint", "pure_pursuit")


#: The probe's tuning in ``avoidance:`` (:attr:`CautionProbe.KEYS`). Ranges are the probe's to check.
_PROBE_FIELDS = {
    "lookahead": Field(float, default=1.2, unit="m", doc="clear corridor needed, from the front"),
    "width": Field(float, default=0.6, unit="m", doc="corridor ahead: the body plus its clearance"),
    "horizon": Field(
        float, default=0.0, unit="s", doc="reach: max(lookahead, horizon x speed); 0: lookahead"
    ),
    "decel": Field(
        float, default=0.0, unit="m/s^2", doc="speed follows the gap ahead; 0: hold at once"
    ),
    "stop_gap": Field(
        float,
        default=0.3,
        unit="m",
        doc="with decel: stands this short of what stands or goes along",
    ),
    "wait_gap": Field(
        float,
        default=None,
        unit="m",
        doc="with decel: short of a mover crossing; default: stop_gap",
    ),
    "tau": Field(
        float, default=0.0, unit="s", doc="after a hold, speed rises with this; 0: at once"
    ),
    "clear_time": Field(float, default=0.5, unit="s", doc="the way stays open this long to go on"),
    "yield_time": Field(
        float, default=3.0, unit="s", doc="a blockage is traffic this long before recovery may run"
    ),
    "forget_after": Field(
        float, default=5.0, unit="s", doc="a remembered blockage steers the planner this long"
    ),
    "blockage_radius": Field(
        float, default=None, unit="m", doc="disc a blockage marks; default: half the corridor width"
    ),
    "ignore": Field(list, default=[], doc="entities this mover never stops for"),
    "margin": Field(
        float,
        default=0.0,
        unit="m",
        doc="with decel: the predicted gap, edge to edge, kept from a crosser, or it slows for it",
    ),
}

#: ``avoidance.sidestep``: how far a mover on its route may leave it to get round what stands in
#: its way, and where it starts and is back.
SIDESTEP_SCHEMA = {
    "max": Field(float, default=1.0, unit="m", doc="how far from its route it may go"),
    "onset": Field(
        float, default=2.2, unit="m", doc="steps aside this far before what is in its way"
    ),
    "back": Field(float, default=4.85, unit="m", doc="is back on its route this far after it"),
    "clearance": Field(float, default=0.24, unit="m", doc="the gap it keeps from what it passes"),
}

#: ``avoidance:``: the three capabilities (:data:`AVOIDANCE_KEYS`), the model's parameters, and the
#: probe's tuning.
AVOIDANCE_SCHEMA = {
    "stop": Field(bool, default=True, doc="look ahead and hold until the way is clear"),
    "steer": Field(
        str, default="none", doc="none | give_way | orca | module:Class: which model gives way"
    ),
    "reroute": Field(bool, default=False, doc="plan around what stopped it; needs stop"),
    "params": Field(dict, default={}, doc="the steer model's world-level keys"),
    "agent_radius": Field(
        float,
        default=None,
        unit="m",
        doc="its disc to the avoidance model; default: its embodiment's, else radius",
    ),
    "sidestep": Field(
        (dict, bool),
        default=None,
        schema=SIDESTEP_SCHEMA,
        doc=(
            "steer none, stop: steps aside round what stands in its way, and back; default: off, "
            "or what its embodiment declares; false: off, whatever that declares"
        ),
    ),
    **_PROBE_FIELDS,
}

#: ``perception:``: what a mover sees and how fast it reacts to it (:mod:`roqsim_nav.perception`).
PERCEPTION_SCHEMA = {
    "eye_height": Field(
        float, default=PERCEPTION_DEFAULTS["eye_height"], unit="m", doc="above its body's bottom"
    ),
    "fov": Field(float, default=PERCEPTION_DEFAULTS["fov"], unit="deg", doc="to each side"),
    "memory": Field(
        float, default=PERCEPTION_DEFAULTS["memory"], unit="s", doc="what went out of sight is kept"
    ),
    "reaction": Field(
        float, default=PERCEPTION_DEFAULTS["reaction"], unit="s", doc="in sight this long to count"
    ),
}

#: ``planner:``.
PLANNER_SCHEMA = {
    "inflation_radius": Field(
        float, default=None, unit="m", doc="wall inflation; default: the mover's footprint radius"
    ),
    "waypoint_radius": Field(float, default=0.3, unit="m", doc="a path waypoint counts as reached"),
}

#: ``recovery:``.
RECOVERY_SCHEMA = {
    "enabled": Field(bool, default=True, doc="back away and re-plan when wedged"),
    "stuck_time": Field(float, default=1.5, unit="s", doc="window progress is measured over"),
    "stuck_eps": Field(
        float,
        default=0.10,
        unit="m",
        doc="less progress than this is stuck; for a mover whose speed covers less: half of that",
    ),
    "backup_time": Field(float, default=0.5, unit="s", doc="how long it backs away"),
    "backup_speed": Field(float, default=0.4, unit="m/s", doc="speed it backs away at"),
    "max_recovery": Field(int, default=4, doc="recoveries before it gives up on a goal"),
}


def _number(value) -> bool:
    """A YAML number; the schema reports anything else."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _params_errors(where: str, cls, steer: str, params) -> list[str]:
    """Keys of *params* the model *steer* does not accept."""
    retired = getattr(cls, "retired_params", {}) or {}
    named = [
        f"'{where}.{key}' is not read by avoidance model {steer!r} any more: {why}"
        for key, why in retired.items()
        if key in (params or {})
    ]
    if named:
        return named
    schema = set(getattr(cls, "params_schema", ()) or ())
    unknown = sorted(set(params or {}) - schema) if schema else []
    if not unknown:
        return []
    return [
        f"'{where}': avoidance model {steer!r} does not accept {', '.join(unknown)}. It accepts: "
        f"{', '.join(sorted(schema))}."
    ]


def _validate_avoidance(config: dict, base_dir) -> list[str]:
    """What the schema cannot say about `avoidance:`: how its keys combine, and its model."""
    spec = config.get("avoidance")
    if spec is None:
        return []
    if not isinstance(spec, dict):
        return [
            "'avoidance' is a block, not a value. It carries three independent capabilities -- "
            "`stop` (look ahead and hold), `steer` (which model gives way for this mover, or none) "
            "and `reroute` (remember a blockage and plan around it) -- plus the probe's tuning. "
            "For example: avoidance: {steer: give_way, stop: true, lookahead: 0.6}"
        ]
    errors = [
        f"'avoidance.{key}' is not read any more: {why}. Remove it."
        for key, why in RETIRED.items()
        if key in spec
    ]
    margin, decel = spec.get("margin"), spec.get("decel")
    if _number(margin) and margin > 0.0 and _number(decel) and decel <= 0.0:
        errors.append(_MARGIN_NEEDS_DECEL)
    agent_radius = spec.get("agent_radius")
    if _number(agent_radius) and not (math.isfinite(agent_radius) and agent_radius > 0.0):
        errors.append("'avoidance.agent_radius' must be a finite number > 0")
    if spec.get("sidestep") is True:
        errors.append(
            "'avoidance.sidestep' is a block, or false to keep a mover standing before what is in "
            "its route; write {} for the block's defaults."
        )
    elif isinstance(spec.get("sidestep"), dict):
        if spec.get("steer", "none") != "none":
            errors.append(
                "'avoidance.sidestep' is how a mover that does not steer gets round what stands in "
                "its way; a mover that steers is taken round by its model. Drop one of the two."
            )
        if not spec.get("stop", True):
            errors.append("'avoidance.sidestep' needs 'stop': it steps aside for what it looks at.")
        if config.get("route_mode") == "exact":
            errors.append(
                "'avoidance.sidestep' leaves the route, and a route_mode: exact route is walked as "
                "given. Drop one of the two."
            )
        for key, value in (spec.get("sidestep") or {}).items():
            if _number(value) and value <= 0:
                errors.append(f"'avoidance.sidestep.{key}' must be > 0")
    if spec.get("reroute") and not spec.get("stop", True):
        errors.append(
            "'avoidance.reroute' needs 'stop': a blockage is only ever discovered by looking ahead "
            "and stopping for it, so there is nothing to plan around without it."
        )
    steer = spec.get("steer", "none")
    if isinstance(steer, bool):
        errors.append(
            f"'avoidance.steer' names a model, not a yes/no -- there is more than one and 'yes' "
            f"does not say which. Use 'none' or one of: "
            f"{', '.join(avoidance_models()) or '(none registered)'}."
        )
    elif isinstance(steer, str) and steer != "none":
        try:
            cls = resolve_model(steer, base_dir)
        except RegistryError as exc:
            errors.append(str(exc))
        else:
            errors += _params_errors("avoidance.params", cls, steer, spec.get("params"))
            errors += _params_errors("params", cls, steer, config.get("params"))
    return errors + CautionProbe.validate({k: v for k, v in spec.items() if k in _PROBE_FIELDS})


#: How often (s) the heading with the freest way is chosen again while stepping aside: a person
#: does not change their mind every tick, and each choice looks along 13 headings.
_CHOOSE_EVERY = 0.1

#: How much room beyond ``stop_gap`` a heading must have to be taken to step aside: one the mover
#: would stand on at once is no way round.
_ROOM = 0.2

#: How far (m) to one side of the mover someone coming the other way must be, across its route,
#: for it to pass on the side away from them; nearer, they are on its line and it passes on its
#: right.
_ON_LINE = 0.1

#: How much faster across its way than toward it someone coming toward the mover may move and still
#: be coming toward it, to step round, not crossing, to wait for: 2, about 63 degrees off its line.
#: Stepping aside, a mover turns up to 90 degrees from its way, and is most of the time within that.
_ONCOMING = 2.0


def _project(pos, route):
    """``(point, offset, leg, direction)``: where ``pos`` is nearest the polyline ``route``, how far
    beside it (left positive), on which leg, and that leg's direction."""
    best = None
    for k, (a, b) in enumerate(zip(route[:-1], route[1:], strict=False)):
        d = b - a
        n = float(np.linalg.norm(d))
        if n < 1e-9:
            continue
        u = d / n
        t = float(np.clip((pos - a) @ u, 0.0, n))
        p = a + u * t
        dist = float(np.linalg.norm(pos - p))
        if best is None or dist < best[0]:
            left = float(u[0] * (pos - a)[1] - u[1] * (pos - a)[0])
            best = (dist, p, left, k, u)
    if best is None:
        return np.asarray(pos, dtype=float), 0.0, 0, np.array([1.0, 0.0])
    _, p, left, k, u = best
    return p, left, k, u


def _in_way(thing, speed: float, horizon: float) -> bool:
    """Whether a mover stepping aside at ``speed`` takes ``thing`` (an entry of the probe's
    ``things``) as in its way: standing, coming the other way or going its way slower, and met
    within ``horizon`` seconds. Someone coming toward it is in its way even as they step aside
    themselves, which takes them across its way as fast as toward it: only one moving more across
    than toward it (more than :data:`_ONCOMING` times as fast) is crossing, and waited for."""
    v_lat, v_along = thing["v_lat"], thing["v_along"]
    return (
        (
            abs(v_lat) <= max(_CROSSING, 0.5 * abs(v_along))
            or (v_along < -_CROSSING and abs(v_lat) <= _ONCOMING * -v_along)
        )
        and v_along < 0.8 * speed
        and thing["dist"] / (speed - min(v_along, 0.0)) <= horizon
    )


def _along_route(route, k, point, distance: float):
    """The point ``distance`` on along the polyline ``route`` from ``point`` on its leg ``k``, or its
    end."""
    here, left = np.asarray(point, dtype=float), float(distance)
    for b in route[k + 1 :]:
        step = float(np.linalg.norm(b - here))
        if step >= left:
            return here + (b - here) / step * left if step > 1e-9 else b
        left -= step
        here = b
    return here


def _dwell_pair(d) -> tuple[float, float]:
    """One dwell entry: ``s`` seconds, or ``[lo, hi]`` for a random pause, as a ``(lo, hi)`` pair."""
    if isinstance(d, (list, tuple)):
        if len(d) != 2:
            raise ValueError(f"a random pause is [lo, hi], got {list(d)!r}")
        lo, hi = float(d[0]), float(d[1])
        if lo > hi:
            raise ValueError(f"[lo, hi] must be ordered, got [{lo}, {hi}]")
    else:
        lo = hi = float(d)
    if lo < 0.0:
        raise ValueError(f"a dwell cannot be negative, got {lo}")
    return lo, hi


def _dwell_list(spec, n: int) -> list[tuple[float, float]]:
    """`n` dwell pairs from a scalar, a ``[lo, hi]`` pair, or one entry per route point.

    Entries may be scalars, ``[lo, hi]`` pairs, or a mix of the two.

    One case is genuinely ambiguous: two bare numbers on a two-point route are either a random pause
    or one dwell per point. It is read as the random pause, which is the form a world writes far more
    often; nesting (``[[1, 1], [2, 2]]``) says the other thing. Anything with a nested entry, or a
    length other than two, is unambiguous and read as per-point.
    """
    if isinstance(spec, (list, tuple)):
        # A per-point list may mix the two forms -- `[0, [2, 4], 0, [1, 3]]` is what a patrol with a
        # pause at only some of its waypoints looks like -- so ANY nested entry makes it per-point.
        # Requiring every entry to be nested would reject exactly that, the commonest shape there is.
        nested = any(isinstance(e, (list, tuple)) for e in spec)
        if not nested and len(spec) == 2:
            return [_dwell_pair(spec)] * n  # the documented tie-break, below
        if len(spec) != n:
            raise ValueError(f"one dwell per route point: expected {n}, got {len(spec)}")
        return [_dwell_pair(e) for e in spec]
    return [_dwell_pair(spec)] * n


#: The refusals of a route request, one text whichever route it came by.
_NO_ROUTE = "{entity!r} has no configured route to start; send it goals instead"
_NO_GOALS = "{entity!r}: a goal needs at least one pose"


@dataclass
class RouteStatus:
    """The route a navigator has in hand, as :meth:`NavigatorPlugin.status` reports it.

    Attributes:
        seq: sequence number of the last route request applied
        finished: whether that route has finished
        goals_left: goals of it not yet reached
        distance_left: path length still to drive
        error: why the finished route did not reach every goal; empty for an arrival
    """

    seq: int
    finished: bool
    goals_left: int
    distance_left: Length
    error: str = ""


class NavigatorPlugin(Plugin):
    #: It drives an entity somebody else provided and builds nothing, so it belongs inside that
    #: entity's ``components:`` block -- in every output mode, which is why this is a class
    #: attribute it can honestly carry.
    requires_owner = True

    #: Action types a bridge may serve this navigator's goal endpoint as. Named as STRINGS, so this
    #: package imports nothing ROS and a world that declares no bridge needs no nav2 installed --
    #: the bridge resolves the name and finds its handler.
    ACTIONS = {
        "navigate_to_pose": "nav2_msgs.action.NavigateToPose",
        "navigate_through_poses": "nav2_msgs.action.NavigateThroughPoses",
        "start_route": "roqsim_nav_interfaces.action.StartRoute",
    }

    #: Every key the navigator and its ``drive`` and ``mocap`` outputs read, its nested blocks'
    #: included.
    CONFIG_SCHEMA = {
        "output": Field(str, default="auto", doc="auto | drive | mocap | walker | module:Class"),
        "speed": Field(float, required=True, minimum=0.0, unit="m/s", doc="0: does not move"),
        "goals": Field(list, default=[], unit="m", doc="the route: [x, y] or [x, y, yaw] each"),
        "dwell": Field(
            object,
            default=0.0,
            unit="s",
            doc="pause at a point: s, [lo, hi], or one per route point; the start's waits first",
        ),
        "route_mode": Field(str, default="plan", choices=ROUTE_MODES, doc="exact: no planner"),
        "tracker": Field(str, default="waypoint", choices=TRACKERS),
        "lookahead": Field(float, default=0.6, unit="m", doc="pure_pursuit carrot distance"),
        "autostart": Field(bool, default=True, doc="false: hold at the start until started"),
        "loop": Field(bool, default=False, doc="cycle the route forever"),
        "arrival_radius": Field(float, default=0.25, unit="m", doc="a goal counts as reached"),
        "avoidance": Field(dict, schema=AVOIDANCE_SCHEMA, doc="what it does about the unplanned"),
        "perception": Field(
            (dict, bool),
            default=None,
            schema=PERCEPTION_SCHEMA,
            doc=(
                "it meets only what it sees; default: everything, or what its embodiment declares; "
                "false: everything, whatever that declares"
            ),
        ),
        "params": Field(dict, default={}, doc="this mover's own keys for the steer model"),
        "radius": Field(float, default=None, unit="m", doc="footprint; default: measured"),
        "max_speed": Field(
            float, default=None, unit="m/s", doc="cap for avoidance; default: max(1, 2 * speed)"
        ),
        "kinematics": Field(
            str, default="auto", choices=("auto", *sorted(LAWS)), doc="drive: the base's law"
        ),
        "heading_gain": Field(float, default=2.0, unit="1/s", doc="drive: yaw rate per rad error"),
        "max_angular_vel": Field(float, default=1.5, unit="rad/s", doc="drive: yaw rate cap"),
        "turn_in_place": Field(
            float, default=0.8, unit="rad", doc="drive, unicycle: pivot above this heading error"
        ),
        "min_speed": Field(float, default=0.15, unit="m/s", doc="drive, ackermann: speed floor"),
        "face": Field(str, default="travel", choices=("travel", "hold"), doc="drive, holonomic"),
        "yaw_rate": Field(float, default=3.0, unit="rad/s", doc="mocap: re-facing rate; 0 snaps"),
        "obstacle_height": Field(
            list, default=[0.1, 1.8], length=2, unit="m", doc="z band a geom spans to be a wall"
        ),
        "resolution": Field(float, default=DEFAULT_RESOLUTION, unit="m", doc="planner grid cell"),
        "planner": Field(dict, schema=PLANNER_SCHEMA, doc="the path between the route's points"),
        "recovery": Field(dict, schema=RECOVERY_SCHEMA, doc="backing away when wedged"),
        "update_hz": Field(
            float, default=None, unit="Hz", doc="nav rate; default: the output's, else 20"
        ),
        "goal_endpoint": Field(bool, default=True, doc="false: declares no goal endpoint"),
        "actions": Field(list, default=None, doc="actions served; default: all"),
        "action_names": Field(
            dict,
            schema={a: Field(str, default=a, doc="the action's name") for a in ACTIONS},
            doc="the name each action is served under",
        ),
    }

    def __init__(self, config=None, *, name=None, entity=None, label=None):
        super().__init__(config, name=name, entity=entity, label=label)
        self._output = None
        self._core: NavCore | None = None
        self._tree = None
        self._state: NavState | None = None
        self._accum = 0.0
        self._period = 0.0
        self._started = False
        self._caution: CautionProbe | None = None
        #: Since when its avoidance model has held it back for traffic, or ``None``.
        self._held_since: float | None = None
        self._sight: Sight | None = None
        #: Whether it has said that a route sent exact is not steered by its model.
        self._warned_exact = False
        #: The goals it has said lie inside something standing this run (:meth:`_report_covered`).
        self._covered: set = set()
        self._cover_looked = -math.inf
        self._bid = -1
        self._seq = Sequencer()
        self._plan_pending = True
        self._radius: float | None = None
        self._avoid = None
        self._agent = NO_AGENT
        self._yields = False
        self._configured_goals: list[tuple] = []
        self._commanded = False
        #: The ``avoidance:`` keys this mover took from its output, as logged at configure.
        self.avoidance_defaults_taken: dict = {}
        #: The ``perception:`` keys this mover took from its output, as logged at configure.
        self.perception_taken: dict = {}
        #: ``(sim time, xy)`` of the last tick, for the velocity of a body whose pose is written.
        self._last_pose: tuple[float, np.ndarray] | None = None
        #: The speed the probe's pace has reached (m/s), or ``None`` while nothing paces it.
        self._paced_speed: float | None = None
        #: Whether its model held it or pushed it aside since it last went along a way it has
        #: seen along; since when that way has been in its view (``None`` while it is not); since
        #: when it has stood to look; and whether it said its look became a hold
        #: (:meth:`_looks_first`).
        self._setting_off = False
        self._seen_since: float | None = None
        self._looking_since: float | None = None
        self._said_held = False
        self._pose_snapshot = (0.0, 0.0, 0.0)
        self._failure_logged = ""

    # -- validation ----------------------------------------------------------------------------
    def validate_config(self, config: dict) -> list[str]:
        """What the schema cannot say: keys that depend on each other, and the avoidance model."""
        errors: list[str] = []
        tracker = config.get("tracker", "waypoint")
        if config.get("lookahead") is not None:
            if _number(config["lookahead"]) and config["lookahead"] <= 0.0:
                errors.append("'lookahead' must be > 0")
            if tracker != "pure_pursuit":
                errors.append(
                    "'lookahead' has no meaning with tracker: waypoint -- it is the pure-pursuit "
                    "carrot distance"
                )

        for i, g in enumerate(config.get("goals") or []):
            if not (isinstance(g, (list, tuple)) and 2 <= len(g) <= 3):
                errors.append(f"goals[{i}] must be [x, y] or [x, y, yaw] in world metres")
        try:
            _dwell_list(config.get("dwell", 0.0), 1 + len(config.get("goals") or []))
        except (TypeError, ValueError) as exc:
            errors.append(f"'dwell': {exc}")
        if config.get("loop") and not (config.get("goals") or []):
            # The route is the mover's start plus its goals, so ONE goal is already a two-point
            # shuttle -- which is exactly what a two-waypoint patrol is. Counting goals rather than
            # route points would refuse that.
            errors.append("'loop: true' needs at least one goal to cycle through")

        errors += self._output_key_errors(config)

        band = config.get("obstacle_height")
        if band is not None:
            ok = isinstance(band, (list, tuple)) and len(band) == 2 and all(map(_number, band))
            if not ok or band[0] >= band[1]:
                errors.append("'obstacle_height' must be [z_lo, z_hi] with z_lo < z_hi")

        for key in ("arrival_radius", "resolution", "update_hz", "heading_gain", "max_angular_vel"):
            value = config.get(key)
            if _number(value) and value <= 0.0:
                errors.append(f"'{key}' must be > 0")

        actions = config.get("actions")
        for key in actions if isinstance(actions, list) else ():
            if key not in self.ACTIONS:
                errors.append(f"'actions' names {key!r}; the actions are {', '.join(self.ACTIONS)}")
        errors += _validate_avoidance(config, self.dir_for("avoidance.steer"))
        perception = config.get("perception")
        if isinstance(perception, Mapping):
            errors += Sight.validate(perception)
        elif perception is True:
            errors.append(
                "'perception: true' says nothing: give its keys ({eye_height, fov, memory, "
                "reaction}), or leave it out for what the embodiment declares"
            )
        avoid_spec = config.get("avoidance")
        avoid_spec = avoid_spec if isinstance(avoid_spec, dict) else {}
        exact = config.get("route_mode") == "exact"
        if avoid_spec.get("reroute") and exact:
            errors.append(
                "'avoidance.reroute' cannot be used with 'route_mode: exact'. An exact route IS the "
                "given polyline, so planning around something means not walking it; stopping is the "
                "only response that keeps that promise."
            )

        steer = avoid_spec.get("steer", "none")
        if exact and isinstance(steer, str) and steer != "none":
            # A model steers a mover off its legs, and an exact route has no planner to bring it
            # back round what stands between it and its next point -- a wall it was pushed past,
            # a body standing on the point -- so it would steer straight into it.
            errors.append(
                f"'avoidance.steer: {steer}' cannot be used with 'route_mode: exact': the model "
                f"pushes the mover off the given polyline, and an exact route has no planner to "
                f"take it round a wall or a body back to it. Use 'route_mode: plan' (with "
                f"'tracker: pure_pursuit' to pass each point on crossing it), or 'steer: none'."
            )

        recovery = config.get("recovery")
        if isinstance(recovery, dict) and recovery.get("enabled") and exact:
            # Backing up and re-planning is, by definition, leaving the path that was given.
            errors.append(
                "'recovery' cannot be enabled with route_mode: exact -- recovery re-plans, and "
                "'exact' promises the given polyline. Traffic is handled by stopping instead."
            )
        return errors

    def _output_key_errors(self, config: dict) -> list[str]:
        """Output keys set for a named output that does not read them, as the output declares.

        Under ``output: auto`` the output is not known until the entity is, so nothing is refused.
        """
        ref = config.get("output", "auto")
        if not isinstance(ref, str) or ref == "auto":
            return []
        try:
            cls = resolve_output(ref, self.dir_for("output"))
        except RegistryError as exc:
            return [f"'output': {exc}"]
        reads = set(cls.config_keys)
        return [
            f"'{key}' has no meaning with output: {ref} -- that output does not read it"
            f" (it reads: {', '.join(cls.config_keys) or 'none of the output keys'})"
            for key in OUTPUT_KEYS
            if key in config and key not in reads
        ]

    # -- lifecycle -----------------------------------------------------------------------------
    def build(self, spec, ctx: SimContext) -> None:
        """Nothing: this plugin builds no geometry. (Said out loud so nobody goes looking.)"""

    def configure(self, ctx: SimContext) -> None:
        cfg = self.config
        entity = ctx.entities.get(self.entity)
        if entity is None:
            raise RuntimeError(
                f"navigator {self.address!r}: no entity {self.entity!r}. It must be nested under an "
                f"entry that provides one (spawn_robot, spawn_model, walker)."
            )
        if ctx.blackboard.get(f"nav:{self.entity}") is not None:
            raise RuntimeError(
                f"navigator {self.address!r}: entity {self.entity!r} already has a navigator. Two "
                f"would fight over one body every step."
            )
        self._output = self._resolve_output(ctx, entity)

        # Ground truth, not odometry: see NavOutput.pose.
        x, y, yaw = self._output.pose(ctx)
        # Read per tick rather than cached here: `data.xpos` is not populated until the first
        # forward pass, so caching it in `configure` yields 0.0, a pose that is not where the body
        # is. Reading it each tick is one array index and is always right, including for a body
        # whose height changes.
        self._bid = mujoco.mj_name2id(ctx.model, mujoco.mjtObj.mjOBJ_BODY, entity.body)
        goals = [tuple(g)[:2] for g in (cfg.get("goals") or [])]
        waypoints = np.asarray([(x, y), *goals] if goals else [(x, y)], dtype=float)
        # `dwell` is indexed by `goal_idx`, which indexes `waypoints` -- so it is built to that
        # length here rather than to the length of `goals`, and the mover's own start point gets an
        # entry like every other route point.
        dwell = _dwell_list(cfg.get("dwell", 0.0), len(waypoints))

        self._state = NavState(
            name=self.entity,
            waypoints=waypoints,
            dwell=dwell,
            speed=float(cfg.get("speed", 0.5)),
            loop=bool(cfg.get("loop", False)),
            arrival_radius=float(cfg.get("arrival_radius", 0.25)),
            pos=np.array([x, y], dtype=float),
            yaw=yaw,
        )

        # The planner is built on the first tick, not here. `configure` runs before any presence has
        # been applied, so a grid rasterized now contains every obstacle the world COMPILED --
        # including the ones compiled in precisely so they can appear mid-trial, which are absent at
        # the start. The mover would then route around a thing nothing can see or touch. Deferring to
        # the first tick puts it after every plugin's `on_reset`, which is where presence is settled.
        planner = None

        params = NavParams.from_spec(cfg, float(cfg.get("radius", 0.3)))
        # A fresh generator PER DRAW, not one captured here. `rng_for` is counter-based and keyed on
        # `(seed, run, sim_time, name)`, so a dwell drawn at the moment of arrival is a pure
        # function of when the mover arrived. A generator held from here would be a stateful stream
        # whose position depends on how many draws preceded it, and would draw at configure time --
        # before this plugin's own arrival, and before a driver need have resolved the seed.
        stream = self.draw_key("dwell")
        self._core = NavCore(
            self._state,
            planner,
            params,
            uniform=lambda lo, hi: ctx.rng_for(stream).uniform(lo, hi),
        )
        self._tree = build_tree(
            self._core,
            recovery=bool((cfg.get("recovery") or {}).get("enabled", True)),
            lookahead=(
                float(cfg.get("lookahead", 0.6))
                if cfg.get("tracker", "waypoint") == "pure_pursuit"
                else None
            ),
        )

        avoid = dict(cfg.get("avoidance") or {})
        # What the embodiment declares for how its mover meets what is in its way, where the world
        # says nothing: a world's own key wins, and each value taken is logged, so the choice the
        # default made is never hidden.
        declared = dict(getattr(self._output, "avoidance_defaults", None) or {})
        if avoid.get("steer", "none") != "none" or not avoid.get("stop", True):
            # Stepping aside is for a mover on its route that looks ahead; a steered one is taken
            # round by its model.
            declared.pop("sidestep", None)
        if "decel" in avoid and not float(avoid["decel"] or 0.0) > 0.0 and "margin" not in avoid:
            # A world that turns slowing at `decel` off turns off with it what slows at `decel`.
            declared.pop("margin", None)
        taken = {k: v for k, v in declared.items() if k not in avoid}
        if taken:
            logger.info(
                "navigator %s: avoidance from its %s output: %s",
                self.entity,
                type(self._output).__name__,
                ", ".join(f"{k}={v}" for k, v in sorted(taken.items())),
            )
        avoid = {**taken, **avoid}
        self.avoidance_defaults_taken = taken
        if float(avoid.get("margin") or 0.0) > 0.0 and float(avoid.get("decel") or 0.0) <= 0.0:
            # Checked once the embodiment's keys are in: a world's margin over its embodiment's
            # decel, or an embodiment that declares a margin and no decel.
            raise RuntimeError(f"navigator {self.address!r}: {_MARGIN_NEEDS_DECEL}")
        # `avoidance.steer` names the model that gives way for this mover, or 'none' to never
        # deviate. There is no world-level entry to declare: the model appears when a mover asks to
        # be steered, and the first to ask fixes it for the world.
        steer = str(avoid.get("steer", "none"))
        self._yields = steer != "none"
        if self._yields:
            spec = {"model": steer, **(avoid.get("params") or {})}
            # Created here, joined at reset. Configure order is deterministic and every configure
            # precedes every reset, so a mover that only opts OUT still finds the model at reset
            # time and can register as something the others must avoid.
            service = service_for(ctx, spec, self.dir_for("avoidance.steer"))

        self._caution = CautionProbe(
            {
                # The probe's tuning lives in the same block as the capabilities it serves, so it is
                # passed through whole; the navigator has already refused any key neither reads.
                **{k: v for k, v in avoid.items() if k not in AVOIDANCE_KEYS},
                "enabled": bool(avoid.get("stop", True)),
                "reroute": bool(avoid.get("reroute", False)),
                # The probe scans inside the same band the planner rasterizes, so "what counts as an
                # obstacle" is declared once for this mover rather than twice.
                "band": cfg.get("obstacle_height") or (0.1, 1.8),
            }
        )
        self._caution.attach(ctx, entity)
        self._sight = self._perception(entity)
        if self._sight is not None:
            self._sight.attach(self._caution._own)
            if self._yields and type(service.model).perceive is AvoidanceModel.perceive:
                # Refused at load, not at the first step: a world that cannot run should not start.
                raise RegistryError(
                    f"navigator {self.address!r}: avoidance model {steer!r} cannot limit an "
                    f"agent's steering to what its mover perceives, so this mover's `perception` "
                    f"cannot apply to its steering. Steer it with a model that can (give_way, "
                    f"orca), or set `perception: false`."
                )
            margin = self._in_view_margin()
            looks = self._yields and self._output.turns_in_hold
            if looks and getattr(service.model, "drifts_held", False) and self._sight.fov <= margin:
                # It moves only along a way in its view by this margin (`_looks_first`): with a
                # narrower field of view no way ever is, and it would stand looking for good.
                raise RegistryError(
                    f"navigator {self.address!r}: 'perception.fov' "
                    f"{math.degrees(self._sight.fov):.1f} degrees is not wider than the half width "
                    f"of the path its body sweeps where it stands short of a thing, "
                    f"{math.degrees(margin):.1f} degrees (atan(avoidance.width / 2 / "
                    f"avoidance.stop_gap)): a steered mover that turns to look along its way would "
                    f"never see along it. Widen 'perception.fov', or narrow 'avoidance.width' or "
                    f"lengthen 'avoidance.stop_gap'."
                )
        # `sidestep: false` keeps it off, whatever its embodiment declares: a world's own key wins.
        side = avoid.get("sidestep")
        self._sidestep = (
            {k: float(side.get(k, f.default)) for k, f in SIDESTEP_SCHEMA.items()}
            if isinstance(side, Mapping)
            else None
        )
        self._aside = 0.0  # the largest offset of the step aside under way, 0 when on the route
        #: Stepped aside with no heading free, the points of the standing things that box it in,
        #: for the probe to stand it for; ``None`` when nothing does.
        self._boxed = None
        self._side = 0  # the side it stepped to, left 1, right -1; 0 until it has chosen
        self._chosen = None  # (sim time, heading) of the last choice of the freest way

        # Joining the avoidance model is deferred to on_reset, not done here: components are
        # configured with their owner, so a mover that does not steer, configured before the first
        # one that does, would find no model yet and never become an agent the others go round --
        # the world would behave differently for the order of two lines in a file.

        rate = cfg.get("update_hz")
        if rate is None:
            rate = self._output.update_hz or 20.0
        self._period = 1.0 / float(rate)
        self._started = bool(cfg.get("autostart", True))

        self._configured_goals = list(goals)
        # Kept, not just applied once: `st.dwell` is indexed by `goal_idx` against
        # `st.waypoints`, so every route rebuild below has to resize it too.
        self._dwell_spec = cfg.get("dwell", 0.0)
        self._ctx = ctx
        self._select_goal_endpoints()
        ctx.blackboard.set(f"nav:{self.entity}", self)
        ctx.blackboard.set(
            f"nav:{self.entity}:handle",
            NavHandle(
                name=self.entity,
                send_goals=self.send_goals,
                start=self.start,
                cancel=self.cancel,
                status=self.status,
                pose=lambda: self._pose_snapshot,
            ),
        )

    def _perception(self, entity) -> Sight | None:
        """What this mover perceives: ``perception:`` over what its embodiment declares, each value
        taken logged; ``None`` for a mover that perceives everything (none declared, or
        ``perception: false``)."""
        own = self.config.get("perception")
        if own is False:
            return None
        declared = dict(getattr(self._output, "perception", None) or {})
        own = dict(own or {})
        if not declared and not own:
            return None
        taken = {k: v for k, v in declared.items() if k not in own}
        if taken:
            logger.info(
                "navigator %s: perception from its %s output: %s",
                self.entity,
                type(self._output).__name__,
                ", ".join(f"{k}={v}" for k, v in sorted(taken.items())),
            )
        self.perception_taken = taken
        return Sight({**declared, **own})

    def _look(self, ctx, speed: float) -> None:
        """Look once this tick, and tell the probe what it perceives.

        It looks as far as anything could matter to it: as far as its probe reaches at its speed,
        plus what a thing walking at a person's pace covers in its ``horizon`` and the distance it
        steps aside from, and, while a model steers it, as far as the model looks."""
        probe = self._caution
        reach = max(probe.lookahead, probe.horizon * speed) + probe.horizon * _PACE + 1.0
        if self._sidestep is not None:
            reach += self._sidestep["onset"]
        if self._avoid is not None and self._yields:
            reach = max(reach, float(getattr(self._avoid.model, "neighbor_dist", 0.0)))
        # Beyond that by as much as it and a thing can close within its reaction time: a thing
        # it has had in sight that long is perceived the moment it comes within reach, so its
        # reaction runs from coming into sight, not from coming into reach.
        reach += self._sight.reaction * (speed + _PACE)
        model, data = ctx.model, ctx.data
        st = self._state
        probe.perceived = self._sight.look(
            ctx,
            float(ctx.sim_time),
            st.pos,
            st.yaw,
            probe.things(model),
            reach,
            held=probe.held_geoms(model, data),
        )
        if self._avoid is not None and self._yields and self._agent != NO_AGENT:
            names = probe.owner_names
            self._avoid.perceive(self._agent, [names[o] for o in probe.perceived if o in names])

    def _resolve_output(self, ctx, entity):
        """The embodiment, named or probed. ``auto`` reports every reason it tried, not the first."""
        ref = self.config.get("output", "auto")
        if ref != "auto":
            output = resolve_output(ref, self.dir_for("output"))(self.config)
            output.attach(ctx, entity)
            return output
        reasons = []
        for name in _AUTO_ORDER:
            try:
                output = resolve_output(name, self.dir_for("output"))(self.config)
                output.attach(ctx, entity)
                return output
            except RegistryError as exc:
                # RegistryError, not just OutputUnavailable: a candidate that is not installed here
                # is as unavailable as one that cannot drive this entity, and probing must degrade
                # over what the environment actually has rather than dying on the first gap.
                reasons.append(f"  {name}: {exc}")
        raise RuntimeError(
            f"navigator {self.address!r}: no output can move entity {self.entity!r}.\n"
            + "\n".join(reasons)
            + f"\nRegistered outputs: {', '.join(available()) or '(none)'}. Name one explicitly "
            f"with `output:` if it is not probed automatically."
        )

    def _planner(self, ctx, waypoints) -> GridPlanner | None:
        """The world's shared grid, wrapped in this mover's own inflation.

        One raster per (resolution, height band) rather than one per navigator: building it walks
        every geom in the model and rasterizes every wall, which is wasted work repeated for each
        mover in a scene. ``GridPlanner`` memoises inflation per radius on top, so movers of
        different sizes still share the raster underneath.
        """
        cfg = self.config
        band = cfg.get("obstacle_height") or (0.1, 1.8)
        z_lo, z_hi = float(band[0]), float(band[1])
        resolution = float(cfg.get("resolution", DEFAULT_RESOLUTION))
        resting = self._parked_props(ctx)
        key = f"{grid_key(resolution, z_lo, z_hi, resting)}:{ctx.reset_count}"
        grid = ctx.blackboard.get(key)
        if grid is None:
            mujoco.mj_forward(ctx.model, ctx.data)  # geom_xpos must be valid to read footprints
            grid = build_grid(
                ctx.model,
                ctx.data,
                extra_points=waypoints,
                z_lo=z_lo,
                z_hi=z_hi,
                resolution=resolution,
                resting_roots=resting,
            )
            ctx.blackboard.set(key, grid if grid is not None else False)
        elif grid is False:
            grid = None
        if grid is None:
            # Not an error: with no static geometry the behaviour tree walks straight legs.
            logger.info("navigator %s: no walls to plan around; legs are straight", self.entity)
            return None
        # Inflated by the mover's own footprint, so the path it plans is one it fits through.
        return GridPlanner(grid, NavParams.from_spec(cfg, self.radius(ctx)).inflation_radius)

    def _parked_props(self, ctx) -> tuple[int, ...]:
        """Weld roots of the free props nobody is driving, for the grid to treat as walls.

        A prop with a free joint and no navigator is scenery that happens to be movable -- a crate
        somebody left in a doorway. Planning through it and then stopping in front of it wastes the
        whole route, so while it is standing still it is a wall.

        Nor is a prop the mover's own hands can hold (:func:`~roqsim_nav.obstacles.holdable_roots`):
        the grid is built once a run, and a tote a worker carries away would stay a wall where it
        stood for every walk it plans after. Every other mover keeps it as a wall: it does not take
        it, and a walker that does not stop for what its plan lacks would walk into it.

        Robots are NOT in this set even when they are motionless, and that is the distinction that
        matters: the subject stands still at spawn because nothing is driving it *yet*. Baking it
        into the grid would make every opponent plan around where the robot under test was parked at
        t = 0, for the whole run. Traffic is the business of caution and avoidance, which can
        watch it move; the grid only gets what will still be true in a minute.
        """
        model = ctx.model
        roots = set()
        holdable = holdable_roots(model, self.entity)
        for entity in ctx.entities.all():
            # The free joint, not the kind: what decides whether a prop is baked into the
            # grid is whether physics can move it, which a placement plugin registers as
            # `base_joint`. `kind` names the prop's role and never answered this.
            if not entity.meta.get("base_joint") or not entity.body:
                continue
            if ctx.blackboard.get(f"nav:{entity.name}:handle") is not None:
                continue  # driven, so it is traffic rather than scenery
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, entity.body)
            if bid >= 0 and int(model.body_weldid[bid]) != 0:
                if int(model.body_weldid[bid]) in holdable:
                    continue  # something can take it away: it is not where the run began
                roots.add(int(model.body_weldid[bid]))
        return tuple(sorted(roots))

    def on_reset(self, ctx: SimContext) -> None:
        """The owner's ``on_reset`` ran first (owners flatten before their components), so the body
        is already back at its spawn pose -- read it rather than assuming the configured start."""
        x, y, yaw = self._output.pose(ctx)
        self._state.pos = np.array([x, y], dtype=float)
        self._state.yaw = yaw
        self._last_pose = None
        self._covered = set()  # the goals reported as covered this run (_report_covered)
        self._cover_looked = -math.inf
        self._paced_speed = None  # a run starts as its world says, not as the last one ended
        self._end_look()
        self._aside, self._side, self._chosen = 0.0, 0, None
        self._boxed = None
        self._state.waypoints[0] = (x, y)
        # Built again on the first tick, against this run's world.
        self._core.planner = None
        self._pose_snapshot = (x, y, yaw)
        # First point at which every entity in the document has registered, so `caution.ignore` can
        # name one declared after this mover.
        self._caution.resolve_ignored(ctx)
        # Which things keep the tie rule themselves, by what each mover's navigator declares:
        # every navigator has configured by now.
        self._caution.tie_keepers = {
            thing
            for thing, name in self._caution.owner_names.items()
            if getattr(ctx.blackboard.get(f"nav:{name}"), "keeps_tie_rule", False)
        }
        self._caution.reset()
        self._held_since = None
        if self._sight is not None:
            self._sight.reset()
        self._accum = 0.0
        self._started = bool(self.config.get("autostart", True))
        # Run N must not inherit run N-1's route, nor its completion latch.
        self._commanded = False
        st = self._state
        st.waypoints = np.asarray([(x, y), *self._configured_goals], dtype=float)
        st.dwell = _dwell_list(self._dwell_spec, len(st.waypoints))
        st.loop = bool(self.config.get("loop", False))
        # After the route is rebuilt: the goal index is set against it, and a route a cancel left
        # at one point would otherwise leave the first goal skipped.
        self._core.reset()
        self._core.exact = False
        # The run starts from the configured route's start: its dwell there comes first.
        self._core.wait_at_start()
        # What `status()` and the handle's `pose` answer before the first tick.
        self._core.observe(ctx.sim_time, (x, y), None)
        self._seq.apply(0)
        # Re-plan next tick: a run may make a different set of obstacles present, and a grid
        # carried over from the last one would route around whichever were present then.
        self._plan_pending = True
        self._join_avoidance(ctx)
        if self._avoid is not None:
            self._avoid.ensure_reset(ctx)
        self._output.stop(ctx)

    def pre_step(self, ctx: SimContext) -> None:
        # Ahead of the decimation gate, and only ever true once per run: the route must be
        # planned on the FIRST tick rather than a decimation period later, so that a route the
        # planner cannot solve surfaces at the start of the run instead of whenever the mover
        # happens to first be ticked. One boolean test on the hot path, False ever after.
        if self._plan_pending:
            self._plan_pending = False
            if self.config.get("route_mode", "plan") == "plan":
                self._core.planner = self._planner(ctx, self._state.waypoints)

        # Decimate, before reading anything else: at 20 Hz inside a 500 Hz loop this hook is a float
        # comparison on 24 steps out of 25, and it shares the one thread with the stack under test.
        # A thousandth of a step short still counts: float drift in the summed timesteps would
        # otherwise push a period the timestep divides to the step after it.
        self._accum += ctx.dt
        if self._accum < self._period - 1e-3 * ctx.dt:
            return
        step_dt, self._accum = self._accum, 0.0

        if not self._started:
            return
        if ctx.manual_control and self._output.kinematics != "holonomic":
            return  # the viewer's sliders own the actuators

        x, y, yaw = self._output.pose(ctx)
        self._state.pos = np.array([x, y], dtype=float)
        self._state.yaw = yaw
        # Rebound, never mutated: `NavHandle.pose` reads this from another thread, and a tuple swap
        # is atomic where writing into a shared array is not.
        self._pose_snapshot = (x, y, yaw)

        # Order: plan, then AVOID, then decide whether to stop. Caution run first, against the raw
        # preferred velocity, makes steering impossible: it stops the mover, a stopped mover has no
        # velocity to steer, so the avoidance model sees nothing to shape and two movers meeting
        # head-on stop nose to nose however good the model is. Stopping is the
        # fallback for what steering cannot clear, so it has to judge the steered velocity.
        # The blocker is last tick's, which is what there is: caution runs after the tree, because
        # it has to judge the velocity avoidance produced rather than the raw one. A tick of lag is
        # nothing next to the seconds recovery waits for before it acts.
        self._core.observe(ctx.sim_time, self._state.pos, self._caution.blocker_xy)
        # Beside its route, stepping aside, it passes a goal it walks round by how far along the
        # route it is, not within a radius of it: rejoining past a corner, it does not turn back.
        self._core.beside = self._aside > 0.0
        self._tree.tick()
        if self._core.failure != self._failure_logged:
            self._failure_logged = self._core.failure
            if self._failure_logged:
                logger.warning("navigator %s: %s", self.entity, self._failure_logged)
        if self._state.done and not self._seq.finished:
            self._seq.finish(self._core.failure)
            self._resume_configured_route()

        wanted = self._core.pref_vel
        if float(np.hypot(wanted[0], wanted[1])) < STOPPED:
            # Its own route asks for no speed: a dwell, or a goal reached.
            self._caution.leg_ended()
        if self._sight is not None:
            self._look(ctx, float(self._state.speed))
        if self._avoid is not None:
            preferred = wanted
            entity = ctx.entities.get(self.entity)
            self._ensure_solved(ctx)
            self._avoid.submit(
                self._agent,
                self._state.pos,
                self._velocity(ctx),
                wanted,
                present=bool(entity.present) if entity is not None else True,
            )
            # Where its body faces, which the others can see of where it is going.
            self._avoid.face(self._agent, yaw)
            wanted = self._avoid.result(self._agent)
            model_holds = self._yields and self._avoid.holds(self._agent)
            if self._core.exact:
                # still an agent the others give way to, but it walks the legs it was given
                wanted = preferred

        else:
            model_holds = False

        steering = self._avoid is not None and self._yields and not self._core.exact
        path = self._path_ahead()
        if self._sidestep is not None and not self._yields and not self._core.exact:
            wanted, path = self._step_aside(ctx, wanted, path)
        else:
            # Not stepping aside this tick (an exact route, a model steering): nothing boxes it in.
            self._boxed = None
        # Stepping aside, it is already dealing with what it meets: crossers are not judged ahead.
        self._caution.anticipating = self._aside <= 0.0
        self._caution.pace = self._paced_speed
        # Off its route with no heading free, it stands: the probe slows it at `decel` and holds it
        # once at a crawl, as for a crosser no speed keeps the margin for, the settle after.
        self._caution.stand = self._boxed
        held = self._caution.check(ctx, self._state.pos, 0.0, wanted, path, steering=steering)
        self._report_covered(ctx)
        # Waiting for traffic -- held back by its model, or slowed by its probe to let a crosser go
        # first -- is not being stuck, as a hold of the probe is not (below), by the same rule.
        # Set off by its model from a hold or a push aside, it first turns to look along its way.
        looking = not held and self._looks_first(ctx, wanted, model_holds)
        self._wait(ctx, model_holds or looking or (not held and self._caution.ease is not None))
        if held:
            # Hold: do NOT advance along the path. Whether the progress clock is rebased with it
            # depends on what is in the way. Traffic will move, so waiting for it must never look
            # like being stuck -- that is what would turn "wait for the robot to pass" into "back up
            # and re-route around it". Something that has not moved in `yield_time` will not move,
            # and then the opposite is true: the clock has to run, or recovery can never engage. A
            # mover in a pocket needs it, because the way out is toward the obstacle beside it, so
            # every plan it makes is refused by this same probe until it has backed off.
            #
            # Without `reroute` the clock never runs at all, whatever is in the way: that mover's
            # promise is that being blocked cannot change its path, and a recovery is a change of
            # path -- letting one fire after a while would turn "it stopped" into "it went round",
            # which is the failure this whole layer exists to prevent.
            if not self._caution.reroute or self._caution.yielding(ctx.sim_time):
                self._core.forget_progress()
            self._remember_blockage(ctx)
            # `hold`, not `stop`: time is passing and the mover is still in the scene, so an
            # embodiment that is watched can settle -- a walker stands rather than freezing
            # mid-stride -- and turns toward the way it will leave.
            self._output.hold(ctx, step_dt, wanted)
            self._paced_speed = 0.0
            return

        if looking:
            # Turning to the way it is to go, and looking along it: waiting, as `_wait` counts it.
            self._output.hold(ctx, step_dt, wanted)
            self._paced_speed = 0.0
            return

        self._output.emit(ctx, self._paced(wanted, step_dt), yaw, step_dt)

    def _looks_first(self, ctx, wanted, model_holds: bool) -> bool:
        """Whether a steered mover that perceives, set off by its model from a hold or a push
        aside, stands this tick to turn to the way it is to go and look along it.

        Held or pushed aside by a model that keeps moving a held agent
        (:attr:`~roqsim_nav.avoidance.AvoidanceModel.drifts_held`: ``orca``), a mover drifts as
        the model moves it and faces where it drifts, which can turn its back on what it gave way
        to for longer than its memory; neither its model nor its probe gives way to what it does
        not perceive. So once the model lets it go, it goes only along a way that has been in its
        view for ``perception.reaction``, the time a thing there needs to be perceived: one it has
        not seen along it turns to on the spot, and the time restarts whenever the way leaves the
        view, as a person turns and looks before stepping off. The way is in view where the path
        its body sweeps is: within ``perception.fov`` of its heading less that path's angular half
        width where it would stand short of a thing (:meth:`_in_view_margin`). A way it already
        sees as the model lets it go, it takes at once; having gone along its way, it does not look
        again until its model holds or pushes it again.

        While a thing it perceives comes at it, it does not stand to look: its model, which
        perceives that thing, answers for it. A look that has gone on as long as a person keeps a
        thing in mind (``perception.memory``) becomes a hold, said once as a warning and the event
        ``look_held``: it is a wait like any other (:meth:`_wait`), which ``reroute`` bounds at
        ``yield_time``, and it never walks off along a way it has not seen. Only a mover whose
        output turns it on the spot while it holds
        (:attr:`~roqsim_nav.outputs.NavOutput.turns_in_hold`) looks: one that cannot turn would
        never come to face the way. A mover on its route (not steered), one steered by a model
        that holds a held agent still (``give_way``), one that perceives everything, one with
        nobody near it, and one backing off in a recovery never look."""
        now = float(ctx.sim_time)
        sight = self._sight
        if (
            sight is None
            or self._avoid is None
            or not self._yields
            or self._core.exact
            or not self._output.turns_in_hold
            or not getattr(self._avoid.model, "drifts_held", False)
            or self._core.recovery_active()
        ):
            self._end_look()
            return False
        if float(np.hypot(*self._core.pref_vel)) < STOPPED:
            self._end_look()  # its route asks no speed (a dwell, a goal reached): no set-off
            return False
        if float(np.hypot(wanted[0], wanted[1])) < STOPPED:
            return False  # its model gives no way this tick: nothing to look along yet
        heading = math.atan2(float(wanted[1]), float(wanted[0]))
        off = abs((heading - float(self._state.yaw) + math.pi) % (2.0 * math.pi) - math.pi)
        clear = sight.fov - self._in_view_margin()
        if model_holds or self._pushed(wanted, clear):
            # Held, or pushed aside by its model for someone near: what follows is a set-off.
            self._setting_off, self._seen_since = True, None
            self._looking_since, self._said_held = None, False
            return False
        if not self._setting_off:
            return False
        if self._approached():
            self._looking_since = None
            return False
        in_view = off <= clear
        if self._looking_since is None and in_view:
            self._end_look()  # it sees its way already as the model lets it go: it takes it
            return False
        if not in_view:
            self._seen_since = None
        elif self._seen_since is None:
            self._seen_since = now
        if in_view and now - self._seen_since >= sight.reaction - 1e-9:
            self._end_look()
            return False
        if self._looking_since is None:
            self._looking_since = now
        if now - self._looking_since >= sight.memory - 1e-9 and not self._said_held:
            # As long as a person would look: it stands, as a wait the waiting rule bounds, and
            # says so; it never walks off along a way it has not seen.
            self._said_held = True
            logger.warning(
                "navigator %s: looked %.1f s without seeing along its way; holds",
                self.entity,
                now - self._looking_since,
            )
            ctx.events.emit(self.entity, "look_held", seconds=now - self._looking_since)
        return True

    def _pushed(self, wanted, clear: float) -> bool:
        """Whether its model pushes it aside for someone near: the way the model gives is more than
        ``clear`` (``perception.fov`` less :meth:`_in_view_margin`) off the way its route asks
        for, while a thing it perceives is within its probe's ``lookahead`` plus its width, in any
        direction (a wall alone does not count)."""
        pref = np.asarray(self._core.pref_vel, dtype=float)
        if float(np.hypot(pref[0], pref[1])) < STOPPED:
            return False
        turn = math.atan2(float(wanted[1]), float(wanted[0])) - math.atan2(pref[1], pref[0])
        if abs((turn + math.pi) % (2.0 * math.pi) - math.pi) <= clear:
            return False
        return self._near(lambda xy, v, rel, dist: True)

    def _in_view_margin(self) -> float:
        """The angular half width (rad) of the path the mover's body sweeps where it would stand
        short of a thing: ``atan(avoidance.width / 2 / avoidance.stop_gap)``. A way is in its view
        where it lies within ``perception.fov`` of its heading less this."""
        probe = self._caution
        return math.atan2(0.5 * probe.width, max(probe.stop_gap, 1e-6))

    def _approached(self) -> bool:
        """Whether a thing it perceives comes at it within its probe's ``lookahead`` plus its
        width, in any direction, closing at :data:`~roqsim_nav.caution._CROSSING` or more: then
        its model, which perceives that thing, answers for it, and it does not stand to look."""
        return self._near(lambda xy, v, rel, dist: -float(v @ rel) / dist >= _CROSSING)

    def _near(self, test) -> bool:
        """Whether a thing it perceives within its probe's ``lookahead`` plus its width of it, in
        any direction, passes ``test(xy, v, rel, dist)``."""
        probe = self._caution
        perceived = probe.perceived if probe.perceived is not None else ()
        pos = np.asarray(self._state.pos, dtype=float)
        for thing in perceived:
            seen = probe._motion(thing)
            if seen is None:
                continue
            xy, v = seen
            rel = xy - pos
            dist = float(np.hypot(rel[0], rel[1]))
            if dist < 1e-6 or dist > probe.lookahead + probe.width:
                continue
            if test(xy, v, rel, dist):
                return True
        return False

    def _end_look(self) -> None:
        """Nothing to look for: the state :meth:`_looks_first` keeps, cleared, its way unseen."""
        self._setting_off, self._seen_since = False, None
        self._looking_since, self._said_held = None, False

    def _report_covered(self, ctx) -> None:
        """Say, once per goal and run, that its goal lies inside the body of something standing:
        a warning, and the event ``goal_covered`` with the goal and what covers it. Nothing is
        changed: the goal counts as reached only as any goal does (within its radius, or crossed
        under ``tracker: pure_pursuit``), which a body standing on it may never let it -- a route
        is to place its points clear of what stands.
        Looked at every :data:`_COVER_EVERY` seconds, from what the probe saw; a mover with
        ``avoidance.stop: false`` has a probe that looks at nothing, and reports nothing."""
        now = float(ctx.sim_time)
        st = self._state
        if st.done or not len(st.waypoints) or now - self._cover_looked < _COVER_EVERY:
            return
        self._cover_looked = now
        key = (int(st.goal_idx), tuple(float(v) for v in st.waypoints[st.goal_idx][:2]))
        if key in self._covered:
            return
        by = self._caution.standing_on(ctx, key[1])
        if not by:
            return
        self._covered.add(key)
        logger.warning(
            "navigator %s: goal %d at (%.2f, %.2f) lies inside %s, standing; it counts as reached "
            "only as any goal does, which a body standing on it may never let it",
            self.entity,
            key[0],
            key[1][0],
            key[1][1],
            ", ".join(by),
        )
        ctx.events.emit(self.entity, "goal_covered", goal=list(key[1]), by=by)

    def _wait(self, ctx, waiting: bool) -> None:
        """Rebase the progress clock while the mover waits for traffic its probe does not hold it
        for: held back by its model, eased by its probe for a crosser, or turning to look along a
        way it has not seen along (:meth:`_looks_first`). As for a hold of the probe: without
        ``reroute`` always, since a mover that promised its path is never talked into a recovery;
        with it, for ``yield_time``, after which what it waits for may stand there for good and
        recovery is how it gets round."""
        if not waiting:
            self._held_since = None
            return
        now = float(ctx.sim_time)
        if self._held_since is None:
            self._held_since = now
        if not self._caution.reroute or now - self._held_since < self._caution.yield_time:
            self._core.forget_progress()

    def _paced(self, wanted, dt: float):
        """``wanted`` at the speed the way ahead allows (``avoidance.decel``) and, after a hold,
        rising to it with ``avoidance.tau``. Unchanged for a mover that sets neither.

        What is in its way slows it at once to the speed of a stop short of it, which is already
        at ``decel``; a crosser it lets go first (``avoidance.margin``) slows it at ``decel`` from
        the speed it has."""
        probe = self._caution
        if not probe.enabled or (probe.decel <= 0.0 and probe.tau <= 0.0):
            return wanted
        speed = float(np.hypot(wanted[0], wanted[1]))
        if speed < 1e-9:
            # Standing at a goal, or with nowhere to go: not a hold, so it walks off as it would.
            self._paced_speed = None
            return wanted
        hard = speed if probe.limit is None else min(speed, probe.limit)
        soft = hard if probe.ease is None else min(hard, probe.ease)
        now = self._paced_speed
        if now is None or hard <= now and soft >= hard:
            # Slowing follows the stop the gap ahead allows, which is already at `decel`.
            now = hard if now is None or probe.ease is None else min(hard, now)
        if soft < now:
            now = max(soft, now - probe.decel * dt)
        elif soft > now:
            if probe.tau > 0.0:
                now += (soft - now) * (1.0 - float(np.exp(-dt / probe.tau)))
            else:
                now = soft
        now = min(now, hard)
        self._paced_speed = now
        return np.asarray(wanted, dtype=float) * (now / speed)

    def _step_aside(self, ctx, wanted, path):
        """``(wanted, path)`` for a mover on its route that steps aside round what stands in it.

        What stands in its route, or would be passed closer than ``sidestep.clearance``, as soon as
        it would reach ``sidestep.onset`` at its speed -- standing, coming the other way (met
        sooner), or going its way slower than it -- has it take, every 0.1 s, the heading with the
        freest way: of the headings within 90 degrees of its route's, every 15 degrees, each looked
        along by the probe's corridor as far as it can see, the one that brings it nearest a point
        ``back`` metres on along its route, as the heading of the freest way does for a
        pedestrian. A heading that would take it more than ``sidestep.max`` from its route is not
        taken, and each is looked along with ``sidestep.clearance`` more each side, the gap it
        keeps from what it passes. Once it has chosen a side it keeps to it, and takes the other
        only where nothing on its own is free; someone coming the other way it passes on the side
        away from them, and on its right when they are on its line, as they do. With nothing in
        the way, a mover that stepped aside walks back to its route, toward that point, keeping
        ``sidestep.clearance`` from what it passes off the route: what is within it on the way back
        has it take the freest heading toward its route.
        A mover crossing its route is waited for, as before; with no heading free, it walks its
        route and the probe stands it before what is in it, and off its route, where that would
        pass someone standing closer than the clearance, it stands where it is. A goal it walks
        round beside its route counts as passed once it is past it along the route. The route is
        left and rejoined as events (``sidestep``, ``sidestep_back``), with the offset.
        """
        self._boxed = None
        speed = float(np.hypot(wanted[0], wanted[1]))
        if speed < 1e-9 or not path:
            return wanted, path
        st, probe, side = self._state, self._caution, self._sidestep
        pos = np.asarray(st.pos, dtype=float)
        anchor = tuple(st.path[max(0, st.path_idx - 1)])[:2] if st.path else tuple(pos)
        route = [np.asarray(anchor, dtype=float), *(np.asarray(p, dtype=float) for p in path)]
        proj, offset, k, along = _project(pos, route)
        heading = float(np.arctan2(along[1], along[0]))
        now = float(ctx.sim_time)
        # `onset` is taken at its own pace: what comes the other way is met sooner, and looked
        # for as many seconds ahead as `onset` is at its speed.
        horizon = side["onset"] / speed
        reach = side["onset"] + probe.horizon * speed
        # What it would pass closer than `clearance` is in its way to step round.
        wide = probe.width + 2.0 * side["clearance"]
        _, _, things = probe._ahead(ctx, proj, heading, route[k + 1 :], reach, now, width=wide)
        in_way = [t for t in things if _in_way(t, speed, horizon)]
        # Toward a point `back` on along its route, but not past the end of the leg it is on:
        # round a corner, a point beyond it would have it cut the corner.
        target = _along_route(route[: k + 2], k, proj, side["back"])
        if in_way:
            chosen = self._choose(ctx, pos, heading, offset, target, speed, now, in_way, along)
            if chosen is None:
                # With no heading free it walks its route, and the probe stands it before what is
                # in it; off its route, where that would pass someone standing closer than the
                # clearance it keeps -- someone else standing aside -- it stands where it is.
                if self._aside > 0.0:
                    way = float(np.arctan2(wanted[1], wanted[0]))
                    _, _, on = probe._ahead(ctx, pos, way, path, reach, now, width=wide)
                    standing = [
                        p
                        for t in on
                        if math.hypot(t["v_lat"], t["v_along"]) < _CROSSING
                        and _in_way(t, speed, horizon)
                        for p in t["points"]
                    ]
                    self._boxed = standing or None
                return wanted, path
            if self._aside == 0.0:
                ctx.events.emit(self.entity, "sidestep", at=[float(pos[0]), float(pos[1])])
            self._aside = max(self._aside, abs(offset), 1e-3)
            return np.array([np.cos(chosen), np.sin(chosen)]) * speed, None
        if self._aside > 0.0 and abs(offset) > 0.05:
            to = target - pos
            dist = float(np.linalg.norm(to))
            self._aside = max(self._aside, abs(offset))
            if dist <= 1e-9:
                return wanted, None
            # Back to its route it keeps the clearance it kept stepping aside: what stands beside
            # the way back, off its route -- someone else still standing aside -- is passed as
            # what stands in its route is, on the freest heading toward the same point, and on
            # the side of its route: the way back is toward it.
            back = float(np.arctan2(to[1], to[0]))
            _, _, things = probe._ahead(ctx, pos, back, None, reach, now, width=wide)
            beside = [t for t in things if _in_way(t, speed, horizon)]
            if beside:
                toward = -1 if offset > 0.0 else 1
                chosen = self._choose(
                    ctx, pos, heading, offset, target, speed, now, beside, along, own=toward
                )
                if chosen is not None:
                    return np.array([np.cos(chosen), np.sin(chosen)]) * speed, None
            return to / dist * speed, None
        if self._aside > 0.0:
            ctx.events.emit(self.entity, "sidestep_back", offset=round(self._aside, 3))
            self._aside = 0.0
            self._side = 0
        return wanted, path

    def _choose(self, ctx, pos, heading, offset, target, speed, now, in_way, along, own=None):
        """The heading to step aside on, chosen again every :data:`_CHOOSE_EVERY` seconds; ``own``
        as for :meth:`_freest`."""
        last = self._chosen
        if last is not None and now - last[0] < _CHOOSE_EVERY:
            return last[1]
        # Someone coming the other way is passed on the side away from them, or on its right
        # where they are on its line: both do, so neither steps into the other's way.
        oncoming = [t for t in in_way if t["v_along"] < -_CROSSING]
        prefer = 0
        if oncoming:
            rel = min(oncoming, key=lambda t: t["dist"])["xy"] - pos
            # where they are across its route from where it is, left of it positive
            across = float(along[0] * rel[1] - along[1] * rel[0])
            prefer = 1 if across < -_ON_LINE else -1
        chosen = self._freest(ctx, pos, heading, offset, target, speed, now, prefer, own)
        self._chosen = (now, chosen)
        return chosen

    def _freest(
        self,
        ctx,
        pos,
        heading: float,
        offset: float,
        target,
        speed: float,
        now: float,
        prefer=0,
        own=None,
    ):
        """The heading with the freest way within 90 degrees of ``heading`` and ``sidestep.max`` of
        the route, toward ``target``; ``None`` where none is free.

        Of the side it has chosen, or else of ``prefer`` (left 1, right -1, 0 either), only where
        none on that side or straight on is free the other side's. ``own`` is a side to turn to
        that is not chosen: the way back to its route, which leaves the side it stepped to as it
        was."""
        probe, side = self._caution, self._sidestep
        reach = max(side["onset"], probe.lookahead, probe.horizon * speed)
        goal = float(np.arctan2(target[1] - pos[1], target[0] - pos[0]))
        side_given = own is not None
        own = own if side_given else (self._side or prefer)
        costs = []
        for step in range(-6, 7):
            turn = np.deg2rad(15.0 * step)
            alpha = heading + turn
            # where it takes it across the route, left of it positive, by when it chooses again
            lateral = offset + float(np.sin(turn)) * speed * _CHOOSE_EVERY
            if abs(lateral) > side["max"] and abs(lateral) > abs(offset):
                continue
            _, _, things = probe._ahead(
                ctx, pos, alpha, None, reach, now, width=probe.width + 2.0 * side["clearance"]
            )
            # How far it can go this way before it meets what is in it: what comes toward it
            # meets it sooner.
            free = min(
                (t["dist"] * speed / (speed - min(t["v_along"], 0.0)) for t in things),
                default=reach,
            )
            if free <= probe.stop_gap + _ROOM:
                continue
            cost = reach**2 + free**2 - 2.0 * reach * free * np.cos(alpha - goal)
            cost += 1e-6 * step  # a tie goes to the right
            costs.append((cost, step, alpha))
        # It keeps to its side: the other only where nothing on its own, or straight on, is free.
        mine = [c for c in costs if c[1] * own >= 0] or costs
        if not mine:
            return None
        _, step, best = min(mine)
        if step != 0 and not side_given:
            self._side = 1 if step > 0 else -1
        return best

    def _path_ahead(self):
        """The route ahead as world xy points, the next first, for the probe to lay its corridor
        along; ``None`` while a steering model shapes the velocity, which then is the way ahead."""
        if self._avoid is not None and self._yields and not self._core.exact:
            return None
        st = self._state
        if not st.path:
            return None
        # The path runs to the current goal; past it, the route goes on to the goals after it.
        later = [tuple(w)[:2] for w in st.waypoints[st.goal_idx + 1 :]]
        return [tuple(p)[:2] for p in st.path[st.path_idx :]] + later

    def _remember_blockage(self, ctx) -> None:
        """Under ``avoidance.reroute``, mark what stopped us and plan around it.

        Only when asked for: the default is to hold position and keep the path, because a mover that
        re-routes has changed the trajectory an experiment may have been holding fixed.

        Dropping ``path`` is what makes the mark take effect -- the behaviour tree re-plans whenever
        there is no path, and the next plan is the one that sees the mark. The mover still holds this
        tick; it leaves on the next one, along a route that goes round.
        """
        probe = self._caution
        if not probe.reroute or not probe.blocker_points:
            return
        planner = self._core.planner
        if planner is None:
            return  # nothing to route around with: straight legs, and caution is the only answer
        expires = float(ctx.sim_time) + probe.forget_after
        # EVERY point, not just the nearest: a thing in the corridor reports points across it as
        # far as it spans it, so a wall in front produces several spread along it, and marking the
        # lot outlines how far the obstacle reaches across the way. Marking only the nearest point leaves a disc narrower than the
        # thing it stands for -- the next plan rounds the disc, drives into the same wall half a
        # metre along, and reports a point already inside the mark, so nothing new is learnt and the
        # mover holds there for good.
        fresh = [
            planner.add_blockage(p, probe.blockage_radius, expires) for p in probe.blocker_points
        ]
        if any(fresh):
            self._state.path = None
            self._state.path_idx = 0

    def _resume_configured_route(self) -> None:
        """After a commanded route finishes, go back to the route the world configured.

        A patrolling opponent that is sent somewhere should resume patrolling when it gets there,
        rather than standing wherever the last goal left it -- which is what the pedestrian stack
        does, and is the sensible behaviour for a cart on a loop too. The completion latch is
        left alone: the caller that sent the route still has to be able to observe its arrival, and
        restoring the patrol clears ``done``.
        """
        if not self._configured_goals or self._commanded is False:
            return
        self._commanded = False
        self._core.exact = False
        st = self._state
        st.waypoints = np.asarray([tuple(st.pos), *self._configured_goals], dtype=float)
        st.dwell = _dwell_list(self._dwell_spec, len(st.waypoints))
        st.loop = bool(self.config.get("loop", False))
        self._core.reset()

    def _select_goal_endpoints(self) -> None:
        """Which goal endpoints this mover declares, and each one's action name.

        The two nav2 endpoints take one list of points either way, and a single goal is a one-element
        list; they exist as separate endpoints only because a ROS client picks an action type, and
        nav2 has two.

        ``start_route`` releases the configured route, and is its own endpoint with its own type
        rather than an empty nav2 goal: an empty ``NavigateThroughPoses`` is a malformed goal to
        every nav2 client, and giving it a meaning here alone would make the same message mean two
        things. Its ROS action is served only for a mover that has a configured route, since without
        one there is nothing it could release; a transport that wires every endpoint gets the
        endpoint anyway, and the refusal from :meth:`start`.

        Each command returns the sequence number of what it queued, and ``route_status`` (``out``)
        and ``cancel_route`` (a command) carry what :meth:`status` and :meth:`cancel` do, off ROS: a
        client over the control socket follows a route by its sequence number, as an in-process
        caller does.

        ``goal_endpoint: false`` declares none, so a bridge needs no handler -- and therefore no
        nav2_msgs -- for a mover that is only ever commanded in-process. Declaring an endpoint no
        handler serves is a hard error at bridge start-up, by design, so this is not a formality.
        """
        cfg = self.config
        wanted = cfg.get("actions") or self.ACTIONS
        served = [a for a in self.ACTIONS if cfg.get("goal_endpoint", True) and a in wanted]
        self.goal_actions = [a for a in served if a != "start_route"]
        self.serves_start_route = "start_route" in served
        self.serves_goals = bool(cfg.get("goal_endpoint", True))
        names = cfg.get("action_names") or {}
        self._action_hints = {
            a: {"action": self.ACTIONS[a], "name": names.get(a) or a} for a in served
        }

    # Commands, so every goal is applied, in order. The navigation action handlers go through the
    # thread-safe NavHandle instead (send_goals, start, cancel below), which returns the route's
    # sequence number at once.
    @endpoint.command(
        name="{item}",
        each="goal_actions",
        ros2=lambda self, action: self._action_hints[action],
    )
    def goal(self, action: str, poses: list[tuple[float, ...]]) -> int:
        """Replace the route with these points and run it; returns its sequence number.

        Args:
            poses: the route, each point (x, y) in world metres; a trailing yaw is accepted and
                not used
        """
        route = [(float(p[0]), float(p[1])) for p in poses]
        if not route:
            raise ValueError(_NO_GOALS.format(entity=self.entity))
        seq = self._seq.next()
        self._apply_goals(route, seq)
        return seq

    @endpoint.command(
        when="serves_start_route",
        ros2=lambda self: self._action_hints["start_route"] if self._configured_goals else None,
    )
    def start_route(self) -> int:
        """Release the configured route; returns its sequence number, the live one once it runs."""
        if not self._configured_goals:
            raise ValueError(_NO_ROUTE.format(entity=self.entity))
        if self._started:
            return self._seq.applied
        seq = self._seq.next()
        self._apply_start(seq)
        return seq

    @endpoint.out(when="serves_goals", ros2=None)
    def route_status(self) -> RouteStatus:
        """The route in hand: sequence applied, finished, goals and distance left, and the error a
        route that ended short of its goals finished with."""
        return RouteStatus(*self.status())

    @endpoint.command(when="serves_goals", ros2=None)
    def cancel_route(self) -> int:
        """Stop where it stands; returns the cancel's sequence number."""
        seq = self._seq.next()
        self._apply_cancel(seq)
        return seq

    def radius(self, ctx) -> float:
        """This mover's footprint radius: configured, or MEASURED from its own geometry.

        Measured by default, because a declared one is a number a world has to get right about a
        robot it did not build -- and getting it wrong is quiet. An mpo_500 is 0.64 m across the
        diagonal; declaring the 0.35 that looks right makes the avoidance model believe two of them
        clear at 0.70 m when they need 1.29, and they grind past each other in contact for the
        whole pass. The model already computes this for the caution probe, so the default costs
        nothing and cannot be wrong.
        """
        if self._radius is None:
            # `geom_xpos` is only refreshed by a forward pass, and this runs during `on_reset` --
            # after the owner has written the body's new pose but before anything has stepped.
            # Measuring without this reads the PREVIOUS positions: a walker's skeleton still parked
            # where the model compiled it, which comes out as a 4.2 m radius and is then cached for
            # the run.
            mujoco.mj_forward(ctx.model, ctx.data)
            configured = self.config.get("radius")
            self._radius = (
                float(configured)
                if configured is not None
                else self._caution.footprint_radius(ctx, self._state.pos)
            )
        return self._radius

    def _join_avoidance(self, ctx) -> None:
        """Join the world's avoidance model, once every plugin has configured. Idempotent.

        Deferred to ``on_reset`` rather than done in ``configure`` so that a mover declared before
        another still shares its model: the first to arrive creates it, and order does not decide
        who gets one.
        """
        if self._agent != NO_AGENT:
            return
        # EVERY mover joins, including one that never gives way. Opting out of yielding is not
        # opting out of existing: a mover the others cannot see is one they drive into, and
        # "one stops, the other goes around it" needs the stopping one to be there to go around.
        self._avoid = ctx.blackboard.get(SERVICE_KEY)
        if self._avoid is None:
            return  # nobody in this world asked for avoidance at all
        cfg = self.config
        self._agent = self._avoid.add_agent(
            self.entity,
            radius=self._agent_radius(ctx),
            max_speed=float(cfg.get("max_speed", max(1.0, 2.0 * self._state.speed))),
            # Apparatus yields; the subject does not. Opting out still occupies an agent, so others
            # go round this mover -- it simply never gives way itself, which is what keeps a
            # strictly reproducible opponent reproducible.
            yields=self._yields,
            params=cfg.get("params") or {},
        )
        if self._yields:
            # What it never stops for, it never gives way to either.
            for name in self._caution.ignore:
                self._avoid.exclude(self._agent, name)

    def _agent_radius(self, ctx) -> float:
        """This mover's disc to the avoidance model: the world's ``avoidance.agent_radius``, or the
        one its embodiment declares for avoidance (:attr:`NavOutput.agent_radius`: a walker's is a
        person's, whatever footprint it plans with), or else its ``radius`` or measured footprint
        (:meth:`radius`, the planner's)."""
        written = (self.config.get("avoidance") or {}).get("agent_radius")
        if written is not None:
            return float(written)
        declared = getattr(self._output, "agent_radius", None)
        if declared is not None:
            return float(declared)
        return self.radius(ctx)

    def _ensure_solved(self, ctx) -> None:
        """Make sure this step's avoidance solve has happened, whoever gets here first."""
        ensure = getattr(self._avoid, "ensure_solved", None)
        if ensure is not None:
            ensure(ctx)

    def _velocity(self, ctx) -> np.ndarray:
        """Ground-truth planar velocity, for the avoidance model's reciprocity.

        Read from the model rather than from the last command: reciprocal avoidance works because
        agents react to what the others are *doing*, and a mover reporting its intention instead
        would be avoided as though it had already achieved it -- which is how a pair of them end up
        both giving way to a manoeuvre neither has made.
        """
        if self._bid < 0:
            return np.zeros(2)
        if int(ctx.model.body_mocapid[self._bid]) >= 0:
            # A body whose pose is written has no velocity of its own in MuJoCo: its twist reads
            # zero however fast it goes, so it is measured from where it has been instead.
            now, pos = float(ctx.sim_time), np.asarray(self._state.pos, dtype=float).copy()
            last, self._last_pose = self._last_pose, (now, pos)
            if last is None or now - last[0] <= 0.0:
                return np.zeros(2)
            dt = now - last[0]
            limit = float(self.config.get("max_speed") or max(1.0, 2.0 * self._state.speed))
            if float(np.linalg.norm(pos - last[1])) > 2.0 * limit * dt + 0.05:
                # Further than it can move in a tick: placed elsewhere (a presence change, a
                # scenario's placement), not moving; measured afresh from where it is now.
                return np.zeros(2)
            return (pos - last[1]) / dt
        twist = body_twist(ctx.model, ctx.data, self._bid)
        return np.array([twist.linear[0], twist.linear[1]], dtype=float)

    # -- runtime control -----------------------------------------------------------------------
    # Every method here may be called from any thread. None of them touches `model`/`data`: they
    # stamp a sequence number and marshal the actual change onto the physics thread with `ctx.post`,
    # which is the substrate's single-writer rule.
    @property
    def keeps_tie_rule(self) -> bool:
        """Whether this mover keeps the tie rule of the crosser model (``docs/plugins.rst``, "A
        crosser seen coming"): it perceives (``perception``), looks out for what crosses its way
        (``avoidance.stop``), judges a crosser at a ``margin`` and is steered by no model, which
        would judge what crosses in its place, so it waits at a tie for one on its right. Another
        mover takes the right of way at a tie only from such a mover; a walker on its route keeps
        the rule, a scripted robot does not."""
        probe = self._caution
        return bool(
            self._sight is not None
            and not self._yields
            and probe is not None
            and probe.enabled
            and probe.margin > 0.0
        )

    @property
    def started(self) -> bool:
        """Whether the configured route is running. ``autostart: false`` holds it until started."""
        return self._started

    def start(self) -> int:
        """Release a route that was armed but held (``autostart: false``).

        Starting an already-running route is a no-op that returns the live sequence, so a caller can
        trigger unconditionally without having to know whether it already ran.

        A mover configured with no route has nothing to release, and is refused like an empty
        ``send_goals``: returning the live sequence would read as an arrival that never happened.
        """
        if not self._configured_goals:
            raise ValueError(_NO_ROUTE.format(entity=self.entity))
        if self._started:
            return self._seq.applied
        seq = self._seq.next()
        self._ctx.post(lambda ctx: self._apply_start(seq))
        return seq

    def send_goals(self, goals, exact: bool = False) -> int:
        """Replace the route with ``goals`` and run it. Returns its sequence number immediately.

        ``exact``: the route is walked as given -- straight legs between its points, the planner not
        asked, the avoidance model's steering not applied (its forward probe still stops the mover),
        no recovery, no corner cut by the tracker, each point passed where its leg ends and the last
        stopped at within 1 cm rather than at ``arrival_radius``
        (:meth:`~roqsim_nav.behavior.NavCore.follow_exact`). For a caller that has checked the
        legs itself, as a footprint way (:mod:`roqsim_nav.lattice`) is checked: a planned, steered
        or cut leg would leave the way that was checked. It holds for this route only. A mover a
        model steers says once, as a warning, that the model does not steer it on such a route."""
        route = [tuple(float(v) for v in g)[:2] for g in goals]
        if not route:
            raise ValueError(_NO_GOALS.format(entity=self.entity))
        seq = self._seq.next()
        exact = bool(exact)
        self._ctx.post(lambda ctx: self._apply_goals(route, seq, exact))
        return seq

    def cancel(self) -> int:
        """Stop where it stands. The configured route is not resumed -- a cancel is not an arrival."""
        seq = self._seq.next()
        self._ctx.post(lambda ctx: self._apply_cancel(seq))
        return seq

    def status(self) -> tuple[int, bool, int, float, str]:
        """``(applied sequence, finished, goals remaining, distance remaining, error)``.

        ``error`` is ``""`` unless the route finished without reaching every goal: a goal the planner
        found no path to ends the route there, and one given up on after ``max_recovery`` recoveries
        is skipped and reported when the route ends. Either way the caller sees a failure, never an
        arrival.

        Read without a lock: every field is a plain value latched on the physics thread, and a caller
        that sees a half-updated pair polls again a moment later.
        """
        if self._seq.finished:
            # Nothing remains OF THE ROUTE that finished. The mover may well be busy again -- it
            # resumes its configured patrol on arrival -- but reporting that patrol's remaining
            # goals to a caller polling for its own completion would answer a different question.
            return self._seq.applied, True, 0, 0.0, self._seq.error
        goals_left, dist_left = self._core.remaining()
        return self._seq.applied, False, goals_left, dist_left, ""

    # -- applied on the physics thread -----------------------------------------------------------
    def _apply_start(self, seq: int) -> None:
        self._started = True
        self._seq.apply(seq)

    def _apply_goals(self, route, seq: int, exact: bool = False) -> None:
        x, y, _yaw = self._output.pose(self._ctx)
        st = self._state
        st.waypoints = np.asarray([(x, y), *route], dtype=float)
        # A commanded route is a one-off goal sequence, not the configured patrol, so
        # it carries no dwell -- and clearing it also keeps `dwell` the same length as
        # `waypoints`, which `goal_idx` indexes both of.
        st.dwell = None
        st.loop = False  # a commanded route runs once; looping is a property of the configured one
        self._commanded = True
        self._core.reset()
        self._core.exact = exact
        if exact and self._yields and not self._warned_exact:
            # Once: a route sent exact is walked as given, so the model the world asks to steer
            # this mover is not applied to it for that route.
            self._warned_exact = True
            logger.warning(
                "navigator %s: a route sent exact is walked as given, so its avoidance model "
                "%r does not steer it on that route; only its probe stops it",
                self.entity,
                (self.config.get("avoidance") or {}).get("steer"),
            )
        self._caution.reset()
        self._paced_speed = None  # a new route starts as one never held, as its probe does
        self._started = True
        self._seq.apply(seq)

    def _apply_cancel(self, seq: int) -> None:
        x, y, _yaw = self._output.pose(self._ctx)
        self._state.waypoints = np.asarray([(x, y)], dtype=float)
        self._state.dwell = None
        self._core.reset()
        self._core.exact = False
        self._state.done = True
        self._output.stop(self._ctx)
        self._seq.apply(seq)
        self._seq.finish()

    def shutdown(self, ctx: SimContext) -> None:
        if self._output is not None:
            self._output.stop(ctx)
