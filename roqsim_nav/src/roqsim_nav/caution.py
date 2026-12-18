"""Stopping for what the planner cannot see.

The planner's grid holds the world's **static walls and nothing else** -- the robot under test, a
pedestrian, another navigated prop are all deliberately absent from it, because a grid rasterized
once cannot represent something that moves. So a mover following a planned path needs a second,
faster layer that looks where it is actually going.

The invariant, and it is the complement of the grid's:

    **Caution sees exactly what the planner cannot.** A geom counts when it belongs to neither the
    mover itself nor to static geometry -- that is, when its body has degrees of freedom or is a
    mocap body. Those are precisely the bodies :func:`~roqsim_nav.obstacles.wall_polygons` refuses
    to rasterize. A wall ahead at a corner is the planner's problem and never this layer's, or a
    mover would stop dead every time its path hugged one.

The response is to **stop** by default. A stopped mover is still on its path and resumes on the
waypoint it was heading for; a re-routing one has quietly changed the trajectory an experiment was
holding fixed, so which of the two you want is the experiment's call and ``reroute`` is where you
say it.

``reroute`` records the blocker's position and plans around it. What makes that more than
a re-plan of the same path is that the record **persists and decays**: the planner's grid is static,
so a mover that merely re-planned would compute the identical path and drive back into the same
obstacle. A remembered blockage is temporary on purpose -- an obstacle that moved on must stop being
a wall, or a mover would inherit a map of everything that ever got in its way.

**What is in the way is judged against the body, filled in, every tick.** The probe looks at the
corridor the mover's body is about to occupy (:meth:`CautionProbe._ahead`): ``width`` across, from
its body's front to ``lookahead`` beyond it, from the bottom of its body to its top, laid along the
path it is about to walk -- bent where the path turns, not straight along its heading. A thing that
moves counts when any of its geoms, visual ones included, reaches up into the mover's own obstacle
band (``obstacle_height``, the band its planner rasterizes walls in): a robot's tower is part of the
robot, and what sees the tower sees the whole robot, while a mat the mover walks over is not in its
way. Where it is in the corridor is where its body is -- its collidable geoms, each taken by its
extent along the corridor's axes: a robot's base, lower than the band's floor; a walker's legs and
hips, not its swinging arms. A thing nothing of which collides is where its visible geoms are.
What is in the way is what reaches past the body's front: a thing already inside the body that
reaches past it is in the way at once, and one beside the body -- a walker abreast, a shoulder
touching -- is not.
What the mover holds (a body an active weld or connect ties to one of its own) is never in its way.
A mover that perceives (:mod:`roqsim_nav.perception`) has its navigator tell the probe what it
perceives every tick (:attr:`CautionProbe.perceived`): what it does not perceive is not in its way,
unless it already reaches into its body.

Because the same corridor decides holding and setting off, a held mover sets off only once nothing
that moves reaches into it, with at least the clearance it stops for.

Cost matters here, because this runs on the same thread as everything else: per tick it is one
vectorised pass over the geoms of what moves for each leg of the corridor, and none at all when the
mover is not moving.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from roqsim import raycast
from roqsim.presence import entity_geoms, subtree_geom_ids

from .control import STOPPED

#: The probe's own tuning, as it appears in a navigator's ``avoidance:`` block. Named so the
#: navigator can tell a probe setting from one of the three capabilities and refuse a typo in
#: either, rather than silently accepting a key nothing reads.
_TUNING = (
    "lookahead",
    "width",
    "horizon",
    "decel",
    "stop_gap",
    "wait_gap",
    "tau",
    "clear_time",
    "yield_time",
    "forget_after",
    "blockage_radius",
    "ignore",
    "margin",
)

#: Keys nothing reads, each with why: a world that sets one is refused with this, rather than having
#: it silently ignored.
RETIRED = {
    "rays": "the probe fills its corridor in rather than sampling it, so there is no ray count to set",
    "height": "the probe looks at the whole height of the mover's body and counts what reaches into "
    "its obstacle_height band, so there is no one height to set",
}

#: How many legs of the path ahead the corridor follows at most.
_MAX_LEGS = 4

#: Where across the corridor, as fractions of its half width, a thing in it reports points.
_ACROSS = np.linspace(-1.0, 1.0, 5)

#: Slower than this across the corridor, a thing in it is standing or moving along it, not crossing;
#: slower than this at all, a thing is standing, and not judged as a crosser ahead: the model's
#: limit speed (:meth:`CautionProbe._anticipate`).
_CROSSING = 0.05

#: How far back a thing's velocity is measured: its own parts move as it walks (a walker's legs),
#: and a velocity taken over one tick would read a stride as a dash.
_VELOCITY_WINDOW = 0.3

#: What moves along the mover's way at least this share of its speed is going away as fast as the
#: mover comes, and is not in its way: walkers side by side, or one a step behind another.
_ALONG = 0.8


def subtree_geoms(model, body_id: int) -> set[int]:
    """Every geom of ``body_id`` and its descendants.

    A mover's footprint is its root body's subtree: a robot is a base link plus wheels plus sensor
    mounts, and a footprint of its root alone would leave its wheels outside it.
    """
    return set(subtree_geom_ids(model, body_id))


def is_dynamic_body(model, body_id: int) -> bool:
    """Whether this body is something the planner's grid could not have contained.

    The two ways to move in MuJoCo without being a wall: carry degrees of freedom (a robot, a free
    prop), or be a mocap body written each step (a walker's limb, a navigated prop).
    """
    return int(model.body_weldid[body_id]) != 0 or int(model.body_mocapid[body_id]) >= 0


class CautionProbe:
    """A forward clearance check over the corridor a mover is about to occupy.

    ``lookahead`` is how much clear corridor it needs ahead of its body, ``width`` the corridor's
    width (normally the mover's footprint plus the clearance it keeps). ``clear_time`` is how long
    the way must stay clear before moving off again, so a robot crossing tangentially does not make
    the mover stutter forward into its path.
    """

    def __init__(self, config: dict | None = None):
        cfg = config or {}
        # Set by the navigator from its `avoidance: {stop: ...}`, not written in a world directly.
        self.enabled = bool(cfg.get("enabled", True))
        self.reroute = bool(cfg.get("reroute", False))
        self.lookahead = float(cfg.get("lookahead", 1.2))
        #: Width of the corridor. It is deliberately NOT the mover's measured footprint: this width
        #: also decides how early the mover stops for traffic, so deriving it from geometry would
        #: mean a wider robot silently acquiring more cautious manners, and on a base of half a
        #: metre's radius it turns encounters that resolve by steering into stand-offs. Set it to
        #: the body plus the clearance the mover should keep.
        self.width = float(cfg.get("width", 0.6))
        #: The mover's own obstacle band, the declaration its planner rasterizes walls in: a thing
        #: is in its way when any of its geoms reaches above the band's floor.
        band = cfg.get("band") or (0.1, 1.8)
        self.band = (float(band[0]), float(band[1]))
        self.clear_time = float(cfg.get("clear_time", 0.5))
        #: How far ahead it looks, in seconds at its speed: the reach is ``max(lookahead, horizon x
        #: speed)``. 0 keeps the reach at ``lookahead``.
        self.horizon = float(cfg.get("horizon", 0.0))
        #: The speed follows the gap ahead: it is never more than that of a stop at this rate
        #: (m/s²) short of what is in the way, so it slows on that stop's curve from as far out as
        #: it needs. Something that appears inside that stopping distance, or a crosser that stops
        #: being passable, drops the speed to what the gap then allows within a tick. 0 holds at
        #: once for whatever is within the reach, and walks at full speed otherwise.
        self.decel = float(cfg.get("decel", 0.0))
        #: With ``decel``: the gap at which it stands behind something standing or coming the other
        #: way, and short of a mover crossing ahead (``wait_gap``, default ``stop_gap``).
        stop_gap = cfg.get("stop_gap")
        self.stop_gap = 0.3 if stop_gap is None else float(stop_gap)
        wait_gap = cfg.get("wait_gap")
        self.wait_gap = self.stop_gap if wait_gap is None else float(wait_gap)
        #: Setting off after a hold, the speed rises to the set speed with this time constant (s).
        #: Read by the navigator, which paces the speed.
        self.tau = float(cfg.get("tau", 0.0))
        #: With ``decel``: the speed the gap ahead allows this tick (m/s), or ``None`` for any.
        self.limit: float | None = None
        #: With ``decel``: the least gap (m, edge to edge, both bodies as discs) it lets a thing
        #: crossing its way come, as predicted from both their motions (:meth:`clearance`): it goes
        #: first only with that much to spare, and otherwise slows, at ``decel``, to keep it. 0
        #: judges a crosser only once it is in the corridor, and goes first by who reaches the
        #: crossing first.
        self.margin = float(cfg.get("margin", 0.0))
        #: With ``margin``: the speed it slows to, at ``decel``, for a crosser it lets go first, this
        #: tick (m/s), or ``None`` for any. Read by the navigator, which paces the speed.
        self.ease: float | None = None
        #: Whether it judges crossers ahead this tick (``margin``): set by its navigator, which
        #: leaves it off while the mover steps aside, when what it meets is already its business.
        self.anticipating = True
        #: The speed its navigator is pacing it at, set before each check, or ``None``.
        self.pace: float | None = None
        #: Points of what the mover is to stand for where it is, set by its navigator each tick (a
        #: walker stepped aside with no heading free); ``None`` for none. Slowed at ``decel`` and
        #: held once at a crawl, as for a crosser no speed keeps the margin for; held at once
        #: without ``decel``.
        self.stand: list | None = None
        #: Each thing's radius in the plane, measured the first time it is looked at in a run.
        self._radius_of: dict[int, float] = {}
        #: The path of the last :meth:`check`, which the model lays the mover's way along.
        self._path = None
        #: ``(sim time, *_moving())`` of the tick last looked at.
        self._tick: tuple | None = None
        #: How long a blockage is treated as traffic that will clear. While the mover is inside
        #: this window it holds AND its progress clock is rebased, so waiting for a robot to pass
        #: never talks it into a recovery. Past it, the blockage is treated as something that is not
        #: going to move, the clock runs, and recovery becomes reachable -- which is the only way out
        #: of a pocket whose exit the mover must drive toward an obstacle to reach.
        self.yield_time = float(cfg.get("yield_time", 3.0))
        #: `reroute` only: how long a remembered blockage keeps steering the planner away. Long
        #: enough to get round what is there, short enough that a mover forgets an obstacle which
        #: has since moved on rather than treating the world as permanently narrower.
        self.forget_after = float(cfg.get("forget_after", 5.0))
        #: Radius of the disc a remembered blockage marks out, defaulting to the corridor's own
        #: half width -- a mark as wide as the gap the mover just failed to fit through.
        radius = cfg.get("blockage_radius")
        self.blockage_radius = self.width / 2.0 if radius is None else float(radius)
        self.ignore = tuple(cfg.get("ignore") or ())
        self._own: set[int] = set()
        self._footprint: set[int] = set()
        self._ignored: set[int] = set()
        self._resolved = False
        self._radius: float | None = None
        self._clear_since: float | None = None
        self._blocked_since: float | None = None
        self._was_blocked = False
        #: The mover's own geoms, as an array; which of them collide is read when it runs, because
        #: presence switches a geom's collision off and on at runtime.
        self._body = np.zeros(0, dtype=int)
        #: Geoms of everything else that moves and is not ignored, and for each the thing it belongs
        #: to (an entity, or the root body of what is no entity): what the corridor looks for. Built
        #: on first use, after ``ignore`` is resolved.
        self._others: np.ndarray | None = None
        self._owner: np.ndarray | None = None
        self._entity_of: dict[int, int] = {}
        #: The root body of each thing, where its velocity is measured, and where each thing that
        #: moves was: thing -> [(t, xy), ...].
        self._owner_body: dict[int, int] = {}
        self._track: dict[int, list] = {}
        #: The mover's body's extent in the frame of its root body (lo, hi), measured the first time
        #: it looks and kept (:meth:`_front_along`).
        self._front: tuple | None = None
        self._root: int | None = None
        #: Last verdict, for status reporting and tests.
        self.blocked = False
        #: The distance from the mover's front to the nearest thing in its corridor along its path,
        #: of the last :meth:`check`, or ``None`` when nothing is within its reach.
        self.gap: float | None = None
        #: World xy of the NEAREST thing in the way of the last :meth:`check`, or ``None``. What
        #: recovery backs away from -- without it a wedged mover reverses along its own heading,
        #: which is only the right way out when it drove in head-on.
        self.blocker_xy: np.ndarray | None = None
        #: World xy of EVERY geom in the way of the last check, where each comes nearest the
        #: mover. `reroute` marks all of them, which outlines how far the thing that stopped it
        #: extends across the corridor. A thing crossing it is not among them: it is passing, and
        #: a mark would only send the mover round where it happened to be.
        self.blocker_points: list = []
        # Of the last grading, the points of the things crossing the corridor (:meth:`_grade`).
        self._passing: list = []
        #: The things it perceives (:mod:`roqsim_nav.perception`), set by its navigator every tick,
        #: or ``None`` for a mover that perceives everything. A thing it does not perceive is not in
        #: its way unless it already reaches into its body: what touches it, it feels.
        self.perceived: set | None = None
        #: The entity name of each thing that is an entity, by thing.
        self.owner_names: dict[int, str] = {}
        #: The things that keep the tie rule themselves (:meth:`_right_of_way`), set by its
        #: navigator from what each other mover's navigator declares, or ``None`` for a probe that
        #: takes every thing to keep it.
        self.tie_keepers: set | None = None

    #: What this probe reads out of an ``avoidance:`` block, for the navigator to validate against.
    KEYS = _TUNING

    @staticmethod
    def validate(cfg: dict | None) -> list[str]:
        """The ranges of the tuning in *cfg*. A value that is not a number is the schema's to report."""
        numbers = {
            k: v
            for k, v in (cfg or {}).items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        errors = []
        for key in ("lookahead", "width", "blockage_radius"):
            if key in numbers and numbers[key] <= 0:
                errors.append(f"'avoidance.{key}' must be > 0")
        for key in (
            "clear_time",
            "forget_after",
            "yield_time",
            "horizon",
            "decel",
            "stop_gap",
            "wait_gap",
            "tau",
            "margin",
        ):
            if key in numbers and numbers[key] < 0:
                errors.append(f"'avoidance.{key}' must be >= 0")
        return errors

    def attach(self, ctx, entity) -> None:
        """Learn which geoms are the mover's own.

        Only its own: the entities named in ``ignore`` may be declared *after* this one in the
        document, and components are configured with their owner rather than at the end, so half of
        them would not exist yet. They are resolved in :meth:`resolve_ignored` instead.
        """
        # The whole mover: a walker's limbs are roots of their own (Entity.bodies), and a probe
        # that saw them would find its own arm in the way.
        self._own = set(entity_geoms(ctx.model, entity, strict=False))
        bid = mujoco.mj_name2id(ctx.model, mujoco.mjtObj.mjOBJ_BODY, entity.body or "")
        self._footprint = subtree_geoms(ctx.model, bid) if bid >= 0 else set()
        self._root = bid
        self._body = np.array(sorted(self._own), dtype=int)
        self._others = None
        self._front = None

    def resolve_ignored(self, ctx) -> None:
        """Resolve ``ignore`` once every entity in the world has registered itself.

        Called from the navigator's ``on_reset``, which is the first point at which the whole
        document has been configured. Idempotent, so the repeat on every later run is free.
        """
        if self._resolved:
            return
        model = ctx.model
        ignored: set[int] = set()
        for name in self.ignore:
            other = ctx.entities.get(name)
            if other is None or not other.body:
                known = ", ".join(sorted(e.name for e in ctx.entities.all())) or "(none)"
                raise RuntimeError(
                    f"caution.ignore names {name!r}, which is not an entity in this world. "
                    f"This world has: {known}"
                )
            # The whole entity, so `ignore: [walker]` takes a walker's limbs with its pelvis.
            ignored |= set(entity_geoms(model, other, strict=False))
        self._ignored = ignored
        # Which thing each geom belongs to: a walker's limbs are roots of their own, and are one
        # walker for what counts as in the way.
        self._entity_of = {}
        self._owner_body = {}
        self.owner_names = {}
        for k, other in enumerate(ctx.entities.all()):
            if other.body:
                for g in entity_geoms(model, other, strict=False):
                    self._entity_of.setdefault(int(g), k)
                self._owner_body[k] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, other.body)
                self.owner_names[k] = other.name
        self._others = None
        self._resolved = True

    def reset(self) -> None:
        self._clear_since = None
        self._blocked_since = None
        self._was_blocked = False
        self.blocked = False
        self.gap = None
        self.limit = None
        self.ease = None
        self._tick = None
        self.blocker_xy = None
        self.blocker_points = []
        self._front = None  # measured again at the run's first look
        self._track = {}
        self._radius_of = {}

    def leg_ended(self) -> None:
        """The mover stands with nowhere to go -- a dwell, a goal reached -- so what a hold left is
        over: its next leg starts as a mover that was never held, with no settle. Called by its
        navigator, which knows the difference between that and a tick an avoidance model leaves
        without speed, which ends no hold."""
        self._was_blocked = False
        self._clear_since = None

    def blocked_for(self, now: float) -> float:
        """How long the way has been blocked without a break, in seconds. ``0.0`` when clear."""
        return 0.0 if self._blocked_since is None else max(0.0, float(now) - self._blocked_since)

    def yielding(self, now: float) -> bool:
        """Whether this block should still be read as traffic rather than as an obstacle."""
        return self.blocked_for(now) < self.yield_time

    def check(self, ctx, origin_xy, z: float, pref_vel, path=None, steering=False) -> bool:
        """Whether the mover should hold still this tick.

        ``path`` is the route ahead as world xy points, the next first; the corridor is laid along
        it, and straight along ``pref_vel`` without one. The corridor reaches ``lookahead`` ahead,
        or ``horizon`` seconds at the speed of ``pref_vel`` where that is further -- but only
        ``lookahead`` while a model is ``steering`` the mover: the model then deals with what is
        further ahead, and the probe is the last resort for what steering has not cleared.

        Without ``decel``, returns ``True`` while something is in the corridor, and during the
        ``clear_time`` settle after it has left. With it, :attr:`limit` is the speed the gap ahead
        allows, and it returns ``True`` only once the gap is down to ``stop_gap`` (``wait_gap`` for
        a mover crossing ahead), and during the settle after that.
        """
        if not self.enabled:
            return False
        speed = float(math.hypot(pref_vel[0], pref_vel[1]))
        if speed < STOPPED:
            # Nothing to run into if we are not going anywhere, and no direction to look along.
            self.blocked = False
            self._clear_since = None
            self._blocked_since = None
            self.gap = None
            self.limit = None
            self.ease = None
            self.blocker_xy = None
            self.blocker_points = []
            return False

        heading = math.atan2(float(pref_vel[1]), float(pref_vel[0]))
        now = float(ctx.sim_time)
        self._path = path
        graded = self.decel > 0.0
        reach = self.lookahead if steering else max(self.lookahead, self.horizon * speed)
        # Without `decel`, what goes along the way as fast as the mover comes is left out of the
        # corridor; with it, it is followed (`_grade`).
        gap, points, things = self._ahead(
            ctx, origin_xy, heading, path, reach, now=now, speed=None if graded else speed
        )
        self.limit = None
        self.ease = None
        # What a hold marks under `reroute` is what is in its way, never a thing crossing it.
        passing: list = []
        if graded:
            gap, points, hold = self._grade(things, speed, steering, origin_xy, heading)
            passing = list(self._passing)
            if self.margin > 0.0 and not steering and self.anticipating:
                self.ease, crossers = self._anticipate(origin_xy, heading, speed, now, path)
                if (
                    not hold
                    and self.ease is not None
                    and self.ease <= _EASE_HOLD
                    and (self.pace is None or self.pace <= _EASE_HOLD)
                ):
                    # No speed keeps the margin and it has slowed to a crawl: it waits for the
                    # crosser as for what is in its way, held, with the settle after.
                    passing += list(crossers)
                    hold, points = True, points + list(crossers)
                    self.ease = None
            if not hold and self.stand:
                if self.pace is None or self.pace <= _EASE_HOLD:
                    hold, points = True, points + list(self.stand)
                    self.ease = None
                else:
                    self.ease = 0.0
        else:
            hold = gap is not None or bool(self.stand)
            passing = [p for t in things if _crosses(t) for p in t["points"]]
            if self.stand and gap is None:
                points = list(self.stand)
        self.gap = gap
        if hold:
            self._clear_since = None
            if self._blocked_since is None:
                self._blocked_since = now
            self._was_blocked = True
            self.blocked = True
            moving = {id(p) for p in passing}
            self.blocker_points = [p for p in points if id(p) not in moving]
            self.blocker_xy = min(
                points, key=lambda p: float(np.linalg.norm(p - np.asarray(origin_xy)))
            )
            return True
        if not graded:
            points = []
        self.blocker_points = points
        self.blocker_xy = (
            min(points, key=lambda p: float(np.linalg.norm(p - np.asarray(origin_xy))))
            if points
            else None
        )
        if not self._was_blocked:
            # Never blocked, so there is nothing to settle after, on this tick or any other until
            # it is. Without this a mover holds for `clear_time` at the start of every run -- the
            # timer would start on its first tick and read as "the way only just cleared" from the
            # second, when in fact it was never shut.
            self._clear_since = now
            self.blocked = False
            return False
        if self._clear_since is None:
            self._clear_since = now
        self.blocked = (now - self._clear_since) < self.clear_time
        if self.blocked:
            self.limit = 0.0
        if not self.blocked:
            # Only once the way is open AND has stayed open: a clear tick during the settle is not
            # the same as being through, and treating it as such re-arms the yield window on every
            # flicker -- which is exactly the state a mover stuttering against an obstacle is in.
            self._blocked_since = None
        return self.blocked

    def standing_on(self, ctx, point) -> list[str]:
        """The things standing (slower than :data:`_CROSSING`) whose body covers ``point`` in the
        plane, by name: their collidable geoms, each by its extent along the world's axes. What
        the probe has not looked at yet covers nothing. Read from the last :meth:`check`."""
        if self._tick is None:
            return []
        _, _, others, owners, velocity = self._tick
        if others.size == 0:
            return []
        c, r = _extents(ctx.model, ctx.data, others, np.eye(3), np.zeros(3))
        p = np.asarray(point, dtype=float)[:2]
        inside = np.all(np.abs(c[:, :2] - p) <= r[:, :2], axis=1)
        out = []
        for o in sorted({int(x) for x in owners[inside].tolist()}):
            if float(np.linalg.norm(velocity.get(o, np.zeros(2)))) < _CROSSING:
                out.append(self.owner_names.get(o, f"body {self._owner_body.get(o, o)}"))
        return out

    def footprint_radius(self, ctx, origin_xy) -> float:
        """The mover's own circumscribed xy radius, measured once from its geoms.

        Yaw-invariant (a bounding sphere per geom), so a rotating body never reports a radius below
        its true extent. Measured rather than configured: a world author should not have to restate
        geometry the model already carries. Measured over the root body's subtree: the other roots
        an entity owns (``Entity.bodies``, a walker's limbs) are its own to the probe but not part
        of the footprint.
        """
        if self._radius is None:
            model, data = ctx.model, ctx.data
            origin = np.asarray(origin_xy, dtype=float)
            self._radius = 0.0
            for g in self._footprint:
                d = float(np.linalg.norm(data.geom_xpos[g][:2] - origin))
                self._radius = max(self._radius, d + float(model.geom_rbound[g]))
        return self._radius

    def _first(self, t, origin, heading: float, speed: float) -> bool:
        """Whether the mover reaches the point where its way and a crossing thing's meet first.

        The one slightly ahead goes first, as between two people crossing; within 0.1 s of each
        other, the one coming from the other's right does.
        """
        h = np.array([math.cos(heading), math.sin(heading)])
        v = np.asarray(t["v"], dtype=float)
        sv = float(np.linalg.norm(v))
        rel = np.asarray(t["xy"], dtype=float) - np.asarray(origin, dtype=float)
        cross = h[0] * v[1] - h[1] * v[0]
        if sv < 1e-6 or abs(cross) < 1e-6 * sv:
            return False
        # origin + s h = xy + u v
        s = (rel[0] * v[1] - rel[1] * v[0]) / cross
        u = (rel[0] * h[1] - rel[1] * h[0]) / cross
        if s < 0.0 or u < 0.0:
            return False
        mine, theirs = s / max(speed, 1e-6), u
        if abs(mine - theirs) > 0.1:
            return mine < theirs
        # a tie: it goes first if it comes from the mover's right
        return float(h[0] * rel[1] - h[1] * rel[0]) > 0.0

    def _right_of_way(self, t, origin, heading: float, speed: float) -> bool:
        """Whether the mover has the right of way at a tie: with sigma_c its arc length and tau_c
        the thing's time to where their ways cross, both going straight on, h its heading and x_0
        where it is (``origin``),

            |sigma_c / v_0 - tau_c| <= tau_tie (_TIE)   and   h x (p - x_0) > 0,

        the thing coming from its left. Two that would wait alike for each other do not: one goes,
        as people at a tie do. A rule between two binds only where both keep it, so the mover takes
        it only against a thing in :attr:`tie_keepers`: one that does not, a scripted robot, goes on
        as it goes whoever is on whose left."""
        h = np.array([math.cos(heading), math.sin(heading)])
        v = np.asarray(t["v"], dtype=float)
        sv = float(np.linalg.norm(v))
        rel = np.asarray(t["xy"], dtype=float) - np.asarray(origin, dtype=float)
        cross = h[0] * v[1] - h[1] * v[0]
        if sv < 1e-6 or abs(cross) < 1e-6 * sv:
            return False
        s = (rel[0] * v[1] - rel[1] * v[0]) / cross  # origin + s h = xy + u v
        u = (rel[0] * h[1] - rel[1] * h[0]) / cross
        if s < 0.0 or u < 0.0 or abs(s / speed - u) > _TIE:
            return False
        return float(h[0] * rel[1] - h[1] * rel[0]) > 0.0

    def _goes_first(self, t, origin, heading: float, speed: float, path=None) -> bool:
        """Whether the mover goes first before a thing crossing its way: with ``margin``, when the
        two, going on as they go (the mover at its set speed from that same speed, not from the
        pace it has slowed to; the thing at its velocity), keep ``margin`` between their discs
        (:meth:`clearance`); without, when it gets to where their
        ways cross first (:meth:`_first`)."""
        if self.margin <= 0.0:
            return self._first(t, origin, heading, speed)
        thing = t.get("owner")
        xy, v = self._motion(thing) if thing is not None else (t["xy"], t["v"])
        way = _Way(self._legs(np.asarray(origin, dtype=float), heading, path))
        return self.clearance(way, xy, v, thing, speed, [speed])[0] >= self.margin

    def clearance(self, way, xy, v, thing, pace: float, speeds) -> np.ndarray:
        """The model a mover judges a crosser by (``docs/plugins.rst``, "A crosser seen coming"):
        for each speed v in ``speeds``, the least gap, edge to edge, between the two discs within
        the horizon H, on the times t_k = k * _PREDICT_STEP,

            d(v) = min_{0 <= t_k <= H} | p + u t_k - x_v(t_k) | - (r_m + r_o),

        with p = ``xy`` and u = ``v`` the thing's perceived position and velocity, held constant;
        x_v(t) = gamma(max(sigma_v(t), 0)) the mover along its ``way`` (gamma: the route ahead by
        arc length from where it is), where with v_0 = ``pace``, a = ``decel`` and
        t_1 = |v - v_0| / a

            sigma_v(t) = v_0 t + sgn(v - v_0) a t^2 / 2                          for t < t_1,
            sigma_v(t) = v_0 t_1 + sgn(v - v_0) a t_1^2 / 2 + v (t - t_1)          for t >= t_1,

        (sigma_v(t) = v t without ``decel``); r_m half its ``width``, r_o the thing's radius in the
        plane as measured, a person's until it is. So v = 0 is the mover standing where it stops,
        not where it is. Returns d(v) for each v, in m."""
        speeds = np.asarray(speeds, dtype=float)
        t = np.linspace(0.0, self.horizon, int(round(self.horizon / _PREDICT_STEP)) + 1)
        a = self.decel
        if a > 0.0:
            t1 = np.abs(speeds - pace)[:, None] / a  # how long the change takes
            sign = np.sign(speeds - pace)[:, None]
            during = pace * t + 0.5 * sign * a * t * t
            after = pace * t1 + 0.5 * sign * a * t1 * t1 + speeds[:, None] * (t - t1)
            s = np.where(t[None, :] < t1, during, after)
        else:
            s = speeds[:, None] * t[None, :]
        mover = way.at(np.maximum(s, 0.0))  # (speeds, times, 2)
        other = np.asarray(xy, dtype=float) + np.outer(t, np.asarray(v, dtype=float))
        gap = np.linalg.norm(mover - other[None, :, :], axis=2).min(axis=1)
        return gap - (self.width / 2.0 + self._radius_of.get(thing, _OTHER_RADIUS))

    def _anticipate(self, origin, heading: float, speed: float, now: float, path=None):
        """``(ease, crossers)``: the speed v* to slow to for what crosses its way ahead, judged
        before it is in the corridor (``None`` where nothing asks it to slow), and the xy of each
        crosser it slows for.

        A thing is a crosser where it is perceived and, with u its velocity, t* the time its centre
        and the mover's at its set speed come nearest, e the route's direction there,
        u_par = u . e and u_perp = e x u,

            |u| >= v_min (_CROSSING),   |u_perp| > max(v_min, |u_par| / 2),   0 < t* < H.

        It is let be at a tie with a thing that keeps the tie rule itself (:meth:`_right_of_way`,
        :attr:`tie_keepers`). Otherwise, over V = {v_set k / N}
        (N = _EASE_STEPS) and d(v) = :meth:`clearance`,

            v* = v_set                         if d(v_set) >= s (``margin``),
            v* = max {v in V : d(v) >= s}      if that set is not empty,
            v* = argmax_{v in V} d(v)          otherwise,

        and ``ease`` is the least v* over every crosser. What stands, or goes along its way, is the
        corridor's to meet."""
        o = np.asarray(origin, dtype=float)
        velocity = self._tick[4] if self._tick is not None else {}
        if not velocity:
            return None, []
        way = _Way(self._legs(o, heading, path))
        pace = speed if self.pace is None else float(self.pace)
        speeds = speed * np.arange(_EASE_STEPS, -1, -1) / _EASE_STEPS  # fastest first
        ease, crossers = None, []
        for thing in velocity:
            if self.perceived is not None and thing not in self.perceived:
                continue
            seen = self._motion(thing)
            if seen is None:
                continue
            xy, v = seen
            if float(np.linalg.norm(v)) < _CROSSING:
                continue
            _, t_now = way.closest(xy, v, speed, self.horizon)
            if t_now <= 1e-6 or t_now >= self.horizon - 1e-6:
                continue  # drawing apart already, or nearest beyond the horizon
            d = way.direction(speed * t_now)
            v_along = float(v @ d)
            v_lat = float(d[0] * v[1] - d[1] * v[0])
            if abs(v_lat) <= max(_CROSSING, 0.5 * abs(v_along)):
                continue
            here = math.atan2(float(d[1]), float(d[0]))
            back = way.at(np.array([speed * t_now]))[0] - d * speed * t_now
            keeps_rule = self.tie_keepers is None or thing in self.tie_keepers
            if keeps_rule and self._right_of_way({"xy": xy, "v": v}, back, here, max(pace, 1e-6)):
                continue  # a tie with one that keeps the rule, and on its left: the other waits
            gap = self.clearance(way, xy, v, thing, pace, speeds)
            if gap[0] >= self.margin:
                continue  # it keeps the margin going on as it goes
            keeps = np.flatnonzero(gap >= self.margin)
            best = float(speeds[keeps[0]]) if keeps.size else float(speeds[int(np.argmax(gap))])
            ease = best if ease is None else min(ease, best)
            crossers.append(xy)
        return ease, crossers

    def _motion(self, thing):
        """``(xy, v)`` of a thing as the mover perceives it: where it is and the velocity it moves
        at, measured over the last :data:`_VELOCITY_WINDOW` (:mod:`roqsim_nav.perception` decides
        whether it is perceived at all, and keeps it in mind where it really is). ``None`` for one
        not tracked."""
        track = self._track.get(thing)
        velocity = (self._tick[4] if self._tick is not None else {}).get(thing)
        if not track or velocity is None:
            return None
        return np.asarray(track[-1][1], dtype=float), np.asarray(velocity, dtype=float)

    def _grade(self, things, speed: float, steering: bool = False, origin=None, heading=0.0):
        """``(gap, points, hold)`` for a speed that follows the gap ahead, and :attr:`limit`.

        A thing crossing the corridor that will have left it before the mover gets there is passed
        without slowing. One moving along the way is followed: it allows its own speed and that of a
        stop at ``decel`` in the gap left short of ``stop_gap``, and it never holds the mover, which
        does not stand for what walks away from it -- a walker beside it in a group, whose hip
        reaches into its corridor as they go, holds it up not at all. The rest are each stood short
        of, at ``wait_gap`` for one crossing and ``stop_gap`` for one standing or coming the other
        way, and the speed each allows is that of a stop there at ``decel``. While a model steers
        the mover, a mover crossing is the model's to go round, and the probe stands only
        ``stop_gap`` short of it, as of anything else; and it does not hold the mover for a thing
        that already reaches into its body, which the model is steering it away from.
        """
        half = self.width / 2.0
        gap, points, hold, limit = None, [], False, None
        self._passing = []
        for t in things:
            v_lat = t["v_lat"]
            crossing = _crosses(t)
            if crossing and t["dist"] > 0.0:
                # It has left when its trailing edge is past the far side of the corridor.
                out = (half - t["lat_lo"]) / v_lat if v_lat > 0 else (t["lat_hi"] + half) / -v_lat
                if out < t["dist"] / max(speed, 1e-6):
                    continue
                if not steering and self._goes_first(t, origin, heading, speed, self._path):
                    # It will cross where the mover is going after the mover has: the mover passes
                    # first, and it is for the one crossing to wait.
                    continue
            v_along = t["v_along"]
            if not crossing and v_along > _CROSSING:
                allows = v_along + math.sqrt(2.0 * self.decel * max(0.0, t["dist"] - self.stop_gap))
                if allows >= speed:
                    continue
                limit = allows if limit is None else min(limit, allows)
                if gap is None or t["dist"] < gap:
                    gap = t["dist"]
                points.extend(t["points"])
                continue
            stand = self.wait_gap if crossing and not steering else self.stop_gap
            allows = math.sqrt(2.0 * self.decel * max(0.0, t["dist"] - stand))
            if steering and t["dist"] <= 0.0:
                # Already reaching into the body while a model steers it away: holding it still
                # would only let the thing drive on into it.
                continue
            if t["dist"] <= stand + _TOUCH:
                hold = True
            limit = allows if limit is None else min(limit, allows)
            if gap is None or t["dist"] < gap:
                gap = t["dist"]
            points.extend(t["points"])
            if crossing:
                self._passing.extend(t["points"])
        self.limit = limit
        return gap, points, hold

    def _ahead(
        self,
        ctx,
        origin_xy,
        heading: float,
        path,
        reach: float,
        now: float = 0.0,
        speed=None,
        width=None,
    ):
        """``(gap, points, things)``: what lies in the corridor ahead, within ``reach`` of the front.

        ``gap`` is the distance along the corridor from the mover's front to the nearest thing in
        it (0 for one already inside the body that reaches past its front), ``None`` when there is
        none; ``points``
        is the world xy where each geom found comes nearest the mover, and where it spans the
        corridor at five points across it. ``things`` has one entry per thing found: its gap
        (``dist``), its span across the corridor where it is nearest (``lat_lo``, ``lat_hi``), its
        velocity across the corridor there and along it (``v_lat``, ``v_along``) and its points.
        With ``speed``, what goes along the way at least 0.8 times as fast is left out.

        The corridor is ``width`` across (the probe's own unless given) and spans the height of the mover's own body, from its
        bottom (the floor, for a mover standing on it) to its top. Its first leg runs from the
        front of the mover's body along ``heading``, or toward the first point of ``path`` when
        that is within a right angle of the heading; it then follows ``path`` point to point, up to
        :data:`_MAX_LEGS` legs, until it is ``reach`` long. Each geom of what moves is taken by its
        extent along each leg's axes (:func:`_extents`), which is exact for a sphere, capsule,
        cylinder and box and the bounding box for any other shape, so it can find one in the
        corridor that is not, never miss one that is. A geom counts when it reaches into a leg by
        more than a millimetre and its thing reaches above the floor of the mover's obstacle band.
        """
        model, data = ctx.model, ctx.data
        start = np.array([float(origin_xy[0]), float(origin_xy[1])])
        half = (self.width if width is None else float(width)) / 2.0
        if self._tick is None or self._tick[0] != now:
            # What moves, where it is and how fast, once a tick however often it is looked at.
            self._tick = (now, *self._moving(model, data, now))
        _, body, others, owners, velocity = self._tick
        if body.size == 0 or others.size == 0:
            return None, [], []
        legs = self._legs(start, heading, path)
        best, points, things = None, [], {}
        covered = 0.0  # corridor length behind the leg being looked at, from the mover's front
        for k, (a, b) in enumerate(legs):
            d = b - a
            length = float(np.linalg.norm(d))
            if length < 1e-9:
                continue
            cos, sin = d[0] / length, d[1] / length
            axes = np.array([[cos, sin, 0.0], [-sin, cos, 0.0], [0.0, 0.0, 1.0]])
            o3 = np.array([a[0], a[1], 0.0])
            c, r = _extents(model, data, others, axes, o3)
            if k == 0:
                front, z_lo, z_hi = self._front_along(model, data, body, start, heading_of(axes))
                # From the body's front: what is in the way of its motion ahead. A thing already
                # inside the body that reaches past its front is in its way at once (its gap is
                # 0); one beside it, a walker abreast with a touching shoulder, is not ahead of it.
                lo_x, end = front, min(length, front + reach)
            else:
                lo_x, end = 0.0, min(length, reach - covered)
            if end > lo_x:
                lo = np.array([lo_x, -half, z_lo])
                hi = np.array([end, half, z_hi])
                meets = np.all((c + r > lo + _TOUCH) & (c - r < hi - _TOUCH), axis=1)
                if meets.any():
                    near = np.flatnonzero(meets)
                    meets[near] = ~_apart(model, data, others[near], a, axes, lo, hi)
            else:
                meets = np.zeros(len(others), dtype=bool)
            if speed is not None and meets.any():
                # What goes along the way as fast as the mover comes is not in its way.
                along = np.array([velocity[o] @ axes[0, :2] for o in owners.tolist()])
                meets &= along < _ALONG * float(speed)
            for i in np.flatnonzero(meets):
                dist = covered + max(lo_x, float(c[i, 0] - r[i, 0])) - lo_x
                if (
                    self.perceived is not None
                    and dist > 0.0
                    and int(owners[i]) not in self.perceived
                ):
                    # Not perceived, and not touching it: not in its way.
                    continue
                near = np.clip(np.array([lo_x, 0.0, 0.0]), c[i] - r[i], c[i] + r[i])
                # Where it comes nearest, and across the corridor as far as it spans it: a long
                # barrier outlines itself by the points it shows the corridor, which is what
                # `reroute` marks.
                across = _ACROSS * half
                span = across[(across >= c[i, 1] - r[i, 1]) & (across <= c[i, 1] + r[i, 1])]
                mine = [
                    a + near[0] * axes[0, :2] + y * axes[1, :2]
                    for y in sorted({float(near[1]), *span.tolist()})
                ]
                points.extend(mine)
                if best is None or dist < best:
                    best = dist
                o = int(owners[i])
                lat_lo, lat_hi = float(c[i, 1] - r[i, 1]), float(c[i, 1] + r[i, 1])
                t = things.get(o)
                if t is None or dist < t["dist"]:
                    things[o] = {
                        "owner": o,
                        "dist": dist,
                        "lat_lo": lat_lo if t is None else min(lat_lo, t["lat_lo"]),
                        "lat_hi": lat_hi if t is None else max(lat_hi, t["lat_hi"]),
                        "v_lat": float(velocity[o] @ axes[1, :2]),
                        "v_along": float(velocity[o] @ axes[0, :2]),
                        "xy": np.array(self._track[o][-1][1]),
                        "v": np.array(velocity[o]),
                        "points": mine + ([] if t is None else t["points"]),
                    }
                else:
                    t["lat_lo"], t["lat_hi"] = min(lat_lo, t["lat_lo"]), max(lat_hi, t["lat_hi"])
                    t["points"].extend(mine)
            covered += end - lo_x
            if covered >= reach - 1e-9:
                break
        return best, points, list(things.values())

    def _front_along(self, model, data, body, start, heading: float):
        """``(front, bottom, top)``: how far the mover's body reaches ahead of its centre along
        ``heading``, and its bottom and top.

        Its extent is measured once, in the frame of its own root body, and kept: a walker's front
        moves by a stride as it walks and stands, and a corridor that started where its foot
        happens to be would open and close as it settles. The front along a heading is then where
        that extent reaches along it, turned with the body: a body that is not round in plan (a
        long cart, a robot not yet facing its first goal) has the front of the side it is going.
        """
        yaw = self._yaw(data)
        if self._front is None:
            c, s_ = math.cos(yaw), math.sin(yaw)
            axes = np.array([[c, s_, 0.0], [-s_, c, 0.0], [0.0, 0.0, 1.0]])
            own_c, own_r = _extents(model, data, body, axes, np.array([start[0], start[1], 0.0]))
            lo, hi = (own_c - own_r).min(axis=0), (own_c + own_r).max(axis=0)
            self._front = (lo, hi)
        lo, hi = self._front
        turn = heading - yaw
        u = np.array([math.cos(turn), math.sin(turn)])
        corners = np.array([[x, y] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
        return float((corners @ u).max()), float(lo[2]), float(hi[2])

    def _yaw(self, data) -> float:
        """The heading of the mover's root body in the plane, 0 where it has none."""
        if self._root is None or self._root < 0:
            return 0.0
        m = data.xmat[self._root].reshape(3, 3)
        return math.atan2(float(m[1, 0]), float(m[0, 0]))

    def _velocity(self, owner: int, xy, now: float) -> np.ndarray:
        """A thing's planar velocity, from where it was over the last :data:`_VELOCITY_WINDOW`."""
        seen = self._track.setdefault(owner, [])
        seen.append((now, np.array(xy, dtype=float)))  # a copy: `xy` may be a view of mjData
        while len(seen) > 2 and now - seen[1][0] >= _VELOCITY_WINDOW:
            seen.pop(0)
        t0, p0 = seen[0]
        return (seen[-1][1] - p0) / (now - t0) if now - t0 > 1e-6 else np.zeros(2)

    def _moving(self, model, data, now: float):
        """``(body, others, owners, velocity)`` this tick: the mover's own collidable geoms, the
        geoms of what moves and counts (in the band, visible, not held, its body's), the thing each
        belongs to, and each thing's velocity."""
        own = self._body
        body = own[(model.geom_contype[own] | model.geom_conaffinity[own]) > 0]
        if body.size == 0:
            body = own
        others, owners = self._candidates(model)
        if body.size == 0 or others.size == 0:
            return body, others, owners, {}
        visible = raycast.VISIBLE_GROUPS[model.geom_group[others]] > 0
        others, owners = others[visible], owners[visible]
        held = _held_bodies(model, data, self._body)
        if held:
            keep = ~np.isin(model.geom_bodyid[others], list(held))
            others, owners = others[keep], owners[keep]
        if others.size == 0:
            return body, others, owners, {}
        floor = np.zeros(3)
        # The things that reach into the band: a thing below its floor is walked or driven over.
        world = np.eye(3)
        wc, wr = _extents(model, data, others, world, floor)
        tops = {}
        for o, top in zip(owners.tolist(), (wc[:, 2] + wr[:, 2]).tolist(), strict=True):
            tops[o] = max(tops.get(o, -np.inf), top)
        counts = np.array([tops[o] > self.band[0] + _TOUCH for o in owners.tolist()])
        # Where each thing in the band is, every tick, for its velocity: where its root body is, not
        # the middle of its geoms, which a walker's swinging arms move about.
        velocity = {}
        for o in set(owners[counts].tolist()):
            velocity[o] = self._velocity(o, data.xpos[self._owner_body[o]][:2], now)
        for o in list(self._track):
            if o not in velocity:
                del self._track[o]
        others, owners = others[counts], owners[counts]
        # Where a thing is in the corridor is where its body is, what can collide: a robot's base,
        # a walker's legs and hips, not its swinging arms. A thing nothing of which collides is
        # where its visible geoms are.
        solid = (model.geom_contype[others] | model.geom_conaffinity[others]) > 0
        has_solid = {o for o, sd in zip(owners.tolist(), solid.tolist(), strict=True) if sd}
        keep = solid | ~np.isin(owners, list(has_solid))
        others, owners = others[keep], owners[keep]
        # Each thing's radius in the plane, the disc the model takes it as (:meth:`clearance`):
        # how far its body reaches from its root, measured the first time it is looked at.
        new = [o for o in set(owners.tolist()) if o not in self._radius_of]
        for o in new:
            root = data.xpos[self._owner_body[o]][:2]
            self._radius_of[o] = _planar_reach(model, data, others[owners == o], root)
        return body, others, owners, velocity

    def _legs(self, start, heading: float, path) -> list:
        """The legs of the corridor: from ``start`` along the path ahead, or along ``heading``."""
        ahead = np.array([math.cos(heading), math.sin(heading)])
        pts = [np.asarray(p, dtype=float)[:2] for p in (path or [])]
        legs = []
        if pts:
            first = pts[0] - start
            dist = float(np.linalg.norm(first))
            if dist > 1e-6 and float(first @ ahead) / dist > 0.0:
                legs.append((start, pts[0]))
                for p, q in zip(pts[:-1], pts[1:], strict=False):
                    if len(legs) >= _MAX_LEGS:
                        break
                    legs.append((p, q))
        if not legs:
            legs = [(start, start + ahead * 1e3)]
        else:
            # Past the path's last point the corridor runs on along its last leg, so a mover
            # arriving at its goal still looks at what stands just beyond it.
            p, q = legs[-1]
            d = q - p
            n = float(np.linalg.norm(d))
            if n > 1e-9:
                legs.append((q, q + d / n * 1e3))
        return legs

    def things(self, model) -> dict:
        """What it could perceive: every thing that moves and is not ignored, by thing, with its
        geoms in the visible groups (an absent thing has none)."""
        others, owners = self._candidates(model)
        visible = raycast.VISIBLE_GROUPS[model.geom_group[others]] > 0
        others, owners = others[visible], owners[visible]
        out: dict[int, list] = {}
        for g, o in zip(others.tolist(), owners.tolist(), strict=True):
            out.setdefault(o, []).append(g)
        return {o: np.array(gs, dtype=int) for o, gs in out.items()}

    def held_geoms(self, model, data) -> list[int]:
        """The geoms of what the mover holds (an active weld or connect to one of its bodies)."""
        held = _held_bodies(model, data, self._body)
        if not held:
            return []
        return [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in held]

    def _candidates(self, model):
        """Every geom of a thing that moves, other than the mover's own and the ignored ones, and
        the thing each belongs to."""
        if self._others is None:
            skip = self._own | self._ignored
            geoms = [
                g
                for g in range(model.ngeom)
                if g not in skip and is_dynamic_body(model, int(model.geom_bodyid[g]))
            ]
            self._others = np.array(geoms, dtype=int)
            # Not an entity's: one thing per root body, numbered past the entities.
            base = 1 + max(self._entity_of.values(), default=-1)
            self._owner = np.array(
                [
                    self._entity_of.get(g, base + int(model.body_rootid[model.geom_bodyid[g]]))
                    for g in geoms
                ],
                dtype=int,
            )
            for g, o in zip(geoms, self._owner.tolist(), strict=True):
                self._owner_body.setdefault(o, int(model.body_rootid[model.geom_bodyid[g]]))
        return self._others, self._owner


#: Within this (s) of each other at where their ways cross, a mover and a crosser are at a tie,
#: which the one with the other on its left goes first at (:meth:`CautionProbe._right_of_way`).
_TIE = 0.1

#: The step (s) the model's prediction is taken at over its horizon
#: (:meth:`CautionProbe.clearance`).
_PREDICT_STEP = 0.05

#: The radius (m) taken for a thing not yet measured: a person's half width.
_OTHER_RADIUS = 0.23

#: Speeds tried, between standing and the mover's own, for the highest that lets a crosser go first.
_EASE_STEPS = 20

#: Eased to this speed or less (m/s) and slowed to it, a mover is held for the crosser instead.
_EASE_HOLD = 0.05


class _Way:
    """The route ahead as a polyline from the mover: where it is ``s`` metres along it, and the
    direction it runs there."""

    def __init__(self, legs):
        pts = [np.asarray(legs[0][0], dtype=float)] + [np.asarray(b, dtype=float) for _, b in legs]
        self.pts = np.array(pts)
        seg = np.diff(self.pts, axis=0)
        self.len = np.linalg.norm(seg, axis=1)
        self.dir = seg / np.maximum(self.len, 1e-12)[:, None]
        self.cum = np.concatenate([[0.0], np.cumsum(self.len)])

    def at(self, s):
        s = np.asarray(s, dtype=float)
        i = np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.len) - 1)
        return self.pts[i] + self.dir[i] * (s - self.cum[i])[..., None]

    def closest(self, xy, v, speed: float, horizon: float):
        """``(distance, time)``: the least distance between a mover going ``speed`` along the way
        and a thing at ``xy`` going ``v``, within ``horizon`` seconds, and when."""
        xy, v = np.asarray(xy, dtype=float), np.asarray(v, dtype=float)
        if speed <= 1e-9:
            w, r0 = v, xy - self.pts[0]
            t = (
                0.0
                if float(w @ w) < 1e-12
                else min(horizon, max(0.0, -float(r0 @ w) / float(w @ w)))
            )
            return float(np.linalg.norm(r0 + w * t)), t
        best, when = np.inf, 0.0
        for i in range(len(self.len)):
            t0, t1 = self.cum[i] / speed, min(horizon, self.cum[i + 1] / speed)
            if t0 > horizon:
                break
            # here the mover is at pts[i] + dir[i] * (speed t - cum[i]): both move straight
            w = v - speed * self.dir[i]
            r0 = xy - self.pts[i] + self.dir[i] * self.cum[i]
            ww = float(w @ w)
            t = t0 if ww < 1e-12 else min(t1, max(t0, -float(r0 @ w) / ww))
            d = float(np.linalg.norm(r0 + w * t))
            if d < best:
                best, when = d, t
        return best, when

    def direction(self, s: float):
        i = int(np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.len) - 1))
        return self.dir[i]


#: How far two extents must overlap to meet: a millimetre, so that what rests flush on a mover's top
#: is not counted as in its way.
_TOUCH = 1e-3


def _crosses(thing) -> bool:
    """Whether a thing in the corridor (:meth:`CautionProbe._ahead`) is crossing it: across the way,
    and more across it than half as fast along it. A walker going the same way sways a little from
    side to side and is not crossing."""
    return abs(thing["v_lat"]) > max(_CROSSING, 0.5 * abs(thing["v_along"]))


def _held_bodies(model, data, own_geoms) -> set[int]:
    """Bodies an active weld or connect ties to one of the mover's own bodies: what it holds."""
    if model.neq == 0:
        return set()
    own = {int(model.geom_bodyid[g]) for g in own_geoms}
    held = set()
    for i in np.flatnonzero(data.eq_active):
        if int(model.eq_type[i]) not in (mujoco.mjtEq.mjEQ_WELD, mujoco.mjtEq.mjEQ_CONNECT):
            continue
        if int(model.eq_objtype[i]) == mujoco.mjtObj.mjOBJ_SITE:
            a = int(model.site_bodyid[model.eq_obj1id[i]])
            b = int(model.site_bodyid[model.eq_obj2id[i]])
        else:
            a, b = int(model.eq_obj1id[i]), int(model.eq_obj2id[i])
        if a in own and b not in own:
            held.add(b)
        elif b in own and a not in own:
            held.add(a)
    # A held body takes what hangs from it along: a tote's lid, a tray's load.
    roots = {int(model.body_rootid[b]) for b in held}
    return {b for b in range(model.nbody) if int(model.body_rootid[b]) in roots and b != 0}


def heading_of(axes) -> float:
    """The heading of a frame's x axis in the plane."""
    return math.atan2(float(axes[0, 1]), float(axes[0, 0]))


def _apart(model, data, geoms, start, axes, lo, hi) -> np.ndarray:
    """Which ``geoms`` are clear of the box ``lo``..``hi`` in the frame ``axes`` at ``start``.

    :func:`_extents` measures a geom along the frame's axes, which is exact for one lined up with
    them and, for one turned against them, the box around it in that frame -- a long barrier at 45
    degrees to the corridor fills a square there that reaches far beside it. This looks along the
    geom's own horizontal axes as well, the other axes that can separate two boxes seen from above:
    the box's plan view against the geom's (its ``geom_aabb`` in its own frame, turned into the
    plane). A geom it finds clear along any of them is clear of the box.
    """
    rot = data.geom_xmat[geoms].reshape(-1, 3, 3)
    aabb = model.geom_aabb[geoms]
    centre = data.geom_xpos[geoms] + np.einsum("nij,nj->ni", rot, aabb[:, :3])
    size = aabb[:, 3:]
    box_c = np.asarray(start, dtype=float)[:2] + (
        (lo[0] + hi[0]) / 2.0 * axes[0, :2] + (lo[1] + hi[1]) / 2.0 * axes[1, :2]
    )
    box_h = np.array([(hi[0] - lo[0]) / 2.0, (hi[1] - lo[1]) / 2.0])
    apart = np.zeros(len(geoms), dtype=bool)
    for k in range(2):  # the geom's own x and y axes, in the plane
        u = rot[:, :2, k]
        n = np.linalg.norm(u, axis=1)
        ok = n > 0.3  # an axis that stands up shows the plane no edge to separate along
        u = np.where(ok[:, None], u / np.maximum(n, 1e-9)[:, None], 0.0)
        # the geom's reach along u: its three half sizes, each leaning onto u
        reach = np.sum(np.abs(np.einsum("nji,nj->ni", rot[:, :2, :], u)) * size, axis=1)
        box_r = box_h[0] * np.abs(u @ axes[0, :2]) + box_h[1] * np.abs(u @ axes[1, :2])
        gap = np.abs(np.einsum("ni,ni->n", centre[:, :2] - box_c, u)) - reach - box_r
        apart |= ok & (gap > -_TOUCH)
    return apart


#: The directions in the plane a body's reach is measured along (:func:`_planar_reach`): the reach
#: found is short of the true one by at most 1 - cos(pi / n) of it, 0.1 % at 64.
_REACH_DIRECTIONS = np.array(
    [[math.cos(a), math.sin(a), 0.0] for a in np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)]
)


def _planar_reach(model, data, geoms, root) -> float:
    """How far ``geoms`` reach from ``root`` in the plane: the largest of their extents
    (:func:`_extents`) along :data:`_REACH_DIRECTIONS`, measured from ``root``. For a convex
    geom the farthest extent along any direction is its farthest point, so a box reaches its
    corners, whichever way it is turned; a mesh is taken as its own bounding box, which can reach
    further than it."""
    origin = np.array([float(root[0]), float(root[1]), 0.0])
    c, h = _extents(model, data, geoms, _REACH_DIRECTIONS, origin)
    return float((c + h).max())


def _extents(model, data, geoms, axes, origin):
    """Centre and half extent of each geom along ``axes``, measured from ``origin``.

    Exact for a sphere, a capsule, a cylinder and a box: a capsule reaches its half length times how
    far its axis leans onto the frame's axis, plus its radius; a cylinder its half length so, plus its
    radius times how far it leans off; a box the sum of its half sizes weighted by how far each of its
    axes leans on. Any other shape is taken as its bounding box in its own frame (``geom_aabb``) the
    same way a box is, which can be larger than it, never smaller.
    """
    rot = data.geom_xmat[geoms].reshape(-1, 3, 3)
    size = model.geom_size[geoms]
    gtype = model.geom_type[geoms]
    aabb = model.geom_aabb[geoms]
    centre = data.geom_xpos[geoms] + np.einsum("nij,nj->ni", rot, aabb[:, :3])
    lean = np.abs(np.einsum("kj,nji->nki", axes, rot))  # (n, frame axis, geom axis)
    half = np.einsum("nki,ni->nk", lean, aabb[:, 3:])
    sphere = gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE)
    half[sphere] = size[sphere, :1]
    capsule = gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE)
    half[capsule] = lean[capsule, :, 2] * size[capsule, 1:2] + size[capsule, :1]
    cyl = gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER)
    off = np.sqrt(np.clip(1.0 - lean[cyl, :, 2] ** 2, 0.0, 1.0))
    half[cyl] = lean[cyl, :, 2] * size[cyl, 1:2] + off * size[cyl, :1]
    box = gtype == int(mujoco.mjtGeom.mjGEOM_BOX)
    half[box] = np.einsum("nki,ni->nk", lean[box], size[box])
    return (centre - origin) @ axes.T, half
