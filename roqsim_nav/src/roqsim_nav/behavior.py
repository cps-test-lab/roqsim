"""Per-mover behaviour: navigate to goals, recover when stuck.

The high-level decisions a mover makes each tick live here, between the global plan (where to
route) and the local avoidance model (how to avoid collisions right now). The behaviour is a small
py-trees tree::

    Selector "root"
    |-- Sequence "recovery"     (higher priority)
    |   |-- IsStuck             condition: no progress over `stuck_time`
    |   '-- BackUpThenReplan    back away from the blocker, then clear the path
    '-- Sequence "navigate"
        |-- EnsurePath          plan (A*) to the current goal if there isn't one
        '-- FollowPath          steer to the next path point; advance goals (loop)

All leaves are thin wrappers over :class:`NavCore`, which holds the state and the actual logic. Each
tick the chosen branch writes ``NavCore.pref_vel`` (the preferred velocity the avoidance model
shapes); the navigator reads it after ticking.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import py_trees

from .control import path_remaining, pure_pursuit

logger = logging.getLogger(__name__)

#: A tick may legitimately pass a few short goals; more than this means progress is misreported.
_MAX_GOALS_PER_TICK = 16

#: How close along the path counts as having reached a goal (m). A tolerance is required, not a
#: nicety: the mover converges on a goal asymptotically, so a bare ``travelled >= goal_at`` is only
#: satisfied in the limit and the mover parks a millimetre short of the last goal of a lap forever.
#: A centimetre is far below any sensible ``arrival_radius`` and far above float noise.
_PROGRESS_EPS = 0.01

#: How early a tick may end the wait at the start (s): sim time summed step by step lands a hair
#: short of the instant the wait ends, which would otherwise hold the mover a whole tick longer.
_START_EPS = 1e-6

#: A route sent ``exact``: how near its last point the mover stops (m), not ``arrival_radius``;
#: how far ahead on the leg it steers (m), never past the leg's end; and from how far off its last
#: point it slows, to no less than a tenth of its speed, so it stops there rather than past it.
EXACT_ARRIVE = 0.01
EXACT_AHEAD = 0.15
EXACT_SLOW = 0.3


#: The share of what a mover's own speed covers in ``stuck_time`` below which a mover too slow to
#: cover ``stuck_eps`` counts as stuck (:meth:`NavCore.stuck_eps`). Half: a mover easing round a
#: corner or slowing onto a goal still makes it, one that has stopped does not.
_SLOW_PROGRESS = 0.5


@dataclass
class NavParams:
    """Navigation / recovery tuning (sane defaults; overridable per mover)."""

    inflation_radius: float = 0.0  # A* clearance; defaults to the mover's radius
    waypoint_radius: float = 0.3  # "reached" radius for intermediate points
    stuck_time: float = 1.5  # s of no progress before declaring stuck
    stuck_eps: float = 0.10  # m travelled within stuck_time -> stuck
    backup_time: float = 0.5  # s to drive away from the blocker
    backup_speed: float = 0.4  # m/s during backup
    max_recovery: int = 4  # consecutive recoveries before skipping goal

    @classmethod
    def from_spec(cls, spec: dict, radius: float) -> NavParams:
        plan = spec.get("planner") or {}
        rec = spec.get("recovery") or {}
        return cls(
            inflation_radius=float(plan.get("inflation_radius", radius)),
            waypoint_radius=float(plan.get("waypoint_radius", 0.3)),
            stuck_time=float(rec.get("stuck_time", 1.5)),
            stuck_eps=float(rec.get("stuck_eps", 0.10)),
            backup_time=float(rec.get("backup_time", 0.5)),
            backup_speed=float(rec.get("backup_speed", 0.4)),
            max_recovery=int(rec.get("max_recovery", 4)),
        )


class NavCore:
    """State + logic for one agent's navigation, shared by the py-trees leaves.

    ``st`` is anything satisfying :class:`~roqsim_nav.state.NavStateLike`, such as the plain
    :class:`~roqsim_nav.state.NavState`.
    ``planner`` is a :class:`~roqsim_nav.planner.GridPlanner` or ``None`` (then paths are straight
    lines to each goal -- recovery still applies).

    ``uniform(lo, hi)`` is where the one random draw in this module -- a waypoint's dwell -- comes
    from, and it is **required**. Randomness belongs to the run, not to this module: the only
    correct source is the run's own counter-based stream (``ctx.rng_for``), so there is no default
    to fall back to. A module-level generator would make a dwell unreproducible while looking
    exactly like a working one.

    Pass something that draws **freshly on each call** --
    ``lambda lo, hi: ctx.rng_for(name).uniform(lo, hi)`` -- not a bound method of one generator held
    for the run. ``rng_for`` is keyed on ``(seed, run, sim_time, name)``, so a per-call draw is a
    pure function of the moment the mover arrived and replays exactly under the same seed. A held
    generator is a stateful stream instead: its position depends on how many draws preceded it, and
    the draw happens when this object is constructed rather than when the dwell is needed.
    """

    def __init__(self, st, planner, params: NavParams, *, uniform):
        self._uniform = uniform
        self.st = st
        self.planner = planner
        self.p = params
        self.pref_vel = np.zeros(2)
        # per-tick inputs, refreshed by the controller before each tick
        self._t = 0.0
        self._pos = np.array(st.pos, dtype=float)
        self._blocker = None  # nearest blocking agent xy, or None
        #: Arc curvature to the pure-pursuit carrot, for a base that steers by curvature rather than
        #: by heading error. Zero for the waypoint follower, which does not compute one.
        self.curvature = 0.0
        #: The current route is walked as given: straight legs between its points, the planner not
        #: asked. Set by a route sent ``exact``, and dropped by the next route.
        self.exact = False
        #: The mover is beside its route, stepping aside round what is in it: a goal is passed by
        #: progress along the route, not only within a radius. Set by the controller each tick.
        self.beside = False
        self.reset()

    # -- lifecycle -----------------------------------------------------------------------------
    def reset(self) -> None:
        st = self.st
        st.goal_idx = 1 % len(st.waypoints)
        st.path = None
        st.path_idx = 0
        st.done = False
        self._recover_until = 0.0
        self._recover_count = 0
        self._backup_vel = np.zeros(2)
        self._recover_from = None  # where the last recovery started, for the progress reset
        self._dwell_until = 0.0  # standing-idle-at-goal until this sim time
        #: Whether the start's dwell is still to be drawn, on the first tick of the route; set by
        #: :meth:`wait_at_start` for a route the mover starts from, not for one it resumes.
        self._start_pending = False
        self._leave_at = 0.0  # standing at the start until this sim time
        self._hist = []  # list[(t, x, y)] for stuck detection
        self.pref_vel = np.zeros(2)
        self._blocker = None
        #: Why this route did not reach every goal, or ``""``: the first goal it could not plan to or
        #: gave up on. Read by the navigator when the route finishes, so a failed route is reported
        #: as one rather than as an arrival.
        self.failure = ""
        if self.planner is not None:
            # A run plans against the world as built, never against what the last one ran into.
            self.planner.forget_blockages()

    def wait_at_start(self) -> None:
        """Stand at the start for its dwell before setting off, once: the dwell's first entry.

        Called for a route a run starts from; a route with no goal past its start has none, the
        start being its one goal, dwelt at on arrival. The wait is drawn on the route's first tick,
        through the same ``uniform`` as every other dwell, so a random one is a function of the
        moment the route started; a looping route's dwell on coming back to its start is that entry
        again, read on arrival like any goal's.
        """
        self._start_pending = True
        self._leave_at = 0.0

    def at_start(self) -> bool:
        """Whether the mover is still standing at its start for the start's dwell; while it is,
        its preferred velocity is zero."""
        st = self.st
        if self._start_pending:
            self._start_pending = False
            # What was seen before the route's first tick is no progress to judge: a route held
            # until `start_route` would read its hold as stuck and back off on release.
            self.forget_progress()
            # A route with no goal past its start has the start as its only goal, whose dwell is
            # read on arriving there, as any goal's: waiting here too would wait it twice.
            lo, hi = st.dwell[0] if st.dwell and len(st.waypoints) > 1 else (0.0, 0.0)
            if hi > 0.0:
                self._leave_at = self._t + self._uniform(lo, hi)
        if self._leave_at <= 0.0:
            return False
        if self._t < self._leave_at - _START_EPS:
            self.pref_vel = np.zeros(2)
            return True
        self._leave_at = 0.0
        self._hist = []  # don't read the wait as "stuck"
        return False

    def observe(self, t, pos, blocker) -> None:
        """Feed the current sim time, world position and nearest blocker (xy or None) before
        ticking."""
        self._t = float(t)
        self._pos = np.asarray(pos, dtype=float)
        self._blocker = None if blocker is None else np.asarray(blocker, dtype=float)
        # `max_recovery` bounds CONSECUTIVE recoveries, so getting somewhere has to clear the
        # count. Resetting only on goal arrival would make that false for the case it matters in: a
        # mover working its way out of a pocket takes several recover-and-replan cycles to get free,
        # and would exhaust its budget and abandon the goal while it was still making progress. The
        # threshold is the distance a backup itself covers -- having moved further than the last
        # manoeuvre pushed it is the evidence that this is not the same wedge.
        if self._recover_count and self._recover_from is not None:
            moved = float(np.linalg.norm(self._pos - self._recover_from))
            if moved > self.p.backup_speed * self.p.backup_time:
                self._recover_count = 0
                self._recover_from = None
        self._hist.append((self._t, self._pos[0], self._pos[1]))
        # Keep ONE sample older than the cutoff, not none. Dropping every sample older than
        # `t - stuck_time` leaves a window that always spans slightly LESS than stuck_time, and
        # `is_stuck` requires at least that much -- so with samples arriving at a fixed rate the
        # test could never pass and no mover could ever detect itself stuck. Trimming on the SECOND
        # sample keeps the window spanning stuck_time or more, which is what the check reads.
        cutoff = self._t - self.p.stuck_time
        while len(self._hist) > 2 and self._hist[1][0] < cutoff:
            self._hist.pop(0)

    def forget_progress(self) -> None:
        """Discard the movement history stuck-detection reads, keeping only the latest sample.

        For a mover that is deliberately holding still -- yielding to traffic it must not drive into
        -- rather than failing to move. Both look identical to :meth:`is_stuck`, which only knows
        that the position has not changed for a while, so the layer that knows *why* has to say so.
        Without this a paused mover declares itself stuck after ``stuck_time`` and recovers out of a
        pause it was supposed to be waiting through.
        """
        self._hist = self._hist[-1:]
        self._recover_until = 0.0

    # -- shared leaf logic ---------------------------------------------------------------------
    def is_stuck(self) -> bool:
        st = self.st
        if (
            st.done
            or self._t < self._recover_until
            or self._t < self._dwell_until
            or self._start_pending
            or self._leave_at > 0.0
        ):
            # Not stuck -- deliberately dwelling at a goal, or at its start: before the route's
            # first tick has drawn its wait, and during it until the follower releases it, which
            # also clears the history the wait filled.
            return False
        if len(self._hist) < 2 or (self._t - self._hist[0][0]) < self.p.stuck_time:
            return False  # not enough history yet
        if self._dwell_until > 0.0 and self._hist[0][0] < self._dwell_until:
            # A dwell that is over but not yet released: the recovery branch is ticked before the
            # follower that releases it and clears the history it filled, so it sees the dwell end
            # first. Standing through it is no wedge; only what came after it is judged.
            self._hist = [h for h in self._hist if h[0] >= self._dwell_until]
            if len(self._hist) < 2 or (self._t - self._hist[0][0]) < self.p.stuck_time:
                return False
        xs = np.array([[x, y] for _, x, y in self._hist])
        travelled = float(np.linalg.norm(xs - self._pos, axis=1).max())
        return travelled < self.stuck_eps()

    def stuck_eps(self) -> float:
        """Less progress than this (m) over ``stuck_time`` is stuck: ``stuck_eps``, or for a mover
        whose own speed covers less than that in ``stuck_time``, :data:`_SLOW_PROGRESS` of what it
        does cover.

        A fixed distance reads a slow mover's pace as a wedge: walking its route freely, it never
        covers ``stuck_eps`` in the window, so every window ends in a recovery that backs it off
        against its heading, and it walks backwards off its route. Scaled to its speed, it walks its
        route at that speed, a slow mover that stops is still caught, and a mover at speed 0 -- asked
        to make no progress -- is never stuck and stands. From ``stuck_eps / (_SLOW_PROGRESS *
        stuck_time)`` up (0.13 m/s by default) the threshold is ``stuck_eps`` as given.
        """
        own = _SLOW_PROGRESS * max(float(self.st.speed), 0.0) * self.p.stuck_time
        return min(self.p.stuck_eps, own)

    def start_recovery(self) -> None:
        """Back away from the blocker (or reverse the last heading), then drop the path so the
        navigate branch replans from the unwedged pose. After ``max_recovery`` consecutive attempts
        (the count clears on reaching a goal or on moving clear of the last backup), give up on this
        goal, record it in :attr:`failure`, and move on so we never loop forever."""
        st = self.st
        self._recover_count += 1
        if self._recover_count > self.p.max_recovery:
            self._note_failure(
                f"gave up on goal {self._goal_text()} after {self.p.max_recovery} recoveries"
            )
            self._recover_count = 0
            self._recover_from = None
            self._recover_until = 0.0
            self._backup_vel = np.zeros(2)
            self._advance_goal()  # skip the unreachable goal
            st.path = None
            st.path_idx = 0
            self.pref_vel = np.zeros(2)
            return
        if self._blocker is not None:
            away = self._pos - self._blocker
        else:  # reverse recent travel, else current yaw
            away = -np.array([math.cos(st.yaw), math.sin(st.yaw)])
        n = float(np.linalg.norm(away))
        away = away / n if n > 1e-6 else np.array([-math.cos(st.yaw), -math.sin(st.yaw)])
        self._backup_vel = away * self.p.backup_speed
        self._recover_from = self._pos.copy()
        self._recover_until = self._t + self.p.backup_time
        st.path = None
        st.path_idx = 0

    def recovery_active(self) -> bool:
        return self._t < self._recover_until

    def needs_recovery(self) -> bool:
        """True while the recovery branch should own the tick: a backup already in progress, or
        freshly detected stuck. Never on a route sent ``exact``: a recovery leaves the route."""
        if self.exact:
            return False
        return self.recovery_active() or self.is_stuck()

    def recovery_vel(self):
        self.pref_vel = self._backup_vel
        return self.pref_vel

    def ensure_path(self) -> bool:
        """Make sure ``st.path`` heads to the current goal. Returns False when there is no goal to
        pursue: the route is done, or the planner found no path to the goal.

        Without a planner (a world with no walls) the path is the straight leg. With one, a goal it
        cannot reach ends the route as failed -- :attr:`failure` says which goal -- rather than
        becoming a straight leg: that leg runs through the wall the planner could not get round, and
        a pose-written body would walk through it and report an arrival.
        """
        st = self.st
        if st.done:
            return False
        if st.path:
            return True
        goal = (float(st.waypoints[st.goal_idx][0]), float(st.waypoints[st.goal_idx][1]))
        if self.planner is None or self.exact:
            st.path = [goal]
        else:
            path = self.planner.plan((self._pos[0], self._pos[1]), goal, now=self._t)
            if not path:
                self._note_failure(
                    f"goal {self._goal_text()} is unreachable from "
                    f"({self._pos[0]:.2f}, {self._pos[1]:.2f}): the planner finds no path"
                )
                st.done = True
                self.pref_vel = np.zeros(2)
                return False
            st.path = path
        st.path_idx = 0
        return True

    def _note_failure(self, reason: str) -> None:
        """Record why the route misses a goal; the first reason is the one reported."""
        if not self.failure:
            self.failure = reason

    def _goal_text(self) -> str:
        goal = self.st.waypoints[self.st.goal_idx]
        return f"{self.st.goal_idx} at ({float(goal[0]):.2f}, {float(goal[1]):.2f})"

    def follow_path(self, depth: int = 0) -> bool:
        """Steer toward the next path point; advance through the path and on to the next goal
        (loop-aware). Resets the recovery counter on progress."""
        st = self.st
        if not st.path:
            self.pref_vel = np.zeros(2)
            return False
        # Skip reached intermediate points; the final point uses arrival_radius.
        while st.path_idx < len(st.path):
            tgt = np.array(st.path[st.path_idx], dtype=float)
            last = st.path_idx == len(st.path) - 1
            radius = st.arrival_radius if last else self.p.waypoint_radius
            reached = float(np.linalg.norm(tgt - self._pos)) < radius
            if not reached and last and self.beside and not self._dwells():
                # Beside its route (stepping aside), the goal is passed once the mover is past it
                # along the route, as the pure pursuit follower has it; one it dwells at it reaches.
                reached = self._reached_goal()
            if reached:
                if last:  # reached the goal
                    lo, hi = st.dwell[st.goal_idx] if st.dwell else (0.0, 0.0)
                    if hi > 0.0:  # pause and stand-idle here for a while
                        if self._dwell_until <= 0.0:
                            self._dwell_until = self._t + self._uniform(lo, hi)
                        if self._t < self._dwell_until:
                            self.pref_vel = np.zeros(2)
                            return True
                        self._dwell_until = 0.0  # done dwelling -> proceed
                        self._hist = []  # don't read the idle dwell as "stuck"
                    self._recover_count = 0
                    if not self._advance_goal():
                        self.pref_vel = np.zeros(2)
                        return True
                    st.path = None
                    st.path_idx = 0
                    if not self.ensure_path():
                        return False
                    # Bounded, as follow_path_pure_pursuit is: a looping route whose every goal is
                    # already within reach (one waypoint looped onto itself) would otherwise pass
                    # goals for ever and blow the Python stack from inside a physics step.
                    if depth >= _MAX_GOALS_PER_TICK:
                        logger.warning(
                            "navigator passed %d goals in one tick; holding. Every goal is reading "
                            "as already reached, which is a route with nowhere to go, not progress.",
                            depth,
                        )
                        self.pref_vel = np.zeros(2)
                        return True
                    return self.follow_path(depth=depth + 1)
                st.path_idx += 1
            else:
                break
        if st.path_idx >= len(st.path):
            self.pref_vel = np.zeros(2)
            return True
        tgt = np.array(st.path[st.path_idx], dtype=float)
        to = tgt - self._pos
        dist = float(np.linalg.norm(to))
        self.pref_vel = (to / dist * st.speed) if dist > 1e-6 else np.zeros(2)
        return True

    def follow_exact(self, depth: int = 0) -> bool:
        """Walk a route sent ``exact`` as given: along each straight leg from the point before to
        the next, steering at a point :data:`EXACT_AHEAD` on along the leg and never past its end,
        so no corner is cut; a point is passed once the mover's projection on its leg reaches it,
        not within a radius of it; and the last is stopped at within :data:`EXACT_ARRIVE`, the
        mover slowing over the last :data:`EXACT_SLOW`, not at ``arrival_radius``."""
        st = self.st
        if not st.path:
            self.pref_vel = np.zeros(2)
            return False
        a = np.asarray(self._anchor(), dtype=float)
        b = np.asarray(st.path[st.path_idx], dtype=float)
        leg = b - a
        length = float(np.linalg.norm(leg))
        along = 1.0 if length < 1e-9 else float(np.dot(self._pos - a, leg)) / length
        last = self._goal_after() is None and st.path_idx == len(st.path) - 1
        if (last and float(np.linalg.norm(b - self._pos)) < EXACT_ARRIVE) or (
            not last and along >= length - 1e-6
        ):
            if st.path_idx < len(st.path) - 1:
                st.path_idx += 1
            else:
                self._recover_count = 0
                if not self._advance_goal():
                    self.pref_vel = np.zeros(2)
                    return True
                st.path = None
                st.path_idx = 0
                if not self.ensure_path():
                    return False
            if depth >= _MAX_GOALS_PER_TICK:
                self.pref_vel = np.zeros(2)
                return True
            return self.follow_exact(depth=depth + 1)
        ahead = b if length < 1e-9 else a + leg * min(1.0, (along + EXACT_AHEAD) / length)
        to = ahead - self._pos
        dist = float(np.linalg.norm(to))
        speed = st.speed
        if last:
            speed *= min(1.0, max(0.1, float(np.linalg.norm(b - self._pos)) / EXACT_SLOW))
        self.pref_vel = (to / dist * speed) if dist > 1e-9 else np.zeros(2)
        return True

    def follow_path_pure_pursuit(self, lookahead: float, depth: int = 0) -> bool:
        """Track the path itself, rather than chasing the end of the current leg.

        The difference from :meth:`follow_path` is two changes that have to be made together, which
        is why this is a separate follower and not a switch inside that one:

        * **Steering** aims at a carrot a fixed ``lookahead`` along the route -- and the route
          continues past the current goal onto the ones after it, so the carrot rounds a corner
          before the mover reaches it. Cross-track error is then bounded by the lookahead instead of
          by how close the mover must get before it gives up on a waypoint.
        * **Progress** advances the goal when the mover *crosses the goal*, tested as passing the
          plane through it perpendicular to the approach -- not when it comes within
          ``arrival_radius`` of it. This is the half that cannot be omitted: pure pursuit
          deliberately does not drive at the goal, so a follower still waiting for proximity reaches
          that radius late or never, and the mover stalls short of the corner. (It does, measurably,
          when only the steering is overridden.)

        The final goal of a non-looping route is the exception and still uses ``arrival_radius``:
        there is nothing to round onto, and the mover has to stop *at* the goal rather than cross it.
        """
        st = self.st
        if not st.path:
            self.pref_vel = np.zeros(2)
            return False

        if self._reached_goal():
            lo, hi = st.dwell[st.goal_idx] if st.dwell else (0.0, 0.0)
            if hi > 0.0:
                if self._dwell_until <= 0.0:
                    self._dwell_until = self._t + self._uniform(lo, hi)
                if self._t < self._dwell_until:
                    self.pref_vel = np.zeros(2)
                    return True
                self._dwell_until = 0.0
                self._hist = []  # don't read the idle dwell as "stuck"
            self._recover_count = 0
            if not self._advance_goal():
                self.pref_vel = np.zeros(2)
                return True
            st.path = None
            st.path_idx = 0
            if not self.ensure_path():
                return False
            # A bounded loop rather than tail recursion: passing several goals in one tick is
            # legitimate (a short leg, a slow tick), but a logic error that makes every goal read as
            # reached should degrade into standing still with a warning, not blow the Python stack
            # from inside a physics step.
            if depth >= _MAX_GOALS_PER_TICK:
                logger.warning(
                    "navigator passed %d goals in one tick; holding. This means every goal is "
                    "reading as already reached, which is a progress-measurement bug, not a route.",
                    depth,
                )
                self.pref_vel = np.zeros(2)
                return True
            return self.follow_path_pure_pursuit(lookahead, depth=depth + 1)

        route = self.route_ahead()
        self.pref_vel, self.curvature = pure_pursuit(
            route, self._pos, float(st.yaw), lookahead=lookahead, speed=st.speed
        )
        return True

    def route_ahead(self) -> list[tuple[float, float]]:
        """The polyline still to be driven: the leg the mover is on, the rest of the current path,
        then the goal after it.

        Continuing past the current goal is what lets the carrot round a corner instead of aiming at
        its end.

        **It starts at the anchor the current goal is approached from**, so the leg the mover is on
        is part of it. Without that leg the polyline begins at the current goal, and a route that
        comes back to where the mover stands -- out and back, the goal after the current one being
        its own start -- ends exactly there: the mover projects onto that far end, the remaining
        length reads as zero, and it never sets off.

        **It extends exactly one goal past the current one, and no further -- and not at all where the
        route turns back there by more than 90 degrees** (:meth:`_turns_back`), where the goal is
        stopped at instead. One goal is all the carrot needs to round the upcoming corner, and
        stopping there is what keeps the polyline from crossing itself: the carrot and the
        projection are both found by projecting the mover onto this polyline, which is ambiguous the
        moment the same place appears on it twice. Carrying the whole remainder of a looping route
        does exactly that -- the route comes back round to where the mover is standing, the
        projection lands on that later pass, the remaining length reads as zero, and the end-of-path
        easing scales the mover's speed to nothing. It parks, on a route with no end. A bounded
        window cannot express that however the route is shaped.
        """
        st = self.st
        route = [self._anchor(), *(tuple(float(v) for v in p) for p in st.path[st.path_idx :])]
        after = self._goal_after()
        if after is not None and not self._turns_back(route, after):
            route.append(after)
        return route

    def _goal_after(self) -> tuple[float, float] | None:
        """The goal after the current one, or ``None`` at the end of a route that does not loop."""
        st = self.st
        goals = [tuple(float(v) for v in p) for p in st.waypoints]
        after = goals[st.goal_idx + 1 :] or (goals[:1] if st.loop else [])
        return after[0] if after else None

    @staticmethod
    def _turns_back(route, after) -> bool:
        """Whether leaving the last point of ``route`` for ``after`` turns by more than 90 degrees.

        ``route`` ends at the current goal. Carried round such a turn, the carrot's polyline runs back
        alongside itself -- on an out-and-back route, on top of itself -- so the mover's projection
        lands on the way back before it has arrived, and it turns early and never stops at the goal.
        """
        goal = np.asarray(route[-1], dtype=float)
        arriving = goal - np.asarray(route[-2], dtype=float)
        leaving = np.asarray(after, dtype=float) - goal
        return float(arriving @ leaving) < 0.0

    def _reached_goal(self) -> bool:
        """Whether the current goal counts as passed, measured as **progress along the route**.

        Not "am I within a radius of it" -- pure pursuit deliberately does not drive at the goal, so
        proximity is reached late or never and the mover stalls short of the corner.

        Not "have I crossed the plane through it" either, which is the obvious fix and is also
        wrong: a tracker that rounds a corner passes *inside* it, so it never crosses that plane at
        all. Both failures are silent in the same way -- the carrot keeps dragging the mover along
        the route while ``goal_idx`` sits still, so it appears to work while ``done`` never fires and
        progress reporting is nonsense.

        What does hold under cutting is arc length: the projection of the mover onto the route only
        ever moves forward, so "the projection is at or past the goal" is monotone and corner-shape
        independent. It is what the RPP family uses.
        """
        st = self.st
        goal = np.asarray(st.path[-1], dtype=float)
        after = self._goal_after()
        leg = [self._anchor(), *(tuple(float(v) for v in p) for p in st.path[st.path_idx :])]
        if after is None or self._turns_back(leg, after):
            # Nothing to round onto -- the end of the route, or a turn back the carrot is not carried
            # round: stop AT it, the way any goal-reaching controller must.
            return float(np.linalg.norm(goal - self._pos)) < st.arrival_radius
        # Progress is measured from a fixed ANCHOR behind the mover -- the point the current goal is
        # being approached from. Measuring from the route's own start does not work: with no
        # intermediate path points the goal IS the first route point, so the arc length to it is
        # zero and every goal reads as reached on the first tick.
        route = self._progress_route()
        goal_at = self._arc_length(route, len(st.path) - st.path_idx)
        travelled = self._arc_length(route, len(route) - 1) - path_remaining(route, self._pos)
        return travelled >= goal_at - _PROGRESS_EPS

    def _dwells(self) -> bool:
        """Whether the mover is to dwell at its current goal."""
        st = self.st
        return bool(st.dwell) and st.dwell[st.goal_idx][1] > 0.0

    def _progress_route(self) -> list[tuple[float, float]]:
        """The polyline progress is measured along: anchor, then the path, then the goals after it.

        Built here rather than reused from :meth:`route_ahead`, which serves the *carrot*: it starts
        from the same anchor but carries only one goal past the current one, where progress is
        measured along every goal still ahead. One route per question is cheaper than one route
        with a caveat.
        """
        st = self.st
        goals = [tuple(float(v) for v in p) for p in st.waypoints]
        return [
            self._anchor(),
            *(tuple(float(v) for v in p) for p in st.path[st.path_idx :]),
            *goals[st.goal_idx + 1 :],
        ]

    def _anchor(self) -> tuple[float, float]:
        """The fixed point the current goal is being approached from."""
        st = self.st
        prev = (
            st.path[st.path_idx - 1]
            if st.path_idx >= 1
            else st.waypoints[(st.goal_idx - 1) % len(st.waypoints)]
        )
        return tuple(float(v) for v in prev)

    @staticmethod
    def _arc_length(route, upto: int) -> float:
        """Arc length from the start of ``route`` to its ``upto``-th point."""
        total = 0.0
        for i in range(max(0, min(upto, len(route) - 1))):
            a = np.asarray(route[i], dtype=float)
            b = np.asarray(route[i + 1], dtype=float)
            total += float(np.linalg.norm(b - a))
        return total

    def _advance_goal(self) -> bool:
        st = self.st
        n = len(st.waypoints)
        if n <= 1:
            st.done = True
            return False
        nxt = st.goal_idx + 1
        if nxt < n:
            st.goal_idx = nxt
            return True
        if st.loop:
            st.goal_idx = 0
            return True
        st.done = True
        return False

    # -- progress reporting (consumed by goal-driven interfaces, e.g. NavigateThroughPoses) -----
    def remaining(self) -> tuple[int, float]:
        """``(goals_remaining, distance_remaining)`` along the current route.

        ``distance_remaining`` sums the leg to the active goal plus the straight-line legs between
        the goals still ahead -- the same estimate nav2's controllers report as feedback.
        """
        st = self.st
        if st.done:
            return 0, 0.0
        n = len(st.waypoints)
        idx = st.goal_idx
        goals_left = (n - idx) if not st.loop else 1
        dist = float(np.linalg.norm(np.asarray(st.waypoints[idx], float) - self._pos))
        if not st.loop:
            for i in range(idx, n - 1):
                a = np.asarray(st.waypoints[i], float)
                b = np.asarray(st.waypoints[i + 1], float)
                dist += float(np.linalg.norm(b - a))
        return int(goals_left), dist


# -- py-trees leaves ---------------------------------------------------------------------------
class _Leaf(py_trees.behaviour.Behaviour):
    def __init__(self, name, core):
        super().__init__(name)
        self.core = core


class _IsStuck(_Leaf):
    def update(self):
        s = py_trees.common.Status
        return s.SUCCESS if self.core.needs_recovery() else s.FAILURE


class _BackUpThenReplan(_Leaf):
    def update(self):
        s = py_trees.common.Status
        if not self.core.recovery_active():
            self.core.start_recovery()
        self.core.recovery_vel()
        return s.RUNNING if self.core.recovery_active() else s.SUCCESS


class _EnsurePath(_Leaf):
    def update(self):
        s = py_trees.common.Status
        return s.SUCCESS if self.core.ensure_path() else s.FAILURE


class _FollowPath(_Leaf):
    def update(self):
        s = py_trees.common.Status
        if self.core.at_start():
            return s.SUCCESS
        follow = self.core.follow_exact if self.core.exact else self.core.follow_path
        return s.SUCCESS if follow() else s.FAILURE


class _FollowPathPurePursuit(_Leaf):
    def __init__(self, name, core, lookahead: float):
        super().__init__(name, core)
        self.lookahead = float(lookahead)

    def update(self):
        s = py_trees.common.Status
        if self.core.at_start():
            return s.SUCCESS
        if self.core.exact:
            return s.SUCCESS if self.core.follow_exact() else s.FAILURE
        return s.SUCCESS if self.core.follow_path_pure_pursuit(self.lookahead) else s.FAILURE


def build_tree(core: NavCore, *, recovery: bool = True, lookahead: float | None = None):
    """A ticked py-trees ``BehaviourTree`` for one navigating agent.

    ``lookahead`` selects the path tracker: ``None`` keeps the waypoint follower (steer at the goal,
    advance on proximity), a distance switches to pure pursuit (steer at a carrot on the path,
    advance on crossing the goal). The pedestrian stack keeps the former by default -- a walker
    rounding corners by its arrival radius is how a pedestrian looks.

    ``recovery=False`` drops the higher-priority recovery branch, leaving ``navigate`` alone. That is
    the difference between an agent that gets itself unstuck -- backing up and re-planning, so its
    trajectory can differ from run to run -- and one whose path is planned once and then only ever
    followed or paused. Which is wanted is the experiment's call: a wandering pedestrian usually
    wants recovery, an obstacle whose motion must be identical in every repetition of a cell does
    not. The branch is omitted rather than disabled so that a tick costs nothing when it is off.
    """
    follow = (
        _FollowPath("FollowPath", core)
        if lookahead is None
        else _FollowPathPurePursuit("PurePursuit", core, lookahead)
    )
    navigate = py_trees.composites.Sequence(
        name="navigate", memory=False, children=[_EnsurePath("EnsurePath", core), follow]
    )
    if not recovery:
        return py_trees.trees.BehaviourTree(navigate)
    recover = py_trees.composites.Sequence(
        name="recovery",
        memory=False,
        children=[_IsStuck("IsStuck", core), _BackUpThenReplan("BackUp", core)],
    )
    root = py_trees.composites.Selector(name="root", memory=False, children=[recover, navigate])
    return py_trees.trees.BehaviourTree(root)
