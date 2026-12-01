"""Reciprocal give-way: rules that get two movers past each other.

The default model. Each agent changes course by itself, to a side the encounter decides (below);
``orca`` solves every agent's velocity jointly, and resolves a crowd this does not.

What it does, per agent, per solve:

* look at the other agents within ``neighbor_dist``;
* for each, extrapolate the straight-line closest approach at the current velocities, and treat it
  as a conflict when that approach falls inside both radii plus the clearance it keeps --
  ``clearance``, and ``clearance_time`` more for each m/s the two close at -- within ``horizon``
  seconds;
* alter course to one side, more strongly the sooner and the tighter the conflict.

**What comes out is a course change, not a lateral step.** The lateral push is an intermediate: the
result is renormalised back to the commanded speed, so the model emits the same speed on a rotated
heading and never asks a body to translate sideways. That matters because the avoidance layer is
shared by everything that moves -- a wheeled base cannot strafe, and a model that told it to would
be unusable on the majority of what this package drives. How the course change is realised is the
embodiment's business: a differential base turns and drives, a car steers, a walker or an
omnidirectional base may strafe if it likes.

Two properties are what make it work rather than merely move things about:

**It picks a side by the encounter, and by a rule where the encounter does not say.** A mover
crossing its way is passed behind, on the side it comes from. It crosses as it goes: where its
body faces, within 60 degrees of how it moves, else how it moves, so a neighbour pushed a little
sideways while facing our way does not cross it, and a cart pushed across our way does. One
coming the other way, standing, or going the same way is passed on the side it is on, judged
against how the two face relative to each other, which both of a pair see alike, each reading
itself as the other sees it; one standing that does not face us, or where the two face alike or
close in across our way, is judged beside our heading. It reads only what can be seen of another:
where it is, how it moves and where its body faces
(:meth:`~roqsim_nav.avoidance.AvoidanceModel.face`), never what its planner wants. For one on its
line, both give way to their own right, so a head-on pair resolves into a pass rather than into the
mirror-image dance two greedy avoiders fall into. ``side: left`` mirrors that rule for a
left-hand-traffic world; every agent in a world must agree, which is why it is set once on the model
rather than per agent.

**It is deterministic.** No sampling, no state carried between solves, no iteration order
dependence -- the same encounter replays identically, which is the point of an opponent.

What it is not: it does not reason about who yields to whom, it cannot squeeze through a gap it does
not fit, and it will not resolve a crowd the way a proper velocity-obstacle solver does. It is a
lower bound on useful, and ``orca`` is there when the encounter is the experiment rather than the
traffic around it. The forward caution probe still backs it up: giving way shapes a velocity, and
stopping is what happens when shaping is not enough.
"""

from __future__ import annotations

import numpy as np

from . import NO_AGENT, AvoidanceModel

#: Below this the relative motion is too slow for a closest-approach time to mean anything.
_STILL = 1e-6

#: Slower than this, another agent is standing, not crossing: it is passed on the side it is on.
_STANDING = 0.1

#: How far to one side another agent must pass, where the two come nearest, for that to decide the
#: side it is passed on; nearer, it is on the line, and the rule (``side``) does.
_ON_THE_LINE = 0.05

#: The cosine below which two facings differ across our way rather than along it, so that they
#: say nothing about which side of it the other is on (about 73 degrees).
_ACROSS = 0.3

#: How little two facings may differ (the length of their difference, of unit vectors) and still
#: say which side one passes the other on: below it they face alike.
_ALIKE = 0.2

#: The cosine past which a moving agent's facing stands for the way it goes (60 degrees); further
#: off, it goes the way it moves.
_FACING_ALONG = 0.5

#: The cosine past which another agent is coming the other way, head-on; between it and its negative
#: it is crossing.
_HEAD_ON = 0.7


def _seen_way(agent: dict):
    """The way an agent is seen to go, a unit vector, or ``None``. Moving, the way it moves, or
    where its body faces where that is within 60 degrees of it (:data:`_FACING_ALONG`): a cart
    pushed sideways, a base strafing or a body whose front is not its x-axis goes where it moves,
    whatever it faces. Standing, where its body faces, where it has a facing; else ``None``. Every
    mover alike: whether it gives way is its controller's setting, which nobody can see."""
    facing = agent["facing"]
    vel = agent["vel"]
    speed = float(np.linalg.norm(vel))
    if speed > _STANDING:
        way = vel / speed
        if facing is not None and float(facing @ way) > _FACING_ALONG:
            return facing
        return way
    return facing


class GiveWayModel(AvoidanceModel):
    """Deterministic reciprocal give-way, in pure numpy."""

    params_schema = ("neighbor_dist", "horizon", "clearance", "clearance_time", "strength", "side")

    #: Parameters it once read, and what replaced each.
    retired_params = {
        "margin": "the gap it keeps is `clearance` (m), and `clearance_time` (s) more for each m/s "
        "the two close at"
    }

    def __init__(self) -> None:
        self._agents: dict[int, dict] = {}
        self._result: dict[int, np.ndarray] = {}
        self._next = 0
        self.neighbor_dist = 4.0
        self.horizon = 4.0
        #: The gap it keeps between two discs passing (m), and how much more for each m/s they
        #: close at (s).
        self.clearance = 0.24
        self.clearance_time = 0.06
        self.strength = 1.6
        self.side = "right"
        self._excluded: dict[int, set[int]] = {}
        #: What each agent's mover perceives, as agent ids; an agent not here sees every other.
        self._perceived: dict[int, set[int]] = {}

    def configure(self, ctx, params: dict) -> None:
        self.neighbor_dist = float(params.get("neighbor_dist", self.neighbor_dist))
        self.horizon = float(params.get("horizon", self.horizon))
        self.clearance = float(params.get("clearance", self.clearance))
        self.clearance_time = float(params.get("clearance_time", self.clearance_time))
        self.strength = float(params.get("strength", self.strength))
        self.side = str(params.get("side", self.side))
        if self.side not in ("right", "left"):
            raise ValueError("avoidance 'side' must be 'right' or 'left'")

    def add_agent(self, key, *, radius, max_speed, yields, params):
        aid = self._next
        self._next += 1
        self._agents[aid] = {
            "key": key,
            "radius": float(radius),
            "max_speed": float(max_speed),
            "yields": bool(yields),
            "pos": np.zeros(2),
            "vel": np.zeros(2),
            "pref": np.zeros(2),
            "present": True,
            "facing": None,
        }
        return aid

    def add_static(self, polygons) -> None:
        """Walls are the planner's business here.

        Deliberately ignored rather than approximated: this model shapes a velocity around *movers*,
        and a course change that pushed an agent into a wall the planner had carefully routed around
        would be worse than none. The caution probe stops for anything this does not handle.
        """

    def submit(self, aid, pos, vel, pref_vel, *, present: bool = True) -> None:
        if aid == NO_AGENT:
            return
        agent = self._agents[aid]
        agent["pos"] = np.asarray(pos, dtype=float)[:2]
        agent["vel"] = np.asarray(vel, dtype=float)[:2]
        agent["pref"] = np.asarray(pref_vel, dtype=float)[:2]
        agent["present"] = bool(present)

    def solve(self, dt: float) -> None:
        self._result = {}
        for aid, me in self._agents.items():
            pref = me["pref"]
            speed = float(np.linalg.norm(pref))
            # A non-yielding agent is not this model's to move, and a stopped one has no course to
            # alter -- stopping is the caution probe's job, and overriding it here would undo it.
            if not me["yields"] or not me["present"] or speed < _STILL:
                self._result[aid] = pref
                continue
            push = np.zeros(2)
            skip = self._excluded.get(aid, ())
            sees = self._perceived.get(aid)
            for other, they in self._agents.items():
                if other == aid or not they["present"] or other in skip:
                    continue
                if sees is not None and other not in sees:
                    continue
                push += self._avoid(me, they, pref)
            if not push.any():
                self._result[aid] = pref
                continue
            shaped = pref + push * speed
            # Keep the commanded SPEED: giving way changes where the mover is going, not how fast.
            # This is also what makes the result embodiment-neutral -- same speed, rotated heading,
            # which every base can execute, rather than a sideways translation only some can.
            # Letting the push add speed would make an agent accelerate out of a conflict, which
            # reads as panic and breaks the constant-speed assumption the follower is built on.
            norm = float(np.linalg.norm(shaped))
            self._result[aid] = pref if norm < _STILL else shaped / norm * speed

    def _avoid(self, me: dict, they: dict, pref: np.ndarray) -> np.ndarray:
        """The lateral push one neighbour contributes, or zero when there is no conflict."""
        rel_p = they["pos"] - me["pos"]
        distance = float(np.linalg.norm(rel_p))
        if distance > self.neighbor_dist or distance < _STILL:
            return np.zeros(2)
        # Whether and when they conflict: our INTENDED velocity against their actual one, reacting
        # to what they are doing. Which way to give way is read from what is seen of it below.
        rel_v = pref - they["vel"]
        closing = float(rel_p @ rel_v)
        if closing <= 0.0:  # already separating
            return np.zeros(2)
        speed_sq = float(rel_v @ rel_v)
        if speed_sq < _STILL:
            return np.zeros(2)
        t_closest = closing / speed_sq
        if t_closest > self.horizon:
            return np.zeros(2)
        miss = float(np.linalg.norm(rel_p - rel_v * t_closest))
        clearance = (
            me["radius"]
            + they["radius"]
            + self.clearance
            + self.clearance_time * float(np.sqrt(speed_sq))
        )
        if miss >= clearance:
            return np.zeros(2)
        heading = pref / float(np.linalg.norm(pref))
        right = np.array([heading[1], -heading[0]])
        rule = right if self.side == "right" else -right
        # Whether it crosses our way is read from what can be seen of it: that it moves, and the way
        # its body faces where that is near the way it moves (_seen_way) -- a neighbour giving way
        # a little sideways beside us, still facing our way, is not crossing it.
        their = _seen_way(they)
        moving = float(np.linalg.norm(they["vel"])) > _STANDING
        if moving and their is not None and abs(float(heading @ their)) < _HEAD_ON:
            # Crossing: pass behind it, on the side it comes from.
            lateral = -right if float(their @ right) > 0.0 else right
        else:
            # Head-on, standing, or going our way: pass it on the side it is on, by the rule on
            # its line.
            lateral = self._side(me, they, rel_p, pref, right, rule)
        urgency = 1.0 - t_closest / self.horizon
        tightness = 1.0 - miss / clearance
        return lateral * (self.strength * urgency * tightness)

    def _side(self, me, they, rel_p, pref, right, rule) -> np.ndarray:
        """Which way to give way to one coming the other way, standing, or going our way: away
        from the side it passes on, and by the rule (``side``) where it passes on our line.

        The side is read from what each can see of the other: where the other is, and where each
        is seen to go (:func:`_seen_way`) -- moving, its body facing (:meth:`face`) where that is
        within 60 degrees of how it moves, else how it moves; standing, its facing. We read
        ourselves as the others see us, and by our heading only where nothing is seen of us. One
        standing that does not face us, or of which nothing is seen, is passed on the side it is
        on beside our heading. Against how the two face relative to each other -- ours less its
        -- the other passes on one side; both of a pair see that alike, mirrored, so each passes the
        other on the same shoulder and the pair parts. Judged against each one's own heading
        instead, two whose headings differ (round a corner) or one already beside the other's way,
        on the side the rule turns toward, can each read the other on a different side and give way
        into each other -- the closer, the more urgently.

        Where the two face nearly alike, or their facings differ more across our way than along it
        -- two going the same way that close in from beside each other -- that says nothing about
        which side of our way the other is on, and the side is where it is beside our heading: each
        of such a pair, its heading near the other's, reads the other on the opposite side.
        """
        heading = pref / float(np.linalg.norm(pref))
        theirs = _seen_way(they)
        if (
            theirs is not None
            and float(np.linalg.norm(they["vel"])) <= _STANDING
            and float(heading @ theirs) > -_HEAD_ON
        ):
            # Standing, it shows where it will go only by facing us: one facing across or along our
            # way is passed where it stands, robot or walker alike.
            theirs = None
        if theirs is None:
            # Nothing seen of where it goes: it is passed on the side it is on beside our way.
            mine, theirs = heading, np.zeros(2)
        else:
            # Ourselves as the others see us (_seen_way): our facing where it is near the way we
            # move, else that way; standing, our facing; else where we want to go.
            mine = _seen_way(me)
            if mine is None:
                mine = heading
        along = mine - theirs
        size = float(np.linalg.norm(along))
        if size < _ALIKE or abs(float(along @ heading)) / max(size, _STILL) < _ACROSS:
            miss, along = rel_p, heading
        else:
            along = along / size
            miss = rel_p - along * float(rel_p @ along)
        # Positive: it passes on the left of how we face relative to it.
        off = float(along[0] * miss[1] - along[1] * miss[0])
        if abs(off) < _ON_THE_LINE:
            return rule
        away = np.array([along[1], -along[0]]) if off > 0.0 else np.array([-along[1], along[0]])
        return right if float(away @ right) > 0.0 else -right

    def face(self, aid, yaw) -> None:
        if aid == NO_AGENT or aid not in self._agents:
            return
        self._agents[aid]["facing"] = (
            None if yaw is None else np.array([np.cos(float(yaw)), np.sin(float(yaw))])
        )

    def result(self, aid) -> np.ndarray:
        if aid == NO_AGENT:
            return self._agents.get(aid, {}).get("pref", np.zeros(2))
        return self._result.get(aid, self._agents[aid]["pref"])

    def exclude(self, aid, other) -> None:
        self._excluded.setdefault(aid, set()).add(other)

    def perceive(self, aid, others) -> None:
        self._perceived[aid] = set(others)

    def reset(self) -> None:
        self._perceived = {}
        self._result = {}
        for agent in self._agents.values():
            agent["vel"] = np.zeros(2)
            agent["pref"] = np.zeros(2)
            agent["facing"] = None
