"""The ``walker`` embodiment: a navigator's motion, rendered as a walking human.

Registered into ``roqsim_nav.outputs``, which is what makes a pedestrian the *same* navigator a
robot and a prop use. Everything above the output line -- the A* plan, the behaviour tree, the
caution probe, the goal interface, local avoidance -- is shared. What is walker-specific is only
this: the nav root moves, and the body has to look like it walked there.

That is the whole of the difference, and it is a real one. A wheeled base takes a twist and its
drive turns wheels; a prop takes a pose. A walker takes a preferred velocity, integrates the nav
root, then runs CARLA's 2D blendspace -- a speed axis (idle / short shuffle / walk / run) and a
direction axis (turn-in-place, lean, strafe) -- phased by *distance travelled* rather than by time,
so the feet do not slide, and writes all seventeen mocap bodies through forward kinematics.

The gait is what a viewer sees, so this output asks for a faster tick than planning needs
(:attr:`update_hz`), rather than the navigator special-casing a pedestrian by name.
"""

from __future__ import annotations

from types import MappingProxyType

import numpy as np

from roqsim_nav.outputs import NavOutput, OutputUnavailable
from roqsim_walker.animation import animate

#: Blackboard key under which the ``walker`` plugin publishes the animation state it built. The
#: geometry (mocap bodies, skin) and its clip set belong to the plugin that put them in the model;
#: this output only drives them.
STATE_KEY = "walker:anim"

#: The gait is watched, not merely arrived at. 20 Hz is ample to plan at and visibly judders a walk
#: cycle, so this embodiment asks for the rate the pedestrian stack has always run at.
WALKER_UPDATE_HZ = 60.0


#: How a walker meets what is in its way, when its world does not say: its corridor is a person's
#: body wide, 0.46 m, so a walker abreast at a person's spacing is beside it and not in its way; it
#: looks 3 s ahead, slows on the curve of a stop at 1.0 m/s², stands 0.30 m short of something
#: standing or coming the other way and 0.85 m short of a mover crossing ahead, follows what walks
#: ahead of it, waits 0.39 s once the way has cleared and walks off with a 0.54 s time constant; on
#: its route, it steps aside round what stands in its way from 2.2 m before it, up to 1.0 m from its
#: route and 0.24 m clear of it, and is back on its route 4.85 m after. It goes first before a
#: crosser only where the two, as discs, would pass 0.4 m apart edge to edge or more -- 0.8 m centre
#: to centre for a person (0.23 m) and a TurtleBot (0.164 m), the predicted distance at which
#: pedestrians keep going first before a robot -- and otherwise slows to let it go first.
#: ``roqsim_nav``'s navigator documents each key.
WALKER_AVOIDANCE = MappingProxyType(
    {
        "width": 0.46,
        "horizon": 3.0,
        "decel": 1.0,
        "stop_gap": 0.30,
        "wait_gap": 0.85,
        "clear_time": 0.39,
        "tau": 0.54,
        "margin": 0.4,
        "sidestep": MappingProxyType({"max": 1.0, "onset": 2.2, "back": 4.85, "clearance": 0.24}),
    }
)


#: What a walker perceives, when its world does not say: from an eye 1.64 m up, a man's standing eye
#: height, within 75 degrees to either side of its heading, what it has had in sight 0.4 s, and what
#: went out of sight for 4 s after. ``roqsim_nav``'s navigator documents each key.
WALKER_PERCEPTION = MappingProxyType(
    {"eye_height": 1.64, "fov": 75.0, "memory": 4.0, "reaction": 0.4}
)


class WalkerOutput(NavOutput):
    """Moves a walker's nav root and animates its body to match."""

    kinematics = "holonomic"  # a person can step in any direction, including sideways
    update_hz = WALKER_UPDATE_HZ
    avoidance_defaults = WALKER_AVOIDANCE
    perception = WALKER_PERCEPTION
    #: A person's half width, 0.23 m: the disc a walker is to an avoidance model. Its model's hips
    #: are 0.66 m across, wider than a person's.
    agent_radius = 0.23
    #: A held walker turns on the spot towards where it will go (:meth:`hold`).
    turns_in_hold = True

    def __init__(self, config: dict):
        super().__init__(config)
        self._st = None

    def attach(self, ctx, entity) -> None:
        state = (ctx.blackboard.get(STATE_KEY) or {}).get(entity.name)
        if state is None:
            raise OutputUnavailable(
                f"entity {entity.name!r} has no walker animation state, so there is no skeleton to "
                f"drive. This output belongs to a `walker` entry, which builds the humanoid's mocap "
                f"bodies and resolves its motion clips."
            )
        self._st = state

    def emit(self, ctx, pref_vel: np.ndarray, yaw: float, dt: float) -> None:
        st = self._st
        # The blendspace faces where the walker *wants* to go rather than where it is being pushed,
        # so a sidestep reads as a strafe instead of the body whipping round. `animate` reads that
        # intent from the state, so it has to be the velocity we were handed -- after avoidance, but
        # it is still what this walker is trying to do this tick.
        st.pref_vel = np.asarray(pref_vel, dtype=float)
        animate(ctx.data, st, st.pos + st.pref_vel * dt, dt)

    def pose(self, ctx) -> tuple[float, float, float]:
        return float(self._st.pos[0]), float(self._st.pos[1]), float(self._st.yaw)

    def hold(self, ctx, dt: float, facing) -> None:
        """Stand, and turn toward where it will go.

        Real ``dt`` rather than zero, which is the whole difference from :meth:`stop`: the gait is
        blended on a low-passed *speed*, so letting time pass with no travel is what decays it out of
        the walk clip and into the idle one. The feet do not slide while it does, because the walk
        phase advances by distance travelled and that is zero.

        ``facing`` goes in as the intent the blendspace reads, so a waiting walker turns on the spot
        toward the way it is about to leave instead of standing at whatever angle it stopped at.
        """
        st = self._st
        st.pref_vel = np.asarray(facing, dtype=float) if facing is not None else np.zeros(2)
        animate(ctx.data, st, st.pos.copy(), float(dt))

    def stop(self, ctx) -> None:
        """Stand still: re-pose the body where it is, without advancing any clock.

        ``dt = 0`` rather than a frame's worth, and the difference is visible. Stopping happens on
        reset -- right after the owning plugin has posed the skeleton at its start -- so animating a
        frame here would advance the idle clip and settle the body a millimetre off the pose every
        previous run began from. It also happens when traffic blocks the walker, where holding
        the current pose is what standing still means; the blendspace eases into idle on the next
        real tick because the speed it is driven by has fallen to zero.
        """
        st = self._st
        st.pref_vel = np.zeros(2)
        animate(ctx.data, st, st.pos.copy(), 0.0)
