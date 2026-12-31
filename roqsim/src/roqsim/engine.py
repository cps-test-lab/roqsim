"""The engine: owns the plugin pipeline and the MuJoCo model/data lifecycle.

The engine does NOT own pacing or the loop — a *driver* (the standalone runner or the
scenario-execution adapter) calls :meth:`setup`, :meth:`reset`, :meth:`step`, :meth:`shutdown`.

Lifecycle::

    setup()   -> build phase: plugin.build(spec) for all, then plugin.build_late(spec) for all;
                 spec.compile(); make data;
                 plugin.configure(ctx); mj_forward (the initial state's poses, no time advance)
    reset()   -> mj_resetData; plugin.on_reset(ctx); mj_forward; report an interpenetrating start
    step()    -> drain posted commands; plugin.pre_step; keep the poses' instant (ctx.step_start:
                 before mj_step, after it under RK4); mj_step; plugin.post_step; snapshot
                 (mj_step1, GravityReaction, mj_step2 when a drive holds a mechanism on a moving base);
                 refused until a reset() has run since setup()
    idle()    -> drain posted commands; mj_forward if any ran (a paused driver, no time advance)
    shutdown()-> plugin.shutdown(ctx) in reverse order

A driver holds the engine in a ``with`` block: entering runs :meth:`setup`, leaving runs
:meth:`shutdown`, whether the body returned or raised::

    engine = Engine(cfg)
    engine.ctx.seed = seed      # before setup: configure may read it
    with engine:
        engine.reset()
        ...

A trial starts at :meth:`reset`, so :meth:`step` raises until one has run since :meth:`setup`: a set-up
engine is posed for inspection, but no plugin's ``on_reset`` has restored its initial state.

With ``profile=True`` every hook call is timed (:meth:`timing_report`, per-plugin per-hook
wall-time), so is the physics step itself (the ``<physics>`` row: ``mj_step``, or ``mj_step1``,
``gravity_reaction`` and ``mj_step2`` for a step taken in two halves), and the one-shot load
phases — plugin resolution, world load, compile, data creation — are recorded for
:meth:`load_report`. Profiling off (the default) does no timing work at all.
"""

from __future__ import annotations

import contextlib
import copy
import logging
import time
from collections import defaultdict
from pathlib import Path

try:
    import mujoco
except Exception as err:  # noqa: BLE001 — add a readable cause, then re-raise with the chain
    # Importing mujoco pulls in its GL backend (selected by MUJOCO_GL). A broken OpenGL/EGL
    # install or a bad MUJOCO_GL — e.g. MUJOCO_GL=egl atop a PyOpenGL EGL that fails to load —
    # crashes here with a cryptic "undefined symbol" deep in ctypes. Surface the likely cause.
    raise ImportError(
        "failed to import MuJoCo — it may not be installed, or (more often) MUJOCO_GL points "
        "at a broken GL backend. Try unsetting MUJOCO_GL, or for headless rendering set "
        "MUJOCO_GL=egl only after installing libegl1/libglvnd0."
    ) from err

from . import entity_pose
from .actuators import GravityReaction
from .assets import deduplicate_assets
from .conditions import write_to_spec as write_conditions
from .config import (
    SIM_OPTION_KEYS,
    SimConfig,
    drop_transport,
    drop_transport_plugins,
    instantiate_plugins,
)
from .context import SimContext
from .endpoint import apply_world_frame_ids, apply_world_qos
from .flex import AUTO, IntegratorChoice, check_flex_options, resolve_integrator
from .frames import reroot_at_odometry_children
from .interpenetration import Interpenetration, interpenetrations, summary
from .lights import summary as lights_summary
from .lights import undrawn_lights
from .plugin import Plugin, PluginError
from .presence import arm_gravity_compensation
from .rendering import RenderService
from .runs import RunNames
from .seed import PREVIEW_SEED
from .solref import floor_rule, floor_text, solref_floor
from .world import build_world, world_file

_EMPTY_MJCF = "<mujoco><worldbody/></mujoco>"

# Reserved timing group for one-shot engine phases (resolve/load/compile). '<' cannot occur in a
# plugin name, so this never collides with a per-plugin timing key.
_ENGINE_GROUP = "<engine>"

#: Timing group for the physics step under ``profile=True``: a row of :meth:`Engine.timing_report`
#: beside the plugins', reserved the same way.
PHYSICS_GROUP = "<physics>"
#: Timing group for the render service's per-tick batch (``tick``), under ``profile=True``.
RENDER_GROUP = "<render>"

_INTEGRATORS = {
    "euler": mujoco.mjtIntegrator.mjINT_EULER,
    "rk4": mujoco.mjtIntegrator.mjINT_RK4,
    "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT,
    "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
    # What a flex with elasticity or passive contact requires; ``sim.integrator: auto`` picks it for
    # such a model (see :mod:`roqsim.flex`).
    "discrete": mujoco.mjtIntegrator.mjINT_DISCRETE,
}

#: Constraint solvers, for ``sim.solver``. Newton converges in far fewer iterations than PGS/CG and is
#: what a contact-rich (grasping) world wants; MuJoCo's own default is Newton, so this is for worlds
#: that need to say otherwise or to be explicit.
_SOLVERS = {
    "pgs": mujoco.mjtSolver.mjSOL_PGS,
    "cg": mujoco.mjtSolver.mjSOL_CG,
    "newton": mujoco.mjtSolver.mjSOL_NEWTON,
}

#: Friction cone, for ``sim.cone``. Pyramidal is MuJoCo's default and is cheaper; elliptic is the
#: physically correct cone and matters when the *tangential* force is the measurement rather than an
#: incidental — an insertion benchmark reads F_x/F_y directly, and a pyramidal cone quantises their
#: direction to the pyramid's facets.
_CONES = {
    "pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL,
    "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC,
}

#: Global contact overrides, for ``sim.contact_override``. These are MuJoCo's ``o_solref`` /
#: ``o_solimp`` / ``o_friction``, which replace *every* contact's own parameters — but only while the
#: ``override`` flag is enabled, which is why setting them is one key and not three.
#:
#: They are here for FIDELITY first. A published model that enables MuJoCo's global override has to be
#: reproducible as published, and these three are the values such a model states — and often the ones
#: it randomizes, since the flag makes them the only contact parameters in play; without the flag the
#: three have no effect at all. That a sweep over them is then an ordinary campaign factor, needing no
#: bespoke plugin and no hand-edited MJCF per cell, is the second reason rather than the first.
#:
#: GLOBAL, and BEFORE COMPILE — both halves load-bearing. Per-geom ``solref``/``solimp`` stay where
#: they belong, in the model. A change aimed at NAMED geoms, DURING a run, is the ``model_override``
#: plugin: this key cannot be aimed (it replaces every contact's parameters, including the ones a
#: model tuned) and cannot move once the model is built.
_CONTACT_OVERRIDE_KEYS = {
    "solref": ("o_solref", 2),  # (timeconst, dampratio)
    "solimp": ("o_solimp", 5),  # (dmin, dmax, width, midpoint, power)
    "friction": ("o_friction", 5),  # (slide1, slide2, spin, roll1, roll2)
}


class Engine:
    """Drives the MuJoCo model through the plugin lifecycle. One physics thread only."""

    def __init__(
        self,
        config: SimConfig,
        plugins: list[Plugin] | None = None,
        logger: logging.Logger | None = None,
        profile: bool = False,
        preview: bool = False,
        skip_unloadable: bool = False,
    ):
        """Build the engine for *config*.

        *preview* says this driver compiles the world in order to LOOK at it -- a render, a map,
        an export, a load check -- and will never step it into a run whose numbers anyone keeps.
        It pins :data:`roqsim.seed.PREVIEW_SEED` on the context, which is what makes such a tool
        work on a world whose plugins draw.

        The seed is otherwise the driver's to resolve, and an unresolved one raises rather than
        defaulting to zero -- deliberately, because a run whose randomness nobody chose cannot be
        replayed. That rule has no useful meaning for a tool that produces a picture: there is no
        run to replay, and the tool refused a world it could perfectly well have drawn, naming a
        seed the caller has no way to supply. `preview` is how a driver says which of the two it
        is, once, at the place where it is obvious.

        A preview also leaves out the world's transport plugins (:func:`roqsim.config.drop_transport`:
        a class declaring :attr:`roqsim.plugin.Plugin.transport_only`, or a ROS bridge this environment
        cannot resolve). A transport builds no geometry, and its ``configure`` binds a port or waits
        for a peer that a preview never starts. :attr:`dropped_transport` names what went, logged
        once at INFO. The caller's *config* is not changed, so what a world declares stays readable
        from it. *skip_unloadable* additionally leaves out every other ref this environment cannot
        resolve (:func:`roqsim.config.drop_transport_plugins`), for a consumer that wants a picture of
        a world whose third-party plugins are not installed; :attr:`dropped_unloadable` names them,
        logged at WARNING, since the other way to get one is a misspelt ref. Neither applies to
        *plugins* given as instances: the caller chose those.
        """
        if skip_unloadable and not preview:
            raise ValueError(
                "skip_unloadable is for a preview: a run must load every plugin it declares"
            )
        self.logger = logger or logging.getLogger("roqsim.engine")
        #: The transport plugins a preview left out of the build, as ``name (ref)`` or ``ref`` labels.
        self.dropped_transport: list[str] = []
        #: The refs a preview with ``skip_unloadable`` left out because they do not resolve here.
        self.dropped_unloadable: list[str] = []
        if preview and plugins is None:
            config = self._without_transport(config, skip_unloadable)
        self.config = config
        self.ctx = SimContext(config.raw, logger=self.logger)
        #: The engine, for a reader holding only the context (a recorder asking for the plugins).
        self.ctx.engine = self
        self.ctx.preview = preview
        if preview:
            # Assigned HERE and not in `setup`, because a driver may read or override it in
            # between -- and because a fixed seed a caller can see is the whole point: two renders
            # of one world are the same picture.
            self.ctx.seed = PREVIEW_SEED
        self.ctx.sync_enabled = bool(config.sync.get("enabled", False))
        #: The names of this engine's runs (:mod:`roqsim.runs`). A driver that outlives the engine
        #: -- one that rebuilds it for a new world -- assigns the one it holds, so the unnamed runs
        #: of its process keep counting across the rebuild.
        self.runs = RunNames()
        self._setup_done = False
        # Whether a reset() has completed since setup(): step() refuses an engine without one.
        self._reset_done = False
        #: The integrator the model was compiled with and why (:class:`roqsim.flex.IntegratorChoice`);
        #: set by :meth:`setup`, before compile.
        self.integrator: IntegratorChoice | None = None
        #: What the last :meth:`reset` left interpenetrating beyond tolerance, deepest first
        #: (:mod:`roqsim.interpenetration`). Empty until a reset has run.
        self.interpenetrations: list[Interpenetration] = []
        #: Takes the weight a drive holds off the degrees of freedom above it -- a mobile base's free
        #: joint -- between ``mj_step1`` and ``mj_step2`` (:class:`roqsim.actuators.GravityReaction`).
        #: ``None`` when the model has no such mechanism, and then :meth:`step` is one ``mj_step``.
        self._gravity_reaction: GravityReaction | None = None
        # Timing is strictly opt-in: with profile=False neither hooks, the physics step nor load
        # phases pay for a perf_counter call (pre_step/post_step run once per plugin per step).
        self._profile = profile
        # The plugins that override pre_step and post_step, worked out per plugin list (`_stepping`).
        self._stepping_of: tuple[int, int] | None = None
        self._stepping: dict[str, list[Plugin]] = {}
        # timing[group][label] -> [total_seconds, call_count, max_seconds]; groups are plugin
        # names plus the reserved _ENGINE_GROUP and PHYSICS_GROUP. Max is tracked at record time
        # because unnamed plugin instances share their class name as key (240 spawn_models -> one
        # row).
        self._timing: dict[str, dict[str, list]] = defaultdict(
            lambda: defaultdict(lambda: [0.0, 0, 0.0])
        )
        if plugins is not None:
            self.plugins: list[Plugin] = plugins
        else:
            # Covers entry-point scanning, class resolution, and per-plugin validate_config.
            with self._span("resolve_plugins"):
                self.plugins = instantiate_plugins(config)

    def _without_transport(self, config: SimConfig, skip_unloadable: bool) -> SimConfig:
        """A copy of *config* without its transport plugins (and unloadable refs, if asked)."""
        # The drops reassign `plugins` and `unresolved` rather than mutating them, so a shallow copy
        # keeps the caller's lists intact while `resolved` stays shared and still reaches its record.
        config = copy.copy(config)
        self.dropped_transport = drop_transport(config)
        if skip_unloadable:
            _, self.dropped_unloadable = drop_transport_plugins(config)
        if self.dropped_transport:
            self.logger.info(
                "preview: leaving out transport plugin(s) %s", ", ".join(self.dropped_transport)
            )
        if self.dropped_unloadable:
            self.logger.warning(
                "preview: leaving out plugin(s) this environment cannot load: %s -- check the "
                "spelling if you expected one",
                ", ".join(self.dropped_unloadable),
            )
        return config

    # -- lifecycle ----------------------------------------------------------------------------
    def setup(self) -> None:
        """Build the scene from all plugins, compile, create data, and configure plugins.

        ``data`` then describes the model's initial state: ``mj_forward`` has run on it, so body,
        geom, site and camera poses, sensor data and contacts are computed, while ``data.time``
        stays 0. ``configure`` runs before that pass, so a plugin reading a pose there runs its own.
        No plugin's ``on_reset`` has run, so :meth:`step` waits for a :meth:`reset`.
        """
        self._reset_done = False
        with self._span("setup_total"):
            self._setup()
        self._setup_done = True

    def __enter__(self) -> Engine:
        """Run :meth:`setup`. A setup that raises has shut down what it configured."""
        self.setup()
        return self

    def __exit__(self, *exc) -> None:
        self.shutdown()

    def _world_plugins(self) -> list[Plugin]:
        """The plugins that build their own ground + lighting, in declaration order."""
        return [p for p in self.plugins if getattr(p, "provides_world", False)]

    def _check_one_world(self, world_name: str | None) -> None:
        """Refuse a world whose static environment is claimed twice.

        Ground, lighting and enclosure are one slot, filled either by a world definition
        (``sim.world``) or by a ``provides_world`` scene plugin -- never both, and never by two
        such plugins. Both collisions build a scene that compiles: a second ground plane is
        coplanar with the first and a second light only brightens it, so the world looks plausible
        and the robot drives on a floor nobody asked for. What the author wrote is then not what
        ran, which is exactly the difference a campaign is measuring.

        The fix is always to delete one of the two, so the message names both and says so.
        """
        providers = self._world_plugins()
        if len(providers) > 1:
            raise PluginError(
                "two scene plugins each provide the world's ground and lighting: "
                + ", ".join(sorted(p.address for p in providers))
                + ". They build one on top of the other. Keep the one whose environment this "
                "world is, and drop the other."
            )
        if providers and world_name is not None:
            raise PluginError(
                f"sim.world={world_name!r} and the scene plugin {providers[0].address!r}, which "
                "provides its own ground and lighting, both define the static environment. Drop "
                f"sim.world to let {providers[0].address!r} build it, or drop the plugin to sit "
                f"in {world_name!r}."
            )

    def _setup(self) -> None:
        # World definition goes in first, so plugins attach onto it. ``sim.world`` is either a
        # built-in name (ground + lighting) or a path to an MJCF file (a baked scene, e.g.
        # depot/depot.xml) loaded as the base scene. A scene plugin that provides its own
        # ground+light (provides_world, e.g. the mobile floorplan) fills the same slot instead.
        self.ctx.report_progress("Loading the world")
        with self._span("world_load"):
            world_name = self.config.sim.get("world")
            self._check_one_world(world_name)
            world_path = world_file(world_name, self.config.base_dir)
            # Where the world came from, for a plugin that keeps files beside it (baked lighting).
            self.ctx.world_path = Path(world_path) if world_path else None
            self.ctx.world_source = getattr(self.config, "source", None)
            if world_path is not None:
                spec = mujoco.MjSpec.from_file(world_path)
            else:
                spec = mujoco.MjSpec.from_string(_EMPTY_MJCF)
            self.ctx.spec = spec

            # After the check above exactly one of these fills the slot: a loaded MJCF, a
            # ``provides_world`` plugin's own build, or a world definition.
            if world_path is None and not self._world_plugins():
                build_world(spec, world_name)  # a built-in name (or None -> empty_room)

        # Each plugin is told the cut of the plugins after it that remove what was built before them
        # (an opened ceiling), so it can leave out what they would delete one by one from the world.
        cuts = _cuts_after(self.plugins)
        for plugin, cut in zip(self.plugins, cuts, strict=True):
            self.ctx.cut_above = cut
            self._loading(plugin, "build", "Building")
            self._timed(plugin, "build", plugin.build, spec, self.ctx)
        self.ctx.cut_above = None

        # Merge the identical assets that attach duplicated per instance (e.g. 240 copies of one
        # prop's mesh + texture). On by default; ``sim.dedup_assets: false`` opts out for debugging.
        # Once every model is in the spec and before ``build_late``: a plugin there (baked lighting)
        # compiles a copy of the world, which then pays for no duplicate, and adds assets of its own
        # (a bake's composed textures) that are its to keep. Before compile, which is what pays for
        # the duplicates.
        dedup = self.config.sim.get("dedup_assets", True)
        if dedup:
            self.ctx.report_progress("Merging duplicate assets")
            self._dedup_assets(spec, "dedup_assets")
        files = _file_assets(spec) if dedup else set()
        # Every model is in the spec now, so a plugin can link its own to another's.
        for plugin in self.plugins:
            self._loading(plugin, "build_late", "Building")
            self._timed(plugin, "build_late", plugin.build_late, spec, self.ctx)
        # A ``build_late`` that brought in file-backed assets gets them merged as well.
        if dedup and _file_assets(spec) - files:
            self._dedup_assets(spec, "dedup_assets_late")

        # Apply configured physics options before compile, and after every build hook: a stated
        # `sim.timestep` wins over whatever a plugin or the world MJCF wrote, and the integrator is
        # always `sim.integrator`'s.
        if self.config.timestep is not None:
            spec.option.timestep = self.config.timestep
        # After the builds because a plugin may be what adds the flex that decides it. `auto` (the
        # default) is implicitfast for a model without a flex that needs discrete -- what the
        # velocity-servo wheel drives need for stability (Euler blows them up) -- and discrete for
        # one with such a flex, which MuJoCo refuses to compile under anything implicit.
        self.integrator = resolve_integrator(self.config.sim.get("integrator", AUTO), spec)
        spec.option.integrator = _INTEGRATORS[self.integrator.resolved]
        self.config.resolved["integrator"] = self.integrator.resolved
        self.logger.info("integrator: %s (%s)", self.integrator.resolved, self.integrator.reason)

        # Solver effort, left at MuJoCo's defaults unless a world asks for more. A contact-rich world
        # needs more than a navigation world: a grasped object held between two pads creeps out of the
        # jaws at millimetres per second under an under-solved contact -- measured, and it responds to
        # solver/constraint hardness rather than to friction, so it reads as a friction problem and is
        # not one -- so a world that needs a tighter solve asks for one here, in the document, rather
        # than in whatever code happens to build it.
        # SIM_OPTION_KEYS is also what the loader admits, so every key applied here is one a world
        # may carry. Among them the medium, `density`/`viscosity`: MuJoCo defaults both to 0 -- a
        # vacuum -- which is right for a ground robot and wrong for anything that flies, where
        # nothing damps a lateral step, so it rings forever and reads as bad gains rather than as
        # missing air.
        for key in SIM_OPTION_KEYS:
            if (value := self.config.sim.get(key)) is not None:
                setattr(
                    spec.option,
                    key,
                    _SOLVERS[value] if key == "solver" else type(getattr(spec.option, key))(value),
                )
        if (cone := self.config.sim.get("cone")) is not None:
            spec.option.cone = _CONES[cone]
        if (wind := self.config.sim.get("wind")) is not None:
            # Only meaningful with a medium: MuJoCo applies wind as relative velocity into the drag
            # terms, so with density and viscosity at 0 it does nothing at all.
            spec.option.wind = [float(v) for v in wind]
        if (gravity := self.config.sim.get("gravity")) is not None:
            # A fixed-base contact experiment often runs at zero g so the measured wrench carries only
            # contact, not the tool's static weight. That is a property of the experiment, so it is a
            # world key rather than something baked into every model that might be used that way.
            spec.option.gravity = [float(v) for v in gravity]
        self._apply_contact_override(spec)
        # Last, once every option it reads is final: the solver rule depends on the solver and
        # noslip settings, whichever of the world MJCF or `sim` stated them.
        check_flex_options(spec, self.integrator)

        # Name the model so the viewer never shows MuJoCo's default "MuJoCo Model" title: prefer the
        # world's `sim.name`, else keep a meaningful baked name, else "Roqsim".
        sim_name = self.config.sim.get("name")
        if sim_name:
            spec.modelname = str(sim_name)
        elif not spec.modelname or spec.modelname == "MuJoCo Model":
            spec.modelname = "Roqsim"

        # Presence freezes an absent entity by compensating its gravity, and MuJoCo decides whether
        # that field is live at all when the model compiles. Armed for every world rather than for
        # the ones that declare an absent entity: any entity can be deleted at run time.
        arm_gravity_compensation(spec)

        # Into the model, so whatever holds only the model (a renderer, a recording's reader) can
        # say how the world loaded. After every build hook, which is where conditions are raised.
        write_conditions(spec, self.ctx.conditions)

        self.ctx.report_progress("Compiling the model")
        with self._span("compile"):
            self.ctx.model = spec.compile()
        with self._span("make_data"):
            self.ctx.data = mujoco.MjData(self.ctx.model)
            self.ctx.step_start.bind(self.ctx.model)
        # Before configure, where every camera registers its view; nothing renders until one is due.
        self.ctx.render = RenderService.for_config(self.ctx.model, self.config, logger=self.logger)
        # Lights past the renderer's eight compile and are never drawn; every image of the world is
        # then lit otherwise than it reads. Reported, never refused.
        undrawn = undrawn_lights(self.ctx.model)
        if undrawn:
            self.logger.warning("%s", lights_summary(undrawn, self.ctx.model))
        self._gravity_reaction = GravityReaction.of(self.ctx.model)
        if self._gravity_reaction is not None and self.integrator.resolved == "rk4":
            # mj_step2 integrates RK4 as Euler, so stepping in two halves would run a different
            # integrator than the one the world names -- and nothing would say so.
            raise PluginError(
                f"sim.integrator: rk4 cannot step this world: drives on the moving robot(s) rooted "
                f"at {self._gravity_reaction.robots} hold a mechanism up, and the reaction that "
                "keeps its weight on the ground runs between mj_step1 and mj_step2, which integrate "
                "RK4 as Euler -- set sim.integrator: auto (implicitfast), implicit or euler, or "
                "gravity_compensation: false on that robot's spawn if its drives really hold nothing"
            )

        # A failed setup is never handed to a driver, so it shuts down what configure opened itself:
        # every plugin configured so far, the failing one included (it may have opened something
        # before it raised). Build opens nothing, so the build loop needs no such guard.
        configured: list[Plugin] = []
        try:
            for plugin in self.plugins:
                configured.append(plugin)
                # Stamps the endpoints this plugin registers with its address.
                self.ctx.interface.producer = plugin.address
                before = len(self.ctx.interface.all())
                self._loading(plugin, "configure", "Configuring")
                self._timed(plugin, "configure", plugin.configure, self.ctx)
                # After its configure, so an endpoint's options read what configure resolved, and
                # before the next plugin's: a bridge binds the interface in its own configure, and
                # is listed after its producers.
                plugin.register_endpoints(self.ctx)
                self.ctx.interface.producer = ""
                # The world's `qos:` for what this plugin registered, hand-built endpoints included.
                apply_world_qos(plugin, self.ctx.interface.all()[before:])
                # Its `frame_ids:` likewise, before a bridge binds the frame names.
                apply_world_frame_ids(plugin, self.ctx.interface.all()[before:])
                # Each entity the plugin registered gets its core pose endpoint, likewise before a
                # bridge listed next binds.
                entity_pose.register(self.ctx)
                # After configure, because the entity has to be registered before its presence can
                # be set; here rather than inside each plugin so that a plugin registering an entity
                # gets the world's `present:` honoured by declaring that it registers one.
                plugin.apply_declared_presence(self.ctx)
                plugin.check_topic_keys()
            # Every frame chain has registered: an odometry whose child is a frame inside one roots
            # that chain there, before a bridge sends the first static transform.
            for note in reroot_at_odometry_children(self.ctx.interface.all()):
                self.logger.info(note)
            # Every camera has registered: a renderer that cannot give what one asks for fails the
            # load here, naming it, rather than at its first frame.
            self.ctx.render.check()
            # Last, once every plugin has written its part: a world inspected before its first reset
            # -- a geometry check, an export, a test -- reads body, geom, site and camera
            # poses, sensor data and contacts of the initial state, not MjData's zeros, which put
            # every part at the origin. No time passes, and reset() starts from mj_resetData.
            mujoco.mj_forward(self.ctx.model, self.ctx.data)
            self.ctx.step_start.take(self.ctx.data)
        except BaseException:
            self._shutdown_plugins(configured, " after a configure failed")
            self.ctx.render.close()
            self._close_raycast()
            raise

    def _apply_contact_override(self, spec) -> None:
        """Apply ``sim.contact_override`` — MuJoCo's global ``o_solref``/``o_solimp``/``o_friction``.

        Setting any of them enables the ``override`` flag, because without it MuJoCo silently ignores
        all three. That coupling is the whole reason this is one config key: a world that sets
        ``o_solref`` and gets no effect looks like a solver that does not respond to tuning, and the
        missing flag is not visible anywhere in the resulting model.

        A partial vector is padded from MuJoCo's current value rather than zero-filled, so
        ``{solref: [0.05]}`` varies the contact time constant and leaves the damping ratio alone —
        which is what a sweep over one element means.

        A contact time constant below MuJoCo's floor (:func:`roqsim.solref.solref_floor`) is
        refused, because MuJoCo raises it to the floor and says nothing: asked for 0.5 ms at a 2 ms
        step under ``implicitfast``, a world gets 4 ms and a penetration bit-identical to the one it
        was trying to tighten away from. That is the same invisibility this key's unknown-name check
        exists for, one level down -- a value rather than a spelling. The floor is the one for the
        integrator this model compiles with (two steps, or under ``discrete`` about one, depending on
        the damping ratio and ``solimp``), so it is checked here, after the integrator is resolved
        and before compile, rather than at load. It judges the ``o_solref`` the override puts in
        force against the ``o_solimp`` it puts in force, stated or kept from the model.
        """
        override = self.config.sim.get("contact_override")
        if not override:
            return
        for key, (attr, _width) in _CONTACT_OVERRIDE_KEYS.items():
            value = override.get(key)
            if value is None:
                continue
            values = [float(v) for v in (value if isinstance(value, (list, tuple)) else [value])]
            current = list(getattr(spec.option, attr))
            setattr(spec.option, attr, values + current[len(values) :])
        self._check_solref_floor(spec.option, stated="solref" in override)
        spec.option.enableflags |= mujoco.mjtEnableBit.mjENBL_OVERRIDE
        self.logger.info("contact_override active: %s", dict(override))

    @staticmethod
    def _check_solref_floor(option, stated: bool) -> None:
        """Refuse an override time constant MuJoCo would silently raise to its floor.

        Only the standard form is a time constant. A negative ``solref`` is MuJoCo's direct
        parameterisation, where the pair is ``(-stiffness, -damping)`` and no floor applies; refusing
        it would reject a world that is not asking for a time constant at all.
        """
        solref = [float(v) for v in option.o_solref]
        if solref[0] <= 0.0 or solref[1] <= 0.0:
            return
        floor = solref_floor(option, solref, [float(v) for v in option.o_solimp])
        if floor is None or solref[0] >= floor:
            return
        source = "" if stated else ", the model's o_solref that the override puts in force,"
        shown = floor_text(floor)
        raise PluginError(
            f"sim.contact_override.solref: a contact time constant of {solref[0]:.6g} s{source} is "
            f"below MuJoCo's floor of {shown} s ({floor_rule(option)}), which it would silently "
            f"use instead -- the run would report the tighter value and behave as though {shown} s "
            f"had been asked for. Lower sim.timestep to reach it (the floor scales with the step), "
            f"or state {shown} s or more."
        )

    def reset(self, *, run: str | None = None, **params) -> None:
        """Reset physics and let plugins restore initial state: the start of a run.

        ``run`` names the run it starts (:mod:`roqsim.runs`); without one it is the next unnamed
        name of :attr:`runs`. The name keys the run's random draws, so it is set before any
        plugin's ``on_reset``, and one that is not a run name raises before anything is reset.

        ``params`` describe the run being started: they are set on the blackboard as
        ``reset_params`` before any plugin's ``on_reset``, an empty mapping when none are given.
        The scenario-execution adapter forwards the scenario parameters it does not consume here.

        The state it leaves is checked for bodies placed inside one another
        (:func:`roqsim.interpenetration.interpenetrations`): what it finds is kept in
        :attr:`interpenetrations` and logged as one WARNING naming the deepest pairs. Nothing is
        refused, and the state is not touched.

        It is what :meth:`step` waits for after :meth:`setup`. One that raises leaves the engine
        un-reset, so stepping it raises until a reset completes.
        """
        self._require_setup()
        name = self.runs.next(run)
        self._reset_done = False
        # Flush any pending commands so nothing targets the pre-reset state.
        self.ctx.drain_commands()
        # A new run, and the draws' key says so. Set BEFORE the plugins are reset, so anything
        # that starts a recording or draws in its own on_reset has the run it is about to run.
        # `mj_resetData` puts `data.time` back to zero and `rng_for` is keyed on simulated time,
        # so without it every run after the first would replay the first one's noise exactly.
        self.ctx.run = name
        self.ctx.reset_count += 1
        # A stop request ends the trial that made it, not the next one.
        self.ctx.stop_requested = False
        self.ctx.stop_reason = ""
        mujoco.mj_resetData(self.ctx.model, self.ctx.data)
        mujoco.mj_forward(self.ctx.model, self.ctx.data)
        # Set on every reset, so no trial reads the previous one's parameters.
        self.ctx.blackboard.set("reset_params", dict(params))
        # A reset restarts sim time: a frame rendered before it would carry a stamp from the future.
        self.ctx.render.clear()
        for plugin in self.plugins:
            self._timed(plugin, "on_reset", plugin.on_reset, self.ctx)
            # Presence lives in `model`, which mj_resetData does not restore, so a spare spawned
            # in one run would still be in the room at the start of the next.
            plugin.apply_declared_presence(self.ctx)
        # Once more, after every plugin has written its part of the initial state -- a pose, a
        # command, a presence: until the next step, the derived quantities (site poses, sensor data,
        # contacts) must describe that state and not the one before the plugins ran.
        mujoco.mj_forward(self.ctx.model, self.ctx.data)
        self.ctx.step_start.take(self.ctx.data)
        # That state is what the trial starts from, so it is where an overlap the solver will blow
        # apart on the first steps is visible -- and the run's own log is where it must be said,
        # since what follows looks like a controller or protocol fault. Reported, never refused.
        self.interpenetrations = interpenetrations(self.ctx.model, self.ctx.data, self.ctx.entities)
        if self.interpenetrations:
            self.logger.warning("%s", summary(self.interpenetrations))
        for gate in self.ctx.gates():
            gate.reset()
        self._reset_done = True

    def step(self) -> None:
        """Advance one physics step through the plugin pipeline.

        Raises :class:`RuntimeError` on an engine that has not been reset since :meth:`setup`:
        a trial starts from the state :meth:`reset` leaves, with every plugin's ``on_reset`` run.
        """
        self._require_reset()
        # 1) apply all externally-posted mutations on this (physics) thread.
        self.ctx.drain_commands()
        # 2) controllers write actuators.
        self._run_step_hook("pre_step")
        # Between the controllers and the physics: the state this step starts from, as mj_step
        # receives it -- for whoever asked to see it (a recorder's extra state samples) and, unless
        # the integrator leaves the poses at the step's end, as the instant every output of this
        # step describes (ctx.step_start).
        start = self.ctx.step_start
        if not start.after_step:
            start.take(self.ctx.data)
        for observe in self.ctx.before_physics:
            observe(self.ctx)
        # 3) physics. In two halves when a drive holds a mechanism on a moving base, so its weight
        # reaches the ground through that base (roqsim.actuators.GravityReaction).
        m, d = self.ctx.model, self.ctx.data
        if not self._profile:
            if self._gravity_reaction is None:
                mujoco.mj_step(m, d)
            else:
                mujoco.mj_step1(m, d)
                self._gravity_reaction.apply(m, d)
                mujoco.mj_step2(m, d)
        elif self._gravity_reaction is None:
            self._timed_physics("mj_step", mujoco.mj_step, m, d)
        else:
            self._timed_physics("mj_step1", mujoco.mj_step1, m, d)
            self._timed_physics("gravity_reaction", self._gravity_reaction.apply, m, d)
            self._timed_physics("mj_step2", mujoco.mj_step2, m, d)
        # Under RK4 mj_step leaves the poses at the step's end, and the outputs describe that.
        if start.after_step:
            start.take(d)
        for observe in self.ctx.after_physics:
            observe(self.ctx)
        # 4) the cameras due this tick, as one batch per renderer, read in post_step.
        render = self.ctx.render
        if render.views:
            if self._profile:
                t0 = time.perf_counter()
                render.tick(d)
                self._record(RENDER_GROUP, "tick", time.perf_counter() - t0)
            else:
                render.tick(d)
        # 5) sensors/transport/recording read state.
        self._run_step_hook("post_step")
        # 6) snapshot for cross-thread readers.
        self.ctx.publish_snapshot({"time": self.ctx.sim_time})

    def idle(self) -> int:
        """Run posted commands without advancing time; the driver calls it while not stepping.

        A paused run still owes its callers their commands: a service that posts a change and waits
        for it would otherwise time out for as long as the pause lasts. When any command ran,
        ``mj_forward`` brings the derived quantities (body poses, sensor data, contacts) in line
        with what it wrote, so a read before the next step sees the change. ``data.time`` does not
        move and no plugin hook runs. Returns the number of commands run.
        """
        self._require_setup()
        ran = self.ctx.drain_commands()
        if ran:
            mujoco.mj_forward(self.ctx.model, self.ctx.data)
            self.ctx.step_start.take(self.ctx.data)
        return ran

    def shutdown(self) -> None:
        """Tear down plugins in reverse order (best-effort; one failure does not stop the rest).

        A no-op before :meth:`setup` completed and after a shutdown: a setup that failed in
        configure has already shut down what it configured, and nothing else is open.
        """
        if not self._setup_done:
            return
        self._shutdown_plugins(self.plugins, "")
        # After the plugins, which may still read a frame in their shutdown.
        self.ctx.render.close()
        self._close_raycast()
        self._setup_done = False
        self._reset_done = False

    def _close_raycast(self) -> None:
        """Close the ray-cast backends the sensors opened (a device scene, for a GPU one)."""
        if self.ctx.raycast is not None:
            self.ctx.raycast.close()
            self.ctx.raycast = None

    def _shutdown_plugins(self, plugins: list[Plugin], why: str) -> None:
        for plugin in reversed(plugins):
            try:
                self._timed(plugin, "shutdown", plugin.shutdown, self.ctx)
            except Exception:
                self.logger.exception("plugin %s shutdown failed%s", plugin.name, why)

    # -- introspection ------------------------------------------------------------------------
    @property
    def dt(self) -> float:
        return self.ctx.dt

    def timing_report(self) -> dict[str, dict[str, float]]:
        """Return ``{plugin_name: {hook: avg_microseconds_per_call}}`` for the ``--profile`` table.

        The physics step is the :data:`PHYSICS_GROUP` row, so its per-step cost reads beside the
        plugins' hooks: ``mj_step``, or ``mj_step1``/``gravity_reaction``/``mj_step2`` when a drive
        holds a mechanism on a moving base. MuJoCo's own split of the step into its stages is the
        ``step_timers`` plugin's.
        """
        report: dict[str, dict[str, float]] = {}
        for pname, hooks in self._timing.items():
            if pname == _ENGINE_GROUP:
                continue
            report[pname] = {}
            for hook, (total, count, _mx) in hooks.items():
                if count:
                    report[pname][hook] = (total / count) * 1e6
        return report

    def format_timing(self) -> str:
        report = self.timing_report()
        lines = ["physics step and per-plugin hook timing (avg µs/call):"]
        for pname in sorted(report):
            for hook, us in sorted(report[pname].items()):
                lines.append(f"  {pname:24s} {hook:10s} {us:10.2f} µs")
        return "\n".join(lines)

    def load_report(self) -> dict:
        """Load-phase totals: ``{"phases": {label: total_s}, "plugins": {name: {hook: (count,
        total_s, max_s)}}}``.

        ``phases`` are the one-shot engine spans (resolve_plugins, world_load, compile, ...) in
        recording order. ``plugins`` covers the build/configure hooks; instances that don't set an
        entry-level ``name:`` share their class name as key, so a row is typically an aggregate
        (240 spawn_models -> one row), which is why count and per-call max are reported.
        """
        phases = {label: slot[0] for label, slot in self._timing.get(_ENGINE_GROUP, {}).items()}
        plugins: dict[str, dict[str, tuple[int, float, float]]] = {}
        for pname, hooks in self._timing.items():
            if pname == _ENGINE_GROUP:
                continue
            for hook in ("build", "configure"):
                if hook in hooks:
                    total, count, mx = hooks[hook]
                    plugins.setdefault(pname, {})[hook] = (count, total, mx)
        return {"phases": phases, "plugins": plugins}

    def format_load_report(self) -> str:
        report = self.load_report()
        lines = ["load-phase timing (totals, ms):"]
        for label, total in report["phases"].items():
            lines.append(f"  {label:24s} {total * 1e3:10.1f}")
        lines.append("per-plugin build/configure (count / total ms / max ms):")
        rows = [
            (pname, hook, count, total, mx)
            for pname, hooks in report["plugins"].items()
            for hook, (count, total, mx) in hooks.items()
        ]
        for pname, hook, count, total, mx in sorted(rows, key=lambda r: -r[3]):
            lines.append(f"  {pname:24s} {hook:10s} {count:5d} {total * 1e3:10.1f} {mx * 1e3:9.1f}")
        return "\n".join(lines)

    # -- internals ----------------------------------------------------------------------------
    def _dedup_assets(self, spec: mujoco.MjSpec, label: str) -> None:
        with self._span(label):
            merged = deduplicate_assets(spec)
        if any(merged.values()):
            self.logger.info(
                "%s: removed %d meshes and %d textures, merged %d materials",
                label,
                merged["meshes_removed"],
                merged["textures_removed"],
                merged["materials_merged"],
            )

    def _run_step_hook(self, hook: str) -> None:
        """Run *hook* (``pre_step`` or ``post_step``) of every plugin that overrides it, in order.

        A world of furniture has hundreds of plugins that do nothing per step; asking each of them
        on every step costs more than the physics of a small robot, so the ones that override the
        hook are listed once per plugin list.
        """
        key = (id(self.plugins), len(self.plugins))
        if self._stepping_of != key:
            self._stepping = {
                name: [
                    p for p in self.plugins if getattr(type(p), name) is not getattr(Plugin, name)
                ]
                for name in ("pre_step", "post_step")
            }
            self._stepping_of = key
        ctx = self.ctx
        if self._profile:
            for plugin in self._stepping[hook]:
                self._timed(plugin, hook, getattr(plugin, hook), ctx)
            return
        for plugin in self._stepping[hook]:
            getattr(plugin, hook)(ctx)

    def _loading(self, plugin: Plugin, hook: str, verb: str) -> None:
        """Report a loading hook of *plugin* (:meth:`SimContext.report_progress`) when it has one."""
        if self.ctx.progress is not None and getattr(type(plugin), hook) is not getattr(
            Plugin, hook
        ):
            self.ctx.report_progress(f"{verb} {plugin.address}")

    def _timed(self, plugin: Plugin, hook: str, fn, *args) -> None:
        # Skip hooks the plugin did not override (no cost, keeps the timing table clean).
        if getattr(type(plugin), hook) is getattr(Plugin, hook):
            return
        if not self._profile:
            fn(*args)
            return
        t0 = time.perf_counter()
        fn(*args)
        self._record(plugin.name, hook, time.perf_counter() - t0)

    def _timed_physics(self, label: str, fn, *args) -> None:
        t0 = time.perf_counter()
        fn(*args)
        self._record(PHYSICS_GROUP, label, time.perf_counter() - t0)

    def _record(self, group: str, label: str, dt: float) -> None:
        slot = self._timing[group][label]
        slot[0] += dt
        slot[1] += 1
        slot[2] = max(slot[2], dt)

    @contextlib.contextmanager
    def _span(self, label: str, group: str = _ENGINE_GROUP):
        """Time a one-shot phase into the shared timing store (totals; see :meth:`load_report`)."""
        if not self._profile:
            yield
            return
        t0 = time.perf_counter()
        yield
        self._record(group, label, time.perf_counter() - t0)

    def _require_setup(self) -> None:
        if not self._setup_done:
            raise RuntimeError("Engine.setup() must be called before reset()/step()")

    def _require_reset(self) -> None:
        self._require_setup()
        if not self._reset_done:
            raise RuntimeError(
                "Engine.step() on an engine that was set up but not reset: call engine.reset() "
                "first, so every plugin's on_reset has put the world in its initial state"
            )


def _file_assets(spec: mujoco.MjSpec) -> set[str]:
    """The names of the meshes and textures of ``spec`` read from a file."""
    return {m.name for m in spec.meshes if m.file} | {t.name for t in spec.textures if t.file}


def _cuts_after(plugins) -> list[float | None]:
    """For each plugin, the lowest :meth:`~roqsim.plugin.Plugin.removes_above` of those after it."""
    out: list[float | None] = []
    lowest: float | None = None
    for plugin in reversed(plugins):
        out.append(lowest)
        cut = plugin.removes_above()
        if cut is not None:
            lowest = cut if lowest is None else min(lowest, cut)
    return out[::-1]
