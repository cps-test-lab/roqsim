"""Load and validate the single world YAML, and instantiate its plugin pipeline.

The YAML has two top-level sections::

    sim:
      name: OpenSpace        # optional; viewer window title becomes "Roqsim: <name>"
      timestep: 0.004        # optional; else taken from the model
      pacing: realtime       # realtime | {factor: 4.0} | asap
      integrator: auto       # optional; auto | euler | rk4 | implicit | implicitfast | discrete
      solver: newton         # optional; newton | cg | pgs. Else MuJoCo's default (newton)
      density: 1.225         # optional; kg/m^3. MuJoCo's default is 0, i.e. a vacuum
      viscosity: 1.8e-5      # optional; Pa*s
      contact_override:      # optional; MuJoCo's global o_solref / o_solimp / o_friction
        solref: [0.02, 1.0]  # a short vector keeps MuJoCo's values for the rest
      view:                  # optional initial viewer setup (windowed only; see viewer)
        lookat: [0, 0.4, 0.9]
        distance: 3.2
        azimuth: 130
        elevation: -20
        track: robot         # optional: keep an entity/body centred (MuJoCo tracking camera)
        follow_heading: true # optional: chase cam -- azimuth becomes an offset from the robot's yaw
      sync: {enabled: false} # foreseen lockstep mode (inert in M1)

    components:
      - floorplan:                                # a short-name ref is the entry's key
          size: 3.0                               # its config: opaque, validated by the plugin itself
        name: ground                              # reserved sibling key; identifies this instance
                                                  # (`components:` and `enabled:` are reserved too;
                                                  # `base_dir:` is written by `extends` only)
      - "my_pkg.mod:MyPlugin": { rays: 90 }       # a ref with a ':' MUST be a quoted key (see below)
      - "./plugins/custom.py:Foo": {}             # empty config; file refs are quoted too

``timestep`` and ``integrator`` are applied to the model after every plugin's ``build`` hook and
before compile. A stated ``timestep`` wins over one a plugin or the world MJCF set, and an unstated
one keeps the model's. The integrator is always this key's, whatever a plugin or the MJCF wrote:
``auto`` unless stated, resolved at that point once the model's flexes are known -- ``discrete`` for a model with a flex that has elasticity or passive contact, which MuJoCo
refuses to compile under anything implicit, else ``implicitfast``. The resolved integrator is
logged and recorded in the run's provenance. A stated integrator a flex cannot run under, ``solver:
pgs`` or ``noslip_iterations`` above 0 alongside such a flex, and a flex attached to a mocap body
are refused before compile, naming the key to change -- the rules are :mod:`roqsim.flex`'s.

``contact_override`` is validated in shape here, at load: only ``solref`` / ``solimp`` /
``friction``, each a vector no longer than MuJoCo's. Its ``solref`` is judged later, before compile,
once the integrator is resolved: a time constant below MuJoCo's floor for that integrator
(:func:`roqsim.solref.solref_floor` -- two steps, or under ``discrete`` about one, depending on the
damping ratio and ``solimp``) is refused naming the floor, since MuJoCo would silently use the floor
instead.

Each entry is a mapping with exactly one plugin-ref key (whose value is the plugin's ``config`` map)
plus an optional reserved ``name:`` sibling that names the instance (any plugin may carry one), which
defaults to the ref. An empty config is written ``<ref>: {}`` (or ``<ref>:``).

``name:`` or ``components:`` written one level down, *inside* the config map, is refused rather than
ignored: no plugin reads either out of its own config, so there it can only be a misplaced sibling --
and one that would otherwise leave every entry answering to the plugin's ref.

A plugin ref containing a colon -- the ``module.path:Class`` and ``path/to/file.py:Class`` forms
(see :func:`roqsim.registry.resolve_plugin`) -- **must be quoted** when used as the key, e.g.
``- "my_pkg.mod:MyPlugin": {rays: 90}``. Unquoted it still parses as long as no space follows the
colon, but a stray ``key: value`` space (``- my_pkg.mod: MyPlugin``) would silently split the ref;
quoting keeps the whole ref intact. Short entry-point names never contain a colon, so they need no
quotes.

A world may inherit another with two optional top-level keys (see :func:`_resolve_inheritance`)::

    extends: roqsim_scenes:depot # a parent world YAML ("<package>:<world>" ref or a path)
    disable: [table_2]      # OPTIONAL: drop inherited plugins by name (needs ``extends``)

The parent's ``sim`` is deep-merged (the child wins per key) and the child's ``components`` are
appended after the parent's (minus any ``disable``\\ d). To *modify* an inherited plugin, ``disable``
it and re-add a tweaked copy in the child's ``components``.

Those keys and ``version:`` are the whole top level (:data:`WORLD_KEYS`); any other key is refused.
A world declares no parameters and substitutes nothing into itself: a value that varies per run is
written as its ordinary literal and changed by an *override* (below), which addresses that key in
place. An override is rooted at ``sim`` or ``components`` (:data:`OVERRIDE_ROOTS`) and any other
root is refused, since nothing would read it.

Validation is delegated to each plugin's ``validate_config``; the engine aggregates all errors and
fails fast with one readable report before the build phase.

A caller may override parts of the world before it is built by passing a nested ``overrides`` dict to
:func:`load_config` (see :func:`apply_overrides`). Plugins are addressed **by name** (their ``name:``,
else their plugin ref) rather than by list index, and the value is merged into that plugin's config::

    load_config("world.yaml", {"sim": {"pacing": "asap"},
                               "components": {"floorplan": {"floor": {"reflectance": 0.3}}}})

:func:`overrides_from_dotlist` turns ``["components.floorplan.floor.reflectance=0.3"]`` into that dict,
for command-line use.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .document import check_version, refuse_unknown_keys
from .plugin import VALIDATOR_RAISED, Plugin, PluginError
from .registry import resolve_plugin
from .render_api import DEFAULT_RENDERER, RENDER_MODES
from .world import dir_ref, resolve_dir_ref, resolve_world_yaml_ref

_logger = logging.getLogger("roqsim.config")


@dataclass
class PluginSpec:
    ref: str
    name: str | None
    config: dict
    #: Entries this one owns. A component's owner is the entry it is nested under, so ownership is
    #: the shape of the document rather than a value anyone can write wrong or forget.
    children: list[PluginSpec] = field(default_factory=list)
    #: The entity this entry belongs to: its owner's label, filled in by the loader. ``None`` at the
    #: root, where an entry belongs to the world itself.
    entity: str | None = None
    #: Whether this component runs. ``false`` turns a component off without deleting it, so it is
    #: still addressable, still in the record, and still re-enablable by a later override -- which
    #: makes "is this sensor present" a value a campaign can sweep rather than a structural edit.
    enabled: bool = True
    #: The directory of the document that declared this entry, where the paths in it resolve: a
    #: model file, a plugin file, any file its config names. ``None`` is the world's own
    #: (:attr:`SimConfig.base_dir`). An entry a world inherits through ``extends`` carries its own
    #: document's directory, so a parent's relative path names the parent's file wherever the
    #: child lives. Read it through :func:`entry_dir`.
    base_dir: Path | None = None
    #: :attr:`base_dir` as the ``<package>:<dir>`` ref it was inherited by, for a parent reached by
    #: reference: what the record keeps, so a replay finds the package wherever it is installed.
    base_ref: str | None = None
    #: Where a config key an override set resolves (dotted path -> directory): the world being run,
    #: for an entry whose :attr:`base_dir` is another document's. See :func:`entry_dir`.
    key_dirs: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        """How this entry is addressed among its siblings: its ``name:``, else its plugin ref.

        A ref may be ``module.path:Class`` or ``./file.py:Class`` -- full of dots and colons, neither
        of which can live in a dot-delimited address -- so for those the class part is the label.
        """
        return self.name or self.ref.rpartition(":")[2] or self.ref

    @property
    def address(self) -> str:
        """The dotted path of labels from the root: ``robot``, ``robot.lidar``."""
        return f"{self.entity}.{self.label}" if self.entity else self.label


#: The document key holding the list of entries.
_ENTRIES_KEY = "components"


def document_entries(doc: dict) -> list:
    """The entry list of *doc*; ``[]`` when it has none."""
    return list(doc.get(_ENTRIES_KEY) or [])


def with_document_entries(doc: dict, entries: list) -> dict:
    """*doc* with its entry list replaced."""
    return {**doc, _ENTRIES_KEY: entries}


#: Reserved sibling keys on a components-list entry: everything an entry says about *itself* rather
#: than about the plugin it names. The plugin's own config is the single remaining key, so a plugin
#: can never collide with one of these.
_NAME_KEY = "name"
_CHILDREN_KEY = "components"
_ENABLED_KEY = "enabled"
#: Where the entry's paths resolve (:attr:`PluginSpec.base_dir`). ``extends`` writes it on every entry
#: it brings in from a parent document; a document or an override stating it is refused.
_BASE_DIR_KEY = "base_dir"
_RESERVED_SIBLINGS = frozenset({_NAME_KEY, _CHILDREN_KEY, _ENABLED_KEY, _BASE_DIR_KEY})

#: Reserved siblings that are refused when found INSIDE a plugin's config, where no plugin reads
#: them. ``enabled`` is deliberately not one: a plugin may intercept it in its own config and say
#: something better than "move it out one level" -- for a SUBTRACTIVE plugin such as ``ceiling``,
#: the sibling means the opposite of what a reader writing it into the config intends.
_MISPLACED_IN_CONFIG = frozenset({_NAME_KEY, _CHILDREN_KEY, _BASE_DIR_KEY})


def entry_ref(entry: dict) -> str:
    """The plugin ref of a components-list ``entry`` -- its single non-reserved key.

    Raises :class:`PluginError` if the entry is not a mapping with exactly one plugin-ref key.
    """
    if not isinstance(entry, dict):
        raise PluginError(f"plugin entry must be a mapping, got {type(entry).__name__}")
    refs = [k for k in entry if k not in _RESERVED_SIBLINGS]
    if len(refs) != 1:
        reserved = ", ".join(sorted(_RESERVED_SIBLINGS))
        raise PluginError(
            f"plugin entry must have exactly one plugin-ref key (plus optional {reserved}); "
            f"got keys {list(entry)}"
        )
    return refs[0]


def _refuse_reserved_in_config(ref: str, config: dict | None, where: str) -> None:
    """Refuse a reserved sibling key written one level too deep, inside the plugin's config.

    No plugin reads one -- what an entry says about *itself* is a sibling of the ref -- so the key
    can only be a mistake. Ignoring it would leave the document looking accepted and move the
    failure far from its cause: every component keeps the plugin's default label, and what is
    reported is a duplicate label, or an override that matches nothing, or nothing at all.
    """
    misplaced = sorted(_MISPLACED_IN_CONFIG & set(config or {}))
    if not misplaced:
        return
    if _BASE_DIR_KEY in misplaced:
        # not one to move out: as a sibling it is refused too, since only `extends` writes it
        raise PluginError(
            f"{where}: '{_BASE_DIR_KEY}' is a reserved sibling key that only 'extends' writes, not "
            f"config for '{ref}': an entry's paths resolve against the document that declares it. "
            f"Take it out."
        )
    key = misplaced[0]
    keys = ", ".join(repr(k) for k in misplaced)
    one = len(misplaced) == 1
    raise PluginError(
        f"{where}: {keys} {'is a reserved sibling key' if one else 'are reserved sibling keys'} "
        f"of the plugin ref, not config for '{ref}'. Move {'it' if one else 'them'} out one "
        f"level:\n"
        f"  - {ref}: {{...}}\n"
        f"    {key}: {(config or {})[key]!r}"
    )


def parse_plugin_entry(
    entry: dict,
    where: str = "plugin entry",
    base_dir: Path | None = None,
    base_ref: str | None = None,
) -> PluginSpec:
    """Parse one ``components:`` entry -- ``<ref>: {config}`` plus its reserved siblings -- to a spec.

    A nested ``components:`` list is parsed with it, recursively: those entries belong to *this* one.
    Whether an entry may own components is the producing plugin's call (``provides_entity``) and is
    checked once the ref has been resolved to a class, not here -- this function reads shape only.
    """
    try:
        ref = entry_ref(entry)
    except PluginError as exc:
        raise PluginError(f"{where}: {exc}") from None
    config = entry[ref]
    if config is not None and not isinstance(config, dict):
        raise PluginError(
            f"{where}: config for '{ref}' must be a mapping, got {type(config).__name__}"
        )
    _refuse_reserved_in_config(ref, config, where)
    enabled = entry.get(_ENABLED_KEY, True)
    if not isinstance(enabled, bool):
        raise PluginError(f"{where}: '{_ENABLED_KEY}:' must be true or false, got {enabled!r}")
    stated = entry.get(_BASE_DIR_KEY)
    if stated is not None and not isinstance(stated, str):
        raise PluginError(f"{where}: '{_BASE_DIR_KEY}:' must be a directory, got {stated!r}")
    # A nested entry belongs to the document its owner came from. The sibling is written by
    # inheritance (`_resolve_inheritance`), never by a document: see `_refuse_stated_base_dirs`.
    base_ref = _entry_base_ref(stated) if stated is not None else base_ref
    base_dir = _entry_base_dir(stated) if stated is not None else base_dir
    spec = PluginSpec(
        ref=str(ref),
        name=entry.get(_NAME_KEY),
        config=dict(config or {}),
        enabled=enabled,
        base_dir=base_dir,
        base_ref=base_ref,
    )
    children = entry.get(_CHILDREN_KEY)
    if children is not None and not isinstance(children, list):
        raise PluginError(
            f"{where}: '{_CHILDREN_KEY}:' must be a list of entries, got {type(children).__name__}"
        )
    spec.children = [
        parse_plugin_entry(child, f"{where}.{_CHILDREN_KEY}[{i}]", base_dir, base_ref)
        for i, child in enumerate(children or [])
    ]
    return spec


def entry_dir(spec: PluginSpec, base_dir: Path, key: str | None = None) -> Path:
    """Where ``spec``'s paths resolve: the directory of the document that declared it, else
    ``base_dir``, the world's own. With *key* (a dotted config path, ``model``), the world being run
    where an override set that key or one enclosing it (:attr:`PluginSpec.key_dirs`)."""
    if key is not None and spec.key_dirs:
        parts = key.split(".")
        for n in range(len(parts), 0, -1):
            found = spec.key_dirs.get(".".join(parts[:n]))
            if found is not None:
                return found
    return spec.base_dir if spec.base_dir is not None else base_dir


def _resolve_where(sub: PluginSpec, owner: PluginSpec) -> None:
    """Give *sub*, and each entry nested in it, *owner*'s directory where it states none: what an
    entry expands into resolves, and is recorded, as that entry is -- by ``<package>:<dir>`` ref too."""
    if sub.base_dir is None:
        sub.base_dir, sub.base_ref = owner.base_dir, owner.base_ref
    for child in sub.children:
        _resolve_where(child, sub)


def _is_dir_ref(value: str) -> bool:
    return ":" in value and not Path(value).is_absolute() and not Path(value).exists()


def _entry_base_dir(value: str | None) -> Path | None:
    """The directory an entry's ``base_dir`` names: a path, or a ``<package>:<dir>`` ref."""
    if not value:
        return None
    if _is_dir_ref(value):
        try:
            return resolve_dir_ref(value)
        except FileNotFoundError as exc:
            raise PluginError(str(exc)) from None
    return Path(value)


def _entry_base_ref(value: str | None) -> str | None:
    return value if value and _is_dir_ref(value) else None


def _refuse_stated_base_dirs(entries: list, where: str) -> None:
    """Refuse ``base_dir:`` written on an entry, nested ones too: inheritance alone sets it."""
    for i, e in enumerate(entries):
        if not isinstance(e, dict):
            continue
        if _BASE_DIR_KEY in e:
            raise PluginError(
                f"{where}: components[{i}] states '{_BASE_DIR_KEY}:', which only 'extends' sets: an "
                f"entry's paths resolve against the document that declares it. Take it out."
            )
        children = e.get(_CHILDREN_KEY)
        if isinstance(children, list):
            _refuse_stated_base_dirs(children, f"{where}: components[{i}]")


#: Characters a label may not contain, and why each is reserved. ``.`` separates address segments;
#: the rest are the shapes an address grammar grows into (wildcards, indices, key paths), kept free
#: now so adding one later cannot invalidate a document that was legal when it was written.
_RESERVED_IN_LABEL = ".*#[]=:/"


def _check_label_chars(spec: PluginSpec) -> None:
    """Refuse a ``name:`` that could not be spelled in an address."""
    if spec.name is None:
        return
    bad = sorted({c for c in spec.name if c in _RESERVED_IN_LABEL or c.isspace()})
    if bad:
        shown = " ".join(repr(c) for c in bad)
        raise PluginError(
            f"name {spec.name!r} contains {shown}, which an address cannot spell: an address is a "
            f"dot-separated path of labels ({_RESERVED_IN_LABEL!r} and whitespace are reserved). "
            f"Rename it to something an override could name."
        )


def _check_label_vs_config(spec: PluginSpec) -> None:
    """Refuse a child whose label is also one of its owner's own config keys.

    ``components.robot.pos`` has to mean one thing. If a robot both carries a ``pos:`` and owns a
    component labelled ``pos``, it means two, and no rule chooses between them that is not a
    surprise to somebody.
    """
    clash = sorted({c.label for c in spec.children} & set(spec.config))
    if clash:
        raise PluginError(
            f"'{spec.address}' ({spec.ref}) has a component labelled {clash[0]!r} and a config key "
            f"of the same name, so 'components.{spec.address}.{clash[0]}' would be ambiguous. "
            f"Rename the component."
        )


def resolve_enabled(specs: list[PluginSpec]) -> None:
    """Propagate ``enabled: false`` down the tree, in place.

    Disabling an entry disables everything it owns. Without that the entity is never registered and
    its components hit the soft lookup every one of them does (``ctx.entities.get(...)`` then
    ``if entity else ""``), so a sensor resolves an unprefixed site and fails much later with a
    message about MJCF names -- which is the silent class of failure this design exists to remove.
    The cascade is computed rather than left to the reader, and each spec keeps its own ``enabled``
    so the record shows what was turned off and what merely went with it. Walked at every depth: a
    device mounted on a robot is a component that owns components too.
    """
    for spec in specs:
        if not spec.enabled:
            for child in _subtree(spec):
                child.enabled = False
        else:
            resolve_enabled(spec.children)


def _subtree(spec: PluginSpec) -> list[PluginSpec]:
    out: list[PluginSpec] = []
    for child in spec.children:
        out.append(child)
        out.extend(_subtree(child))
    return out


def _check_labels_unique(specs: list[PluginSpec], owner: str | None) -> None:
    """Refuse two components of one owner answering to the same label.

    A label is what an override addresses, what an entity is registered under, and what a generated
    MJCF name is built from -- so two of them is one instance silently standing in for the other: a
    robot's second lidar collapses into the first, and the document that declared both says nothing
    about it.
    """
    seen: dict[str, PluginSpec] = {}
    for spec in specs:
        # A disabled entry is not a component: it builds nothing, registers no entity and owns no
        # generated MJCF name, so it cannot be the thing another label silently stands in for. It
        # must be skipped, because `disable:` turns an inherited entry OFF rather than removing it
        # (`_apply_disable`) -- so the documented way to modify an inherited plugin, "disable it and
        # re-add a tweaked copy", leaves exactly one live entry and one dead one under one label.
        if not spec.enabled:
            continue
        clash = seen.get(spec.label)
        if clash is not None:
            where = f"'{owner}'" if owner else "this document"
            # Top-level entries are the ones `extends:` inherits, and re-declaring one to swap it
            # is the usual way to land here -- so say how to replace it, not only how to rename.
            replace = (
                f" To replace an inherited '{spec.label}' with this one, write "
                f"'disable: [{spec.label}]' beside 'extends:'."
                if owner is None
                else ""
            )
            raise PluginError(
                f"{where} has two components labelled '{spec.label}' ({clash.ref} and {spec.ref}). "
                f"A label addresses one component, so give at least one of them a 'name:' of its "
                f"own.{replace}"
            )
        seen[spec.label] = spec


def flatten_specs(specs: list[PluginSpec], entity: str | None = None) -> list[PluginSpec]:
    """The tree in build order, each spec wired to the entity that owns it.

    Depth-first with the owner first: a spawn must build before the controllers and sensors that
    attach to it, so the order the pipeline runs in falls out of the document's shape rather than
    having to be maintained by hand. Wiring is done here, in the core, because the owner is *where an
    entry sits* -- there is nothing for a plugin to parse and therefore nothing to get wrong.
    """
    _check_labels_unique(specs, entity)
    out: list[PluginSpec] = []
    for spec in specs:
        spec.entity = entity
        _check_label_chars(spec)
        _check_label_vs_config(spec)
        out.append(spec)
        # Children are wired to their owner's ADDRESS, not its label: labels are unique only among
        # siblings, so two robots each owning an `arm` would otherwise both call their owner "arm".
        out.extend(flatten_specs(spec.children, spec.address))
    return out


@dataclass
class SimConfig:
    sim: dict = field(default_factory=dict)
    #: The EFFECTIVE components, in build order: what the document declares plus what its models'
    #: manifests contribute. Materialised at load time, so every consumer sees what will run.
    plugins: list[PluginSpec] = field(default_factory=list)
    #: What the document itself declared, before expansion -- kept because that is the thing a
    #: reader wrote, and the two are worth being able to tell apart.
    declared: list[PluginSpec] = field(default_factory=list)
    #: ``(ref, message)`` for every ref that would not import, deferred so a scene-only consumer can
    #: still load a world whose transport is not installed. :func:`instantiate_plugins` refuses.
    unresolved: list[tuple[str, str]] = field(default_factory=list)
    base_dir: Path = field(default_factory=Path.cwd)
    raw: dict = field(default_factory=dict)
    #: The world YAML this config was loaded from (``None`` for one built from a dict): what a message
    #: names when it tells the user a command to run on the world.
    source: Path | None = None
    #: ``sim`` values the engine settled at setup where the document left the choice to it --
    #: ``integrator``, which ``auto`` resolves once the model's flexes are known. Overlaid on ``sim``
    #: in :meth:`as_record`, so a run's provenance states what ran rather than what was delegated.
    resolved: dict = field(default_factory=dict)

    # -- the record a run leaves ---------------------------------------------------------------

    def as_record(self) -> dict:
        """This config as plain data, for a run's provenance.

        The RESOLVED tree, not the document plus the overrides that were applied to it. A recording
        that stored only the recipe had to re-run the whole load path to be replayed, which coupled
        replay to the override grammar: any change to it invalidated every recording ever made. What
        ran is recorded outright, so rebuilding reads rather than re-interprets. That includes the
        ``sim`` values the engine resolved (:attr:`resolved`): ``integrator: auto`` is recorded as
        the integrator it became.
        """
        return {
            "sim": {**self.sim, **self.resolved},
            "base_dir": str(self.base_dir),
            "components": [
                {
                    "address": spec.address,
                    "ref": spec.ref,
                    "name": spec.name,
                    "entity": spec.entity,
                    "enabled": spec.enabled,
                    "config": spec.config,
                    # only where it differs from the world's: an entry inherited from elsewhere,
                    # by reference where it was reached by one
                    **(
                        {"base_dir": spec.base_ref or str(spec.base_dir)}
                        if spec.base_dir is not None and spec.base_dir != self.base_dir
                        else {}
                    ),
                    **(
                        {"key_dirs": {k: str(v) for k, v in spec.key_dirs.items()}}
                        if spec.key_dirs
                        else {}
                    ),
                }
                for spec in self.plugins
            ],
        }

    @classmethod
    def from_record(cls, record: dict) -> SimConfig:
        """Rebuild a config from :meth:`as_record`.

        The components are already flat and in build order, and each already knows its entity -- so
        this is a read, and nothing here can disagree with what the run actually had. The one thing
        it resolves is an entry's ``<package>:<dir>`` ``base_dir``, which raises ``PluginError``
        where that package is not installed.
        """
        specs = [
            PluginSpec(
                ref=c["ref"],
                name=c.get("name"),
                config=dict(c.get("config") or {}),
                entity=c.get("entity"),
                enabled=bool(c.get("enabled", True)),
                base_dir=_entry_base_dir(c.get("base_dir")),
                base_ref=_entry_base_ref(c.get("base_dir")),
                key_dirs={k: Path(v) for k, v in (c.get("key_dirs") or {}).items()},
            )
            for c in record.get("components") or []
        ]
        return cls(
            sim=dict(record.get("sim") or {}),
            plugins=specs,
            declared=specs,
            base_dir=Path(record.get("base_dir") or Path.cwd()),
            raw={"sim": dict(record.get("sim") or {})},
        )

    # -- convenience accessors for the ``sim:`` block -----------------------------------------
    @property
    def name(self) -> str | None:
        """Display name for the viewer window (``Roqsim: <name>``); ``None`` keeps MuJoCo's
        model-derived name. Cosmetic, windowed-only (see :func:`roqsim.window_branding.brand_window_async`)."""
        n = self.sim.get("name")
        return None if n is None else str(n)

    @property
    def timestep(self) -> float | None:
        ts = self.sim.get("timestep")
        return None if ts is None else float(ts)

    @property
    def seed(self) -> int | None:
        """The run's noise seed, or ``None`` to draw one.

        Sensor noise is drawn from :meth:`roqsim.context.SimContext.rng_for`, which is
        keyed on this. Stating it here rather than only on the command line is what lets
        a seed be set the same way as every other simulator setting -- through
        ``--set``/``--override``, and therefore from whatever drives the run.

        ``None`` means "draw one and announce it", which is NOT the same as ``0``: a
        seed of zero is a chosen seed like any other.
        """
        v = self.sim.get("seed")
        return None if v is None else int(v)

    @property
    def pacing(self) -> Any:
        return self.sim.get("pacing", "realtime")

    @property
    def sync(self) -> dict:
        return dict(self.sim.get("sync", {}) or {})

    @property
    def renderer(self) -> str:
        """The renderer every camera draws through unless it names its own (``sim.renderer``)."""
        return str(self.sim.get("renderer") or DEFAULT_RENDERER)

    @property
    def render(self) -> dict:
        """The render service's own settings (``sim.render``), defaults filled in."""
        return {**RENDER_DEFAULTS, **(self.sim.get("render") or {})}

    @property
    def renderers(self) -> dict:
        """Each renderer's settings block (``sim.renderers.<name>``)."""
        return {str(k): dict(v or {}) for k, v in (self.sim.get("renderers") or {}).items()}

    @property
    def view(self) -> dict:
        """Initial viewer setup; windowed only (ignored in headless mode). See :mod:`roqsim.viewer`.

        Free camera (``lookat``/``distance``/``azimuth``/``elevation``) — any subset; omitted keys
        keep MuJoCo's model-derived default. ``track`` (entity or body name) instead attaches the
        camera to a robot, and ``follow_heading`` makes it a chase cam.

        Camera only: the Simulate side panels are run-level switches (``roqsim --left-ui`` /
        ``--right-ui``), and a world still naming ``left_ui``/``right_ui`` here is rejected.
        """
        return dict(self.sim.get("view", {}) or {})


# -- world inheritance (``extends`` / ``disable``) ---------------------------------------------
#
# A world YAML may inherit another world's ``sim`` block and ``components`` list, then add, remove, or
# modify elements::
#
#     extends: roqsim_scenes:depot # parent world YAML: a "<package>:<world>" ref or a path
#     sim: {timestep: 0.001}         # deep-merged over the parent's sim (child wins per key)
#     disable: [table_2]      # drop inherited entries by identity (name: sibling / config name)
#     components: [ ... ]            # child entries are APPENDED after the (kept) parent entries
#
# The two primitives -- append (child ``components``) and remove (``disable``) -- also cover
# *modify*: disable the inherited entry and re-add a tweaked copy in the child's ``components``.


def _is_package_ref(ext: Any) -> bool:
    """Whether an ``extends`` value is a ``<package>:<world>`` ref rather than a path."""
    return isinstance(ext, str) and ":" in ext and not Path(ext).exists()


def _package_world(world: Any, ext: str) -> Any:
    """A package parent's *relative file* ``sim.world`` as a ``<package>:<path>`` ref.

    The parent was reached by reference, so what it names beside itself is named by reference too,
    never by where this interpreter happens to have the package installed. That is what lets a
    run's provenance rebuild on another machine: an absolute path into one ``dist-packages`` exists
    nowhere else, while ``roqsim_scenes:depot/depot.xml`` resolves wherever the package is. Built-in
    names, refs and absolute paths are left as they are.
    """
    if not isinstance(world, str) or ":" in world or Path(world).is_absolute():
        return world
    is_path = world.endswith((".xml", ".mjcf")) or "/" in world or os.sep in world
    if not is_path:
        return world
    package = ext.partition(":")[0]
    return f"{package}:{world}"


def _absolutize_world(world: Any, parent_dir: Path) -> Any:
    """Rewrite a parent's *relative file* ``sim.world`` to an absolute path (so it still resolves
    when the inheriting child lives in another dir). Built-in names and ``<package>:<world>`` refs
    resolve globally and are left untouched."""
    if not isinstance(world, str) or ":" in world:
        return world
    is_path = world.endswith((".xml", ".mjcf")) or "/" in world or os.sep in world
    if not is_path or Path(world).is_absolute():
        return world
    return str((parent_dir / world).resolve())


def _resolve_extends_target(ext: Any, base_dir: Path) -> Path:
    """Resolve an ``extends`` value (a ``<package>:<world>`` ref or a path relative to the child
    YAML's dir) to the parent world YAML's absolute path. Fails loud if it does not exist."""
    if not isinstance(ext, str):
        raise PluginError(
            f"'extends' must be a string ('<package>:<world>' ref or a path), got {type(ext).__name__}"
        )
    if ":" in ext and not Path(ext).exists():
        resolved = resolve_world_yaml_ref(ext)
        if resolved is None:
            raise PluginError(
                f"'extends' ref {ext!r} names no known 'roqsim.worlds' provider/module"
            )
        return Path(resolved)
    path = Path(ext)
    if not path.is_absolute():
        path = base_dir / ext
    path = path.resolve()
    if not path.is_file():
        raise PluginError(f"'extends' world YAML not found: {path}")
    return path


def _entry_identities(entry: dict) -> set[str]:
    """The name a ``disable`` selector addresses an entry by: its **label**.

    The label is the only name an entry has, so ``disable:`` and an override address a component by
    the same string. A ``name`` inside the plugin's own config is not a second one: the loader
    refuses it (:func:`_refuse_reserved_in_config`), which is what keeps that single spelling true.
    """
    reserved = entry.get(_NAME_KEY)
    if isinstance(reserved, str):
        return {reserved}
    ref = entry_ref(entry)
    return {ref.rpartition(":")[2] or ref}


def _apply_disable(plugins: list, selectors: list) -> list:
    """Return ``plugins`` with every entry an inherited ``disable`` selector names turned OFF.

    Sugar for ``enabled: false`` at that label, which is what makes it one mechanism rather than two:
    the entry stays in the document, so it is still addressable, still in the record, and a later
    override can turn it back on. Deleting it instead leaves no trace that the base world
    contributed it at all.

    Selectors are labels (see :func:`_entry_identities`). A selector matching **no** inherited entry
    is a hard error -- a typo must not silently keep something the document meant to drop.
    """
    if not isinstance(selectors, list):
        raise PluginError(f"'disable' must be a list of labels, got {type(selectors).__name__}")
    sel_set: set[str] = set()
    for sel in selectors:
        if not isinstance(sel, str):
            raise PluginError(
                f"'disable' entries must be strings (labels), got {type(sel).__name__}"
            )
        sel_set.add(sel)
    out, matched = [], set()
    for entry in plugins:
        hit = _entry_identities(entry) & sel_set
        if hit:
            matched |= hit
            entry = {**entry, _ENABLED_KEY: False}
        out.append(entry)
    unmatched = sel_set - matched
    if unmatched:
        raise PluginError(f"'disable' selector(s) matched no inherited entry: {sorted(unmatched)}")
    return out


#: The world document version this roqsim reads, stated with a top-level ``version:`` (absent is 1).
#: It covers the world document's own keys (:data:`WORLD_KEYS`), and is bumped when one of them is
#: renamed, moved or changes meaning, not when one is added. Each plugin's config is that plugin's
#: own.
WORLD_VERSION = 1
_VERSION_KEY = "version"

#: The top-level keys of a world document.
WORLD_KEYS = frozenset({_VERSION_KEY, "extends", "disable", "sim", _ENTRIES_KEY})

#: The roots an override may address. ``version``, ``extends`` and ``disable`` are consumed while
#: inheritance resolves, before overrides merge, so one addressed there would be read by nothing.
OVERRIDE_ROOTS = frozenset({"sim", _ENTRIES_KEY})

#: Appended to a refused top-level key or override root: a world has no parameter block, so a key
#: invented for one is told where a value that varies per run goes instead.
_VARYING_VALUE_HINT = (
    "A world declares no parameters and substitutes nothing into itself: a value that varies per "
    "run is written as its ordinary literal and changed by an override "
    "('sim.<key>=<value>' or 'components.<name>.<key>=<value>'), which addresses that key in place."
)


def _refuse_unknown_world_keys(block: dict, known: frozenset, where: str) -> None:
    """:func:`refuse_unknown_keys` for a world's top level, with :data:`_VARYING_VALUE_HINT`."""
    try:
        refuse_unknown_keys(block, known, where, error=PluginError)
    except PluginError as err:
        raise PluginError(f"{err}\n{_VARYING_VALUE_HINT}") from None


def _check_world_version(raw: dict, where: str) -> dict:
    """Refuse a document stating a newer or malformed version; return it without the stamp.

    The stamp is not passed on, so nothing after inheritance sees it.
    """
    check_version(
        raw, _VERSION_KEY, reads=WORLD_VERSION, document="world", where=where, error=PluginError
    )
    return {k: v for k, v in raw.items() if k != _VERSION_KEY}


def _resolve_inheritance(
    raw: dict, base_dir: Path, seen: frozenset[Path] = frozenset(), *, where: str = "world config"
) -> dict:
    """Expand an ``extends``/``disable`` world into a plain ``{sim, components}`` dict.

    Recursively merges the parent world (which may itself ``extends``): ``sim`` is deep-merged with
    the child winning, and ``components`` becomes ``(parent - disabled) + child``. A no-op when the
    world declares no ``extends``. Cycles raise.

    Every document in the chain passes through here, so each one's top-level keys
    (:data:`WORLD_KEYS`) and ``version:`` (:data:`WORLD_VERSION`) are checked, a parent's like a
    leaf's.
    """
    if not isinstance(raw, dict):
        raise PluginError("world config must be a mapping at the top level")
    _refuse_unknown_world_keys(raw, WORLD_KEYS, where)
    raw = _check_world_version(raw, where)
    if isinstance(raw.get(_ENTRIES_KEY), list):
        _refuse_stated_base_dirs(raw[_ENTRIES_KEY], where)
    ext = raw.get("extends")
    disable = raw.get("disable")
    if ext is None:
        if disable is not None:
            raise PluginError(
                "'disable' requires 'extends' (nothing to disable without a parent world)"
            )
        return raw

    parent_path = _resolve_extends_target(ext, base_dir)
    if parent_path in seen:
        chain = " -> ".join(str(p) for p in (*seen, parent_path))
        raise PluginError(f"'extends' cycle detected: {chain}")
    with parent_path.open() as fh:
        parent_raw = yaml.safe_load(fh) or {}
    if not isinstance(parent_raw, dict):
        raise PluginError(f"extended world {parent_path} must be a mapping at the top level")
    parent_raw = _resolve_inheritance(
        parent_raw, parent_path.parent, seen | {parent_path}, where=str(parent_path)
    )

    parent_sim = dict(parent_raw.get("sim") or {})
    if "world" in parent_sim:
        parent_sim["world"] = (
            _package_world(parent_sim["world"], ext)
            if _is_package_ref(ext)
            else _absolutize_world(parent_sim["world"], parent_path.parent)
        )
    merged_sim = deep_merge(parent_sim, raw.get("sim") or {})

    # Each entry the parent brings keeps the directory of the document that declared it -- the
    # parent's, or one further up that already said so -- so its relative paths keep naming that
    # document's files from wherever the child lives. A parent reached by reference names it by
    # reference, `<package>:<dir>`, as its `sim.world` is, so a record replays wherever the
    # package is installed; one reached by path names it absolutely, like `SimConfig.base_dir`.
    package = ext.partition(":")[0] if _is_package_ref(ext) else None

    def tagged(e):
        if not isinstance(e, dict):
            return e
        stated = e.get(_BASE_DIR_KEY)
        if stated is None:
            stated = str(parent_path.parent)
        if package and not _is_dir_ref(stated):
            stated = dir_ref(package, Path(stated)) or stated
        return {**e, _BASE_DIR_KEY: stated}

    parent_entries = [tagged(e) for e in document_entries(parent_raw)]
    kept = _apply_disable(parent_entries, disable or [])
    merged = {k: v for k, v in raw.items() if k not in ("extends", "disable")}
    merged["sim"] = merged_sim
    return with_document_entries(merged, kept + document_entries(raw))


def load_config(
    path: str | Path, overrides: dict | None = None, transport: dict | None = None
) -> SimConfig:
    """Parse a world YAML file into a :class:`SimConfig` (does not instantiate plugins).

    If the YAML declares ``extends`` it is first expanded against its parent world (see
    :func:`_resolve_inheritance`). ``overrides`` is an optional nested dict deep-merged into the
    parsed YAML *before* the :class:`SimConfig` is built -- see :func:`apply_overrides`. It must be
    applied here (not to a built ``SimConfig``) because :func:`_from_dict` copies ``sim`` and each
    plugin's ``config``.

    ``transport`` is :func:`with_transport`'s keyword arguments (e.g. ``{"ros": True}``), applied
    after the overrides. Injected here rather than authored into the world so a checked-in world
    stays ROS-free and standalone-runnable.
    """
    # A `<package>:<world>` ref is accepted here, not just as an `extends:` target. Resolved only by
    # `roqsim sim` and the scenario adapter, the ref would be a property of those two entry points
    # rather than of a world, and every other loader (an exporter, a scene cache) would read it as a
    # path that does not exist.
    #
    # Guarded on the path not existing, the same way `extends` and `sim.world` decide: a real file
    # whose name contains a colon is still a file.
    path = Path(path)
    if ":" in str(path) and not path.exists():
        resolved = resolve_world_yaml_ref(str(path))
        if resolved is None:
            raise PluginError(
                f"world ref {str(path)!r} names no known 'roqsim.worlds' provider/module"
            )
        path = Path(resolved)
    path = path.resolve()
    if not path.exists():
        raise PluginError(f"world config {path} does not exist")
    with path.open() as fh:
        raw = yaml.safe_load(fh) or {}
    raw = _resolve_inheritance(raw, path.parent, where=str(path))
    if transport:
        raw = with_transport(raw, **transport)
    cfg = _from_dict(
        raw,
        base_dir=path.parent,
        assignments=assignments_from_mapping(overrides or {}),
        where=str(path),
    )
    cfg.source = path
    return cfg


def world_sources(path: str | Path, *, skipped: list | None = None) -> list[Path]:
    """Every file a world is *defined by*: the YAML, its ``extends`` ancestors, the MJCF they
    name, that MJCF's mesh/texture assets, and whatever its plugins point at.

    A caller that caches something compiled from a world -- an export, a baked scene, a
    thumbnail -- needs to know when to redo it, and the leaf YAML alone is the wrong answer:
    a world that ``extends: roqsim_scenes:depot`` changes when the *parent* changes, or when a
    mesh under the parent's ``assets/`` is replaced. Asking the config layer, which already
    walks the chain to load it, keeps that answer in one place instead of hand-listed by
    every caller.

    A plugin's own config is the one place the YAML walk cannot see: a floorplan's mesh and the
    json-ld beside it, a trajectory CSV. Those are asked of the plugin (:meth:`roqsim.plugin.
    Plugin.sources`), because only it knows which of its keys are paths and how they resolve.

    Best-effort by design: a world that cannot be parsed yields what was resolved so far
    rather than raising, because a caller asking "what does this depend on?" is usually
    about to report a *different* error and should not be pre-empted by this one.

    *skipped* is how a caller learns that the list is short. Every branch that gives up on a
    part of the walk -- an ``extends`` that does not resolve, a YAML in the chain that cannot
    be read, a world that does not load, a plugin that cannot be asked -- appends one line
    naming what it could not follow. It stays empty when the walk was whole, so a caller for
    whom a partial answer is *worse* than none (files about to be shipped somewhere the
    originals are unreachable) can tell the two apart; without it a short list and a complete
    one are the same value.

    A path that simply does not exist is not in there: dropping those is the contract
    :meth:`roqsim.plugin.Plugin.sources` is written against, where an optional file that is
    absent needs no guard. Only a failure to *look* is reported here.
    """
    found: list[Path] = []
    seen: set[Path] = set()
    problems: list = skipped if skipped is not None else []

    def _add(candidate: Path) -> None:
        candidate = candidate.resolve()
        if candidate not in seen and candidate.is_file():
            seen.add(candidate)
            found.append(candidate)

    def _walk(yaml_path: Path) -> dict:
        _add(yaml_path)
        try:
            with yaml_path.open() as fh:
                raw = yaml.safe_load(fh) or {}
        except (OSError, yaml.YAMLError) as exc:
            problems.append(f"cannot read {yaml_path}: {type(exc).__name__}: {exc}")
            return {}
        if not isinstance(raw, dict):
            problems.append(f"{yaml_path} is not a mapping at the top level")
            return {}
        ext = raw.get("extends")
        if ext is not None:
            try:
                _walk(_resolve_extends_target(ext, yaml_path.parent))
            except PluginError as exc:
                problems.append(f"unresolvable 'extends' {ext!r} in {yaml_path}: {exc}")
                _logger.debug("world_sources: unresolvable 'extends' %r in %s", ext, yaml_path)
        return raw

    leaf = Path(path).resolve()
    raw = _walk(leaf)

    # The MJCF the chain settles on, plus its asset dirs. Resolved through the same helper the
    # engine uses, so a built-in name or a '<package>:<world>' ref behaves identically here.
    cfg = None
    try:
        cfg = load_config(leaf)
        world_name = cfg.sim.get("world")
        base_dir = cfg.base_dir
    except Exception as exc:  # noqa: BLE001 - see docstring: never pre-empt the caller's own error
        problems.append(f"{leaf} does not load: {type(exc).__name__}: {exc}")
        world_name, base_dir = (raw.get("sim") or {}).get("world"), leaf.parent
    if world_name:
        from .world import world_file  # noqa: PLC0415 - avoids a config<->world import cycle

        try:
            mjcf = world_file(world_name, base_dir)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"cannot resolve world {world_name!r}: {type(exc).__name__}: {exc}")
            mjcf = None
        if mjcf:
            mjcf_path = Path(mjcf)
            _add(mjcf_path)
            for asset_dir in _mjcf_asset_dirs(mjcf_path):
                for asset in sorted(asset_dir.rglob("*")):
                    _add(asset)

    for source in _plugin_sources(cfg, leaf, problems):
        _add(Path(source))
    return found


def _plugin_sources(cfg, leaf: Path, problems: list) -> list:
    """What the world's components say they point at, asked component by component.

    Asked of the EFFECTIVE list, so a file named by a manifest-supplied component counts, resolved
    against the directory the world lives in rather than the caller's working directory.

    Still **per spec, skipping what does not resolve**: this function's contract is best-effort (see
    :func:`world_sources`), the same tolerance the ``extends`` walk has, and a ROS world in a
    pip-only environment must not become a hard failure here. What it skipped goes into
    *problems*, so a caller that cannot live with a short list can see that it got one.
    """
    if cfg is None:
        return []
    found: list = []
    for spec in getattr(cfg, "plugins", []) or []:
        try:
            plugin_cls = resolve_plugin(spec.ref, base_dir=entry_dir(spec, cfg.base_dir))
            plugin = plugin_cls(spec.config, name=spec.name, entity=spec.entity, label=spec.label)
            plugin.base_dir = entry_dir(spec, cfg.base_dir)
            plugin.key_dirs = dict(spec.key_dirs)
            found.extend(plugin.sources() or [])
        except Exception as exc:  # noqa: BLE001 - see docstring: best-effort by design
            problems.append(
                f"cannot ask plugin {spec.ref!r} in {leaf} for its files: "
                f"{type(exc).__name__}: {exc}"
            )
            _logger.debug(
                "world_sources: no sources from plugin %r in %s (%s)", spec.ref, leaf, exc
            )
    return found


def _mjcf_asset_dirs(mjcf: Path) -> list[Path]:
    """``meshdir``/``texturedir`` of an MJCF's ``<compiler>``, resolved against its own dir."""
    try:
        import xml.etree.ElementTree as ET  # noqa: PLC0415 - only needed on this path

        compiler = ET.parse(mjcf).getroot().find("compiler")  # noqa: S314 - our own asset
    except Exception:  # noqa: BLE001
        return []
    if compiler is None:
        return []
    dirs = []
    for attr in ("meshdir", "texturedir", "assetdir"):
        value = compiler.get(attr)
        if not value:
            continue
        candidate = (mjcf.parent / value).resolve()
        if candidate.is_dir() and candidate not in dirs:
            dirs.append(candidate)
    return dirs


def load_config_from_dict(
    raw: dict, base_dir: str | Path | None = None, overrides: dict | None = None
) -> SimConfig:
    """Build a :class:`SimConfig` from an already-parsed dict (used in tests).

    Honours ``extends``/``disable`` (resolved relative to ``base_dir``), like :func:`load_config`.
    """
    base = Path(base_dir) if base_dir else Path.cwd()
    return _from_dict(
        _resolve_inheritance(raw, base),
        base_dir=base,
        assignments=assignments_from_mapping(overrides or {}),
    )


# -- world overrides ---------------------------------------------------------------------------
#
# A caller (e.g. a scenario parameter, or the CLI's ``--set``) may override any part of the world
# before it is built. Overrides are a *nested dict* mirroring the world YAML, deep-merged into it.
# The one wrinkle: ``components:`` is a YAML **list**, but overrides address components **by name** so a
# caller never has to know list indices; each value is merged into that plugin's config::
#
#     {"sim": {"pacing": "asap"},
#      "components": {"floorplan": {"size": 4.0}}}
#
# A component key matches its ``name:`` first, then its plugin ref.


def deep_merge(base: Any, override: Any) -> Any:
    """Recursively merge ``override`` into ``base``. Non-dict values (incl. lists) replace."""
    if isinstance(base, dict) and isinstance(override, dict):
        merged = dict(base)
        for key, value in override.items():
            merged[key] = deep_merge(merged.get(key), value) if key in merged else value
        return merged
    return override


@dataclass(frozen=True)
class Assignment:
    """One override, as a path and a value -- never pre-nested into a dict.

    Pre-nesting is what made an override ambiguous: ``--set components.robot.lidar.rays=4`` became
    ``{"robot": {"lidar": {"rays": 4}}}``, at which point nothing could tell the two *address*
    segments from the two *config-key* segments, and merging it into the entry labelled ``robot``
    would have been silently wrong. Kept flat, the split is decided once, against the real tree.
    """

    path: tuple[str, ...]
    value: Any
    source: str = "override"


def _is_component(a: Assignment) -> bool:
    return bool(a.path) and a.path[0] in _COMPONENT_ROOTS


def _as_tree(effective: list[PluginSpec]) -> list[PluginSpec]:
    """The effective list re-read as a tree, so injected components are addressable too.

    ``expand_document`` returns build order, flat. Rebuilding the parent/child links from each
    spec's ``entity`` is what lets the second pass walk to ``robot.lidar`` -- a component no entry
    in the document names.
    """
    by_address: dict[str, PluginSpec] = {}
    roots: list[PluginSpec] = []
    for spec in effective:
        by_address[spec.address] = spec
        owner = by_address.get(spec.entity) if spec.entity else None
        if owner is None:
            roots.append(spec)
        elif spec not in owner.children:
            owner.children.append(spec)
    return roots


def _flatten(value: Any, prefix: tuple[str, ...], out: list, source: str) -> None:
    """Leaves of a nested override document, with dotted keys split into segments.

    A non-empty mapping recurses; ``{}``, a list and a scalar are leaves. Splitting dotted keys is
    what makes ``{components: {"robot.lidar": {...}}}`` and
    ``{components: {robot: {lidar: {...}}}}`` the same assignment -- which they have to be, since a caller flattening a path onto a command line
    and one writing a document are describing the same override.
    """
    if isinstance(value, dict) and value:
        for key, item in value.items():
            _flatten(item, prefix + tuple(str(key).split(".")), out, source)
        return
    out.append(Assignment(prefix, value, source))


def assignments_from_mapping(doc: dict, source: str = "override") -> list[Assignment]:
    """Flatten a nested override document into assignments."""
    if not isinstance(doc, dict):
        raise PluginError(f"world overrides must be a mapping, got {type(doc).__name__}")
    out: list[Assignment] = []
    _flatten(doc, (), out, source)
    return out


#: Roots an assignment may address.
_COMPONENT_ROOTS = (_ENTRIES_KEY,)


#: Matches exactly one address segment. One segment, not any number of them, because a path that
#: could swallow a whole subtree would make ``components.*.rays`` mean something different every time
#: a world gained a robot -- and a sweep factor that quietly changes what it addresses is worse than
#: one that has to be written out.
_WILDCARD = "*"


def _resolve_targets(
    rest: tuple[str, ...], specs: list[PluginSpec]
) -> list[tuple[PluginSpec, tuple]]:
    """Every ``(component, config_path)`` *rest* addresses.

    Consume a segment while it names a child; the first that does not begins the path into that
    component's config. No searching and no longest-prefix guessing: the address ends where the tree
    does, which the document decides rather than a heuristic.

    ``*`` matches one segment, so one assignment may land on several components -- which is how a
    multi-robot sweep is written (``components.*.lidar.range_stddev``) without enumerating entities
    the world may not have when the campaign is authored.

    After a ``*``, the next segment must name a component. Otherwise ``components.*.lidar.rays``
    against a fleet with no lidars would quietly write a config key called ``lidar.rays`` on every
    robot: a sweep that reached nothing while every run looked healthy, which is the failure the
    loud refusal exists to prevent. A wildcard is a fan-out over components, so what follows it is
    read as one; to set a key on each of several components, name them.
    """
    # (spec-so-far, siblings to look in, index into rest)
    frontier: list[tuple[PluginSpec | None, list[PluginSpec], int]] = [(None, specs, 0)]
    out: list[tuple[PluginSpec, tuple]] = []
    while frontier:
        spec, siblings, i = frontier.pop()
        if i >= len(rest):
            if spec is not None:
                out.append((spec, ()))
            continue
        segment = rest[i]
        # A disabled entry a live sibling replaces is not addressable (see `_replaced_by_live`):
        # `robot` names the robot that runs, and a value meant for it does not also land on the one
        # it replaced.
        live = {c.label for c in siblings if c.enabled}
        siblings = [c for c in siblings if c.enabled or c.label not in live]
        children = siblings if segment == _WILDCARD else [c for c in siblings if c.label == segment]
        if not children:
            # A segment straight after a wildcard has to name a component -- see the docstring.
            if spec is not None and not (i and rest[i - 1] == _WILDCARD):
                out.append((spec, rest[i:]))
            continue
        frontier.extend((c, c.children, i + 1) for c in children)
    return out


def _did_you_mean(rest: tuple[str, ...], specs: list[PluginSpec]) -> str:
    """What the reader probably meant, drawn from what the document actually has.

    Searches refs as well as addresses, because the interesting failure is a bare ``lidar`` against a
    robot carrying two of them: that is a *no-match* rather than an ambiguity, and the useful answer
    is both their addresses rather than "there is no lidar".
    """
    wanted = set(rest)
    hits = sorted(
        {s.address for s in specs if s.label in wanted or s.ref in wanted or s.ref in rest}
    )
    if hits:
        return f" Did you mean {', '.join(hits)}?"
    known = ", ".join(sorted(s.address for s in specs)) or "(none)"
    return f" This document has: {known}."


def apply_assignments(
    cfg_raw: dict, specs: list[PluginSpec], assignments, world_dir: Path | None = None
) -> list[Assignment]:
    """Apply what these *specs* answer to; return the assignments that matched.

    Everything outside the component tree (``sim.*``, and any other top-level key) merges into the
    document dict, as it always did. A component assignment is resolved against the tree.

    An override belongs to the run, so a relative path it gives resolves beside the world being run
    (*world_dir*), also on an entry inherited from a document elsewhere: the entry keeps, for each
    key an override set, the world's directory (:attr:`PluginSpec.key_dirs`), and a plugin resolves
    that key there (:meth:`roqsim.plugin.Plugin.dir_for`). The value is kept as written.
    """
    matched: list[Assignment] = []
    for a in assignments:
        if a.path and a.path[0] in _COMPONENT_ROOTS:
            targets = _resolve_targets(a.path[1:], specs)
            if not targets:
                continue
            for spec, config_path in targets:
                _assign_one(a, spec, config_path, world_dir)
            matched.append(a)
            continue
        node = cfg_raw
        for key in a.path[:-1]:
            nxt = node.get(key)
            if not isinstance(nxt, dict):
                nxt = {}
                node[key] = nxt
            node = nxt
        if a.path:
            node[a.path[-1]] = a.value
        matched.append(a)
    return matched


def _assign_one(
    a: Assignment, spec: PluginSpec, config_path: tuple, world_dir: Path | None = None
) -> None:
    """Apply one assignment to one component."""
    if not config_path:
        raise PluginError(
            f"override '{'.'.join(a.path)}' names the component '{spec.address}' but no key "
            f"in it. An address is not a value; say which of its keys to set."
        )
    if config_path == (_ENABLED_KEY,):
        # The one reserved sibling an override may set: it is the removal knob, and turning a
        # component off is exactly the kind of thing a campaign varies.
        if not isinstance(a.value, bool):
            raise PluginError(
                f"override '{'.'.join(a.path)}' must be true or false, got {a.value!r}"
            )
        spec.enabled = a.value
        return
    if config_path == (_CHILDREN_KEY,):
        # Adding, not setting: the same key that means "what this owns" in a document means it in
        # an override too, so a campaign can add instrumentation to a robot without editing the
        # world. Appended, then expanded and wired like anything else the owner has.
        if not isinstance(a.value, list):
            raise PluginError(
                f"override '{'.'.join(a.path)}' must be a list of entries to add under "
                f"'{spec.address}', got {type(a.value).__name__}"
            )
        # an added entry is the run's: it resolves beside the world being run, and cannot say
        # otherwise
        _refuse_stated_base_dirs(a.value, f"override {'.'.join(a.path)}")
        spec.children.extend(
            parse_plugin_entry(e, f"override {'.'.join(a.path)}[{i}]")
            for i, e in enumerate(a.value)
        )
        return
    if config_path[0] == _CHILDREN_KEY:
        raise PluginError(
            f"override '{'.'.join(a.path)}' looks like an attempt to add under '{spec.address}'. "
            f"That takes a LIST of entries, the same shape a document's own '{_CHILDREN_KEY}:' "
            f"block has -- a mapping here is read as a path into it instead."
        )
    if config_path[0] in _RESERVED_SIBLINGS:
        if config_path[0] == _BASE_DIR_KEY:
            raise PluginError(
                f"override '{'.'.join(a.path)}' would set '{_BASE_DIR_KEY}', which is where "
                f"'{spec.address}' resolves its paths and only 'extends' sets: an override's own "
                f"paths already resolve beside the world being run. Take it out."
            )
        raise PluginError(
            f"override '{'.'.join(a.path)}' would set '{config_path[0]}', which is how "
            f"'{spec.address}' is addressed rather than something it configures. Change it in "
            f"the document."
        )
    node = spec.config
    for depth, key in enumerate(config_path[:-1]):
        nxt = node.get(key)
        if nxt is None:
            nxt = {}
            node[key] = nxt
        elif not isinstance(nxt, dict):
            # Walking through it would replace the value with a mapping holding one key, which
            # drops everything else the value said and leaves the plugin reading a shape it may
            # not take -- with the run looking configured.
            here = ".".join(config_path[: depth + 1])
            raise PluginError(
                f"override '{'.'.join(a.path)}' walks into '{here}' of '{spec.address}', which is a "
                f"{type(nxt).__name__}, not a mapping: a path can only name keys of a mapping. Set "
                f"'{here}' itself to the whole new value."
            )
        node = nxt
    node[config_path[-1]] = a.value
    if world_dir is not None and spec.base_dir is not None and spec.base_dir != world_dir:
        spec.key_dirs[".".join(config_path)] = world_dir


def overrides_from_files(paths) -> dict:
    """Load and merge override documents from *paths*, in order (later wins).

    The **file spelling of** ``--set``: the same nested mapping
    :func:`apply_overrides` takes, kept in a file instead of flattened onto a command
    line. That matters for anything structured -- a list of obstacle instances, a nested
    plugin config -- which survives a file intact and does not survive argv at all once
    quoting and word splitting have had it.

    Repeatable and mergeable so a saved override set can be combined with an ad-hoc one:
    ``roqsim sim world.yaml --override debug.yaml --set sim.pacing=asap``.
    """
    merged: dict = {}
    for path in paths or []:
        try:
            with open(path, encoding="utf-8") as handle:
                loaded = yaml.safe_load(handle)
        except OSError as err:
            raise PluginError(f"override file {path!r} could not be read: {err}") from None
        except yaml.YAMLError as err:
            raise PluginError(f"override file {path!r} is not valid YAML: {err}") from None
        if loaded is None:
            continue
        if not isinstance(loaded, dict):
            raise PluginError(
                f"override file {path!r} must contain a mapping, got {type(loaded).__name__}"
            )
        merged = deep_merge(merged, loaded)
    return merged


def overrides_from_dotlist(dotlist: list[str]) -> dict:
    """Parse ``["a.b.c=4.0", ...]`` into the nested override dict :func:`apply_overrides` expects.

    Values are parsed with ``yaml.safe_load`` (so ``4.0``/``true``/``[1,2]`` get their natural type;
    quote a value to force a string). A convenience for the CLI's ``--set``; scenarios pass the
    nested dict directly.
    """
    overrides: dict = {}
    for item in dotlist or []:
        path, sep, value = str(item).partition("=")
        if not sep:
            raise PluginError(f"override '{item}' is not of the form path.to.key=value")
        keys = [k for k in path.strip().split(".") if k]
        if not keys:
            raise PluginError(f"override '{item}' has an empty path")
        node = overrides
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = yaml.safe_load(value)
    return overrides


#: The ``sim:`` keys the engine sets straight onto MuJoCo's ``opt.*`` field of the same name. The
#: engine's loop and :data:`SIM_KEYS` both read this tuple, so a key applied there is a key a world
#: may carry, and neither can gain one without the other.
SIM_OPTION_KEYS = (
    "solver",
    "iterations",
    "ls_iterations",
    "noslip_iterations",
    "impratio",
    "density",
    "viscosity",
)

#: The keys of a world's ``sim:`` block: what :class:`SimConfig` and :mod:`roqsim.engine` read.
#: A key read anywhere is listed here; any other is refused at load.
SIM_KEYS = frozenset(
    {
        "cone",
        "contact_override",
        "dedup_assets",
        "gravity",
        "integrator",
        "name",
        "pacing",
        "raycaster",
        "raycasters",
        "render",
        "renderer",
        "renderers",
        "seed",
        "sync",
        "timestep",
        "view",
        "wind",
        "world",
        *SIM_OPTION_KEYS,
    }
)

#: The complete ``sim.view`` schema -- the camera, and nothing else. Anything else there is a typo or
#: a run-level switch that does not belong in a world, and is rejected rather than silently dropped.
_VIEW_KEYS = frozenset({"lookat", "distance", "azimuth", "elevation", "track", "follow_heading"})

#: ``sim.view``'s value shapes: how many numbers each numeric key carries. ``track`` is an entity or
#: body name and ``follow_heading`` a flag, so they are checked on their own.
_VIEW_NUMERIC_WIDTHS = {"lookat": 3, "distance": 1, "azimuth": 1, "elevation": 1}


def _validate_view(view) -> None:
    """Reject a malformed ``sim.view`` at load time, not frames later inside the camera.

    The shape that motivated this is ``lookat: "1,2,0"`` -- a string where three numbers belong.
    Nothing rejected it, so it travelled all the way to ``[float(v) for v in view["lookat"]]`` in
    :func:`roqsim.viewer.apply_view`, which iterates the *characters* of the string and dies on
    ``float('.')``: an error naming a decimal point, no key, and no file.
    """
    if view is None:
        return
    if not isinstance(view, dict):
        raise PluginError("sim.view must be a mapping of camera keys -> values")
    for key, width in _VIEW_NUMERIC_WIDTHS.items():
        if (value := view.get(key)) is None:
            continue
        values = value if isinstance(value, (list, tuple)) else [value]
        numbers = len(values) == width and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in values
        )
        if not numbers:
            want = f"{width} numbers, e.g. [1, 2, 0]" if width > 1 else "a number"
            raise PluginError(f"sim.view.{key}: expected {want}, got {value!r}")
    if (track := view.get("track")) is not None and not isinstance(track, str):
        raise PluginError(f"sim.view.track: expected an entity or body name, got {track!r}")


#: The complete ``sim.contact_override`` schema -- MuJoCo's three global contact overrides and their
#: vector widths. Rejected rather than dropped, because a typo here is invisible: an ignored
#: ``o_solref`` produces a model that compiles, runs, and quietly uses the untouched defaults.
_CONTACT_OVERRIDE_WIDTHS = {"solref": 2, "solimp": 5, "friction": 5}


#: The values ``sim.integrator`` accepts. ``auto`` (the default) lets the model decide: ``discrete``
#: when it has a flex that needs it, else ``implicitfast`` (:mod:`roqsim.flex`). The rest are MuJoCo's
#: integrators by the name its XML uses.
SIM_INTEGRATORS = ("auto", "euler", "rk4", "implicit", "implicitfast", "discrete")

#: The values ``sim.solver`` accepts: MuJoCo's constraint solvers by the name its XML uses.
SIM_SOLVERS = ("pgs", "cg", "newton")

#: The values ``sim.cone`` accepts: MuJoCo's friction cones by the name its XML uses.
SIM_CONES = ("pyramidal", "elliptic")

#: ``sim`` keys the engine writes onto a three-vector ``<option>`` field.
_SIM_VECTORS = ("gravity", "wind")

#: ``sim`` option keys that count solver passes, so a whole number of them, zero or more.
_SIM_COUNTS = ("iterations", "ls_iterations", "noslip_iterations")


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _got(value) -> str:
    """*value* as a refusal quotes it, saying so when YAML read a number as text.

    YAML 1.1 reads ``1e-5`` -- an exponent without a decimal point -- as the string ``'1e-5'``.
    """
    if isinstance(value, str):
        try:
            float(value)
        except ValueError:
            return repr(value)
        return f"the string {value!r} (YAML reads an exponent without a decimal point as text)"
    return repr(value)


def _validate_numbers(sim: dict) -> None:
    """Refuse a ``sim`` value the engine would write onto MuJoCo's ``<option>`` in the wrong shape.

    The engine applies these after every plugin has built, so unchecked a bad one surfaces there as
    a bare ``TypeError`` or ``ValueError`` from a MuJoCo setter, naming neither the key nor the file.
    """
    for key in _SIM_VECTORS:
        value = sim.get(key)
        if value is None:
            continue
        if not (
            isinstance(value, (list, tuple)) and len(value) == 3 and all(map(_is_number, value))
        ):
            raise PluginError(f"sim.{key}: expected 3 numbers, e.g. [0, 0, -9.81], got {value!r}")
    for key in _SIM_COUNTS:
        value = sim.get(key)
        if value is not None and (
            not isinstance(value, int) or isinstance(value, bool) or value < 0
        ):
            raise PluginError(f"sim.{key}: expected a whole number >= 0, got {value!r}")
    for key in ("impratio", "density", "viscosity"):
        value = sim.get(key)
        if value is not None and (not _is_number(value) or value < 0):
            raise PluginError(f"sim.{key}: expected a number >= 0, got {_got(value)}")
    timestep = sim.get("timestep")
    if timestep is not None and (not _is_number(timestep) or timestep <= 0):
        raise PluginError(f"sim.timestep: expected a number of seconds > 0, got {_got(timestep)}")
    dedup = sim.get("dedup_assets")
    if dedup is not None and not isinstance(dedup, bool):
        raise PluginError(f"sim.dedup_assets: expected true or false, got {dedup!r}")


def _validate_pacing(pacing) -> None:
    """Refuse a ``sim.pacing`` the standalone driver's pacer would refuse, at load."""
    from .clock import Pacer

    try:
        Pacer.from_config(pacing, dt=1.0)
    except ValueError as exc:
        raise PluginError(f"sim.pacing: {exc}") from None


#: ``sim.render`` -- the render service's settings -- and their defaults: the mode, how many
#: instances of each renderer its cameras are dealt to (one context each; a thread each off the
#: physics thread in async mode or in processes), whether each draws in a process of its own,
#: and how long a caller waits for a worker to open or to draw a batch before naming it hung.
#: ``auto`` is settled when the first batch is drawn (:mod:`roqsim.render_process`).
RENDER_DEFAULTS = {"mode": "sync", "workers": "auto", "process": "auto", "timeout_s": 60.0}


def validate_render(sim: dict, base_dir: Path | None) -> None:
    """Refuse a ``sim.renderer`` / ``sim.render`` / ``sim.renderers`` a run could not use, at load.

    Every renderer the world names is resolved (an unknown one lists those installed), and each one
    given a settings block validates it with its own ``validate_config``, so a mistyped key names
    the key, the block and the valid ones.
    """
    from .registry import resolve_renderer  # noqa: PLC0415 -- only worlds that name one pay
    from .render_api import validate_renderer_config  # noqa: PLC0415

    renderer = sim.get("renderer")
    if renderer is not None and (not isinstance(renderer, str) or not renderer):
        raise PluginError(f"sim.renderer: a renderer name, got {renderer!r}")
    render = sim.get("render")
    if render is not None:
        if not isinstance(render, dict):
            raise PluginError(
                f"sim.render: a mapping of the render service's settings, got {render!r}"
            )
        refuse_unknown_keys(render, frozenset(RENDER_DEFAULTS), "sim.render", error=PluginError)
        _validate_choice("render.mode", render.get("mode"), RENDER_MODES)
        workers = render.get("workers", "auto")
        if workers != "auto" and (
            isinstance(workers, bool) or not isinstance(workers, int) or workers < 1
        ):
            raise PluginError(f"sim.render.workers: auto or a whole number >= 1, got {workers!r}")
        process = render.get("process", "auto")
        if process != "auto" and not isinstance(process, bool):
            raise PluginError(f"sim.render.process: true, false or auto, got {process!r}")
        timeout = render.get("timeout_s", 60.0)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise PluginError(f"sim.render.timeout_s: a number of seconds > 0, got {timeout!r}")
        if render.get("mode") == "async" and ((sim.get("sync") or {}).get("enabled")):
            raise PluginError(
                "sim.render.mode: async cannot run with sim.sync.enabled: a lockstep tick waits "
                "for the frames due in it, which is sync mode"
            )
    blocks = sim.get("renderers")
    if blocks is not None and not isinstance(blocks, dict):
        raise PluginError(
            f"sim.renderers: a mapping of renderer name to its settings, got {blocks!r}"
        )
    named = dict(blocks or {})
    if renderer is not None:
        named.setdefault(renderer, None)
    for name, settings in named.items():
        if name == DEFAULT_RENDERER and settings is None:
            continue
        cls = resolve_renderer(str(name), base_dir)
        errors = validate_renderer_config(cls, settings or {}, base_dir)
        if errors:
            raise PluginError("; ".join(f"sim.renderers.{name}: {e}" for e in errors))


def validate_raycast(sim: dict, base_dir: Path | None) -> None:
    """Refuse a ``sim.raycaster`` / ``sim.raycasters`` a run could not use, at load.

    Every backend the world names is resolved (an unknown one lists those installed) and its
    settings block validated; ``auto`` and ``cpu`` are always there. Whether a backend can *run*
    here (a GPU, a driver) is decided when the first sensor takes it: a named one fails the load
    naming that sensor, and ``auto`` casts on the CPU, saying why.
    """
    from .raycast import AUTO_RAYCASTER, CPU_RAYCASTER  # noqa: PLC0415
    from .registry import resolve_raycaster  # noqa: PLC0415 -- only worlds that name one pay

    raycaster = sim.get("raycaster")
    if raycaster is not None and (not isinstance(raycaster, str) or not raycaster):
        raise PluginError(f"sim.raycaster: a raycaster name, got {raycaster!r}")
    blocks = sim.get("raycasters")
    if blocks is not None and not isinstance(blocks, dict):
        raise PluginError(
            f"sim.raycasters: a mapping of raycaster name to its settings, got {blocks!r}"
        )
    named = dict(blocks or {})
    if raycaster is not None:
        named.setdefault(raycaster, None)
    for name, settings in named.items():
        if name in (CPU_RAYCASTER, AUTO_RAYCASTER) and settings is None:
            continue
        if name == AUTO_RAYCASTER:
            raise PluginError(
                "sim.raycasters.auto: auto takes no settings; a backend's own block (such as "
                "sim.raycasters.mjwarp) holds what auto reads of it"
            )
        if settings is not None and not isinstance(settings, dict):
            raise PluginError(f"sim.raycasters.{name}: a mapping of settings, got {settings!r}")
        errors = resolve_raycaster(str(name), base_dir).validate_config(settings or {})
        if errors:
            raise PluginError("; ".join(f"sim.raycasters.{name}: {e}" for e in errors))


def _validate_choice(key: str, value, allowed: tuple[str, ...]) -> None:
    """Refuse an unknown enum value for ``sim.<key>`` at load time, naming the ones that exist.

    The engine maps these names onto MuJoCo enums; without this an unknown one surfaced there as a
    bare ``KeyError`` naming only the value, after every plugin had built.
    """
    if value is None:
        return
    if value not in allowed:
        raise PluginError(f"sim.{key}: unknown value {value!r}; one of {', '.join(allowed)}")


def _validate_seed(seed) -> None:
    """Reject a malformed ``sim.seed`` at load time.

    Loudly, and here rather than at first use: a seed that quietly became ``0`` would
    give every run of a campaign one noise draw while still looking varied, and nothing
    downstream could tell that from a deliberate ``seed: 0``.
    """
    if seed is None:
        return
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise PluginError(f"sim.seed must be a non-negative integer, got {type(seed).__name__}")
    if seed < 0:
        raise PluginError(f"sim.seed must be a non-negative integer, got {seed}")


def _validate_contact_override(override) -> None:
    """Reject a malformed ``sim.contact_override`` at load time, not at compile time."""
    if override is None:
        return
    if not isinstance(override, dict):
        raise PluginError(
            "sim.contact_override must be a mapping of "
            f"{{{', '.join(sorted(_CONTACT_OVERRIDE_WIDTHS))}}} -> value(s)"
        )
    if unknown := sorted(set(override) - set(_CONTACT_OVERRIDE_WIDTHS)):
        raise PluginError(
            f"sim.contact_override: unknown key(s) {', '.join(unknown)}; MuJoCo's global contact "
            f"overrides are {', '.join(sorted(_CONTACT_OVERRIDE_WIDTHS))} "
            "(o_solref / o_solimp / o_friction). Per-geom values belong in the model."
        )
    for key, width in _CONTACT_OVERRIDE_WIDTHS.items():
        if (value := override.get(key)) is None:
            continue
        values = value if isinstance(value, (list, tuple)) else [value]
        if not values or len(values) > width:
            raise PluginError(
                f"sim.contact_override.{key}: expected 1..{width} numbers, got {len(values)}. "
                "A short vector varies its leading elements and leaves the rest at MuJoCo's values."
            )
        if any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in values):
            raise PluginError(f"sim.contact_override.{key}: all entries must be numbers")


def _from_dict(raw: dict, base_dir: Path, assignments=None, where: str | None = None) -> SimConfig:
    if not isinstance(raw, dict):
        raise PluginError("world config must be a mapping at the top level")
    assignments = list(assignments or ())
    # Non-component assignments (`sim.*`) merge into the document before anything reads it -- and
    # before it is validated, so a typo arriving by `--set` is refused exactly like one written in
    # the file.
    rest = [a for a in assignments if not _is_component(a)]
    _refuse_unknown_world_keys(
        {a.path[0]: None for a in rest if a.path}, OVERRIDE_ROOTS, "world override"
    )
    apply_assignments(raw, [], rest)
    refuse_unknown_keys(raw.get("sim") or {}, SIM_KEYS, "sim", error=PluginError)
    unknown = sorted(set((raw.get("sim") or {}).get("view") or {}) - _VIEW_KEYS)
    if unknown:
        raise PluginError(
            f"sim.view: unknown key(s) {', '.join(unknown)}; sim.view configures the camera only "
            f"({', '.join(sorted(_VIEW_KEYS))}). The viewer's side panels are run-level switches: "
            "see 'roqsim --help'."
        )
    _validate_view((raw.get("sim") or {}).get("view"))
    _validate_seed((raw.get("sim") or {}).get("seed"))
    _validate_choice("integrator", (raw.get("sim") or {}).get("integrator"), SIM_INTEGRATORS)
    _validate_choice("solver", (raw.get("sim") or {}).get("solver"), SIM_SOLVERS)
    _validate_choice("cone", (raw.get("sim") or {}).get("cone"), SIM_CONES)
    _validate_numbers(raw.get("sim") or {})
    if "pacing" in (raw.get("sim") or {}):
        _validate_pacing(raw["sim"]["pacing"])
    _validate_contact_override((raw.get("sim") or {}).get("contact_override"))
    validate_render(raw.get("sim") or {}, base_dir)
    validate_raycast(raw.get("sim") or {}, base_dir)

    component_assignments = [a for a in assignments if _is_component(a)]
    plugins = flatten_specs(
        [
            parse_plugin_entry(entry, f"components[{i}]")
            for i, entry in enumerate(document_entries(raw))
        ]
    )
    # Two passes, and the boundary is expansion's inputs versus its outputs. The first is what lets
    # a structural override work -- `--set components.robot.model=husky` lands before step two reads
    # `model:` -- and the second is what reaches a component a manifest supplied.
    declared_tree = [s for s in plugins if s.entity is None]
    keys_before = {id(s): set(s.config) for s in _subtrees(declared_tree)}
    matched = apply_assignments(raw, declared_tree, component_assignments, base_dir)
    # Re-flatten: pass one may have ADDED components (`components:` on an address), and those have
    # to be wired, checked and ordered exactly like the ones the document declared -- so they go
    # back through the same walk rather than being spliced in beside it.
    plugins = flatten_specs(declared_tree)
    # Every entry states where its paths resolve before anything expands, so an `expand` reading
    # ANOTHER entry (a mount reading its carrier's model) resolves that entry's paths with its own
    # directory rather than with the one it was handed for itself.
    for spec in plugins:
        if spec.base_dir is None:
            spec.base_dir = base_dir
    effective, unresolved = expand_document(plugins, base_dir, where=where)
    _refuse_late_expansion_overrides(component_assignments, _as_tree(effective), plugins, base_dir)
    _refuse_late_additions(component_assignments, _as_tree(effective), plugins)
    matched += apply_assignments(raw, _as_tree(effective), component_assignments, base_dir)
    _drop_keys_that_named_injected_components(_as_tree(effective), keys_before)
    resolve_enabled(_as_tree(effective))
    unmatched = [a for a in component_assignments if a not in matched]
    if unmatched:
        a = unmatched[0]
        hint = _did_you_mean(a.path[1:], effective)
        if _WILDCARD in a.path:
            hint += (
                f" ('{_WILDCARD}' fans out over components, so the segment after it is read as a "
                f"component name too. To set a key on each of several components, name them.)"
            )
        raise PluginError(
            f"override '{'.'.join(a.path)}' matches no component in this document." + hint
        )
    # After every assignment has landed, on the tree that will run: both refusals name an address
    # only that tree has, and both would otherwise pass load and fail -- or do nothing -- later.
    tree = _as_tree(effective)
    _refuse_config_keys_naming_components(tree, base_dir)
    _refuse_declared_beside_mounted_device(tree, plugins, base_dir)
    return SimConfig(
        sim=dict(raw.get("sim", {}) or {}),
        plugins=effective,
        declared=plugins,
        unresolved=unresolved,
        base_dir=base_dir,
        raw=raw,
    )


def _refuse_late_expansion_overrides(
    assignments, tree: list[PluginSpec], declared: list[PluginSpec], base_dir: Path
) -> None:
    """Refuse an override of an expansion input on a component a manifest injected.

    The first pass reaches only what the document declares; a manifest-injected mount is first
    addressable after it has expanded. Setting its ``frame_id`` or ``model`` then would change the
    mount and leave the components it brought in built from the old value -- a scan stamped in one
    frame while the mount publishes another, with nothing to say so. The plugin names the keys its
    ``expand`` reads (:attr:`roqsim.plugin.Plugin.expansion_keys`).
    """
    written = {id(s) for s in declared}
    for a in assignments:
        for spec, config_path in _resolve_targets(a.path[1:], tree):
            if id(spec) in written or not config_path:
                continue
            try:
                keys = resolve_plugin(spec.ref, base_dir=entry_dir(spec, base_dir)).expansion_keys
            except PluginError:
                continue
            if config_path[0] in keys:
                owner, _, label = spec.address.rpartition(".")
                raise PluginError(
                    f"override '{'.'.join(a.path)}' sets '{config_path[0]}' on '{spec.address}', "
                    f"which a model manifest supplies -- and '{config_path[0]}' is read while that "
                    f"component expands, which has already happened by the time an override can "
                    f"reach it. Declare it in the world instead, where the value lands first: under "
                    f"'{owner or '(root)'}', a '{_CHILDREN_KEY}:' entry "
                    f"'- {spec.ref}: {{{config_path[0]}: ...}}' with name: {label}."
                )


def _refuse_late_additions(assignments, tree: list[PluginSpec], declared: list[PluginSpec]) -> None:
    """Refuse an override that adds under a component a manifest injected.

    Adding is a first-pass operation: what is added is flattened, expanded and merged with the
    owner's manifest defaults like anything the document declares. A manifest-injected owner is first
    addressable after expansion, so entries appended to it then would never be expanded or built,
    and the run would report success without them. The same entries reach it when the override adds
    an entry for that component under its nearest declared ancestor, which expansion then merges the
    manifest's defaults under -- and the message writes that override out.
    """
    written = {id(s) for s in declared}
    by_address = {s.address: s for s in _subtrees(tree)}
    for a in assignments:
        for spec, config_path in _resolve_targets(a.path[1:], tree):
            if id(spec) in written or config_path != (_CHILDREN_KEY,):
                continue
            chain = [spec]
            while chain[-1].entity is not None and id(by_address[chain[-1].entity]) not in written:
                chain.append(by_address[chain[-1].entity])
            ancestor = chain[-1].entity
            nested = "[...]"
            for link in chain:
                nested = f"[{{{link.ref}: {{}}, name: {link.label}, {_CHILDREN_KEY}: {nested}}}]"
            raise PluginError(
                f"override '{'.'.join(a.path)}' adds under '{spec.address}', which a model manifest "
                f"supplies -- and what it owns is expanded and wired while that manifest expands, "
                f"which has already happened by the time an override can reach it, so the entries "
                f"would be dropped. Add them through its declared owner instead, where they land "
                f"first: '{_ENTRIES_KEY}.{ancestor}.{_CHILDREN_KEY}: {nested}'. The manifest still "
                f"fills in everything that entry does not say."
            )


def _drop_keys_that_named_injected_components(tree: list[PluginSpec], keys_before: dict) -> None:
    """Remove what the first pass wrote under a name that turned out to be a component.

    Pass one sees only what the document declares, so ``robot.rplidar.lidar.rays`` -- a scanner the
    model's manifest mounts -- resolves there as the config key ``rplidar`` on ``robot``. Pass two
    reaches the real component and sets the value where it belongs; the first write stays behind as a
    key nothing reads, and the run record would carry it as though the spawn had been configured
    with it. Only keys pass one ADDED are candidates, and a declared key can never share a
    component's label (:func:`_check_label_vs_config`), so nothing the document wrote is touched.
    """
    for spec in _subtrees(tree):
        before = keys_before.get(id(spec))
        if before is None:
            continue
        labels = {child.label for child in spec.children}
        for key in set(spec.config) - before:
            if key in labels:
                del spec.config[key]


def _subtrees(roots: list[PluginSpec]) -> list[PluginSpec]:
    return [s for root in roots for s in (root, *_subtree(root))]


def _refuse_config_keys_naming_components(tree: list[PluginSpec], base_dir: Path) -> None:
    """Refuse a key a strict plugin does not read when it is the label of a component it owns.

    An override is split where the tree ends (:func:`_resolve_targets`), so ``robot.lidar.rays``
    against a robot whose scanner hangs off a mounted device (``robot.rplidar.lidar``) stops at
    ``robot`` and writes a config key ``lidar`` there: nothing reads it, the real component keeps its
    value, and the run looks configured. A strict plugin (every one with a schema it does not open)
    refuses any unknown key when it is instantiated; this runs earlier, at load, because only the
    effective tree can say which address was meant -- any depth below the entry, since a mounted
    device nests one level.
    """
    from .schema import INJECTED_KEYS

    for spec in _subtrees(tree):
        try:
            cls = resolve_plugin(spec.ref, base_dir=entry_dir(spec, base_dir))
        except PluginError:
            continue  # refused by instantiate_plugins, with the rest of the unresolved refs
        schema = cls.CONFIG_SCHEMA
        if not (schema and cls.STRICT_KEYS):
            continue
        descendants = _subtree(spec)
        for key in spec.config:
            if key in schema or key in INJECTED_KEYS:
                continue
            hits = sorted(f"{_ENTRIES_KEY}.{d.address}" for d in descendants if d.label == key)
            if hits:
                raise PluginError(
                    f"'{key}' is not a {spec.ref} key; {spec.address}'s {key} is "
                    f"{' and '.join(hits)}. A config key or override naming it has to spell that "
                    f"whole address (e.g. {hits[0]}.<key>), or it reaches nothing."
                )


def _refuse_declared_beside_mounted_device(
    tree: list[PluginSpec], declared: list[PluginSpec], base_dir: Path
) -> None:
    """Refuse an entry declared on a carrier when its model mounts that component on a device.

    An entry nested directly under the carrier (``robot: [- lidar: {...}]``) when the model mounts
    that component on a device merges into nothing, so it loads as a second component beside the
    device's (``robot.lidar`` next to ``robot.rplidar.lidar``) and fails only once the model is
    compiled, naming a site rather than the mount it belongs under.

    Refused when all of these hold, keyed on refs and the tree, never on a plugin's name:

    * the owner's model manifest supplies a component that registers an entity (a mounted device),
      and somewhere below it a component with the entry's plugin ref;
    * the world declares that ref directly under the owner, enabled, with a label the owner's
      manifest does not supply -- a label it supplies merges into the default and is not stale;
    * no top-level string of the entry's config names a site, camera or declared frame of the
      owner's model (``manifest frames:`` and the owner's ``frames:`` become sites at build).

    The last condition is what keeps a real second sensor legal: one that states where it hangs on
    the carrier itself has a placement of its own. One that relies on the plugin's default site is
    refused here, and stating that site explicitly is the way through; the message says so.
    """
    from .manifest import load_manifest
    from .models import ModelError, resolve_model

    written = {id(s) for s in declared}
    for owner in _subtrees(tree):
        entries = [c for c in owner.children if id(c) in written and c.enabled]
        model = owner.config.get("model")
        if not entries or not model or not owner.config.get("default_plugins", True):
            continue
        try:
            own = entry_dir(owner, base_dir, "model")
            model_file = resolve_model(str(model), base_dir=own).path
            supplied = {parse_plugin_entry(e).label for e in load_manifest(model_file, own)}
        except (ModelError, PluginError):
            continue  # the owner's own validation reports an unresolvable model or manifest
        devices = []
        for child in owner.children:
            if child.label not in supplied:
                continue
            try:
                if resolve_plugin(child.ref, base_dir=entry_dir(child, base_dir)).provides_entity:
                    devices.append(child)
            except PluginError:
                continue
        own_names: set[str] | None = None
        for entry in entries:
            if entry.label in supplied:
                continue
            mounts = [(d, c) for d in devices for c in _subtree(d) if c.ref == entry.ref]
            if not mounts:
                continue
            if own_names is None:
                own_names = _model_attach_names(model_file, owner.config.get("frames"))
                if own_names is None:
                    break  # the model does not parse; its spawn's build reports that
            if any(isinstance(v, str) and v in own_names for v in entry.config.values()):
                continue
            where = "; ".join(
                f"{c.address} -- nest it under '{d.address}' ({d.ref}, name: {d.label})"
                for d, c in mounts
            )
            raise PluginError(
                f"'{entry.address}' ({entry.ref}) is declared directly under '{owner.address}', "
                f"but that model mounts its {entry.ref} on a device: {where}. The model supplies no "
                f"'{entry.label}' on '{owner.address}' itself and the entry names no site, camera or "
                f"frame of it, so it would build as a second {entry.ref} with nothing to attach to. "
                f"To configure the mounted one, move the entry into that device's "
                f"'{_CHILDREN_KEY}:' block with name: {mounts[0][1].label}. To add a second "
                f"{entry.ref} of its own, state the site of '{owner.address}' it hangs from."
            )


def _model_attach_names(model_file: Path, frames) -> set[str] | None:
    """Sites, cameras and declared frames of a model, unprefixed; ``None`` if the MJCF won't parse."""
    import mujoco

    from .manifest import manifest_frames

    try:
        spec = mujoco.MjSpec.from_file(str(model_file))
    except Exception:  # noqa: BLE001 - the spawn's build reports a broken model with its own message
        return None
    names = {s.name for s in spec.sites} | {c.name for c in spec.cameras}
    for frame in list(manifest_frames(model_file)) + list(frames or []):
        if isinstance(frame, dict) and frame.get("name"):
            names.add(str(frame["name"]))
    return names


#: Plugin refs :func:`with_transport` appends, in order. Names rather than classes: they
#: are registered by a colcon package (``roqsim_ros_bridge``) that a pip-only environment
#: does not have, and resolution happens later, where a missing one is a loud failure.
_ROS_TRANSPORT = "ros2_bridge"
_ROS_CONTROL = "sim_interfaces"


def with_transport(
    raw: dict, *, ros: bool = True, tf_namespace: str | None = None, control: bool = False
) -> dict:
    """Return *raw* with a transport plugin appended, if it has none.

    The exact inverse of :func:`drop_transport_plugins`, and the reason a checked-in
    world can stay **ROS-free**: a world that declares ``ros2_bridge`` cannot be run by
    ``roqsim sim`` in a pip-only environment, so keeping the bridge out of the file is what
    makes it standalone-runnable. Transport is a property of *how a run is deployed*,
    not of the experiment, so it is added here rather than authored into the world.

    Nothing is copied, so the world's relative paths resolve against its own directory.

    ``control`` additionally serves the ``simulation_interfaces`` control plane, which is
    what a scenario's ``osc.sim`` actions are clients of. Off by default: it is a handful
    of extra services that only a scenario touching entities needs.

    Idempotent -- a world that already declares a transport is returned unchanged, so a
    caller never has to know whether the author put one there.
    """
    if not ros:
        return raw
    plugins = document_entries(raw)
    if any(
        entry_ref(entry) in (_ROS_TRANSPORT, _ROS_CONTROL)
        for entry in plugins
        if isinstance(entry, dict)
    ):
        return raw
    bridge: dict = {}
    if tf_namespace:
        # Topic-only: /<ns>/tf and /<ns>/tf_static, frames unchanged. Nav2 launches with
        # the standard /tf -> tf remap, and scenario-execution's transform listener is
        # namespaced too; without this both look under /<ns>/tf while the bridge
        # publishes globally, and init_nav2 hangs on "Waiting for transform".
        bridge["tf_namespace"] = tf_namespace
    return with_document_entries(
        raw, plugins + [{_ROS_TRANSPORT: bridge}] + ([{_ROS_CONTROL: {}}] if control else [])
    )


def drop_transport_plugins(cfg: SimConfig) -> tuple[list[str], list[str]]:
    """Keep only the plugins that build the scene; return ``(transport, unavailable)`` labels dropped.

    For a consumer that wants the *world* rather than a running simulation -- ``roqsim render``, the
    scene-review window, the exporters -- a transport plugin is dead weight: it publishes what the
    others built and adds nothing to the model. Two kinds go:

    * a plugin whose class declares :attr:`roqsim.plugin.Plugin.transport_only` (``BridgeBase`` and any
      subclass, so an out-of-tree transport is covered without anyone listing its name here);
    * a ref that does not resolve at all -- typically the ROS bridge, registered by a colcon package
      and so absent from a pip-only environment. It cannot contribute geometry either way, so a
      picture of the world is still exactly right; the caller warns and names it, because the other
      way to get here is a typo.

    Returned separately so the caller can log the expected case and the surprising one at different
    levels. A simulation must not use this: dropping *any* unresolvable ref would silently swallow a
    misspelt geometry plugin, which changes the run. ``roqsim sim --no-communication`` uses :func:`drop_transport`
    instead, which only removes what it can identify as transport.
    """
    transport: list[str] = []
    unavailable: list[str] = []
    kept: list[PluginSpec] = []
    for spec in cfg.plugins:
        label = f"{spec.name} ({spec.ref})" if spec.name else spec.ref
        try:
            cls = resolve_plugin(spec.ref, base_dir=entry_dir(spec, cfg.base_dir))
        except PluginError:
            unavailable.append(label)
            continue
        if cls.transport_only:
            transport.append(label)
            continue
        kept.append(spec)
    cfg.plugins = kept
    # The deferred failures go with the specs they belong to, or a scene-only consumer would drop
    # the bridge it cannot import and then still be refused for it by `instantiate_plugins`.
    _prune_unresolved(cfg)
    return transport, unavailable


def _prune_unresolved(cfg: SimConfig) -> None:
    """Forget deferred resolution failures for specs no longer in the effective list."""
    live = {spec.ref for spec in cfg.plugins}
    cfg.unresolved = [(ref, msg) for ref, msg in cfg.unresolved if ref in live]


def transport_rate_overrides(cfg: SimConfig) -> dict[str, float]:
    """The ``rates:`` the world's transport plugins set per endpoint name, merged.

    Read before a reader drops the transport, so the rate a world would publish an output at can
    still be stated (:func:`roqsim.endpoint.describe_endpoints`). A ref that does not resolve is
    skipped: whether it is transport cannot be told, and it is reported where it is dropped.
    """
    rates: dict[str, float] = {}
    for spec in cfg.plugins:
        try:
            cls = resolve_plugin(spec.ref, base_dir=entry_dir(spec, cfg.base_dir))
        except PluginError:
            continue
        if cls.transport_only and isinstance((spec.config or {}).get("rates"), dict):
            rates.update(spec.config["rates"])
    return rates


def drop_transport(cfg: SimConfig) -> list[str]:
    """Drop the transport plugins from *cfg* and return their labels -- for a deliberately offline run.

    The inverse of :func:`with_transport` for a world whose author put the bridge in the file, and the
    narrow counterpart of :func:`drop_transport_plugins`: a plugin goes only when it can be *identified*
    as transport, never merely because this environment cannot load it. An unresolvable ref that is not
    a bridge stays in the list, so a misspelt geometry plugin remains the loud failure a simulation
    needs it to be.

    Two ways to be identified, one per environment:

    * the ref resolves and the class declares :attr:`roqsim.plugin.Plugin.transport_only` -- the middleware
      is installed and the caller is simply choosing not to publish;
    * the ref is one of the bridges this module already names for :func:`with_transport`, in a pip-only
      environment where it does not resolve at all. Nothing else can identify it there: the class that
      would declare the capability is precisely what is missing.

    **The caller must say out loud what the run gives up** (see ``roqsim sim --no-communication``). A simulation
    stripped of its transport is not a quieter run of the same experiment -- it publishes nothing and
    receives nothing, so every consumer outside the process is looking at a simulator that, as far as
    it can tell, was never started.
    """
    dropped: list[str] = []
    kept: list[PluginSpec] = []
    for spec in cfg.plugins:
        try:
            is_transport = resolve_plugin(
                spec.ref, base_dir=entry_dir(spec, cfg.base_dir)
            ).transport_only
        except PluginError:
            is_transport = spec.ref in (_ROS_TRANSPORT, _ROS_CONTROL)
        if is_transport:
            dropped.append(f"{spec.name} ({spec.ref})" if spec.name else spec.ref)
        else:
            kept.append(spec)
    cfg.plugins = kept
    _prune_unresolved(cfg)
    return dropped


#: What :func:`with_control` adds: the driver's run control at ``sim.run_control``, entity placement
#: and presence at ``sim.entities``, and the bridge.
_RUN_CONTROL = "run_control"
_ENTITY_CONTROL = "entity_control"
_CONTROL_BRIDGE = "ipc_bridge"


def with_control(cfg: SimConfig, uri: str, *, world: str = "") -> str:
    """Serve *cfg*'s endpoints at control URI *uri*: add ``run_control``, ``entity_control`` and
    the ``ipc`` bridge.

    The two control plugins go first, so their endpoints exist before any bridge binds, and the bridge
    last, after every producer. Added by the driver rather than written into a world, like
    :func:`with_transport`: how a run is reached is a property of the run. A world that already
    declares either keeps its own. Returns the URI the run will serve -- the world's own bridge's,
    where it declares one.
    """
    refs = {spec.ref for spec in cfg.plugins}
    if _ENTITY_CONTROL not in refs:
        cfg.plugins.insert(0, PluginSpec(_ENTITY_CONTROL, "entities", {}, entity="sim"))
    if _RUN_CONTROL not in refs:
        cfg.plugins.insert(0, PluginSpec(_RUN_CONTROL, "run_control", {}, entity="sim"))
    declared = next((s for s in cfg.plugins if s.ref == _CONTROL_BRIDGE), None)
    if declared is not None:
        return str(declared.config.get("uri", ""))
    cfg.plugins.append(PluginSpec(_CONTROL_BRIDGE, None, {"uri": uri, "world": world}))
    return uri


def expand_document(
    declared: list[PluginSpec], base_dir: Path, *, where: str | None = None
) -> tuple[list[PluginSpec], list[tuple[str, str]]]:
    """The document's EFFECTIVE components, and the refs that would not resolve.

    Runs while the document loads, so what a consumer gets back is what will actually run: a model's
    manifest components are in the list, not conjured later inside the engine. That is what lets
    ``roqsim scenes describe`` name a sensor the document never declared, and what makes a
    manifest-supplied plugin's ``sources()`` visible to :func:`world_sources`.

    Injected specs (a spawn plugin's manifest) land right after the entry that produced them, so
    build order still falls out of the document's shape. Whether to skip a default the document
    already declares is the producing plugin's call: it is handed every spec declared or injected so
    far and dedupes on the label (see :func:`roqsim.manifest.expand_manifest`).

    **Recursive, depth-first.** What ``expand`` returns is expanded in turn, so a robot's manifest can
    mount a device whose own manifest brings its capture plugin: robot, its first component, a
    mounted sensor, the sensor's components, the robot's next component. An injected spec owned by
    an entry that has not landed yet -- a manifest child of a component the world declared itself --
    waits for that owner and follows it, so a carrier always builds before what it carries. A chain
    that reaches the same model file twice, or nests deeper than :data:`_MAX_EXPANSION_DEPTH`, is
    refused with the chain named.

    **A disabled entry that a live sibling replaces is not expanded** (:func:`_replaced_by_live`).
    Everything here is keyed on addresses -- a manifest's dedupe, a mount finding its carrier, the
    wait for an owner -- and ``disable:`` leaves the inherited entry in the document, so a world that
    disables its parent's ``robot`` and declares its own holds two entries at one address. The
    replaced one and what it owns stay in the list, in the record and turned off, but nothing looks
    them up: otherwise the live robot dedupes its manifest against the dead one's injected copies
    and loses every one of them, or takes the dead model's defaults into the overrides it declares.

    Unresolvable refs are **returned, not raised**. See the comment on the tolerance below.

    An :func:`input_errors` error raised while expanding an entry is re-raised as a
    :class:`PluginError` prefixed with *where* (the world file, ``None`` for a document with none)
    and the entry's address (:func:`_located`), as is every unresolved ref's message. Any other
    exception is a bug and propagates unchanged.
    """
    effective: list[PluginSpec] = []
    unresolved: list[tuple[str, str]] = []
    replaced = _replaced_by_live(declared)
    # Handed to every `expand`, and grown by what each returns, so a nested producer dedupes against
    # what the world AND an outer manifest already said for its entity.
    world: list[PluginSpec] = [s for s in declared if id(s) not in replaced]
    landed: set[str] = set()
    waiting: dict[str, list[tuple[PluginSpec, tuple]]] = {}

    def place(spec: PluginSpec, chain: tuple) -> None:
        effective.append(spec)
        if id(spec) in replaced:
            return
        landed.add(spec.address)
        try:
            cls = resolve_plugin(spec.ref, base_dir=entry_dir(spec, base_dir))
        except PluginError as exc:
            # Tolerated, not raised: this runs while the document LOADS, and a consumer that only
            # wants the scene (`roqsim render`, the exporters, `roqsim scenes describe`) must still
            # get one for a world whose transport it cannot import. The spec stays, unexpanded, and
            # `instantiate_plugins` is where the refusal happens -- with the resolver's message,
            # located, including the "this is a ROS world, here are your two ways on" case.
            unresolved.append((spec.ref, _located(str(exc), where, spec.address)))
            cls = None
        if cls is not None:
            # Only this entry's own work is wrapped: a nested entry's error is located by its own
            # `place` below, and passes through here unchanged.
            try:
                _check_ownership(spec, cls)
                own = entry_dir(spec, base_dir)
                link = (spec.address, _expansion_model(spec, entry_dir(spec, base_dir, "model")))
                inner = (*chain, link)
                subs = cls.expand(spec, world, own)
                for sub in subs:
                    # what an entry expands into resolves where the entry itself does
                    _resolve_where(sub, spec)
                    _check_expansion_chain(inner, sub, entry_dir(sub, base_dir))
            except input_errors() as exc:
                raise PluginError(_located(str(exc), where, spec.address)) from exc
            # All of them are visible before any is expanded: a mounted device's manifest must see
            # the override its carrier's manifest nests under it, which is a later entry of `subs`.
            world.extend(subs)
            for sub in subs:
                if sub.entity is not None and sub.entity not in landed:
                    waiting.setdefault(sub.entity, []).append((sub, inner))
                else:
                    place(sub, inner)
        for sub, sub_chain in waiting.pop(spec.address, []):
            place(sub, sub_chain)

    for spec in declared:
        place(spec, ())
    if waiting:
        owners = ", ".join(sorted(waiting))
        raise PluginError(
            f"{_at(where)}expansion injected components for {owners}, which no entry in this "
            f"document is. An `expand` must wire what it returns to its own address or to one of "
            f"its components."
        )
    return effective, unresolved


def input_errors() -> tuple[type[Exception], ...]:
    """What loading a world raises for bad input: a missing or unreadable file, a document that
    does not parse, a model that does not resolve, a refusal. Anything else is a bug in the loader.
    """
    from .models import ModelError

    return (OSError, ValueError, yaml.YAMLError, PluginError, ModelError)


def _at(where: str | None) -> str:
    return f"{where}: " if where else ""


def _located(message: str, where: str | None, address: str) -> str:
    """*message* prefixed with ``<where>: <address>: ``, minus the part it already states.

    A message that starts with *where* is returned as it is; one that already quotes *address*
    gets *where* alone.
    """
    if where and message.startswith(f"{where}:"):
        return message
    if f"'{address}'" in message:
        return f"{_at(where)}{message}"
    return f"{_at(where)}{address}: {message}"


def _replaced_by_live(declared: list[PluginSpec]) -> set[int]:
    """The declared specs a live sibling replaces, and everything they own, by identity.

    A disabled entry is replaced when an enabled sibling -- same owner, same label -- exists: the
    shape ``extends`` + ``disable: [robot]`` + a new ``robot`` leaves. Siblings are read from the
    declared tree rather than from addresses, which are exactly what the two share. A disabled entry
    with no live twin is not replaced: it expands as it always did, so an override reaching below
    it still has a target. An override naming the shared address reaches the live entry alone
    (:func:`_resolve_targets`).
    """
    out: set[int] = set()

    def drop(spec: PluginSpec) -> None:
        out.add(id(spec))
        for child in spec.children:
            drop(child)

    def walk(siblings: list[PluginSpec]) -> None:
        live = {s.label for s in siblings if s.enabled}
        for spec in siblings:
            if not spec.enabled and spec.label in live:
                drop(spec)
            else:
                walk(spec.children)

    walk([s for s in declared if s.entity is None])
    return out


#: How many expansions one chain may nest: a world's robot, the device it mounts, a device on that
#: device, and so on. Real carriers need two or three; the bound turns a runaway producer into a
#: named refusal rather than a hang.
_MAX_EXPANSION_DEPTH = 8


def _expansion_model(spec: PluginSpec, base_dir: Path) -> str | None:
    """The model file an expanding entry brings in, as the identity a cycle is detected on."""
    model = spec.config.get("model")
    if not model or not spec.config.get("default_plugins", True):
        return None
    from .models import ModelError, resolve_model

    try:
        return str(resolve_model(str(model), base_dir=base_dir).path)
    except ModelError:
        # The spawn's own `expand` and `validate_config` report an unresolvable model; as a cycle
        # identity the name as written is still one.
        return str(model)


def _check_expansion_chain(chain: tuple, sub: PluginSpec, base_dir: Path) -> None:
    """Refuse *sub* when expanding it would revisit a model on *chain* or nest past the bound."""

    def shown(links) -> str:
        return " -> ".join(f"{a} ({m})" if m else a for a, m in links)

    if len(chain) > _MAX_EXPANSION_DEPTH:
        raise PluginError(
            f"manifest expansion nests deeper than {_MAX_EXPANSION_DEPTH} levels at "
            f"'{sub.address}': {shown(chain)}. A carrier mounting a device mounting a device is "
            f"two or three; this many is a manifest mounting itself through a chain of models."
        )
    model = _expansion_model(sub, base_dir)
    if model is not None and any(m == model for _a, m in chain):
        raise PluginError(
            f"manifest expansion cycle: '{sub.address}' brings in {model} again, which this chain "
            f"is already expanding: {shown((*chain, (sub.address, model)))}"
        )


def _check_ownership(spec: PluginSpec, cls: type[Plugin]) -> None:
    """Refuse an entry whose position contradicts what its plugin says it is.

    Both mistakes are otherwise silent. A sensor declared at the top of a document has no entity to
    attach to: it resolves unprefixed names and runs alongside the default it meant to replace
    rather than instead of it, so two controllers drive the same actuators and the config appears to
    have no effect. A ``components:`` block on something that registers no entity has nothing to
    own, and would wire its children to a label no entity answers to.
    """
    if spec.children and not cls.provides_entity:
        raise PluginError(
            f"'{spec.address}' ({spec.ref}) has a 'components:' block but registers no entity, so "
            f"there is nothing for those {len(spec.children)} entries to attach to. Declare them "
            f"beside it instead, or nest them under the entry that spawns their entity."
        )
    if cls.requires_owner and spec.entity is None:
        raise PluginError(
            f"'{spec.ref}' attaches to an entity, so it must be nested under the entry that "
            f"provides one -- at the top of a document it has nothing to attach to. Move it into "
            f"that entry's 'components:' block."
        )


def _unresolved_message(unresolved: list[tuple[str, str]]) -> str:
    """The report for refs that did not resolve -- with the way out when they are all transport.

    A world whose *only* unresolvable plugins are bridges is not misspelt; it is a ROS world being run
    somewhere the middleware is not installed, and that has two real answers. Saying so beats the bare
    "unknown plugin" that sent the reader looking for a typo that was never there.

    The distinction has to be made from the ref alone: the class that would declare
    :attr:`roqsim.plugin.Plugin.transport_only` is exactly what could not be imported. So it rests on the
    same two names :func:`with_transport` injects -- an out-of-tree transport is indistinguishable from
    a typo here and correctly gets the plain report.
    """
    detail = (
        unresolved[0][1]
        if len(unresolved) == 1
        else "unresolved plugins:\n  - " + "\n  - ".join(msg for _ref, msg in unresolved)
    )
    if not all(ref in (_ROS_TRANSPORT, _ROS_CONTROL) for ref, _msg in unresolved):
        return detail
    names = ", ".join(ref for ref, _msg in unresolved)
    return (
        f"{detail}\n"
        f"\n"
        f"{names}: transport, not scene -- this world publishes over ROS 2, and the bridge ships in "
        f"the colcon package roqsim_ros_bridge rather than on PyPI, so a pip-only environment cannot "
        f"resolve it. Two ways on:\n"
        f"  - source the ROS 2 overlay (ros2_ws/install/setup.bash) and run the world as authored;\n"
        f"  - pass --no-communication to drop the transport and run the world mute -- it then "
        f"publishes nothing and receives nothing, so it is good for looking at the scene and not for "
        f"running the experiment."
    )


def instantiate_plugins(cfg: SimConfig) -> list[Plugin]:
    """Resolve and construct every plugin in order, then run aggregated config validation.

    Raises :class:`PluginError` listing *all* validation errors if any plugin rejects its config, or
    if a plugin's constructor raises: a constructor reads its config before ``validate_config`` has
    looked at it, so a value of the wrong type fails there first.
    """
    if cfg.unresolved:
        raise PluginError(_unresolved_message(cfg.unresolved))
    # `enabled: false` is the removal. The spec stays in `cfg.plugins` -- addressable, recorded,
    # and re-enablable by a later override -- but nothing is constructed for it.
    resolved = [
        (spec, resolve_plugin(spec.ref, base_dir=entry_dir(spec, cfg.base_dir)))
        for spec in cfg.plugins
        if spec.enabled
    ]
    instances: list[Plugin] = []
    #: What a constructor raised, by position in ``instances``.
    failed: dict[int, Exception] = {}
    for spec, cls in resolved:
        kwargs = {"name": spec.name, "entity": spec.entity, "label": spec.label}
        try:
            inst = cls(spec.config, **kwargs)
        except Exception as exc:
            # Validate the config anyway, on an instance with only the base attributes, so the
            # report names the key a constructor tripped over.
            failed[len(instances)] = exc
            inst = cls.__new__(cls)
            Plugin.__init__(inst, spec.config, **kwargs)
        instances.append(inst)
    # Where this document lives, so a plugin resolving a FILE its config names does it relative to
    # the world rather than to whatever CWD happened to load it. Set here, before the validation
    # below, because `validate_config` is the first thing that resolves such a path.
    # An entry inherited through `extends` resolves against the document that declared it.
    for inst, (spec, _cls) in zip(instances, resolved, strict=True):
        inst.base_dir = entry_dir(spec, cfg.base_dir)
        inst.key_dirs = dict(spec.key_dirs)

    errors: list[str] = []
    for i, (inst, (spec, _cls)) in enumerate(zip(instances, resolved, strict=True)):
        # `config_errors`, not `validate_config`: a declared CONFIG_SCHEMA is checked because it is
        # declared. Leaving that call to each plugin made the schema exactly as reliable as the
        # docstring it replaces -- a plugin could publish a contract through `roqsim plugins
        # describe` and check none of it, with nothing to say so.
        messages = inst.config_errors(inst.config)
        if i in failed:
            # A validator that reads what the constructor would have set raises on this instance;
            # that says nothing of the config, and the constructor's exception is reported below.
            messages = [m for m in messages if not m.startswith(VALIDATOR_RAISED)]
        errors.extend(f"[{inst.name} ({spec.ref})] {msg}" for msg in messages)
        if i in failed:
            exc = failed[i]
            errors.append(
                f"[{inst.name} ({spec.ref})] could not be constructed: {type(exc).__name__}: {exc}"
            )

    if errors:
        # Chained to the first constructor that raised, so its traceback is not lost: a constructor
        # can fail on a bug of its own, not only on a value of the wrong type.
        cause = next(iter(failed.values()), None)
        raise PluginError(
            "plugin config validation failed:\n  - " + "\n  - ".join(errors)
        ) from cause
    for warning in undocumented_key_warnings(instances):
        _logger.warning("%s %s", warning["message"], warning["hint"])
    return instances


def realised_values(plugins: list[Plugin]) -> list[dict]:
    """``[{address, plugin, values}]`` for each configured plugin that reports realised values.

    What :meth:`roqsim.plugin.Plugin.realised` says, read after ``configure`` by ``roqsim check``
    and ``roqsim scenes describe``: the caps a drive clips commands at, a reading that carries no
    noise -- values a world's author did not necessarily write, and a run cannot exceed.
    """
    out = []
    for inst in plugins:
        values = inst.realised()
        if values:
            out.append({"address": inst.address, "plugin": type(inst).__name__, "values": values})
    return out


def undocumented_key_warnings(plugins: list[Plugin]) -> list[dict]:
    """One warning per plugin whose config holds keys it does not document.

    In ``roqsim check``'s ``{"check", "message", "hint"}`` shape, because ``roqsim check`` and
    ``roqsim scenes describe`` report them beside a world that loads: a plugin with no schema accepts
    any key, so a misspelled one leaves its setting at the default with the run looking configured.
    A warning rather than a refusal, since a plugin may read a key its ``Config::`` block leaves out
    (:meth:`roqsim.plugin.Plugin.undocumented_keys`).
    """
    warnings = []
    for inst in plugins:
        keys = type(inst).undocumented_keys(inst.config)
        if not keys:
            continue
        listed = ", ".join(repr(key) for key in keys)
        warnings.append(
            {
                "check": "config-key",
                "message": (
                    f"{inst.address} ({type(inst).__name__}): {listed} "
                    f"{'is not a key' if len(keys) == 1 else 'are not keys'} this plugin documents, "
                    "so unless it reads them undocumented they are ignored and their setting stays at "
                    "its default."
                ),
                "hint": f"check the spelling against `roqsim plugins describe {type(inst).__name__}`",
                "keys": keys,
                "address": inst.address,
            }
        )
    return warnings
