Baked lighting
==============

MuJoCo's classic renderer lights a world with a few lamps and hard shadows: a room comes out flat, its
walls evenly bright, nothing darkens under a table, and the default lamp's shadows fall where no real
light would put them. For a world that should look real -- photoreal-ish colour cameras, believable
shadows, soft contact shadows, light bounced off the walls (global illumination), ambient occlusion --
roqsim bakes the light once with Blender's path tracer (Cycles) into light maps, keeps them with the
world, and draws them through the classic renderer. What moves (a robot, a door's leaf) is lit live and
throws its shadow onto the baked surfaces.

Turning it on
-------------

One component, in the world YAML:

.. code-block:: yaml

   components:
     - baked_lighting: {}

then, once, by hand:

.. code-block:: bash

   roqsim bake worlds/my_world.yaml          # on the CPU; --device optix|cuda|hip|metal for a GPU

The bake lands beside the world's MJCF (``<mjcf stem>.bake/``, a few MB) and is committed with the world,
so every checkout and every container loads it as it is: loading a world never bakes. ``roqsim bake
--dry-run`` says what it would bake. It needs Blender 4.2 or later on ``PATH`` (or ``--blender PATH``);
the world itself loads without Blender. A bake that fails says which light maps and why; how it goes
on is in `A long bake: progress, failures, going on`_.

**A missing or stale bake does not stop the world.** It loads unbaked, drawn as without the component,
with a warning that says which -- missing, or stale and what changed (a geom moved, the lights or the
settings differ, the light maps were laid out before faces were kept off shared texels) -- and gives
the exact ``roqsim bake`` command; a layout from before that is laid out afresh, not reused. The warning is a world condition
(``SimContext.conditions``, :doc:`architecture` §3): it is in a recording's provenance, in ``roqsim
render``'s JSON record (``conditions``), in ``roqsim check``'s warnings and in
``roqsim_conditions.json`` in the run's output directory, so an image made unbaked can be told from a
baked one afterwards. A baked load records ``bake_used`` with the bake's digest. ``require: true`` (or
``--set components.baked_lighting.require=true`` for one run) stops the world instead.

A long bake: progress, failures, going on
-----------------------------------------

While Blender runs, the bake says how far it is, at most every 10 seconds and only when a light map is
new:

.. code-block:: text

   roqsim bake: 37 of 420 light maps, 12:04 so far, about 48:10 left

The time left is estimated from what was baked per second so far, weighing each light map by its
texels, its sides and its triangles; the largest are baked first, so the first estimates run long.
Each Blender process's own log (one line per light map, its passes' times) is in the work directory.
``bake.json`` records every run that made the bake (``runs``) and Blender's time summed over them
(``times.blender_s``).

A bake keeps what Blender made in a work directory, so a bake that failed or was stopped goes on
from there when the same command runs again:

.. code-block:: bash

   roqsim bake worlds/building.yaml     # fails after 40 minutes: one light map cannot be baked
   roqsim bake worlds/building.yaml     # bakes only what is missing, then writes the bake

Without ``--work`` the directory is in the user's cache (``~/.cache/roqsim/bake/<hash of the bake's
path>``, or under ``$XDG_CACHE_HOME``), one per bake, said on the first line; it is removed once the
bake is written and kept after a failure. Delete it to give a failed bake up. ``--work DIR`` puts it
where you say, and keeps it after a success too. The passes are float16 images of every light map:
a large world's can take gigabytes until the bake succeeds.

The directory holds ``work.json`` (what the passes depend on: the world's fingerprint, the bake's
settings, every light map's size, Blender's major and minor version), ``passes/`` (per light map its
passes in float16 and, written last, ``<entity>.done.json``) and every run's Blender logs
(``run<k>.blender<i>.log``). A light map counts as there only with its ``done.json``.

A second run compares ``work.json`` with the world as it loads now. When it fits, the light maps that
are done stay and only the rest go to Blender (``going on from DIR: 369 of 420 light maps there,
baking 51``). When it does not (a geom moved, a light or a setting changed, a light map's size
differs, another Blender), nothing is mixed: a ``--work`` is refused saying what differs (give
another directory, or delete it to bake afresh), and the cache's directory is cleared, saying what
differed, and baked afresh. ``--device``, ``--jobs`` and ``max_mb`` are not in
``work.json``, so a run may change them.

``max_mb`` is judged twice. Before Blender starts, the bake's size is estimated from the light maps'
sizes, at the bytes per texel the world's last bake took (within a quarter either way) when it was
baked with the same settings, or else at 0.08 to 0.25 bytes per texel (the samples, the bounces and
the denoiser change the rate several times over); a bake over ``max_mb`` even at the low end is refused
then, naming its largest light maps, before anything is path-traced. The start line says the
estimate (``about 9.1 to 14.2 MB, max_mb 12``). A bake only perhaps over is judged exactly once
encoded: refused then, its passes stay in the work directory, and the same command with ``max_mb``
raised encodes them without baking again (``every light map is in DIR; encoding only``), in seconds.

With ``store_composed: true`` the composed textures count too: in the estimate's upper end (from each
light map's size and how much finer its textures make it, at the bytes per composed texel of the
world's last bake when it holds them, else at 0.45; its lower end, which refuses a bake, leaves them
out, as a plain texture may take next to nothing) and in the exact judgement, where a refusal says
how much of the bake they are and names the largest files of both kinds. They are composed from the
encoded light maps after Blender, as a load composes them, so a bake refused for its size composes
them again from the kept passes once ``max_mb`` is raised, still without Blender.

A bake stopped while it is written (a full disk) leaves no ``bake.json``: the world is drawn unbaked
and says so until the same command, run again, writes it from the kept passes.

A light map Blender cannot bake (an error while laying it out or baking it) is said in its log with
the light map's name and the reason (``roqsim-bake: cannot bake desk_3: RuntimeError: ...``), and
Blender goes on with the rest. Once all are through, the bake fails listing each such light map and
its reason; the others are done, so the same command again bakes only those. A Blender process that
stops without saying so (it crashed, or failed outside any one light map) fails the bake at once,
naming the light map it stopped on and the end of its log.

What it costs, measured on a furnished room
-------------------------------------------

A room of about 45 m² with 30 props: 32 light maps.

- **Bake**, ``default`` preset, on a 20-core desktop CPU (no GPU): about 4.5 minutes from scratch, less
  when only the lights, the samples or the denoising changed (the UV layout is reused; a change of
  ``texels_per_m`` or of the quality preset's caps lays the light maps out again). An 8-core CPU
  takes roughly twice that (estimated). ``quality: high`` is the full-quality bake, meant for a GPU.
- **A large world**: a furnished building of about 420 light maps takes 30 to 60 minutes on the CPU
  (7 Blender processes, 64 samples). A bake that fails keeps what Blender finished, and running the
  same command again bakes only the rest: 51 missing light maps took 22 minutes, 10 took 2. See
  `A long bake: progress, failures, going on`_.
- **On disk**: about 4 MB (3.8). The default cap is 5 MB per world (``max_mb``): every rebake adds its size to
  the history of the repository the world lives in. A light map takes about 0.1 to 0.2 bytes per
  texel on disk, depending on what it holds (a plain floor least, a prop most). With
  ``store_composed: true`` the composed textures come on top: for a furnished building of about
  3,300 geoms (without its ceiling) and 417 light maps (with it), about 1.25 times the bytes of its
  light maps (a made-up light; a real one compresses less, by about a third on the light maps
  measured).
- **Load**: five to ten seconds more, composing the textures in memory (about 150 MiB of textures on
  the GPU, against 16 unbaked). The light maps are composed side by side, a large one in bands of rows
  (``BAND_TEXELS`` in ``roqsim.bake.compose``), so the time grows with the texels over the CPU's
  cores rather than with the largest map; the maps of an entity none of whose geoms is in the world
  (a ceiling the world removes) are not read. The compiled copy of the world the bake is checked
  against is let go once the world is drawn. A furnished building of a few thousand geoms and about
  240 light maps composes in about 8 s on a desktop CPU. With the composed textures in the bake
  (``store_composed``) nothing is composed: the building of about 3,300 geoms above, drawn with 239
  of its 417 light maps, then loads in about half the time where the user's cache holds nothing of
  it, and in the same time as from a warm cache. ``roqsim bake --compose-only`` takes about as long
  as one or two such loads that compose.
- **Drawing**: on a GPU, the colour camera runs at between half and two thirds of the unbaked world's
  frame rate; most of that is the key light's shadow pass. In software GL (no GPU) set ``moving_shadows: false``
  and the baked world draws at the unbaked world's rate; only what moves loses its shadow.
- **Quality** against the full-quality bake: a mean error of about two 8-bit levels. What the default
  gives up: shadow edges about four times softer on walls and floor, small parts of props less exact,
  bounced colour coarse. Against the photos of the real room it models, it reproduces what the full-quality bake did: the
  walls' brightness against height and the floor's contact shadows come much closer than unbaked.

The keys
--------

``roqsim plugins describe baked_lighting`` lists them from the schema:

.. code-block:: yaml

   - baked_lighting:
       path: ""            # the bake's directory; default <mjcf stem>.bake beside the world's MJCF
                           #   (a world with no MJCF names one)
       require: false      # a missing or stale bake stops the world
       quality: default    # default (CPU-sized) | high (full quality, a GPU, more than 5 MB)
       texels_per_m: {}    # over the preset: {shell: 50, floor: 108, props: 400}
       samples: 0          # Cycles samples per texel over the preset's (default 64, high 512)
       denoise: true       # Open Image Denoise (Blender's own)
       shrink_unseen: true # shell faces nothing in the world faces at a twentieth; false for a
                           #   world seen from outside
       prop_cap: 0         # a prop's light map at most this across, texels (0: the preset's,
                           #   default 512, high 1024); a multiple of 64 up to 4096
       map_cap: 0          # any other light map at most this across (0: the preset's, 4096)
       lights: auto        # or a list of lights, below
       emitters: []        # [{match: "*/lamp_diffuser", strength_w_m2: 20.0, colour: [...], display_rgba: [...]}]
       exclude: []         # static geoms (glob on the name) left unbaked, lit live
       occluders: [...]    # the moving geoms (globs) whose shadow is baked; see below
       moving_shadows: true
       max_mb: 5.0         # the bake's size on disk, its composed textures included
       cache: true         # keep the composed pages for the next load; not in the fingerprint
       store_composed: false  # roqsim bake also keeps the composed textures in the bake, and a load
                           #   reads them instead of composing; not in the fingerprint

Everything that changes the result is a key, so the world says how it was baked and the bake's
fingerprint sees it; ``roqsim bake``'s flags (``--device``, ``--jobs``, ``--blender``) change none.

What is baked, what moves
-------------------------

- **Baked**: every drawn geom (group below 3) welded to the world, not mocap, not excluded. The shell's
  largest up-facing surface is the floor and gets the floor's resolution; a spawned prop (``A1/...``)
  is an entity with a light map of its own.
- **Lit live**: everything else. What hangs on a joint to the world (a door's leaf, a drawer, an arm)
  is an *occluder* in the bake at its reset pose; what floats free (a robot, a crate) and mocap bodies
  are not, so adding a robot to a world keeps its bake fresh. ``occluders:`` names them instead. A
  ``<light>`` on what moves (a robot's headlamp) is lit live too: it is not baked and stays when the
  world's lights are replaced by the run-time rig.
- **Both sides**: a geom drawn from both sides (``roqsim.double_sided``: its mesh holds each face
  again reverse-wound, as MuJoCo's renderer shows a face from its front only) is baked from both
  sides, like a prop, each face once: a twin baked as well would share its face's texels. Each face
  keeps the brighter side, and the baked mesh draws both windings on that one texel, so its two sides
  show the same light. On a shell or floor map only such a geom's faces may take their back; the
  rest of the map keeps its front. In the baked world it is drawn by a visual of its own, never a
  merged mesh, named double-sided as the geom is, so an export takes each face once.
- **Glass** (a static geom with alpha below 1) is neither: light passes it, and it is drawn as it is.
- A geom the world no longer has (a ceiling opened by ``ceiling``, ``roqsim render --no-ceiling``) does
  not make the bake stale: the rest is drawn baked, recorded as ``bake_partial``.

Contacts and rays are those of the unbaked world: each baked geom keeps colliding and every ray still
meets it (it moves to geom group 3), and its bake is drawn by a visual mesh in the window group
(``presence.WINDOW_GEOM_GROUP``), which rays pass. The visual mesh is recorded as drawing its geom
(``roqsim.bake.compose.baked_sources``), so a segmentation camera's ``geoms:`` class that names the geom
labels what the camera sees of it. A merged mesh draws the geoms of one thing together and takes the
class of the thing's body or entity; a ``geoms:`` class that names one of them alone is refused,
saying so (``roqsim.bake.compose.merged_sources``). A camera that draws only chosen groups
(``geomgroup:``) sees the bake only if group 5 is among them.

Where the light comes from
--------------------------

``lights: auto`` takes the first that applies, and the bake records which:

1. **Emitting fixtures** -- static geoms whose material's emission is 0.5 or more (a ceiling panel): an
   emissive surface of 83 W/m² in the bake, glowing at run time. The world's MJCF lights are then their
   run-time stand-ins and are not baked again.
2. **The MJCF lights** welded to the world -- point, spot (a ``cutoff`` of 90° is a point), directional
   as a sun. Each gives the face straight under it what a sun of its ``diffuse`` gives, 3 W/m² per
   unit: a point or spot light at h metres above the world's origin (at least 1 m) is
   ``3 x diffuse x 4 pi h²`` watts, as a physically based renderer scales it, so the sky stands to it
   at the same ratio wherever it hangs.
3. **The default** -- one area light the size of the static footprint, 10 cm under its top, facing
   down.

``emitters`` adds lamps no material declares (a photographer's LED panel) and sets a fixture's
strength. ``lights`` as a list replaces rules 2 and 3. Each light has a ``type``, optionally a
``name`` and a ``colour`` (linear RGB, no component below 0), and the keys its type reads:

- ``area``: ``pos``, ``size``, ``power_w``; facing down and turned ``yaw_deg`` about its axis, or
  aimed along ``dir``
- ``point``: ``pos``, ``power_w``
- ``spot``: ``pos``, ``dir``, ``spot_deg`` (1 to 180), ``power_w``
- ``sun``: ``dir``, ``strength``

Each key is checked when the world loads. A key the light's type does not read, and ``yaw_deg``
beside ``dir``, are refused, naming the light and the key.

**The sky is the world's**, whatever the rule (:doc:`rendering`, "A world's sky"): a uniform white
sky of 1 W/(m² sr) per unit of the world's ambient -- its headlight's ambient and diffuse and its
fixed lights' ambient. It lights every face open to it, as daylight does, so faces turned away from the
lamps are not left to bounced light alone, and a face it cannot reach (the inside of a closed box)
stays dark, as MuJoCo's headlight ambient cannot leave it. Open to all of it, a face receives pi W/m² per
unit of ambient against a lamp's 3 W/m² per unit of ``diffuse``: the ratio pi / 3 a physically based
renderer draws. An area light of ``power_w`` P gives about P / (pi d²) at d metres under it. A world
changes the bake's sky by changing its ambient, and the bake goes stale; ``roqsim bake`` says the sky
it used and the ambient it came from. There is no key for it: a sky for the bake alone would make the
baked world disagree with the world drawn live, and a world that still sets ``sky`` is refused,
saying so.

Only the ratio between sources matters: one exposure per world puts the shell's lit walls at a fixed
level.

The bake, renderer-neutral
--------------------------

The bake is the light alone, not the light times the surface colour: per entity a light map (direct
and bounced light, luminance plus coarse chroma), the indirect light and ambient occlusion at a quarter
of its resolution, its lightmap UVs, and ``bake.json`` (fingerprint, lights, settings, exposure,
times). The surface colour is the model's own textures and materials. MuJoCo's classic renderer is one
consumer (``roqsim.bake.compose``: light map times the model's colour, divided by the run-time rig's
light for each texel's normal, composed in memory). A physically based renderer takes the indirect
light and the occlusion as its emission and occlusion inputs and does the direct light itself -- for
MuJoCo's Filament renderer, a material's ``emissive`` and ``occlusion`` textures over the same
lightmap UVs; as a mesh carries one UV set, the adapter also resamples the surface colour into that
layout, as the classic renderer's composition does, multiplies the indirect light by it and takes its
colour from the chroma map, and lights directly with the world's lights where they stand for the baked
sources -- and a glTF export can carry the same files: each is an adapter over this format, not a
rebake. The format is documented in ``python -m pydoc roqsim.bake.store``.

For the classic renderer the composed textures are tiles of a few atlas pages (at most 4096 texels a
side), and the entities of a page with the same emission share one material: MuJoCo's renderer holds
at most 998 materials and 1000 textures, and a bake adds a handful whatever the number of its
entities. What collides with nothing and never moves -- a thing whose geoms all collide with nothing,
welded to the world, such as a suspended ceiling, its lights and the floor markings -- is drawn by one
merged mesh per material and thing it belongs to, on the thing's body, so it is hidden with the thing
(presence); everything else a robot can touch keeps a drawn geom of
its own, ``<geom>__baked``. A world with more materials or textures than the renderer holds is refused
by every camera, viewer and render before a GL context opens, and ``roqsim check`` reports it.

Composing is most of what loading a baked world costs, so the composed pages are kept in the user's
cache (``$XDG_CACHE_HOME/roqsim/composed``, the eight most recently used) and the next load of the
same world reads them back instead. The entry is keyed on a hash of every input the composition
reads -- every file of the bake, each entity's triangles, UVs and materials, the textures they name,
and roqsim's own code that composes it -- so a change to any of them composes again; ``cache: false`` composes every time and keeps nothing.

A bake may also hold the composed textures themselves, one lossless WebP per light map
(``<entity>.composed.webp``, ``python -m pydoc roqsim.bake.store``): ``roqsim bake`` writes them
when the world sets ``store_composed: true``. They are off by default because they cost disk: a
composed texture is in colour and, where an entity's textures are finer than its light map, finer
too, so they take about as many bytes as the light maps again, or more, and every rebake adds them
to the history of the repository the world lives in. They count in ``max_mb``. The key is not in the
fingerprint, so turning it on or off never makes a bake stale, and a load reads composed textures
wherever a bake holds fitting ones, whichever world made it. A load reads a light map's
composed texture instead of composing it when all of these hold, and composes it otherwise:

- the bake is fresh, or partial (as for drawing it at all);
- its textures were composed by this roqsim's composition (``COMPOSE_VERSION`` in
  ``roqsim.bake.compose``, raised with every change that changes a texel) for the run-time rig and
  composition constants as they are;
- every geom of the light map is in the world (a light map that lost some, such as walls sharing a
  map with a removed ceiling, composes; one that lost all is not drawn);
- what its composition reads is what it read then: its light map's files, the exposure, and the
  world's normals, UVs, materials and textures, and how fine these make the composed texture, kept as
  a digest with each texture. So a read texture is the one composing would make. The float noise
  another CPU leaves in a turned geom's position or normal is not in the digest: a bake made on one
  machine is read on another.

A bake made before, or with the key off, gains its composed textures without Blender:

.. code-block:: bash

   roqsim bake worlds/building.yaml --compose-only

loads the world as ``roqsim bake`` does, composes every light map from the bake's own maps and the
world, checks ``max_mb``, and writes only the composed textures and their records in ``bake.json``;
the light maps and the fingerprint stay byte for byte. It is refused for a world whose
``store_composed`` is false (the next bake would drop them again), for a bake missing or stale, and
for a world loaded without some of the bake's geoms: the textures are composed whole, so load the
world as it was baked (a ``--set`` that keeps what a plugin removes).

The load says once why it composed what it did: a log line (``composed 3 of 239 light maps (...)``)
and ``composed`` in the ``bake_used`` record (how many were read, how many composed, each reason and
how many). A load from the user's cache composes nothing and logs no such line; its record says
``cache: hit``. A texture that cannot be read, or is not the file its record was written with (a
merge that took one without the other), is composed, with a warning. When nothing is left to
compose, the user's cache is neither read nor written (``cache: unused`` in the record).

Only the classic renderer (``mujoco``) draws a baked world today. A camera whose renderer does not
declare it draws the bake (``baked_lighting`` in ``roqsim renderers describe``) is refused when the
world loads, as its images would light the bake a second time: choose ``renderer: mujoco`` for it, or
load the world unbaked with ``disable: [baked_lighting]``.

The run-time rig
----------------

A baked world is drawn under a fixed rig, which replaces the world's lights: no headlight; a key light
straight down that throws the shadow of what moves; three shadowless fills. The baked textures are
divided by exactly that rig's light, so MuJoCo draws the bake and not the bake lit again, and what moves
is lit the way the room was: brighter on top than at its sides. The baked surfaces throw no shadow
(their geoms' ``castshadow`` is off), so the key darkens the floor only under what moves.

Limits
------

- A texture finer than about 500 texels per metre is drawn at that resolution in a baked world (thin
  lines of a floor pattern fade at a distance).
- A metal underside does not mirror the floor: the bake holds diffuse light only.
- A static geom in a body without a name cannot be found again by the bake (it finds a geom's body by
  name), and a world with baked lighting refuses it, saying to name its body; so are two static geoms
  the bake would name alike.
- A texel is baked at one point. Where that point lies under a covering -- a print 0.1 mm in front of
  a panel, a sticker, a part resting on a surface -- its light is the darkness there, which none of
  the surface it stands for shows (the middle of a printed 0). Such a texel is found by a short
  ambient-occlusion pass (half a texel's reach, at least 0.5 mm: closed to within a tenth) and takes
  its valid neighbours' light, up to eight texels in. Each bake says how many, in its output and in
  ``bake.json`` (``texels_buried_filled``).
- Cycles writes a texel whose centre lies in a face. A face narrower than a texel (a sliver round a
  hole, a thread's flank, the edge of a print) may hold none, and stand on another surface's texel
  or on none baked. The bake's normal pass says whose surface a texel is; a face whose middle's
  texel does not carry its own normal takes the light of the nearest face of its part that does and
  faces its way, the distance taken between the faces' middles (within 32 mm). ``bake.json`` records
  how many faces of each light map do (``faces_borrowing``).
- No two faces share a light-map texel: a hollow part's front and its inside, facing the same way,
  are laid out apart, or the front would be drawn with the inside's darkness. ``bake.json`` records
  how many faces were laid out apart (``faces_overlapping``). Two faces share a texel when its centre,
  where Cycles bakes it, lies in both; a layout that leaves one shared fails the bake, naming the
  light map.
- A part modelled as finely as a device's connectors is many small UV islands, whose least sizes and
  margins take more texels than its area. Its light map then grows past what its area asks until its
  faces reach three quarters of ``texels_per_m``, up to its class's cap (``prop_cap`` for a prop,
  ``map_cap`` else, from the quality preset, which a world sets over it). At the cap it keeps the
  density it reached, and the bake says so, naming the map, the density and the cap. Under half of
  what it could hold -- ``texels_per_m``, or less where the cap holds less of the map's area -- the
  bake fails instead, naming the map, the density it holds and the cap: a world raises the cap, or
  asks for the density it accepts. A large plain prop at its cap by its area alone is so baked.
  ``bake.json`` records each map's size, the texels per metre reached and, at the cap, the texels
  per metre the cap holds of its area (``texels_per_m_at_cap``).
- A shell face whose outward ray meets nothing -- a wall's outside, the ceiling's top -- is laid out at
  a twentieth of the resolution, as the cameras of a world seen from inside never see it. In a world
  seen from outside (an object on an open floor) those faces are what the cameras see:
  ``shrink_unseen: false`` keeps them full size. Every bake says how many faces it shrank, in its
  output and in ``bake.json`` (``faces_shrunk`` per light map).
- Moving a static prop makes the bake stale; the world then loads unbaked until it is baked again. A
  rebake reuses the UV layout of every light map whose geometry is unchanged and that is asked the
  same size, cap and texels per metre as before, and a shell's only when ``shrink_unseen`` is as
  before; the others are laid out again.
