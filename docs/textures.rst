Textures
========

``roqsim_assets`` provides reusable PBR surface **textures** that scene and floor plugins draw on
(the mobile ``floorplan``, the ``roqsim_scenes`` baker). A texture is referenced explicitly as
``roqsim_assets:<Name>`` (resolved by :func:`roqsim.textures.resolve_texture`; see
:doc:`architecture`).

The package's **props** (tables, chairs, …) are placeable models — they live in the
:doc:`models` catalog and are spawned with ``spawn_model``.

How a texture is referenced
---------------------------

``resolve_texture`` accepts **two explicit forms** and no bare-name search, so two packages can never
clash on a shared name:

* ``<package>:<name>`` — a texture from an installed provider, typically the shared ``roqsim_assets``
  (e.g. ``roqsim_assets:Concrete030``).
* a **path** to a PNG.

MuJoCo loads PNG only, so convert JPEGs first, and use a **seamless / tileable** image.

Surface properties
------------------

**Tile scale.** ``physical_size`` is how many metres one image tile spans (larger = bigger tiles). It is
honoured for the floor plane and for the wall mesh whether that is a UV-less ``.stl`` (auto-projected,
scaled via ``texuniform``) or a UV'd ``.obj`` (its baked UVs are scaled — MuJoCo ignores ``texrepeat``
on those). Precedence: explicit config → the texture's ``manifest.yaml`` → default.

**Tint.** ``rgba`` is multiplied over the texture, like a base colour: RGB **> 1 brightens** (it is not
clamped to 1), **< 1 darkens or tints**; alpha in ``[0, 1]``. Omit it for the texture's own colour.

**Per-texture defaults.** An optional ``manifest.yaml`` next to the PNG carries ``reflectance``
(``0..1``) and ``physical_size`` (metres), used whenever the world does not set them. Reflectance
precedence is **explicit** ``floor.reflectance`` **→ manifest → default (0.2)**. The bundled textures
set meaningful values: matte raw concrete ``0.05``, sealed concrete ``0.10``, varnished wood ``0.15``.

.. note::

   The roughness / normal / ambient-occlusion maps that ship with texture packs are **visual only and
   are not wired**. Wheel behaviour comes from the ``friction`` setting, never from the texture.

Floor and wall appearance
-------------------------

The mobile ``floorplan`` plugin builds the world from exactly one source: a **floorplan mesh** (the
mesh as visual/lidar walls, with exact convex wall colliders from the json-ld beside it, which a mesh
source requires), or the wall segments of a floorplan JSON (``floorplan:`` or inline ``lines:``, built
as boxes). Either way it adds a ground plane fitted to the footprint and a light. A scene that only
wants a bare floor and light should omit the plugin entirely and use the engine's default world
(``sim.world`` unset → ``empty_room``).

The ground plane is a light-gray checker by default. Override the look **and physics** of the floor and
of the walls through the optional ``floor`` / ``wall`` blocks:

.. code-block:: yaml

   floorplan:
     mesh: path/to/floorplan.stl       # or floorplan:/lines:; a mesh's json-ld sits at <env>/json-ld/
     floor:
       rgb1: [0.85, 0.85, 0.85]        # builtin-checker colours (0..1 RGB); omit for the default
       rgb2: [0.78, 0.78, 0.79]
       texture: roqsim_assets:WoodFloor051   # image texture; overrides rgb1/rgb2
       physical_size: 1.8              # metres one texture tile spans (omit to use the manifest)
       reflectance: 0.2                # omit to use the texture's manifest value (else 0.2)
       friction: [2.0, 0.005, 0.0001]  # [sliding, torsional, rolling] — tune per floor type
     wall:                             # same keys as `floor` minus `friction` (walls have no contacts)
       texture: roqsim_assets:Concrete046    # default is solid gray (rgb1 == rgb2)
       rgba: [1.0, 1.0, 1.0, 1.0]      # optional tint multiplied over the texture; RGB >1 brightens
     light:                            # one overhead light at the centre + a global fill (defaults shown)
       height: 2.5                     # metres above the floor; by default 0.15 m under the walls'
                                       #   top when it would be at it (their tops then flicker)
       diffuse: [0.35, 0.35, 0.35]     # light intensity
       cutoff: 90.0                    # spot half-angle (deg); 90 = hemisphere, no visible cone edge
       castshadow: true                # false: no shadows from this lamp, whose shadows of the props
                                       #   stand metres wide on the floor when it hangs low
       fill: [0.3, 0.3, 0.3]           # uniform global ambient so shadowed corners aren't black

**Lighting** is one downward spotlight over the centre of the floor, flat across its cone
(``exponent = 0``) so it leaves no hotspot, plus ``fill`` as the scene's global ambient rather than a
second positional light.

Adding a texture
----------------

Use **CC0** (public-domain, no attribution) seamless textures and grab the **Color/albedo** map:

* `ambientCG <https://ambientcg.com>`_ — CC0; search "wood floor" / "tiles" / "concrete". PNG downloads.
* `Poly Haven <https://polyhaven.com/textures>`_ — CC0; tileable PBR textures.

Drop the Color PNG into its own folder ``roqsim_assets/src/roqsim_assets/assets/<Name>/`` (one PNG per
folder) and reference it as ``texture: roqsim_assets:<Name>`` — no code change needed. Optionally add a
``manifest.yaml`` in that folder for its ``reflectance`` / ``physical_size``, and keep a ``CREDITS.txt``
beside it recording the source and licence. The ``assets/*/*.png`` and ``assets/*/*.yaml`` package-data
globs in ``roqsim_assets/pyproject.toml`` ship it in the installed wheel.

Any package exposing an ``ASSETS_DIR`` can be a provider too — reference its textures as
``<that_package>:<Name>``.

Catalog
-------

.. The catalog below is generated at build time by globbing the package (see docs/_ext/asset_docs.py);
   each swatch is the texture's own colour map. This note is a source comment, not rendered.

All bundled textures are third-party CC0; see each entry's credits.

.. roqsim-textures::
