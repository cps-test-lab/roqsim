# SPDX-License-Identifier: Apache-2.0
"""Convert a building given as meshes -- a baked scene -- into a floorplan JSON.

``floorplan-to-world`` builds a world with doors that open, windows, columns, a ceiling and walls of
their own thickness from a floorplan. A building imported from a 3D source arrives as a scene instead:
``scene.json`` and its world-space meshes, walls with holes cut in them, door leaves, glass, frames.
This reads the floorplan back out of those meshes (:mod:`roqsim_scenes.meshes_to_floorplan`) and
writes, into ``--out-dir``:

* ``floorplan.json`` -- lines with their ``thickness_m``, doors and windows on them, columns; the
  input of ``floorplan-to-world`` and of the sketch window, where a person reviews it;
* ``doors_map.json`` -- what the meshes say fills the openings, as ``--doors-map`` takes it (a glass
  leaf as ``door_glass``, a hole nothing fills as a cased opening). Hinge side and swing are not in
  the meshes and are not guessed;
* ``report.json`` -- every object with the role it was given and why, every line, opening and column
  with the objects it came from, what is rebuilt by the plugins (frames, the floor), what is
  ambiguous, what of a hole the wall closes again, and what could not be mapped, with why.

Which mesh is which comes from ``--roles`` (a JSON object of name glob -> role, the caller's say,
which wins), then a ``role`` an object states in ``scene.json``, then its shape; never from a name.
Roles: wall, column, door, window, frame, floor, ignore.

It is its own command, not a mode of ``scene-to-floorplan``: that one follows the floorplan a scene
was built from, exactly, and refuses a scene built otherwise; this one reconstructs.

Usage::

    roqsim scenes meshes-to-floorplan --scene path/to/scene --out-dir converted/
    roqsim scenes meshes-to-floorplan --scene path/to/scene --out-dir converted/ \\
        --roles '{"Pane_Entrance": "door"}'
    roqsim-floorplan-to-png converted/floorplan.json --underlay path/to/scene --ids

Exit status (``roqsim.exit_status``): ``0`` when every object is accounted for; ``5`` when one is not
mapped (the files are still written, the summary names each); ``2`` and one line on stderr when an
input is wrong: no scene, no wall in it, a role nothing knows, a ``--roles`` glob that matches no
object.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from roqsim import exit_status
from roqsim_scenes.mesh_section import read_scene
from roqsim_scenes.meshes_to_floorplan import ROLES, Tolerances, convert


def _roles(text: str | None) -> dict:
    """``--roles``: inline JSON, or the path of a JSON file."""
    if not text:
        return {}
    # JSON first: an inline object longer than a file name can be makes a path check raise
    try:
        roles = json.loads(text)
    except json.JSONDecodeError:
        try:
            raw = Path(text).read_text(encoding="utf-8")
        except OSError:
            raise ValueError(f"--roles {text!r} is neither JSON nor a readable file") from None
        try:
            roles = json.loads(raw)
        except json.JSONDecodeError as err:
            raise ValueError(f"--roles file {text} is not JSON: {err}") from None
    if not isinstance(roles, dict):
        raise ValueError("--roles is a JSON object of name glob -> role")
    return {str(k): v for k, v in roles.items()}


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Convert a building's meshes (a scene.json and its OBJs) into a floorplan JSON.",
        epilog=exit_status.epilog(exit_status.BAD_INPUT, exit_status.FINDING),
    )
    ap.add_argument("--scene", required=True, type=Path, help="scene dir holding scene.json")
    ap.add_argument(
        "--out-dir",
        required=True,
        type=Path,
        help="where floorplan.json, doors_map.json and report.json are written",
    )
    ap.add_argument(
        "--roles",
        help="JSON object (inline or a file) of object-name glob -> role, for what the shapes "
        f"cannot tell; roles: {', '.join(ROLES)}",
    )
    defaults = Tolerances()
    ap.add_argument(
        "--max-wall-thickness",
        type=float,
        default=defaults.max_wall_thickness,
        help=f"a strip thicker than this is no wall, m (default {defaults.max_wall_thickness:g})",
    )
    ap.add_argument(
        "--max-column-side",
        type=float,
        default=defaults.max_column_side,
        help=f"a prism wider than this is no column, m (default {defaults.max_column_side:g})",
    )
    args = ap.parse_args(argv)

    try:
        roles = _roles(args.roles)
        manifest, objects = read_scene(args.scene)
        tol = Tolerances(
            max_wall_thickness=args.max_wall_thickness, max_column_side=args.max_column_side
        )
        result = convert(manifest, objects, roles, tol)
    except (ValueError, OSError) as err:
        return exit_status.fail("roqsim scenes meshes-to-floorplan", err)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, doc in (
        ("floorplan.json", result.floorplan),
        ("doors_map.json", result.doors_map),
        ("report.json", result.report),
    ):
        (args.out_dir / name).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    fp, rep = result.floorplan, result.report
    kinds = [d.get("kind", "door") for d in fp["doors"]]
    print(
        f"wrote {args.out_dir / 'floorplan.json'}: {len(fp['lines'])} wall lines, "
        f"{kinds.count('door')} doors, {kinds.count('window')} windows, "
        f"{len(fp.get('columns', []))} columns; storey {rep['storey_m']:g} m"
    )
    print(
        f"  {len(rep['rebuilt'])} objects rebuilt by the plugins, {len(rep['residuals'])} "
        f"residuals, {len(rep['ambiguous'])} ambiguous -- {args.out_dir / 'report.json'}"
    )
    for item in rep["ambiguous"]:
        print(f"  ambiguous: {', '.join(item['opening'])}: {item['what']}")
    for item in rep["not_mapped"]:
        print(f"  NOT MAPPED: {item['object']}: {item['why']}", file=sys.stderr)
    if rep["not_mapped"]:
        return exit_status.FINDING
    return exit_status.OK


if __name__ == "__main__":
    raise SystemExit(main())
