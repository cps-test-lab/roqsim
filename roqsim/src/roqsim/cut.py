"""Which geoms lie above a height cut: the one test the ``ceiling`` plugin opens a roof by.

A geom is above the cut iff all eight corners of its compiled bounding box, posed in the world, are
higher than the cut. A geom that reaches down through it -- a wall, a pillar, a lamp's rod -- stays.
:func:`geoms_above` is that test.

Removing a geom from a spec (``MjSpec.delete``) costs a pass over the whole spec, and MuJoCo has no
way to remove many at once; removing every ceiling geom from a built world one by one costs their
number times the world's size. So a plugin that places ceiling geometry -- a panel field, a duct, a
batten -- removes it from its own small child spec before attaching it, with
:func:`trim_above_cut`, and the ``ceiling`` plugin is left the few geoms nobody trimmed.

What is told is decided by the plugins, never by a name: a plugin that removes what was built before
it declares the height (:meth:`roqsim.plugin.Plugin.removes_above`), and while each plugin builds the
engine sets ``ctx.cut_above`` to the lowest such height among the plugins listed *after* it. A plugin
listed after the ceiling is told nothing and keeps its geometry.
"""

from __future__ import annotations

import itertools

import mujoco
import numpy as np

#: The eight corners of the unit cube, scaled by a geom's half-extents.
_CORNERS = np.array(list(itertools.product((-1.0, 1.0), repeat=3)))

#: How far above the cut (m) a geom must clear it to be trimmed. A child posed by its frame and the
#: compiled world differ by rounding, so a geom resting on the cut is left for the ceiling to judge.
_CLEARANCE = 1e-6


def geoms_above(model: mujoco.MjModel, data: mujoco.MjData, z: float, pose=None) -> list[int]:
    """The ids of the geoms of *model* whose posed bounding box lies wholly above *z*.

    *data* must hold ``geom_xpos``/``geom_xmat`` (``mj_forward`` has run). *pose*, a ``(pos,
    quat)`` pair, places the whole model in the world first: the pose of the frame a child spec is
    attached on.

    The box is ``geom_aabb``, in the geom's frame (MuJoCo recentres a mesh geom on its inertial
    frame and turns it), so each corner is carried to the world by the geom's pose and then by
    *pose*: ``world_z = p_z + R[2, :] . (xpos + xmat @ corner)``.
    """
    rot = None
    if pose is not None:
        pos, quat = pose
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, np.asarray(quat, dtype=float))
        offset, row = float(pos[2]), rot.reshape(3, 3)[2]
    out = []
    for g in range(model.ngeom):
        local = model.geom_aabb[g][:3] + _CORNERS * model.geom_aabb[g][3:]
        xmat = data.geom_xmat[g].reshape(3, 3)
        if rot is None:
            world_z = data.geom_xpos[g][2] + local @ xmat[2]
        else:
            world_z = offset + (data.geom_xpos[g] + local @ xmat.T) @ row
        if world_z.min() > z:
            out.append(g)
    return out


def trim_above_cut(child: mujoco.MjSpec, frame: mujoco.MjsFrame, ctx) -> int:
    """Delete from *child* every geom that will lie above ``ctx.cut_above`` once attached on *frame*.

    Call it right before ``spec.attach(child, frame=frame)``. It removes what the ``ceiling``
    plugin would remove after the attach -- the same test on the same compiled bounds, the geoms
    with a name -- and then each mesh only those geoms used. A geom within a micrometre of the cut is
    left for the ceiling, which judges it on the compiled world. Bodies, materials and textures stay,
    as the ceiling leaves them, so an entity registered by a body that is emptied still names it,
    at the pose the frame gives it. Each delete is a pass over the child, not over the world, and a
    body that would be left empty -- a panel field's -- is emptied in one: it is deleted and added
    back, empty, in its place, so a field of a thousand panels costs no thousand passes over itself.
    A body that keeps something, or is not its parent's last, is trimmed geom by geom, each a pass
    over the child. A child with elements that can refer to a body (an exclude, a sensor, a keyframe) is
    trimmed so throughout, since deleting a body deletes what refers to it.

    *frame* must be a frame on the worldbody of ``ctx.spec``, not nested in another frame and with no
    scale: its pose is then the child's pose in the world. Anything else is refused, since a body's
    pose is not known before the world compiles. Without a cut (``ctx.cut_above`` is ``None``)
    nothing is touched. Returns the number of geoms removed.
    """
    z = ctx.cut_above
    if z is None:
        return 0
    spec = ctx.spec
    if spec is None or frame.parent != spec.worldbody or frame.frame is not None:
        raise ValueError(
            "trim_above_cut needs a frame on the worldbody of the spec being built, not nested in "
            "another frame: only that frame's pose is the child's pose in the world before compile"
        )
    if not np.all(np.asarray(frame.scale) == 1.0):
        raise ValueError(
            "trim_above_cut needs a frame without a scale: it places the child, unscaled"
        )
    if frame.alt.type == mujoco.mjtOrientation.mjORIENTATION_QUAT:
        quat = np.asarray(frame.quat, dtype=float)
    else:
        quat = np.asarray(
            mujoco.MjSpec.resolve_orientation(
                degree=spec.compiler.degree, sequence=spec.compiler.eulerseq, orientation=frame.alt
            ),
            dtype=float,
        )
    quat = quat / np.linalg.norm(quat)
    model = child.copy().compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    names = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)
        for g in geoms_above(model, data, z + _CLEARANCE, pose=(frame.pos, quat))
    } - {None, ""}
    if not names:
        return 0
    orphans = {g.meshname for g in child.geoms if g.name in names and g.meshname}
    if not any(getattr(child, kind) for kind in _REFERRING):
        for body in list(child.bodies):
            if _holds_only(body, names):
                _empty(child, body)
    for geom in list(child.geoms):
        if geom.name in names:
            child.delete(geom)
    used = {geom.meshname for geom in child.geoms if geom.meshname}
    for mesh in list(child.meshes):
        if mesh.name in orphans and mesh.name not in used:
            child.delete(mesh)
    return len(names)


#: The kinds of element that can name a body or go with one: deleting the body would delete them.
_REFERRING = (
    "excludes", "sensors", "equalities", "tuples", "actuators", "tendons", "flexes", "skins",
    "pairs", "keys", "plugins",
)  # fmt: skip

#: What an empty body is, besides its name: the attributes it is added back with.
_BODY_ATTRS = (
    "pos", "quat", "mocap", "gravcomp", "explicitinertial", "mass", "ipos", "iquat", "inertia",
    "fullinertia", "userdata", "sleep", "childclass", "simple", "fuse", "info",
)  # fmt: skip
_ORIENTATION_ATTRS = ("type", "axisangle", "euler", "xyaxes", "zaxis")


def _holds_only(body, names: set[str]) -> bool:
    """Whether *body* holds nothing but geoms in *names*, so that removing them empties it, and is
    the last body of its parent, so that adding it back keeps every body where it was."""
    if body.parent is None or body.frame is not None or body.plugin.active:
        return False
    if body.bodies or body.frames or body.sites or body.joints or body.cameras or body.lights:
        return False
    if not body.geoms or any(g.name not in names for g in body.geoms):
        return False
    siblings = body.parent.bodies
    return siblings[-1] == body


def _empty(spec: mujoco.MjSpec, body) -> None:
    """Replace *body* by an empty body of the same name and attributes, at the same place."""
    parent = body.parent
    kept = {attr: _plain(getattr(body, attr)) for attr in _BODY_ATTRS}
    alts = {
        which: {a: _plain(getattr(getattr(body, which), a)) for a in _ORIENTATION_ATTRS}
        for which in ("alt", "ialt")
    }
    name = body.name
    spec.delete(body)
    new = parent.add_body(name=name)
    for attr, value in kept.items():
        setattr(new, attr, value)
    for which, values in alts.items():
        for attr, value in values.items():
            setattr(getattr(new, which), attr, value)


def _plain(value):
    return list(value) if hasattr(value, "__len__") and not isinstance(value, str) else value
