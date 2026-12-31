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
listed after the ceiling is told nothing and keeps its geometry, as it would have.
"""

from __future__ import annotations

import itertools

import mujoco
import numpy as np

#: The eight corners of the unit cube, scaled by a geom's half-extents.
_CORNERS = np.array(list(itertools.product((-1.0, 1.0), repeat=3)))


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
    with a name -- and then each mesh only those geoms used. Bodies, materials and textures stay,
    as the ceiling leaves them, so an entity registered by a body that is emptied still names it,
    at the pose the frame gives it. Each delete is a pass over the child, not over the world.

    *frame* must be a frame on the worldbody of ``ctx.spec``, not nested in another frame: its pose
    is then the child's pose in the world. Anything else is refused, since a body's pose is not
    known before the world compiles. Without a cut (``ctx.cut_above`` is ``None``) nothing is
    touched. Returns the number of geoms removed.
    """
    z = getattr(ctx, "cut_above", None)
    if z is None:
        return 0
    spec = ctx.spec
    if spec is None or frame.parent != spec.worldbody or frame.frame is not None:
        raise ValueError(
            "trim_above_cut needs a frame on the worldbody of the spec being built, not nested in "
            "another frame: only that frame's pose is the child's pose in the world before compile"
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
        for g in geoms_above(model, data, z, pose=(frame.pos, quat))
    } - {None, ""}
    if not names:
        return 0
    orphans: set[str] = set()
    for geom in list(child.geoms):
        if geom.name in names:
            if geom.meshname:
                orphans.add(geom.meshname)
            child.delete(geom)
    used = {geom.meshname for geom in child.geoms if geom.meshname}
    for mesh in list(child.meshes):
        if mesh.name in orphans and mesh.name not in used:
            child.delete(mesh)
    return len(names)
