"""Export one robot's kinematic tree from a compiled roqsim world to URDF, for MoveIt 2.

Why generate rather than ship a vendor URDF
===========================================
MoveIt plans against a URDF; MuJoCo simulates an MJCF. When those two describe the *same* robot from
different sources they agree only approximately -- MuJoCo Menagerie's UR10e, for instance, carries
wrist offsets ~2 mm from `ur_description`'s (0.176 vs 0.17415 m). Two millimetres is roughly the
margin a parallel-jaw grasp has, so the divergence shows up as a grasp that misses for no visible
reason, on a stack where both halves look correct in isolation. Deriving the URDF from the MJCF the
simulator actually loaded makes plan-space and sim-space the same space by construction, and makes the
agreement *testable* (see ``round_trip_error``).

It also removes a dependency: a campaign image needs no vendor description packages to plan.

What it does and does not cover
==============================
This exports a **tree**, because URDF is a tree. That is the one real limitation and it is not
cosmetic:

* One joint per body. MuJoCo allows several; URDF's joint *is* the parent link, so a multi-joint body
  has no URDF spelling. Raises rather than silently dropping a DOF.
* No closed loops. A Robotiq 2F-85's four-bar linkage is closed by ``equality/connect`` and simply
  cannot be written in URDF -- the official `robotiq_description` approximates it with ``mimic``
  joints for the same reason. Use ``collapse`` to lump such a subtree into one fixed link: its
  geometry is preserved (so MoveIt still plans around the real gripper volume) while its internal
  DOFs are dropped. What is lost is the *fingers'* articulation in the planning model, which MoveIt
  does not plan through anyway -- a gripper is driven by a GripperCommand controller, not by IK.
* A joint coupling is not a loop. An ``equality/joint`` between two exported joints -- an X-Series
  or Panda gripper's second finger mirroring the first -- is written as a URDF ``<mimic>`` on the
  joint that is not commanded, following the one that is. URDF's mimic is linear, so a coupling with
  a non-zero quadratic or higher ``polycoef`` term raises, as does one coupling a kept joint to a
  dropped one.
* Free joints become a fixed root. A mobile base's pose belongs to TF (``odom -> base_link``), not to
  the robot description, and MoveIt expects a fixed-root URDF.
* A **hinge or slide** root joint is kept, not dropped: the robot gets a synthetic fixed ``world`` link
  (``--world-link``) above it. That is the standard URDF spelling for a rail-mounted or gantry arm, and
  it still gives MoveIt the fixed root it needs -- only the axis moves below it. Without this the DOF
  would exist in the simulation and in ``/joint_states`` but not in the description, and MoveIt would
  reject the trajectory the controller reports.

Joint anchors are handled properly: a MuJoCo joint may sit at an offset inside its body
(``<joint pos="...">``, as the 2F-85's ``follower`` class does), whereas a URDF joint frame *is* the
child link frame. Where the anchor is non-zero the child frame is shifted onto it and everything
expressed in that frame -- inertial, geoms, child joints -- is shifted back by the same amount, so the
result is geometrically identical rather than merely close.

Usage::

    roqsim export urdf --world w.yaml --prefix ur10e_ --name husky_ur10e --out urdf/robot.urdf \\
        --root-link base_link --collapse base_mount --manifest urdf/.generated.json

``--prefix`` selects the robot: every body whose MJCF name starts with it. The prefix is stripped from
the emitted names, so the URDF carries the model's own names (``shoulder_pan_joint``) and matches the
joint names ``arm_controller`` publishes in ``/joint_states``.

Several robots in one description
=================================
``--prefix a_,b_`` exports several robots into ONE URDF, each hanging off a common ``--root-link`` by
a fixed joint at the pose the compiled model puts it at (``combine_urdfs``). That is what a planner
needs to plan two arms *together* rather than one after the other: MoveIt reasons over a single robot
description, so two chains it must check against each other have to be in the same one. Names are
then KEPT rather than stripped -- one URDF is one flat namespace, and two arms of the same model
would otherwise both claim ``base``, ``shoulder_link``, ``shoulder_pan_joint``. A name two parts both
claim is refused rather than resolved.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from . import double_sided, exit_status, logging_setup
from .actuators import joint_force_range
from .export_mesh import _quat_to_mat
from .override_options import (
    add_override_options,
    overrides_from_options,
    refuse_world_options,
)

logger = logging.getLogger(__name__)

# MuJoCo geom type -> how URDF spells it. Capsules have no URDF equivalent; see _write_geoms.
_PRIMITIVES = {
    mujoco.mjtGeom.mjGEOM_BOX,
    mujoco.mjtGeom.mjGEOM_SPHERE,
    mujoco.mjtGeom.mjGEOM_CYLINDER,
    mujoco.mjtGeom.mjGEOM_CAPSULE,
    mujoco.mjtGeom.mjGEOM_MESH,
}


def _name(model, objtype, idx: int) -> str:
    return mujoco.mj_id2name(model, objtype, idx) or ""


def _quat_to_rpy(quat) -> tuple[float, float, float]:
    """(w,x,y,z) -> fixed-axis XYZ roll/pitch/yaw, the convention URDF's ``rpy`` uses.

    Derived from the rotation MATRIX rather than from the quaternion components directly. That is not
    a style choice: the direct form needs a ``1 - 2(y^2 + z^2)`` term which, for exactly the quaternions
    this substrate's arms are full of (``quat="1 0 1 0"``, a 90 deg turn about y, on four of the UR10e's
    six links), evaluates to -1e-17 instead of 0. ``atan2(0, -1e-17)`` is -pi, not 0, so the link came
    out rotated by 180 deg -- and because it happened at the shoulder it moved the whole arm by metres.
    Going through the matrix keeps the degenerate case in one explicit branch.

    URDF's rpy is R = Rz(yaw) @ Ry(pitch) @ Rx(roll), so pitch = asin(-R[2,0]). At pitch = +-90 deg
    roll and yaw are the same rotation; the convention here puts all of it in roll and leaves yaw at 0.
    """
    r = _quat_to_mat(quat)
    sp = float(np.clip(-r[2, 0], -1.0, 1.0))
    pitch = float(np.arcsin(sp))
    if abs(sp) > 1.0 - 1e-9:
        sign = 1.0 if sp > 0 else -1.0
        roll = float(np.arctan2(sign * r[0, 1], sign * r[0, 2]))
        return (roll, pitch, 0.0)
    roll = float(np.arctan2(r[2, 1], r[2, 2]))
    yaw = float(np.arctan2(r[1, 0], r[0, 0]))
    return (roll, pitch, yaw)


def _origin(parent: ET.Element, pos, quat=None) -> None:
    rpy = _quat_to_rpy(quat) if quat is not None else (0.0, 0.0, 0.0)
    ET.SubElement(
        parent,
        "origin",
        xyz=" ".join(f"{float(v):.9g}" for v in pos),
        rpy=" ".join(f"{v:.9g}" for v in rpy),
    )


class UrdfExporter:
    """Builds the URDF for the bodies of one robot in a compiled model."""

    def __init__(
        self,
        model: mujoco.MjModel,
        prefix: str,
        name: str,
        root_link: str = "base_link",
        collapse: tuple[str, ...] = (),
        mesh_dir: Path | None = None,
        world_link: str = "world",
        gripper_joint: str = "",
        strip: str | None = None,
        mesh_package: str = "",
        mesh_prefix: str = "",
        tip_site: str = "",
        tip_link: str = "tcp",
        link_strip: str | None = None,
        joint_prefix: str = "",
    ):
        self.m = model
        self.prefix = prefix
        # What is removed from emitted names, which is NOT always what selects the bodies. A mobile
        # manipulator is exported whole (prefix "") so its root link is the mobile base -- the frame
        # `odom -> base_link` and nav2's costmaps refer to -- but its ARM bodies carry the arm's MJCF
        # prefix, while `arm_controller` publishes those joints to /joint_states with that prefix
        # already stripped. robot_state_publisher matches joint states to URDF joints BY NAME, so an
        # unstripped URDF leaves every arm link frozen at zero and MoveIt plans from a pose the arm is
        # not in. Defaults to `prefix`, which is the single-robot case.
        self.strip_prefix = prefix if strip is None else strip
        # What is removed from emitted LINK names. Defaults to the selection prefix, so one robot's
        # URDF carries the model's own link names. Set to "" when several robots go into ONE
        # description: a URDF is a flat namespace, and two arms of the same model would otherwise
        # both claim `base`, `shoulder_link`, ... Keeping each arm's MJCF prefix is what makes those
        # names unique, and `collapse` is then read in that same (unstripped) spelling.
        self.link_strip = self.prefix if link_strip is None else link_strip
        # Prepended to every emitted JOINT name once `strip_prefix` is removed: `arm_controller`'s
        # `joint_prefix`, which it puts on every name it reports in /joint_states.
        self.joint_prefix = joint_prefix
        self.name = name
        self.root_link = root_link
        # Parent for a root body that is itself jointed (a rail carriage, a gantry). Only emitted
        # when there is such a joint; a welded-down robot keeps root_link as the URDF root.
        self.world_link = world_link
        # Collapse targets are given in stripped (model-local) names, as a user reads them.
        self.collapse = set(collapse)
        self.mesh_dir = mesh_dir
        # Non-empty -> meshes are referenced as package://<pkg>/... instead of file://<abs path>.
        self.mesh_package = mesh_package
        # Non-empty -> meshes are referenced as <prefix>/<file>: where they will be READ.
        self.mesh_prefix = mesh_prefix
        self.dropped_dofs: list[str] = []
        self.mesh_files: dict[int, Path] = {}
        # body id -> the frame shift its URDF link absorbed (non-zero only for a joint anchor).
        self._shift_of: dict[int, np.ndarray] = {}
        self.gripper_joint = gripper_joint
        # (parent link, joint id, rotation, translation) for a gripper DOF rescued from a collapse.
        self._kept_gripper: tuple | None = None
        # A MuJoCo SITE the arm chain should end at, and the name of the link emitted for it. Empty
        # site -> no such link, and the chain ends at whatever body is last.
        self.tip_site = tip_site
        self.tip_link = tip_link

    # -- naming -------------------------------------------------------------------------------
    def _mesh_uri(self, path: Path) -> str:
        """How a mesh is referenced from the URDF.

        ``file://<abs path>`` by default, which is right for a URDF generated and consumed in the same
        tree. It is wrong for one that SHIPS: an ament package installs to a different prefix, and a
        container to a different path again, so a baked absolute path resolves to nothing there.

        Two ways to say where the meshes will actually be read:

        * ``--mesh-package`` emits ``package://<pkg>/<mesh-dir name>/<file>``, which resolves
          wherever the package is installed.
        * ``--mesh-prefix`` emits ``<prefix>/<file>``, for a consumer that is neither this tree nor
          an ament package -- a campaign stages the meshes into the container that plans, at a path
          that exists only there, and nothing about where they were WRITTEN can name it.

        Neither is cosmetic: a reference that does not resolve gives ``move_group`` a robot whose
        links have no geometry, and it plans through the table and reports success.
        """
        if self.mesh_package:
            return f"package://{self.mesh_package}/{Path(path).parent.name}/{Path(path).name}"
        if self.mesh_prefix:
            return f"{self.mesh_prefix.rstrip('/')}/{Path(path).name}"
        return f"file://{path}"

    def _strip(self, s: str) -> str:
        """Strip the LINK naming prefix. Used for link names, which only have to be unique."""
        sp = self.link_strip
        return s[len(sp) :] if sp and s.startswith(sp) else s

    def _joint_name(self, s: str) -> str:
        """A JOINT's emitted name, which has to match /joint_states: ``strip_prefix`` removed, then
        ``joint_prefix`` prepended.

        Deliberately different from :meth:`_strip`. Only joint names are name-matched against
        ``/joint_states`` by robot_state_publisher, so only they need the arm's prefix removed; link
        names merely need to be unique, and stripping THEM breaks a real robot -- the Kinova Gen3's
        root body is called ``base_link``, exactly like the Husky's, so a stripped ``gen3_base_link``
        collides with the mobile base's link and the URDF will not parse at all.
        """
        sp = self.strip_prefix
        return self.joint_prefix + (s[len(sp) :] if sp and s.startswith(sp) else s)

    def _bodies(self) -> list[int]:
        """The robot's bodies, in model order (parents before children)."""
        return [
            b
            for b in range(1, self.m.nbody)
            if _name(self.m, mujoco.mjtObj.mjOBJ_BODY, b).startswith(self.prefix)
        ]

    def _collapsed_into(self, body: int) -> int | None:
        """The nearest ancestor of ``body`` that is a collapse root, if any."""
        cur = body
        while cur > 0:
            if self._strip(_name(self.m, mujoco.mjtObj.mjOBJ_BODY, cur)) in self.collapse:
                return cur
            cur = int(self.m.body_parentid[cur])
        return None

    # -- geometry -----------------------------------------------------------------------------
    def _geom_geometry(self, parent: ET.Element, g: int) -> bool:
        """Write the <geometry> for geom ``g``. False if it has no URDF spelling."""
        gtype = self.m.geom_type[g]
        size = self.m.geom_size[g]
        geo = ET.SubElement(parent, "geometry")
        if gtype == mujoco.mjtGeom.mjGEOM_BOX:
            ET.SubElement(geo, "box", size=" ".join(f"{2 * float(s):.9g}" for s in size[:3]))
        elif gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
            ET.SubElement(geo, "sphere", radius=f"{float(size[0]):.9g}")
        elif gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
            ET.SubElement(
                geo, "cylinder", radius=f"{float(size[0]):.9g}", length=f"{2 * float(size[1]):.9g}"
            )
        elif gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
            # The capsule's cylinder; _write_geoms adds the caps as spheres.
            ET.SubElement(
                geo, "cylinder", radius=f"{float(size[0]):.9g}", length=f"{2 * float(size[1]):.9g}"
            )
        elif gtype == mujoco.mjtGeom.mjGEOM_MESH:
            mesh_id = int(self.m.geom_dataid[g])
            path = self.mesh_files.get(mesh_id)
            if path is None:
                parent.remove(geo)
                return False
            ET.SubElement(geo, "mesh", filename=self._mesh_uri(path))
        else:
            parent.remove(geo)
            return False
        return True

    def _write_geoms(self, link: ET.Element, body: int, shift: np.ndarray, xform=None) -> None:
        """Emit visual+collision for every geom of ``body``, in the link frame.

        ``shift`` moves geoms out of the MuJoCo body frame into the URDF link frame (non-zero only
        when the body's joint had an anchor). ``xform`` is set for a collapsed descendant: the rigid
        transform from that body's frame into the collapse root's link frame.
        """
        for g in range(self.m.ngeom):
            # int(): mjt* enums compare False against a numpy scalar (set/tuple membership puts the
            # enum on the left of `==`), which would drop every geom and export empty links.
            if self.m.geom_bodyid[g] != body or int(self.m.geom_type[g]) not in _PRIMITIVES:
                continue
            pos = np.asarray(self.m.geom_pos[g], dtype=float) - shift
            quat = np.asarray(self.m.geom_quat[g], dtype=float)
            if xform is not None:
                rot, trans = xform
                pos = rot @ pos + trans
                q = np.zeros(4)
                mujoco.mju_mulQuat(q, self._mat_quat(rot), quat)
                quat = q
            # A MuJoCo geom is collidable unless contype and conaffinity are both zero; that is the
            # substrate's convention for visual-only decoration, and MoveIt must not plan around it.
            collidable = bool(self.m.geom_contype[g] or self.m.geom_conaffinity[g])
            # URDF has no capsule: it is written exactly, as its cylinder and a sphere on each end.
            # The cylinder alone would leave out both caps, and a planner would pass where the
            # simulated segment collides.
            caps = []
            if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                radius, half = float(self.m.geom_size[g][0]), float(self.m.geom_size[g][1])
                axis = _quat_to_mat(quat)[:, 2] * half
                caps = [pos + axis, pos - axis]
            for tag in ("visual",) + (("collision",) if collidable else ()):
                el = ET.SubElement(link, tag)
                _origin(el, pos, quat)
                if not self._geom_geometry(el, g):
                    link.remove(el)
                for centre in caps:
                    cap = ET.SubElement(link, tag)
                    _origin(cap, centre, quat)
                    ET.SubElement(ET.SubElement(cap, "geometry"), "sphere", radius=f"{radius:.9g}")

    @staticmethod
    def _mat_quat(rot: np.ndarray) -> np.ndarray:
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.asarray(rot, dtype=float).reshape(9))
        return q

    def _write_inertial(
        self, link: ET.Element, bodies: list[tuple[int, np.ndarray, object]]
    ) -> None:
        """Lumped inertial for one URDF link, over the MuJoCo bodies it represents.

        A collapsed subtree becomes one rigid link, so its bodies' masses and inertias are summed
        about the combined centre of mass (parallel axis). Doing this instead of keeping only the root
        body's mass matters: the 2F-85's fingers are two thirds of its mass, and an arm planning with a
        third of its real wrist load has the wrong dynamic limits.
        """
        total = sum(float(self.m.body_mass[b]) for b, _, _ in bodies)
        inertial = ET.SubElement(link, "inertial")
        if total <= 0.0:
            _origin(inertial, (0.0, 0.0, 0.0))
            ET.SubElement(inertial, "mass", value="0")
            ET.SubElement(inertial, "inertia", ixx="0", ixy="0", ixz="0", iyy="0", iyz="0", izz="0")
            return

        coms, mats, masses = [], [], []
        for b, shift, xform in bodies:
            mass = float(self.m.body_mass[b])
            com = np.asarray(self.m.body_ipos[b], dtype=float) - shift
            rot = _quat_to_mat(self.m.body_iquat[b])
            if xform is not None:
                xrot, xtrans = xform
                com = xrot @ com + xtrans
                rot = xrot @ rot
            # Diagonal inertia in the body's principal frame -> full tensor in the link frame.
            diag = np.diag(np.asarray(self.m.body_inertia[b], dtype=float))
            coms.append(com)
            mats.append(rot @ diag @ rot.T)
            masses.append(mass)

        com = sum(mss * c for mss, c in zip(masses, coms, strict=True)) / total
        tensor = np.zeros((3, 3))
        for mss, c, tsr in zip(masses, coms, mats, strict=True):
            d = c - com
            tensor += tsr + mss * (float(d @ d) * np.eye(3) - np.outer(d, d))

        _origin(inertial, com)
        ET.SubElement(inertial, "mass", value=f"{total:.9g}")
        ET.SubElement(
            inertial,
            "inertia",
            ixx=f"{tensor[0, 0]:.9g}",
            ixy=f"{tensor[0, 1]:.9g}",
            ixz=f"{tensor[0, 2]:.9g}",
            iyy=f"{tensor[1, 1]:.9g}",
            iyz=f"{tensor[1, 2]:.9g}",
            izz=f"{tensor[2, 2]:.9g}",
        )

    # -- joints -------------------------------------------------------------------------------
    def _body_joint(self, body: int) -> int | None:
        n = int(self.m.body_jntnum[body])
        if n == 0:
            return None
        if n > 1:
            raise ValueError(
                f"body {_name(self.m, mujoco.mjtObj.mjOBJ_BODY, body)!r} has {n} joints; URDF allows "
                f"one joint per link, so there is no faithful spelling. Collapse this subtree "
                f"(--collapse) or split the body in the MJCF."
            )
        return int(self.m.body_jntadr[body])

    def export(self) -> ET.ElementTree:
        robot = ET.Element("robot", name=self.name)
        # MuJoCo's own URDF loader needs this to find relative mesh paths; harmless to ROS. We emit
        # absolute file:// mesh URIs anyway, but keeping it makes the round-trip check work unchanged.
        ET.SubElement(ET.SubElement(robot, "mujoco"), "compiler", discardvisual="false")

        bodies = self._bodies()
        if not bodies:
            raise ValueError(f"no bodies match prefix {self.prefix!r}")

        # `--root-link` RENAMES the root body, so it must not be a name another exported body already
        # holds. Unchecked, both bodies claim one link: `members` keeps only the last, and the child's
        # joint is emitted with itself as its own parent. The URDF then has one link too few, a
        # self-referential joint, and no root -- and none of that raises here. It surfaces only if
        # --check happens to be on, as `MjSpec: URDF body not found`, which reads like a mesh problem.
        # A TIAGo Pro hits it exactly: its root body is `base_footprint` and `base_link` is its child,
        # so `--root-link base_link` looks like the obvious thing to ask for.
        root = bodies[0]
        clash = next(
            (
                b
                for b in bodies[1:]
                if self._strip(_name(self.m, mujoco.mjtObj.mjOBJ_BODY, b)) == self.root_link
            ),
            None,
        )
        if clash is not None:
            raise ValueError(
                f"--root-link {self.root_link!r} is already the name of body "
                f"{_name(self.m, mujoco.mjtObj.mjOBJ_BODY, clash)!r}, which is not the root "
                f"({_name(self.m, mujoco.mjtObj.mjOBJ_BODY, root)!r}). Renaming the root onto it would "
                f"merge two links into one. Pass --root-link "
                f"{self._strip(_name(self.m, mujoco.mjtObj.mjOBJ_BODY, root))!r} to keep the tree as the "
                f"MJCF has it."
            )

        # URDF link name -> the MuJoCo bodies it lumps, each with its frame shift/transform.
        members: dict[str, list[tuple[int, np.ndarray, object]]] = {}
        link_of: dict[int, str] = {}
        shift_of = self._shift_of
        joints: list[tuple[str, int, int, np.ndarray]] = []  # (child link, body, joint, shift)

        for body in bodies:
            bname = self._strip(_name(self.m, mujoco.mjtObj.mjOBJ_BODY, body))
            collapse_root = self._collapsed_into(body)
            if collapse_root is not None and collapse_root != body:
                # A descendant of a collapse root: fold its geometry into that link.
                target = link_of[collapse_root]
                rot, trans = self._rigid_to(body, collapse_root, shift_of[collapse_root])
                members[target].append((body, np.zeros(3), (rot, trans)))
                jid = self._body_joint(body)
                if jid is not None:
                    jname = self._joint_name(_name(self.m, mujoco.mjtObj.mjOBJ_JOINT, jid))
                    if jname == self.gripper_joint:
                        # Keep the ONE joint the gripper is commanded through. Everything else in the
                        # loop is genuinely unrepresentable, but this joint is the name MoveIt's
                        # GripperCommand controller and the SRDF's gripper group refer to -- collapse
                        # it away and MoveIt has a gripper it cannot open.
                        self._kept_gripper = (target, jid, rot, trans)
                    else:
                        self.dropped_dofs.append(jname)
                link_of[body] = target
                shift_of[body] = np.zeros(3)
                continue

            link_name = self.root_link if body == root else bname
            jid = self._body_joint(body)
            if collapse_root == body and jid is not None:
                # The collapse ROOT's own joint goes too: `--collapse` lumps a subtree into one FIXED
                # link, and a root that kept its joint would leave the lump swinging on a DOF nothing
                # drives. That matters exactly where collapse is used -- a closed linkage. Each PAL PRO
                # jaw is a four-bar whose two branches are siblings, so the loop is only removed by
                # collapsing BOTH; keeping the second branch's root joint left four revolute DOFs in the
                # URDF that no controller publishes, and MoveIt then never has a complete robot state:
                # "The complete state of the robot is not yet known. Missing
                # gripper_*_outer_finger_*_joint", followed by "Found empty JointState message" and a
                # planner that cannot sample a single valid state.
                self.dropped_dofs.append(
                    self._joint_name(_name(self.m, mujoco.mjtObj.mjOBJ_JOINT, jid))
                )
                jid = None
            # A URDF joint frame IS the child link frame, so a non-zero MuJoCo anchor shifts it.
            shift = (
                np.asarray(self.m.jnt_pos[jid], dtype=float)
                if jid is not None and self.m.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE
                else np.zeros(3)
            )
            link_of[body] = link_name
            shift_of[body] = shift
            members[link_name] = [(body, shift, None)]
            if body != root:
                joints.append((link_name, body, jid if jid is not None else -1, shift))

        # A jointed root -- a rail carriage, a gantry bridge -- carries a real DOF, and the loop above
        # emits a joint only for non-root bodies, so without this the DOF would vanish from the URDF
        # while still existing in the simulation and in /joint_states. That is the silent DOF drop the
        # module docstring promises not to do, and it fails late and confusingly: MoveIt plans for a
        # 6-DOF arm, then rejects the 7-name trajectory the controller reports.
        #
        # The fix is the standard URDF spelling for a rail: a fixed `world` link parenting the moving
        # root. MoveIt still gets the fixed root it requires; the axis just moves below it. A FREE root
        # is deliberately not handled this way -- a floating base belongs in TF (odom -> base_link),
        # which is why it stays a fixed root.
        root_jid = self._body_joint(root)
        # int(): see the geom_type note above -- the raw numpy value never matches an mjt* enum here.
        if root_jid is not None and int(self.m.jnt_type[root_jid]) in (
            mujoco.mjtJoint.mjJNT_HINGE,
            mujoco.mjtJoint.mjJNT_SLIDE,
        ):
            ET.SubElement(robot, "link", name=self.world_link)
            # body_parentid[root] is worldbody; mapping it to the synthetic link is what makes
            # _write_joint resolve the parent to `world` instead of falling back to root_link (which
            # would make the root its own parent).
            link_of[int(self.m.body_parentid[root])] = self.world_link
            joints.append((self.root_link, root, root_jid, shift_of[root]))

        self._collect_meshes(members)

        for link_name, mem in members.items():
            link = ET.SubElement(robot, "link", name=link_name)
            self._write_inertial(link, mem)
            for body, shift, xform in mem:
                self._write_geoms(link, body, shift, xform)

        written: dict[int, ET.Element] = {}
        for link_name, body, jid, shift in joints:
            element = self._write_joint(robot, link_name, body, jid, shift, link_of)
            if element.get("type") != "fixed":
                written[jid] = element

        self._write_mimics(set(bodies), written)
        self._write_gripper_drive(robot)
        self._write_tip_site(robot, link_of, shift_of)

        return ET.ElementTree(robot)

    def _write_tip_site(self, robot: ET.Element, link_of: dict, shift_of: dict) -> None:
        """Emit a frame link at ``--tip-site``, so the arm chain can end where the tool acts.

        A gripper's grasp point is a SITE in the MJCF (the 2F-85's ``pinch``, 0.145 m out along the
        approach axis), and a site is not a body -- so ``export()`` above, which walks bodies, has no
        way to emit it and MoveIt cannot plan for it. Without this the chain ends at the tool flange
        and a goal for the fingertips has to be written as "the flange, plus N mm down the tool axis".

        That indirection is not merely inconvenient, it is wrong in a way that looks right: every
        orientation tolerance is multiplied by the lever arm, so 0.15 rad of permitted tilt becomes
        +-33 mm at the fingers. A cell measured 61 mm of lateral error against 12.2 mm of jaw
        clearance -- MoveIt had satisfied the goal exactly, and the goal was about the wrong point.
        With the chain ending here, a 3 mm position tolerance means 3 mm at the pads.

        Emitted as a pure FRAME: no <visual>, no <collision>, no <inertial>. An inertial-less link is
        legal in URDF and MoveIt treats it as a frame; giving it mass would change the dynamics of a
        robot this file only describes. MuJoCo's own URDF parser accepts it because the joint is
        FIXED -- its mjMINVAL floor applies to bodies that move.

        The site's full pose is carried, orientation included, because that is what the model says:
        the site's frame IS the tool's axis convention, and dropping it would silently redefine what
        an orientation goal means.
        """
        if not self.tip_site:
            return
        sid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, self.prefix + self.tip_site)
        if sid < 0:  # unprefixed, for a model exported whole (see strip_prefix)
            sid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, self.tip_site)
        if sid < 0:
            sites = sorted(
                filter(
                    None, (_name(self.m, mujoco.mjtObj.mjOBJ_SITE, i) for i in range(self.m.nsite))
                )
            )
            raise ValueError(
                f"--tip-site {self.tip_site!r} names no site in this model. Sites present: "
                f"{', '.join(sites) or '(none)'}"
            )

        body = int(self.m.site_bodyid[sid])
        parent = link_of.get(body)
        if parent is None:
            raise ValueError(
                f"--tip-site {self.tip_site!r} sits on a body outside the exported robot "
                f"(--prefix {self.prefix!r} selects the robot)."
            )

        # Where the site's frame is, expressed in its LINK's frame. Two cases, one formula: a body
        # that owns its link contributes only that link's own anchor shift, while a body `--collapse`
        # folded away contributes the rigid transform up to the surviving link -- which is the case
        # that matters here, since a 2F-85's `pinch` hangs off `robotiq_85_base_link`, a descendant of
        # the `base_mount` a caller collapses.
        owner = self._collapsed_into(body)
        pos = np.asarray(self.m.site_pos[sid], dtype=float)
        quat = np.asarray(self.m.site_quat[sid], dtype=float)
        if owner is not None and owner != body:
            rot, trans = self._rigid_to(body, owner, shift_of[owner])
            pos = rot @ pos + trans
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, self._mat_quat(rot), quat)
            quat = q
        else:
            pos = pos - shift_of[body]

        # The REFERENCE configuration (body_pos/body_quat, via _rigid_to), not FK: a URDF joint origin
        # is the pose at zero, so this needs no MjData and cannot drift with the simulator's state.
        ET.SubElement(robot, "link", name=self.tip_link)
        joint = ET.SubElement(robot, "joint", name=f"{self.tip_link}_fixed", type="fixed")
        ET.SubElement(joint, "parent", link=parent)
        ET.SubElement(joint, "child", link=self.tip_link)
        _origin(joint, pos, quat)
        logger.info(
            "tip site %r -> link %r, %.1f mm from %s",
            self.tip_site,
            self.tip_link,
            float(np.linalg.norm(pos)) * 1000.0,
            parent,
        )

    def _write_gripper_drive(self, robot: ET.Element) -> None:
        """Re-attach the gripper's commanded DOF to the link its linkage was collapsed into.

        The joint is real (same axis, same limits, same name as in ``/joint_states``); the link it
        drives is an empty marker, because the *moving* geometry stayed with the lumped collision
        volume. So MoveIt gets a gripper group it can command and a joint whose reported position is
        meaningful, while the volume it plans around is the whole gripper at its rest opening.

        This is the same trade the official `robotiq_description` makes with ``mimic`` joints: the
        planning model of a closed-loop hand is always an approximation. What matters is that the
        approximation is in the *fingers'* pose, not in the arm's kinematics -- which the round-trip
        check pins to nanometres.
        """
        if self._kept_gripper is None:
            return
        parent_link, jid, rot, trans = self._kept_gripper
        jname = self._joint_name(_name(self.m, mujoco.mjtObj.mjOBJ_JOINT, jid))
        child = f"{jname}_link"
        # A frame-marker link with no geometry. It carries a NEGLIGIBLE but non-zero inertia (1 ug):
        # ROS/MoveIt accept an inertia-free link, but MuJoCo -- which parses this URDF back for the
        # round-trip check, and which other tools may too -- refuses a moving body below mjMINVAL. Six
        # orders of magnitude under the gripper's 0.9 kg, so it cannot perturb the arm's dynamics, and
        # it deliberately does NOT carry the fingers' mass: that is already in the lumped link, and
        # counting it twice here would give the wrist double the real payload.
        marker = ET.SubElement(robot, "link", name=child)
        inertial = ET.SubElement(marker, "inertial")
        _origin(inertial, (0.0, 0.0, 0.0))
        ET.SubElement(inertial, "mass", value="1e-9")
        ET.SubElement(
            inertial, "inertia", ixx="1e-9", ixy="0", ixz="0", iyy="1e-9", iyz="0", izz="1e-9"
        )

        # Type and effort come from the MODEL, exactly as `_write_joint` derives them for every other
        # joint. A hardcoded `revolute` is wrong for the common case: a parallel-jaw gripper's
        # commanded DOF is usually a SLIDE (the PAL PRO's `gripper_*_finger_joint` is a 0..0.07 m
        # travel), and calling it revolute silently turns 70 mm of jaw opening into 0.07 rad of
        # rotation in every planning-side computation, while the number in /joint_states stays the
        # same -- so the two disagree without either looking wrong.
        kind = "prismatic" if self.m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_SLIDE else "revolute"
        joint = ET.SubElement(robot, "joint", name=jname, type=kind)
        ET.SubElement(joint, "parent", link=parent_link)
        ET.SubElement(joint, "child", link=child)
        anchor = rot @ np.asarray(self.m.jnt_pos[jid], dtype=float) + trans
        _origin(joint, anchor, self._mat_quat(rot))
        ET.SubElement(joint, "axis", xyz=" ".join(f"{v:.9g}" for v in rot @ self.m.jnt_axis[jid]))
        lo, hi = (float(v) for v in self.m.jnt_range[jid])
        ET.SubElement(
            joint,
            "limit",
            lower=f"{lo:.9g}",
            upper=f"{hi:.9g}",
            effort=f"{self._actuator_effort(jid):.9g}",
            velocity="3.14",
        )

    def _write_mimics(self, bodies: set[int], written: dict[int, ET.Element]) -> None:
        """Write each ``equality/joint`` inside this robot as a ``<mimic>`` on its follower.

        MuJoCo's coupling is ``q1 - q1_0 = c0 + c1 (q2 - q2_0) + ...`` about the reference positions
        ``qpos0``; URDF's is ``follower = multiplier * leader + offset``, so the offset folds both
        references in. The leader is the joint that is commanded -- the gripper joint, else the one
        an actuator drives, else MuJoCo's ``joint2`` -- because MoveIt commands no mimic joint, and
        a gripper group whose joint follows another cannot open. A coupling whose joints a collapse
        dropped needs nothing: the lump has no DOF to couple.
        """
        m = self.m
        for i in range(m.neq):
            if int(m.eq_type[i]) != mujoco.mjtEq.mjEQ_JOINT or not bool(m.eq_active0[i]):
                continue
            j1, j2 = int(m.eq_obj1id[i]), int(m.eq_obj2id[i])
            ours = [j for j in (j1, j2) if j >= 0 and int(m.jnt_bodyid[j]) in bodies]
            if not ours:
                continue
            names = " and ".join(
                repr(_name(m, mujoco.mjtObj.mjOBJ_JOINT, j)) for j in (j1, j2) if j >= 0
            )
            kept = [j for j in (j1, j2) if j in written]
            if not kept:
                continue
            if j2 < 0 or len(kept) != 2:
                raise ValueError(
                    f"the equality coupling {names} has no URDF spelling here: a <mimic> needs both "
                    "joints in the description as movable joints, and this export keeps "
                    f"{len(kept)} of them. Collapse the subtree holding both (--collapse) or neither."
                )
            c0, c1, *higher = (float(v) for v in m.eq_data[i][:5])
            if any(abs(v) > 0.0 for v in higher):
                raise ValueError(
                    f"the equality coupling {names} is a polynomial of degree "
                    f"{max(k + 2 for k, v in enumerate(higher) if v)}; URDF's <mimic> is linear."
                )
            q1_0 = float(m.qpos0[int(m.jnt_qposadr[j1])])
            q2_0 = float(m.qpos0[int(m.jnt_qposadr[j2])])
            # q1 = c1 * q2 + offset, the coupling as MuJoCo states it.
            follower, leader, mult, offset = j1, j2, c1, q1_0 + c0 - c1 * q2_0
            commanded = {j: self._is_commanded(j, written[j].get("name")) for j in (j1, j2)}
            if commanded[j1] > commanded[j2]:
                if c1 == 0.0:
                    raise ValueError(
                        f"the equality coupling {names} holds {written[j1].get('name')!r}, the "
                        "commanded joint, at a constant, so URDF cannot make it the leader."
                    )
                follower, leader, mult, offset = j2, j1, 1.0 / c1, -offset / c1
            ET.SubElement(
                written[follower],
                "mimic",
                joint=written[leader].get("name"),
                multiplier=f"{mult:.9g}",
                offset=f"{offset + 0.0:.9g}",  # + 0.0 writes -0 as 0
            )

    def _is_commanded(self, jid: int, name: str) -> int:
        """How directly a joint is commanded: 2 the gripper joint, 1 actuated, 0 neither."""
        if name == self.gripper_joint:
            return 2
        driven = any(
            int(self.m.actuator_trntype[a])
            in (mujoco.mjtTrn.mjTRN_JOINT, mujoco.mjtTrn.mjTRN_JOINTINPARENT)
            and int(self.m.actuator_trnid[a, 0]) == jid
            for a in range(self.m.nu)
        )
        return 1 if driven else 0

    def _rigid_to(self, body: int, ancestor: int, anc_shift: np.ndarray):
        """Rigid transform taking coordinates in ``body``'s frame into ``ancestor``'s link frame."""
        rot = np.eye(3)
        trans = np.zeros(3)
        cur = body
        while cur != ancestor:
            parent = int(self.m.body_parentid[cur])
            r = _quat_to_mat(self.m.body_quat[cur])
            p = np.asarray(self.m.body_pos[cur], dtype=float)
            rot = r @ rot
            trans = r @ trans + p
            cur = parent
        return rot, trans - anc_shift

    def _write_joint(self, robot, link_name, body, jid, shift, link_of) -> ET.Element:
        parent_body = int(self.m.body_parentid[body])
        parent_link = link_of.get(parent_body, self.root_link)
        jtype = self.m.jnt_type[jid] if jid >= 0 else None

        if jtype == mujoco.mjtJoint.mjJNT_FREE:
            # A floating base is TF's business (odom -> base_link), not the description's.
            jname, kind = f"{link_name}_fixed", "fixed"
        elif jtype == mujoco.mjtJoint.mjJNT_HINGE:
            jname = self._joint_name(_name(self.m, mujoco.mjtObj.mjOBJ_JOINT, jid))
            kind = "revolute" if self.m.jnt_limited[jid] else "continuous"
        elif jtype == mujoco.mjtJoint.mjJNT_SLIDE:
            jname = self._joint_name(_name(self.m, mujoco.mjtObj.mjOBJ_JOINT, jid))
            kind = "prismatic"
        elif jtype is None:
            jname, kind = f"{link_name}_fixed", "fixed"
        else:
            raise ValueError(
                f"joint {_name(self.m, mujoco.mjtObj.mjOBJ_JOINT, jid)!r} is a ball joint, which "
                f"URDF cannot express; collapse the subtree or replace it with three hinges."
            )

        joint = ET.SubElement(robot, "joint", name=jname, type=kind)
        ET.SubElement(joint, "parent", link=parent_link)
        ET.SubElement(joint, "child", link=link_name)
        # Child link origin: the body's own pose in the parent, plus the joint anchor, minus whatever
        # shift the PARENT link already absorbed.
        parent_shift = self._shift_of.get(parent_body, np.zeros(3))
        pos = (
            np.asarray(self.m.body_pos[body], dtype=float)
            + _quat_to_mat(self.m.body_quat[body]) @ shift
            - parent_shift
        )
        _origin(joint, pos, self.m.body_quat[body])

        if kind == "fixed":
            return joint
        axis = np.asarray(self.m.jnt_axis[jid], dtype=float)
        ET.SubElement(joint, "axis", xyz=" ".join(f"{v:.9g}" for v in axis))
        lo, hi = (float(v) for v in self.m.jnt_range[jid])
        # Effort/velocity are required by URDF but are not MJCF concepts in the same units; take
        # effort from what the joint's drives can deliver where there are any. MoveIt's own
        # joint_limits.yaml is the place velocity/acceleration limits are meant to be set.
        effort = self._actuator_effort(jid)
        attrs = {"effort": f"{effort:.9g}", "velocity": "3.14"}
        if kind in ("revolute", "prismatic"):
            attrs |= {"lower": f"{lo:.9g}", "upper": f"{hi:.9g}"}
        ET.SubElement(joint, "limit", **attrs)
        return joint

    def _actuator_effort(self, jid: int) -> float:
        # URDF's effort is one magnitude, so a one-sided range (a single-acting cylinder) exports
        # its larger bound: the most the drive delivers in the direction it can push.
        limits = joint_force_range(self.m, jid)
        if limits is None or not any(limits):
            return 1000.0
        return max(abs(v) for v in limits)

    def _collect_meshes(self, members) -> None:
        """Write each referenced mesh to ``mesh_dir`` as an STL the URDF can point at."""
        if self.mesh_dir is None:
            return
        self.mesh_dir.mkdir(parents=True, exist_ok=True)
        wanted = set()
        for mem in members.values():
            for body, _, _ in mem:
                for g in range(self.m.ngeom):
                    if (
                        self.m.geom_bodyid[g] == body
                        and self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                    ):
                        wanted.add(int(self.m.geom_dataid[g]))
        for mesh_id in sorted(wanted):
            mname = _name(self.m, mujoco.mjtObj.mjOBJ_MESH, mesh_id) or f"mesh_{mesh_id}"
            out = self.mesh_dir / f"{self._strip(mname)}.stl"
            _write_stl(self.m, mesh_id, out)
            self.mesh_files[mesh_id] = out.resolve()


class _MergedExporters:
    """The exported parts' totals, so one combined export reports like a single one."""

    def __init__(self, exporters: list[UrdfExporter]):
        self.mesh_files = {k: v for e in exporters for k, v in e.mesh_files.items()}
        self.dropped_dofs = [d for e in exporters for d in e.dropped_dofs]
        self.mesh_dir = exporters[0].mesh_dir
        self.strip_prefix = ""


def _first_body(model: mujoco.MjModel, prefix: str) -> int:
    """The first (topmost) body whose name carries ``prefix`` -- that robot's root."""
    for b in range(1, model.nbody):
        if _name(model, mujoco.mjtObj.mjOBJ_BODY, b).startswith(prefix):
            return b
    raise ValueError(f"no bodies match prefix {prefix!r}")


def body_reference_pose(model: mujoco.MjModel, body: int) -> tuple[np.ndarray, np.ndarray]:
    """``(pos, quat)`` of ``body`` in the world, in the model's REFERENCE configuration.

    Composed from ``body_pos``/``body_quat`` up to the world body, not from ``MjData``: a URDF joint
    origin is the pose at zero, so this needs no simulator state and cannot drift with it.
    """
    rot = np.eye(3)
    pos = np.zeros(3)
    cur = body
    while cur > 0:
        r = _quat_to_mat(model.body_quat[cur])
        pos = r @ pos + np.asarray(model.body_pos[cur], dtype=float)
        rot = r @ rot
        cur = int(model.body_parentid[cur])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rot.reshape(9))
    return pos, quat


def combine_urdfs(
    model: mujoco.MjModel,
    parts: list[tuple[ET.ElementTree, int]],
    *,
    name: str,
    root_link: str,
) -> ET.ElementTree:
    """Join several exported robots into ONE URDF hanging off a common root link.

    A URDF is a single tree with a single root, so two robots that must be planned for TOGETHER --
    two arms whose motions have to be checked against each other -- need one description with one
    root. ``root_link`` is that root: a pure frame with no geometry, and each part's own root link
    becomes its fixed child at the pose the compiled model puts it at, so the two robots stand in the
    URDF exactly where they stand in the simulated cell.

    ``parts`` pairs each part's tree with the MuJoCo body its root link represents. Link and joint
    names must already be unique across the parts (that is what ``link_strip=""`` is for); a name two
    parts both claim is refused here rather than silently keeping one of them, because a URDF that
    parses with a link missing plans against a robot that is not there.
    """
    if len(parts) < 2:
        raise ValueError("combine_urdfs needs at least two parts; export the single robot directly")

    robot = ET.Element("robot", name=name)
    ET.SubElement(ET.SubElement(robot, "mujoco"), "compiler", discardvisual="false")
    ET.SubElement(robot, "link", name=root_link)

    seen: dict[str, str] = {}
    for tree, body in parts:
        part = tree.getroot()
        part_name = part.get("name") or "?"
        for element in part:
            if element.tag not in ("link", "joint"):
                continue  # the <mujoco> compiler hint; one copy is emitted above
            ename = element.get("name")
            if ename in seen:
                raise ValueError(
                    f"{element.tag} {ename!r} is claimed by both {seen[ename]!r} and {part_name!r}. "
                    "One URDF is one flat namespace, so the robots going into it must carry distinct "
                    "link and joint names -- keep each one's MJCF prefix instead of stripping it."
                )
            seen[ename] = part_name
            robot.append(element)

        # Which link is this part's root: the one no joint in the part has as its child.
        children = {j.find("child").get("link") for j in part.findall("joint")}
        roots = [
            link.get("name") for link in part.findall("link") if link.get("name") not in children
        ]
        if len(roots) != 1:
            raise ValueError(
                f"part {part_name!r} has {len(roots)} root links ({sorted(roots)}); each part joined "
                "into a combined URDF must itself be a single tree"
            )
        pos, quat = body_reference_pose(model, body)
        joint = ET.SubElement(robot, "joint", name=f"{roots[0]}_mount", type="fixed")
        ET.SubElement(joint, "parent", link=root_link)
        ET.SubElement(joint, "child", link=roots[0])
        _origin(joint, pos, quat)

    return ET.ElementTree(robot)


def _write_stl(model: mujoco.MjModel, mesh_id: int, out: Path) -> None:
    """Dump a compiled mesh as binary STL.

    The compiled mesh is used rather than the source file because it is what MuJoCo actually collides:
    already scaled, and already in the frame the geom refers to. Copying the source OBJ/STL instead
    would reintroduce the scale/frame question this exporter exists to remove.
    """
    vadr, vnum = int(model.mesh_vertadr[mesh_id]), int(model.mesh_vertnum[mesh_id])
    fadr = int(model.mesh_faceadr[mesh_id])
    fnum = double_sided.front_facenum(model, mesh_id, double_sided.geoms(model))  # each face once
    verts = model.mesh_vert[vadr : vadr + vnum].reshape(-1, 3)
    faces = model.mesh_face[fadr : fadr + fnum].reshape(-1, 3)
    # Whole-mesh at a time, not triangle at a time. A per-face Python loop calling np.cross was
    # ~200k calls for one mobile manipulator and made a single export take four seconds -- most of
    # the cost of `roqsim export urdf`, and of every test that exercises it.
    #
    # Every VERTEX this writes is bit-identical to what the loop wrote (checked over all 205k faces
    # of a husky+ur10e+robotiq). The face NORMAL can differ by one float32 ulp on a minority of
    # faces, because numpy's axis-wise norm does not reduce in the same order as its scalar path.
    # That field is redundant -- it is derivable from the winding, and STL consumers (MuJoCo's own
    # loader included) recompute it rather than trust it -- so the geometry is unchanged.
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    n = np.cross(b - a, c - a)
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    # A degenerate face (zero area) has no normal; STL's convention is a zero vector, and dividing
    # would put a NaN in the file instead.
    n = np.divide(n, norm, out=np.zeros_like(n), where=norm > 0)

    # Binary STL is a packed 50-byte record per face: 12 floats then a 2-byte attribute count. Build
    # it as one structured array so the whole mesh is a single write.
    rec = np.zeros(len(faces), dtype=np.dtype([("v", "<f4", 12), ("attr", "<u2")]))
    rec["v"] = np.hstack([n, a, b, c]).astype("<f4")
    with open(out, "wb") as fh:
        fh.write(b"roqsim-export-urdf".ljust(80, b"\0"))
        fh.write(int(len(faces)).to_bytes(4, "little"))
        fh.write(rec.tobytes())


def _temp_roots() -> set[Path]:
    """Directory roots whose contents belong to the process that made them.

    A path under one of these is readable by this export and by nothing that comes after it, which is
    what makes a mesh URI naming it unshippable.
    """
    roots: set[Path] = set()
    for root in (Path(tempfile.gettempdir()), Path("/tmp"), Path("/var/tmp")):
        roots.add(root)
        with contextlib.suppress(OSError):
            roots.add(root.resolve())
    return roots


def unshippable_mesh_uris(tree: ET.ElementTree | ET.Element) -> list[str]:
    """The emitted mesh URIs that resolve nowhere but where this export wrote them.

    A ``file://`` URI under a temporary directory names a path that exists for as long as the export
    does, and only in the process tree that ran it: a campaign generates the description in one
    container and reads it in another. Anything but ``file://`` (``package://``, a ``--mesh-prefix``
    naming the consumer's own path) is somebody else's to resolve and is left alone.
    """
    root = tree.getroot() if isinstance(tree, ET.ElementTree) else tree
    temp_roots = _temp_roots()
    unshippable = []
    for mesh in root.iter("mesh"):
        uri = mesh.get("filename") or ""
        if not uri.startswith("file://"):
            continue
        path = Path(uri[len("file://") :])
        if path.is_absolute() and any(path.is_relative_to(r) for r in temp_roots):
            unshippable.append(uri)
    return unshippable


def warn_on_unshippable_meshes(tree: ET.ElementTree | ET.Element, log: logging.Logger) -> list[str]:
    """Say so when the description carries mesh URIs only this export can resolve. Returns them.

    The consequence is not a crash and so has to be said out loud: ``move_group`` logs one ``Error
    retrieving file`` per mesh, builds the robot with links that have NO collision geometry, and then
    plans a straight line through the bench and reports success.
    """
    unshippable = unshippable_mesh_uris(tree)
    if unshippable:
        root = tree.getroot() if isinstance(tree, ET.ElementTree) else tree
        total = sum(1 for mesh in root.iter("mesh") if mesh.get("filename"))
        log.warning(
            "%d of %d mesh URIs are file:// paths under a temporary directory (%s), which no "
            "consumer of this description can be expected to have. move_group resolves none of "
            "them, comes up with links that have no collision geometry, and plans through what it "
            "cannot see. Pass --mesh-prefix <where the meshes will be READ> -- for a campaign, the "
            "path it stages them to in the planning container -- or --mesh-package <pkg> where an "
            "ament package carries them.",
            len(unshippable),
            total,
            Path(unshippable[0][len("file://") :]).parent,
        )
    return unshippable


def round_trip_error(
    urdf: Path,
    model: mujoco.MjModel,
    prefix: str,
    samples: int = 32,
    seed: int = 0,
    mesh_dir: Path | None = None,
    joint_prefix: str = "",
) -> tuple[float, str]:
    """Max FK position error (m) between the exported URDF and the MJCF it came from.

    ``joint_prefix`` is the one the export put on every joint name (:class:`UrdfExporter`), removed
    again before a joint is looked up in the model.

    This is the assertion that the export is *correct* rather than merely well-formed, and it needs no
    third-party URDF library: MuJoCo parses URDF too, so the URDF is loaded back and both models are
    posed at the same joint values and compared link by link. An exporter bug in a frame, an axis, a
    joint anchor or a quaternion convention shows up here as centimetres.
    """
    rng = np.random.default_rng(seed)
    # ROS needs `file://` or `package://` mesh URIs; MuJoCo's URDF parser wants a bare path. Check a
    # rewritten copy rather than emitting bare paths, so the URDF that ships is the one ROS can
    # actually load. `package://<pkg>/<sub>/<file>` resolves against the URDF's own package root
    # (<urdf>/../), which is the source-tree layout `--mesh-package` is emitted for -- without this,
    # --mesh-package would silently disable the only check that proves the export is correct.
    import re

    text = Path(urdf).read_text(encoding="utf-8")
    # Every mesh URI is resolved against the directory the meshes were WRITTEN to, not by guessing
    # a package root from the URDF's location. Guessing assumes `--mesh-package` is a bare package
    # name with the mesh dir one level under the URDF; a value carrying a subpath (needed when the
    # installed layout is share/<pkg>/config/<platform>/meshes) then produces `config/config/...` and
    # the check fails on a file that is not missing. Only the basename is taken from the URI, so
    # any `--mesh-package` or `--mesh-prefix` value works -- including one naming a path that exists
    # only in the container that will read it -- and the check stays honest about the geometry it
    # loads rather than passing because it found none.
    if mesh_dir is not None:
        # Absolute: the rewritten copy is compiled from a temporary directory, so a relative
        # --mesh-dir (the CLI's default is the bare `meshes`) would resolve against the temp dir and
        # the check would fail on files that are present.
        abs_mesh_dir = Path(mesh_dir).resolve()
        text = re.sub(
            r'filename="(?:package|file)://[^"]*?([^/"]+)"',
            lambda m: f'filename="{abs_mesh_dir}/{m.group(1)}"',
            text,
        )
    else:
        text = text.replace('filename="file://', 'filename="')
        text = re.sub(
            r'filename="package://[^/"]+/', f'filename="{Path(urdf).resolve().parent.parent}/', text
        )
    with tempfile.TemporaryDirectory() as tmp:
        probe = Path(tmp) / "probe.urdf"
        probe.write_text(text, encoding="utf-8")
        um = mujoco.MjSpec.from_file(str(probe)).compile()
    ud, md = mujoco.MjData(um), mujoco.MjData(model)

    # Match by name, trying the bare name first and then `prefix + name`. Both are needed because one
    # robot can mix the two: a mobile manipulator's base joints are unprefixed while its arm joints
    # carry the arm's MJCF prefix (which the URDF strips). Resolving only one form would silently drop
    # half the robot from the comparison -- and a check that skips links cannot fail.
    def _resolve(objtype, nm):
        got = mujoco.mj_name2id(model, objtype, nm)
        return got if got >= 0 else mujoco.mj_name2id(model, objtype, prefix + nm)

    pairs, unmatched = [], []
    for uj in range(um.njnt):
        # int(): a raw numpy value is never found `in` a tuple of mjt* enums.
        if int(um.jnt_type[uj]) not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            continue
        nm = _name(um, mujoco.mjtObj.mjOBJ_JOINT, uj)
        local = nm[len(joint_prefix) :] if joint_prefix and nm.startswith(joint_prefix) else nm
        mj = _resolve(mujoco.mjtObj.mjOBJ_JOINT, local)
        if mj < 0:
            unmatched.append(nm)
        else:
            pairs.append((nm, uj, mj))
    # A joint left unposed sits at zero in both models, so it would agree and hide its own error.
    if unmatched:
        raise ValueError(
            f"the URDF's joints {unmatched} name no joint in the model (prefix {prefix!r}, joint "
            f"prefix {joint_prefix!r}), so the round trip cannot pose them"
        )

    body_pairs = []
    for ub in range(1, um.nbody):
        nm = _name(um, mujoco.mjtObj.mjOBJ_BODY, ub)
        mb = _resolve(mujoco.mjtObj.mjOBJ_BODY, nm)
        if mb >= 0:
            body_pairs.append((nm, ub, mb))

    worst, where = 0.0, "none"
    for _ in range(samples):
        for _nm, uj, mj in pairs:
            lo, hi = (float(v) for v in model.jnt_range[mj])
            q = rng.uniform(lo, hi) if hi > lo else rng.uniform(-np.pi, np.pi)
            ud.qpos[um.jnt_qposadr[uj]] = q
            md.qpos[model.jnt_qposadr[mj]] = q
        mujoco.mj_forward(um, ud)
        mujoco.mj_forward(model, md)
        # Compare each link's pose RELATIVE to the robot's root, so the base's placement in the
        # world (which the URDF deliberately does not carry) cannot mask or fake an error.
        #
        # Expressed IN THE ROOT'S OWN FRAME, not merely offset by the root's position. Subtracting
        # the root translation alone leaves the root's *orientation* in the comparison, and the two
        # models do not share it: a model whose root body carries a rotation (the UR arms' base is
        # `quat="0 0 0 -1"`, the standard UR convention) has every link rotated with it in world
        # coordinates, while the URDF's root -- correctly -- is the frame those links are expressed
        # in. Left in, it reads as a ~1.7 m "error" on a UR5e whose URDF matches the MJCF exactly, body
        # for body: a false alarm that condemns a correct export. Rotating into the root frame makes
        # the check a frame-independent shape comparison.
        uroot, mroot = ud.xpos[body_pairs[0][1]], md.xpos[body_pairs[0][2]]
        urot = ud.xmat[body_pairs[0][1]].reshape(3, 3)
        mrot = md.xmat[body_pairs[0][2]].reshape(3, 3)
        for nm, ub, mb in body_pairs:
            err = float(
                np.linalg.norm(urot.T @ (ud.xpos[ub] - uroot) - mrot.T @ (md.xpos[mb] - mroot))
            )
            if err > worst:
                worst, where = err, nm
    return worst, where


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="roqsim export urdf",
        description="Export one robot's kinematic tree from a compiled roqsim world to URDF for MoveIt.",
        epilog=exit_status.epilog(
            exit_status.BAD_INPUT,
            exit_status.FINDING,
            note="5 is --check finding the URDF's kinematics off the MJCF's by more than --tolerance.",
        ),
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--world", help="path to the world YAML (compiled via the plugin pipeline)")
    source.add_argument(
        "--mjcf",
        help="path to a bare MJCF file (compiled directly, with no plugins, so --set, --override "
        "and --skip-plugins are refused with it)",
    )
    parser.add_argument("--out", required=True, help="output .urdf path")
    parser.add_argument(
        "--prefix",
        default="",
        help="MJCF name prefix selecting the robot (stripped in the output). Several prefixes, "
        "comma-separated, export several robots into ONE description hanging off --root-link -- "
        "what a planner needs to reason about two arms at once. Their names are then KEPT rather "
        "than stripped, since one URDF is one flat namespace",
    )
    parser.add_argument("--name", default="robot", help="robot name in the URDF")
    parser.add_argument(
        "--root-link",
        default="base_link",
        help="name for the robot's root link (default base_link, what nav2/MoveIt expect)",
    )
    parser.add_argument(
        "--world-link",
        default="world",
        help="name of the fixed link parenting a JOINTED root (a rail carriage / gantry). Emitted "
        "only when the root body actually has a hinge or slide joint; ignored otherwise",
    )
    parser.add_argument(
        "--collapse",
        default="",
        help="comma-separated bodies whose subtree is lumped into one fixed link -- for a closed-loop "
        "gripper linkage URDF cannot express (e.g. base_mount for a Robotiq 2F-85)",
    )
    parser.add_argument(
        "--strip",
        default=None,
        help="prefix removed from emitted link/joint names (default: --prefix). Set it when --prefix "
        "selects a whole robot but the joint names published to /joint_states are prefix-stripped, "
        "as for an arm mounted on a mobile base",
    )
    parser.add_argument(
        "--gripper-joint",
        default="",
        help="joint (inside a --collapse subtree) that the gripper is COMMANDED through; it is kept "
        "as a URDF joint so MoveIt's GripperCommand controller and SRDF gripper group have one",
    )
    parser.add_argument(
        "--tip-site",
        default="",
        help="MuJoCo site the arm chain should END at -- a gripper's grasp point (e.g. `pinch` on a "
        "Robotiq 2F-85). A site is not a body, so it has no link of its own; this emits one as a "
        "fixed child of whatever link carries it, `--collapse` included. Without it a goal for the "
        "fingertips must be written as an offset from the flange, and every orientation tolerance "
        "is then multiplied by that lever arm",
    )
    parser.add_argument(
        "--tip-link",
        default="tcp",
        help="name of the link --tip-site emits (ignored without it)",
    )
    # One reference scheme per export: two would mean the URDF says where its meshes are twice.
    where = parser.add_mutually_exclusive_group()
    where.add_argument(
        "--mesh-package",
        default="",
        help="emit meshes as package://<PKG>/<mesh-dir>/<file> instead of file://<abs path>. Use "
        "when the URDF ships inside an ament package, where a baked absolute path resolves to "
        "nothing after install",
    )
    where.add_argument(
        "--mesh-prefix",
        default="",
        help="emit meshes as <PREFIX>/<file>: where they will be READ, when that is neither this "
        "tree nor an ament package -- a campaign stages them into the container that plans",
    )
    parser.add_argument(
        "--mesh-dir",
        help="directory to write the referenced meshes into (default: <out>/../meshes)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the export by comparing FK against the MJCF and fail if it diverges",
    )
    parser.add_argument(
        "--tolerance", type=float, default=1e-6, help="--check: max allowed FK error in metres"
    )
    parser.add_argument(
        "--skip-plugins",
        default="",
        help="extra plugin names/refs to drop before compiling; transport/bridge plugins are always "
        "dropped (they contribute no geometry)",
    )
    add_override_options(parser)
    parser.add_argument(
        "--manifest",
        help="also write {'inputs': [...]} so a caller can tell when this output is stale",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    if args.mjcf:
        refuse_world_options(
            parser, args, "--mjcf compiles a bare MJCF with no plugins -- use --world instead"
        )

    logging_setup.configure(verbose=args.verbose)
    log = logging.getLogger("roqsim.export_urdf")

    from .scene_source import compile_from_mjcf, compile_from_world

    skip = {s.strip() for s in args.skip_plugins.split(",") if s.strip()}
    if args.mjcf:
        model, _data, _view = compile_from_mjcf(Path(args.mjcf))
    else:
        model, _data, _view = compile_from_world(
            args.world, skip, overrides_from_options(args), log
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    mesh_dir = Path(args.mesh_dir) if args.mesh_dir else out.parent / "meshes"
    prefixes = [s.strip() for s in args.prefix.split(",") if s.strip()] or [args.prefix]
    collapse = tuple(s.strip() for s in args.collapse.split(",") if s.strip())
    # A ValueError here is a refusal naming what the model cannot express (no body under the
    # prefix, a tip site that is not there, a multi-joint body), so it is reported as bad input.
    try:
        if len(prefixes) == 1:
            exporter = UrdfExporter(
                model,
                prefix=prefixes[0],
                name=args.name,
                root_link=args.root_link,
                collapse=collapse,
                mesh_dir=mesh_dir,
                world_link=args.world_link,
                gripper_joint=args.gripper_joint,
                strip=args.strip,
                mesh_package=args.mesh_package,
                mesh_prefix=args.mesh_prefix,
                tip_site=args.tip_site,
                tip_link=args.tip_link,
            )
            tree = exporter.export()
        else:
            if args.strip is not None:
                print(
                    "roqsim export urdf: --strip cannot be used with several --prefix values. Each "
                    "robot keeps its own MJCF prefix there, which is what makes the combined "
                    "description's link and joint names unique.",
                    file=sys.stderr,
                )
                return exit_status.BAD_INPUT
            parts, exporters = [], []
            for prefix in prefixes:
                root_body = _first_body(model, prefix)
                exporter = UrdfExporter(
                    model,
                    prefix=prefix,
                    name=f"{args.name}_{prefix.rstrip('_')}",
                    # Names are kept, so the root link keeps the model's own (prefixed) body name and
                    # --root-link names the COMMON root the parts hang off instead.
                    root_link=_name(model, mujoco.mjtObj.mjOBJ_BODY, root_body),
                    collapse=tuple(prefix + c for c in collapse),
                    mesh_dir=mesh_dir,
                    world_link=f"{prefix}{args.world_link}",
                    gripper_joint=f"{prefix}{args.gripper_joint}" if args.gripper_joint else "",
                    strip="",
                    link_strip="",
                    mesh_package=args.mesh_package,
                    mesh_prefix=args.mesh_prefix,
                    tip_site=args.tip_site,
                    tip_link=f"{prefix}{args.tip_link}",
                )
                parts.append((exporter.export(), root_body))
                exporters.append(exporter)
            tree = combine_urdfs(model, parts, name=args.name, root_link=args.root_link)
            exporter = _MergedExporters(exporters)
    except ValueError as err:
        return exit_status.fail(parser.prog, err)
    ET.indent(tree, space="  ")
    tree.write(out, encoding="utf-8", xml_declaration=True)
    log.info(
        "wrote %s (%d links, %d meshes)%s",
        out,
        len(tree.getroot().findall("link")),
        len(exporter.mesh_files),
        f"; dropped {len(exporter.dropped_dofs)} collapsed DOF(s): "
        + ", ".join(exporter.dropped_dofs)
        if exporter.dropped_dofs
        else "",
    )
    unshippable = warn_on_unshippable_meshes(tree, log)

    if args.check:
        err, where = round_trip_error(
            out, model, exporter.strip_prefix if len(prefixes) == 1 else "", mesh_dir=mesh_dir
        )
        log.info("round-trip FK error: %.3e m (worst link: %s)", err, where)
        if unshippable:
            # The check reads the meshes out of --mesh-dir whatever the URIs say, which is what lets
            # it measure an export whose URIs name the consumer's path. Saying so is the difference
            # between "this export is correct" and "this export is deliverable".
            log.warning(
                "--check measured the geometry and the kinematics against the meshes where they "
                "were WRITTEN. It does not resolve the URIs the URDF carries, so it says nothing "
                "about the %d unshippable ones above.",
                len(unshippable),
            )
        if err > args.tolerance:
            log.error(
                "URDF disagrees with the MJCF by %.3e m at %r (tolerance %.1e). MoveIt would plan "
                "against different kinematics than MuJoCo simulates.",
                err,
                where,
                args.tolerance,
            )
            return exit_status.FINDING

    if args.manifest:
        from .config import world_sources

        sources = (
            [str(p) for p in world_sources(args.world)]
            if args.world
            else [str(Path(args.mjcf).resolve())]
        )
        Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
        with open(args.manifest, "w", encoding="utf-8") as fh:
            json.dump({"inputs": sources}, fh, indent=2)
    return exit_status.OK


if __name__ == "__main__":
    sys.exit(main())
