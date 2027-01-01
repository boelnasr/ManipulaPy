#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
URDF Core Class

Main URDF class providing forward kinematics, ManipulaPy integration,
and visualization capabilities.

Copyright (c) 2025 Mohamed Aboelnasr
"""

from collections import OrderedDict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple, Union, TYPE_CHECKING

import numpy as np

from .types import Joint, JointType, Link, Material, Transmission
from .validation import (
    PhysicsValidationResult,
    _check_joint,
    _check_link,
    validate_physics,
)

if TYPE_CHECKING:
    from ..dynamics import ManipulatorDynamics
    from ..kinematics import SerialManipulator


class URDF:
    """
    ManipulaPy native URDF parser.

    Optimized for robotics kinematics and dynamics workflows with
    direct integration to SerialManipulator and ManipulatorDynamics.

    Example:
        >>> robot = URDF.load("robot.urdf")
        >>> robot.num_actuated_joints
        6
        >>> fk = robot.link_fk()
        >>> manipulator = robot.to_serial_manipulator()
    """

    def __init__(
        self,
        name: str = "robot",
        links: Optional[List[Link]] = None,
        joints: Optional[List[Joint]] = None,
        materials: Optional[Dict[str, Material]] = None,
        transmissions: Optional[List[Transmission]] = None,
        filename_handler: Optional[Callable[[str], str]] = None,
    ) -> None:
        """
        Initialize URDF.

        Args:
            name: Robot name
            links: List of Link objects
            joints: List of Joint objects
            materials: Material definitions
            transmissions: List of Transmission objects
            filename_handler: Function to resolve mesh filenames
        """
        self.name = name
        self._filename_handler = filename_handler or (lambda x: x)
        self._mass_data_note: Optional[Tuple[str, str]] = None

        # Build internal maps
        self._links: Dict[str, Link] = {}
        self._joints: Dict[str, Joint] = {}
        self._materials: Dict[str, Material] = materials or {}
        self._transmissions: Dict[str, Transmission] = {}

        if links:
            for link in links:
                if link.name in self._links:
                    raise ValueError(f"Duplicate link name: {link.name}")
                self._links[link.name] = link

        if joints:
            for joint in joints:
                if joint.name in self._joints:
                    raise ValueError(f"Duplicate joint name: {joint.name}")
                self._joints[joint.name] = joint

        if transmissions:
            for transmission in transmissions:
                if transmission.name in self._transmissions:
                    raise ValueError(
                        f"Duplicate transmission name: {transmission.name}"
                    )
                self._transmissions[transmission.name] = transmission

        # Cached computations
        self._kinematic_chain: Optional[List[Joint]] = None
        self._root_link_name: Optional[str] = (
            None  # primary root (for backward compatibility)
        )
        self._root_link_names: Optional[List[str]] = None  # all roots
        self._end_link_names: Optional[List[str]] = None
        # (id(self), candidate names) of the last ambiguity warning; keyed on
        # id so copies and modified clones warn on their own.
        self._warned_end_effector: Optional[Tuple[int, Tuple[str, ...]]] = None
        self._cfg: Dict[str, float] = {}
        self._fk_cache: Dict[str, np.ndarray] = {}

        self._validate_link_graph()

        # Build kinematic structure
        self._build_kinematic_structure()

    # ==================== Loading ====================

    @classmethod
    def load(
        cls,
        filename: Union[str, Path],
        load_meshes: bool = False,
        mesh_dir: Optional[Union[str, Path]] = None,
        backend: str = "builtin",
    ) -> "URDF":
        """
        Load URDF from file.

        Args:
            filename: Path to URDF or XACRO file
            load_meshes: Load mesh geometry data
            mesh_dir: Base directory for mesh file resolution
            backend: Parser backend - "builtin" (default) or "pybullet"

        Returns:
            URDF object

        Note:
            - "builtin": Native ManipulaPy parser (NumPy 2.0 compatible)
            - "pybullet": PyBullet-based parser (requires pybullet package)
        """
        if backend == "builtin":
            return cls._load_builtin(
                filename, load_meshes=load_meshes, mesh_dir=mesh_dir
            )
        elif backend == "pybullet":
            from ..ManipulaPy_data import _mass_data_note

            robot = cls._load_pybullet(filename)
            robot._mass_data_note = _mass_data_note(Path(filename))
            return robot
        else:
            raise ValueError(f"Unknown backend: {backend}. Use 'builtin' or 'pybullet'")

    @classmethod
    def _load_builtin(
        cls,
        filename: Union[str, Path],
        load_meshes: bool = False,
        mesh_dir: Optional[Union[str, Path]] = None,
    ) -> "URDF":
        """Load URDF using native builtin parser."""
        from .parser import URDFParser

        mesh_path = Path(mesh_dir) if mesh_dir else None
        return URDFParser.parse_file(
            filename, load_meshes=load_meshes, mesh_dir=mesh_path
        )

    @classmethod
    def _load_pybullet(cls, filename: Union[str, Path]) -> "URDF":
        """
        Load URDF using PyBullet parser.

        Requires: pip install pybullet
        """
        try:
            import pybullet as p
            import pybullet_data
        except ImportError:
            raise ImportError(
                "pybullet package not installed. Install with: pip install pybullet"
            )

        from ._pybullet import file_inertials, file_mimics, load_urdf
        from .types import Inertial, Joint, JointLimit, JointType, Link, Origin

        def inertial_frame(index: int) -> np.ndarray:
            """Pose of PyBullet's inertial frame in the link frame."""
            info = p.getDynamicsInfo(robot_id, index)
            T = np.eye(4)
            T[:3, :3] = np.reshape(p.getMatrixFromQuaternion(info[4]), (3, 3))
            T[:3, 3] = info[3]
            return T

        def inertial_of(name: str, index: int) -> Optional[Inertial]:
            """Mass data of the file; PyBullet's own if the file is not found."""
            if in_file:
                return in_file.get(name)
            info = p.getDynamicsInfo(robot_id, index)
            if info[0] <= 0:
                return None
            origin = Origin.from_matrix(inertial_frame(index))
            return Inertial(mass=info[0], inertia=np.diag(info[2]), origin=origin)

        # Connect to PyBullet in DIRECT mode (no GUI)
        physics_client = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        try:
            robot_id = load_urdf(p, filename, flags=p.URDF_USE_INERTIA_FROM_FILE)
            # PyBullet invents or changes some mass data and drops mimic joints.
            in_file = file_inertials(filename, pybullet_data.getDataPath())
            mimics = file_mimics(filename, pybullet_data.getDataPath())

            # Get robot info
            num_joints = p.getNumJoints(robot_id)

            # Build links and joints
            links = []
            joints = []

            # Add base link
            base_name = p.getBodyInfo(robot_id)[0].decode("utf-8")
            links.append(Link(name=base_name, inertial=inertial_of(base_name, -1)))

            # Map PyBullet joint types
            pb_joint_type_map = {
                p.JOINT_REVOLUTE: JointType.REVOLUTE,
                p.JOINT_PRISMATIC: JointType.PRISMATIC,
                p.JOINT_SPHERICAL: JointType.FLOATING,
                p.JOINT_PLANAR: JointType.PLANAR,
                p.JOINT_FIXED: JointType.FIXED,
            }

            for i in range(num_joints):
                joint_info = p.getJointInfo(robot_id, i)

                joint_name = joint_info[1].decode("utf-8")
                joint_type_pb = joint_info[2]
                link_name = joint_info[12].decode("utf-8")
                parent_idx = joint_info[16]
                parent_name = (
                    base_name
                    if parent_idx == -1
                    else p.getJointInfo(robot_id, parent_idx)[12].decode("utf-8")
                )

                # PyBullet gives the position of the joint in the inertial frame of
                # the parent, the axis in that of the child, and the rotation from
                # the parent's inertial frame to the child's. A URDF uses the link
                # frames.
                T_joint = np.eye(4)
                T_joint[:3, 3] = joint_info[14]
                T_joint = inertial_frame(parent_idx) @ T_joint
                R_child = inertial_frame(i)[:3, :3]
                R_pb = np.reshape(p.getMatrixFromQuaternion(joint_info[15]), (3, 3))
                T_joint[:3, :3] = T_joint[:3, :3] @ R_pb.T @ R_child.T
                axis = R_child @ np.array(joint_info[13])

                # Joint limits
                lower_limit = joint_info[8]
                upper_limit = joint_info[9]
                max_velocity = joint_info[11]
                max_force = joint_info[10]

                joint_type = pb_joint_type_map.get(joint_type_pb, JointType.FIXED)
                if joint_type == JointType.REVOLUTE and lower_limit > upper_limit:
                    # This is how PyBullet marks a joint without limits.
                    joint_type = JointType.CONTINUOUS
                    lower_limit = upper_limit = 0.0

                links.append(Link(name=link_name, inertial=inertial_of(link_name, i)))

                limit = (
                    JointLimit(
                        lower=lower_limit,
                        upper=upper_limit,
                        velocity=max_velocity if max_velocity > 0 else None,
                        effort=max_force if max_force > 0 else None,
                    )
                    if joint_type != JointType.FIXED
                    else None
                )

                joints.append(
                    Joint(
                        name=joint_name,
                        joint_type=joint_type,
                        parent=parent_name,
                        child=link_name,
                        origin=Origin.from_matrix(T_joint),
                        axis=axis,
                        limit=limit,
                        mimic=mimics.get(joint_name),
                    )
                )

        finally:
            p.disconnect(physics_client)

        return cls(
            name=Path(filename).stem,
            links=links,
            joints=joints,
        )

    @classmethod
    def from_xml_string(cls, xml_string: str, **kwargs: object) -> "URDF":
        """Load URDF from XML string."""
        from .parser import URDFParser
        from .resolver import PackageResolver

        # Default to the guarded PackageResolver rather than the weaker legacy
        # filename handler, mirroring how URDF.load wires mesh resolution.
        if kwargs.get("filename_handler") is None:
            base_path = kwargs.get("base_path")
            resolver = PackageResolver(
                base_path=Path(base_path) if base_path else None
            )
            mesh_dir = kwargs.get("mesh_dir")
            if mesh_dir:
                resolver.add_search_path(mesh_dir)
            kwargs["filename_handler"] = resolver.create_handler()

        return URDFParser.parse_string(xml_string, **kwargs)

    # ==================== Properties ====================

    @property
    def links(self) -> List[Link]:
        """All links in order."""
        return list(self._links.values())

    @property
    def joints(self) -> List[Joint]:
        """All joints in order."""
        return list(self._joints.values())

    @property
    def transmissions(self) -> List[Transmission]:
        """All transmissions."""
        return list(self._transmissions.values())

    @property
    def transmission_map(self) -> Dict[str, Transmission]:
        """Transmission name to Transmission mapping."""
        return self._transmissions

    @property
    def link_map(self) -> Dict[str, Link]:
        """Link name to Link mapping."""
        return self._links

    @property
    def joint_map(self) -> Dict[str, Joint]:
        """Joint name to Joint mapping."""
        return self._joints

    @property
    def actuated_joints(self) -> List[Joint]:
        """Non-fixed, non-mimic joints in kinematic chain order."""
        if self._kinematic_chain is None:
            self._build_kinematic_structure()
        return [j for j in self._kinematic_chain if j.is_actuated and not j.is_mimic]

    @property
    def actuated_joint_names(self) -> List[str]:
        """Names of actuated joints."""
        return [j.name for j in self.actuated_joints]

    @property
    def num_actuated_joints(self) -> int:
        """Number of actuated (non-fixed, non-mimic) joints."""
        return len(self.actuated_joints)

    @property
    def num_dofs(self) -> int:
        """Alias for num_actuated_joints."""
        return self.num_actuated_joints

    @property
    def root_link(self) -> Link:
        """Root link of the kinematic tree."""
        if self._root_link_name is None:
            self._build_kinematic_structure()
        return self._links[self._root_link_name]

    @property
    def root_links(self) -> List[Link]:
        """All root links (supports multi-root URDFs)."""
        if self._root_link_names is None:
            self._build_kinematic_structure()
        return [self._links[name] for name in self._root_link_names]

    @property
    def end_links(self) -> List[Link]:
        """End effector (leaf) links."""
        if self._end_link_names is None:
            self._build_kinematic_structure()
        return [self._links[name] for name in self._end_link_names]

    @property
    def end_effector_link(self) -> Link:
        """Default end effector link, used when no ``tip_link`` is given.

        Rule: among the leaf links whose chain from the primary root contains
        at least one actuated joint, the first by sorted name. A leaf hanging
        off the base on fixed joints (e.g. a UR5 ``base`` frame) never
        qualifies. Leaves whose chain has no mimic joint are preferred.

        The chain stops where a gripper begins: a leaf that a gripper joint
        moves is replaced by the gripper's base link, so a Panda ends at
        ``panda_hand`` (7 joints). The base of a gripper is the parent link of
        a sliding (prismatic) joint that drives mimic joints, if

        * behind that link only this joint, its mimic joints and fixed joints
          exist, so a driver with further joints behind it, as in the parallel
          linkage of an arm, is not a gripper;
        * at least one of its mimic joints sits beside it, not behind it (the
          second jaw);
        * the chain to the link still has an actuated joint, so a gripper
          without an arm keeps its joint.

        A gripper with turning fingers (xArm6 with gripper, Robotiq 2F) stays
        on the chain, with its driving joint as the last column.

        A last arm joint with a mimic partner beside it and nothing else
        behind looks the same as a gripper; pass ``tip_link`` for such a robot.

        When more than one preferred tip remains a ``UserWarning`` is emitted
        once per URDF object; pass ``tip_link`` to choose explicitly. The
        fingers of one gripper count as one tip. If every qualifying leaf is
        behind a mimic joint that is not part of such a gripper, the first by
        name is still used. Strict conversions reject this chain. Other
        conversions warn that the screw-axis model freezes its mimic joints,
        so its kinematics past them are wrong. If no leaf qualifies, the first
        leaf by name is returned, or the root link if there are no leaves.
        """
        return self._default_end_effector(warn=True)

    def _default_end_effector(self, *, warn: bool) -> Link:
        """Select a tip without consuming the ambiguity warning during validation."""
        # Sorted here, not only at build time: rename_link edits the cached
        # leaf list in place.
        end_links = sorted(self.end_links, key=lambda link: link.name)
        if not end_links:
            return self.root_link
        candidates = []
        for link in end_links:
            try:
                self._actuated_chain(link.name, allow_mimic=True)
            except ValueError:
                continue
            candidates.append(link)
        grippers = self._grippers()
        # Leaves without mimic joints first, so that one of them decides the tip.
        candidates.sort(key=lambda link: bool(self._mimic_joints(link)))
        tips = [self._before_gripper(link, grippers) for link in candidates]
        preferred = [
            name
            for name in dict.fromkeys(tip.name for tip in tips)
            if not self._mimic_joints(self._links[name])
        ]
        warn_key = (id(self), tuple(preferred))
        if warn and len(preferred) > 1 and self._warned_end_effector != warn_key:
            import warnings

            self._warned_end_effector = warn_key
            warnings.warn(
                f"URDF has several end-effector candidates "
                f"{preferred}; using "
                f"'{preferred[0]}' (reached by the first leaf by name). Pass tip_link to "
                "choose explicitly.",
                UserWarning,
                stacklevel=3,
            )
        if preferred:
            return self._links[preferred[0]]
        return tips[0] if tips else end_links[0]

    def _grippers(self) -> Dict[str, Set[str]]:
        """Names of the joints that work each gripper, by its base link.

        The rule is described in ``end_effector_link``.
        """
        chain = self.kinematic_chain
        moved: Set[str] = set()  # links that an actuated joint moves
        for joint in chain:
            if (joint.is_actuated and not joint.is_mimic) or joint.parent in moved:
                moved.add(joint.child)

        grippers = {}
        for driver in self.actuated_joints:
            if driver.joint_type != JointType.PRISMATIC:
                continue
            names = {driver.name}
            while True:  # a mimic joint may follow another mimic joint
                more = {j.name for j in chain if j.is_mimic and j.mimic.joint in names}
                if more <= names:
                    break
                names |= more
            if len(names) == 1 or driver.parent not in moved:
                continue
            joints = [j for j in self._joints_behind(driver.parent) if j.is_actuated]
            after_driver = {j.name for j in self._joints_behind(driver.child)}
            after_driver.add(driver.name)
            if all(j.name in names for j in joints) and any(
                j.name not in after_driver for j in joints
            ):
                grippers[driver.parent] = {j.name for j in joints}
        return grippers

    def _joints_behind(self, link: str) -> List[Joint]:
        """All joints below ``link``, parents before children."""
        links, joints = {link}, []
        for joint in self.kinematic_chain:
            if joint.parent in links:
                links.add(joint.child)
                joints.append(joint)
        return joints

    def _before_gripper(self, link: Link, grippers: Dict[str, Set[str]]) -> Link:
        """``link``, or the base of the gripper that moves it."""
        for joint in self.get_chain(self.root_link.name, link.name):
            for base, joints in grippers.items():
                if joint.name in joints:
                    return self._links[base]
        return link

    def _mimic_joints(self, link: Link) -> List[Joint]:
        """Mimic joints on the chain from the primary root to ``link``."""
        return [j for j in self.get_chain(self.root_link.name, link.name) if j.is_mimic]

    @staticmethod
    def _describe_mimics(joints: List[Joint]) -> str:
        return "mimic joint " + ", ".join(
            f"'{j.name}' (driven by '{j.mimic.joint}')" for j in joints
        )

    def _actuated_chain(self, tip_link: str, allow_mimic: bool = False) -> List[Joint]:
        """Actuated, non-mimic joints from the primary root to ``tip_link``.

        Joints are in chain order (root first). With ``allow_mimic``, mimic
        joints on the chain are skipped (held at 0) instead of rejected.

        Raises:
            ValueError: if ``tip_link`` is unknown, unreachable from the
                primary root, has no actuated joint on its chain, or (unless
                ``allow_mimic``) has a mimic joint on its chain.
        """
        if tip_link not in self._links:
            raise ValueError(f"tip_link '{tip_link}' not found among links")
        root = self.root_link.name
        chain = self.get_chain(root, tip_link)
        actuated = [j for j in chain if j.is_actuated and not j.is_mimic]
        if not actuated:
            raise ValueError(
                f"tip_link '{tip_link}' has no actuated joint on its chain "
                f"from root '{root}'"
            )
        mimics = [j for j in chain if j.is_mimic]
        if mimics and not allow_mimic:
            # One PoE column per independent joint cannot express a joint
            # that moves with its driver; it would silently stay at 0.
            raise ValueError(
                f"tip_link '{tip_link}' depends on "
                f"{self._describe_mimics(mimics)}; mimic joints are not "
                "supported in the screw-axis model. Choose a tip whose chain "
                "has no mimic joints."
            )
        return actuated

    def _fixed_descendants(self, link_name: str) -> List[str]:
        """Links below ``link_name`` that only fixed joints connect to it."""
        found: List[str] = []
        stack = [link_name]
        while stack:
            parent = stack.pop()
            for joint in self._joints.values():
                if joint.parent == parent and joint.joint_type == JointType.FIXED:
                    if joint.child == link_name or joint.child in found:
                        raise ValueError(
                            f"Fixed joints form a cycle below '{link_name}': "
                            f"link '{joint.child}' is reached twice "
                            f"(via '{parent}')"
                        )
                    found.append(joint.child)
                    stack.append(joint.child)
        return found

    @staticmethod
    def _merged_inertia(
        child: Link, attached: List[Link], fk: Dict[str, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """CoM frame and spatial inertia of a link with links fixed to it.

        The rigid body is ``child`` plus the ``attached`` links. Its CoM frame
        sits at the combined centre of mass with the orientation of
        ``child``'s inertial frame, or of its link frame when it has no
        inertial. Each part's inertia is rotated into that frame and moved to
        the combined CoM by the parallel-axis theorem.

        Args:
            child: The joint's child link.
            attached: Links with an inertial, fixed (directly or through
                other fixed joints) below ``child``.
            fk: Zero-configuration link transforms in the space frame.

        Returns:
            ``(com_T, G)``: the 4x4 CoM transform in the space frame at zero
            configuration, and the 6x6 ``[[I, 0], [0, m I_3]]`` in that frame
            (kg m^2, kg).
        """
        parts = attached if child.inertial is None else [child, *attached]
        frames = [fk[link.name] @ link.inertial.origin.matrix for link in parts]
        masses = np.array([link.inertial.mass for link in parts], dtype=np.float64)
        positions = np.array([frame[:3, 3] for frame in frames])
        total = float(masses.sum())
        com = masses @ positions / total if total > 0 else positions[0]
        R0 = fk[child.name][:3, :3] if child.inertial is None else frames[0][:3, :3]

        inertia = np.zeros((3, 3), dtype=np.float64)
        for link, frame, mass in zip(parts, frames, masses):
            R = R0.T @ frame[:3, :3]
            d = R0.T @ (frame[:3, 3] - com)
            inertia += R @ link.inertial.inertia @ R.T
            inertia += mass * (d @ d * np.eye(3) - np.outer(d, d))

        com_T = np.eye(4, dtype=np.float64)
        com_T[:3, :3] = R0
        com_T[:3, 3] = com
        G = np.zeros((6, 6), dtype=np.float64)
        G[:3, :3] = inertia
        G[3:, 3:] = total * np.eye(3)
        return com_T, G

    @property
    def kinematic_chain(self) -> List[Joint]:
        """Ordered list of joints from root to leaves."""
        if self._kinematic_chain is None:
            self._build_kinematic_structure()
        return self._kinematic_chain

    @property
    def joint_limits(self) -> List[Tuple[float, float]]:
        """Joint limits as list of (lower, upper) tuples."""
        return [self._joint_limit(joint) for joint in self.actuated_joints]

    @staticmethod
    def _joint_limit(joint: Joint) -> Tuple[float, float]:
        limit = joint.limit
        # A continuous joint's <limit> often gives only effort and velocity;
        # the parser's 0 defaults for the missing bounds would lock it at 0.
        if limit and (
            joint.joint_type != JointType.CONTINUOUS or limit.lower < limit.upper
        ):
            return (limit.lower, limit.upper)
        # Default for continuous joints
        return (-np.pi, np.pi)

    @property
    def cfg(self) -> np.ndarray:
        """Current configuration as array."""
        return np.array(
            [self._cfg.get(j.name, 0.0) for j in self.actuated_joints],
            dtype=np.float64,
        )

    @cfg.setter
    def cfg(self, value: Union[np.ndarray, List[float], Dict[str, float]]) -> None:
        """Set current configuration."""
        self.update_cfg(value)

    # ==================== Kinematic Structure ====================

    def _validate_link_graph(self) -> None:
        """Reject joint graphs that are not a forest of trees.

        Every walk over the joints assumes each link has at most one parent
        joint and no cycles. Several roots are still accepted.

        Raises:
            ValueError: A joint names a link that is not defined, a link is the
                child of two joints, or joints form a cycle.
        """
        parent_joint: Dict[str, Joint] = {}
        for joint in self._joints.values():
            for role, link in (("parent", joint.parent), ("child", joint.child)):
                if link not in self._links:
                    raise ValueError(
                        f"Joint '{joint.name}' has {role} link '{link}' "
                        "which is not defined"
                    )
            first = parent_joint.setdefault(joint.child, joint)
            if first is not joint:
                raise ValueError(
                    f"Link '{joint.child}' is the child of more than one "
                    f"joint ('{first.name}' and '{joint.name}'); a URDF "
                    "link graph must be a tree"
                )

        # Each link has at most one parent joint, so walking up from any link
        # either reaches a root or revisits a link, which is a cycle.
        done: set = set()
        for start in parent_joint:
            path: List[Joint] = []
            on_path: Dict[str, int] = {}
            link = start
            while link in parent_joint and link not in done:
                if link in on_path:
                    names = ", ".join(f"'{j.name}'" for j in path[on_path[link] :])
                    raise ValueError(
                        f"Joints form a cycle through link '{link}': {names}"
                    )
                on_path[link] = len(path)
                path.append(parent_joint[link])
                link = parent_joint[link].parent
            done.update(on_path)

    def _build_kinematic_structure(self) -> None:
        """Build kinematic tree structure."""
        if not self._joints:
            # Single link robot
            if self._links:
                self._root_link_name = list(self._links.keys())[0]
                self._root_link_names = [self._root_link_name]
                self._end_link_names = [self._root_link_name]
            self._kinematic_chain = []
            return

        # Find all child links
        child_links = {j.child for j in self._joints.values()}
        parent_links = {j.parent for j in self._joints.values()}

        # Root = parent that is never a child
        root_candidates = parent_links - child_links
        if not root_candidates:
            raise ValueError("URDF has no root link (cyclic structure?)")

        # Allow multiple roots: keep all, choose first as primary for legacy APIs
        # Sorted, not set order: set order varies with PYTHONHASHSEED.
        self._root_link_names = sorted(root_candidates)
        self._root_link_name = self._root_link_names[0]
        if len(self._root_link_names) > 1:
            import warnings

            warnings.warn(
                f"URDF has multiple roots: {self._root_link_names}. "
                "Using the first as primary; all roots will be included in FK.",
                UserWarning,
            )

        # End links = children that are never parents
        all_links = set(self._links.keys())
        self._end_link_names = sorted(all_links - parent_links)
        if not self._end_link_names:
            # All links are parents - find leaves in joint tree
            self._end_link_names = sorted(child_links - parent_links)

        # Build kinematic chain via BFS from root
        chain = []
        visited = set(self._root_link_names)
        queue = list(self._root_link_names)

        # Build parent->joint mapping
        parent_to_joints: Dict[str, List[Joint]] = {}
        for joint in self._joints.values():
            if joint.parent not in parent_to_joints:
                parent_to_joints[joint.parent] = []
            parent_to_joints[joint.parent].append(joint)

        while queue:
            current = queue.pop(0)

            if current in parent_to_joints:
                for joint in parent_to_joints[current]:
                    if joint.child not in visited:
                        chain.append(joint)
                        visited.add(joint.child)
                        queue.append(joint.child)

        self._kinematic_chain = chain

        # Initialize configuration
        for joint in self.actuated_joints:
            if joint.name not in self._cfg:
                self._cfg[joint.name] = 0.0

    # ==================== Configuration ====================

    def update_cfg(
        self, cfg: Union[np.ndarray, List[float], Dict[str, float], None]
    ) -> None:
        """
        Update joint configuration.

        Args:
            cfg: Configuration as dict {joint_name: value}, array, or list
        """
        self._fk_cache.clear()

        if cfg is None:
            return

        if isinstance(cfg, dict):
            self._cfg.update(cfg)
        else:
            cfg_array = np.asarray(cfg, dtype=np.float64).flatten()
            if len(cfg_array) != self.num_actuated_joints:
                raise ValueError(
                    f"Configuration length {len(cfg_array)} != "
                    f"num_actuated_joints {self.num_actuated_joints}"
                )
            for i, joint in enumerate(self.actuated_joints):
                self._cfg[joint.name] = cfg_array[i]

    def _driver(self, joint: Joint) -> Tuple[Optional[str], float, float]:
        """Driver, factor and offset that give a joint's value.

        A mimic joint may follow another one. The driver is None if a chain of
        them ends nowhere or in a circle.
        """
        factor, offset, seen = 1.0, 0.0, set()
        while joint.mimic:
            offset += factor * joint.mimic.offset
            factor *= joint.mimic.multiplier
            seen.add(joint.name)
            source = self._joints.get(joint.mimic.joint)
            if source is None or source.name in seen:
                return None, factor, offset
            joint = source
        return joint.name, factor, offset

    def _get_joint_cfg(self, joint: Joint) -> float:
        """Get configuration value for a joint, handling mimic joints."""
        driver, factor, offset = self._driver(joint)
        return self._cfg.get(driver, 0.0) * factor + offset

    # ==================== Forward Kinematics ====================

    def link_fk(
        self,
        cfg: Union[np.ndarray, List[float], Dict[str, float], None] = None,
        links: Optional[List[str]] = None,
        use_names: bool = False,
    ) -> Union[Dict[Link, np.ndarray], Dict[str, np.ndarray]]:
        """
        Compute forward kinematics for links.

        Args:
            cfg: Joint configuration (uses current if None)
            links: Specific link names to compute (None = all)
            use_names: Return dict with string keys instead of Link keys

        Returns:
            Dict mapping links (or link names) to 4x4 transformation matrices
        """
        if cfg is not None:
            self.update_cfg(cfg)

        # Compute transforms for all links (support multi-root)
        transforms: Dict[str, np.ndarray] = {
            root: np.eye(4, dtype=np.float64) for root in self._root_link_names
        }

        for joint in self._kinematic_chain:
            parent_T = transforms.get(joint.parent, np.eye(4, dtype=np.float64))
            q = self._get_joint_cfg(joint)
            joint_T = joint.get_child_pose(q)
            transforms[joint.child] = parent_T @ joint_T

        # Filter if specific links requested
        if links is not None:
            transforms = {k: v for k, v in transforms.items() if k in links}

        if use_names:
            return transforms
        else:
            return OrderedDict(
                (self._links[name], T)
                for name, T in transforms.items()
                if name in self._links
            )

    def link_fk_batch(
        self,
        cfgs: np.ndarray,
        links: Optional[List[str]] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Batch compute forward kinematics for multiple configurations.

        Optimized vectorized implementation.

        Args:
            cfgs: Array of configurations (N, num_dofs)
            links: Specific link names to compute (None = all)

        Returns:
            Dict mapping link names to (N, 4, 4) transformation arrays
        """
        cfgs = np.asarray(cfgs, dtype=np.float64)
        if cfgs.ndim == 1:
            cfgs = cfgs.reshape(1, -1)

        n_cfgs = cfgs.shape[0]

        if cfgs.shape[1] != self.num_actuated_joints:
            raise ValueError(
                f"Configuration columns {cfgs.shape[1]} != "
                f"num_actuated_joints {self.num_actuated_joints}"
            )

        # Build joint name to column index mapping
        joint_idx = {j.name: i for i, j in enumerate(self.actuated_joints)}

        # Initialize transforms for each root (multi-root support)
        transforms: Dict[str, np.ndarray] = {
            root: np.tile(np.eye(4), (n_cfgs, 1, 1)) for root in self._root_link_names
        }

        for joint in self._kinematic_chain:
            parent_T = transforms.get(joint.parent, np.tile(np.eye(4), (n_cfgs, 1, 1)))

            # Get configuration for this joint
            driver, factor, offset = self._driver(joint)
            if driver in joint_idx:
                q = cfgs[:, joint_idx[driver]] * factor + offset
            else:
                q = np.full(n_cfgs, offset, dtype=np.float64)

            joint_T = joint.get_child_poses_batch(q)
            transforms[joint.child] = np.matmul(parent_T, joint_T)

        # Filter if specific links requested
        if links is not None:
            transforms = {k: v for k, v in transforms.items() if k in links}

        return transforms

    def get_transform(
        self,
        frame_to: str,
        frame_from: str = "world",
        cfg: Optional[Union[np.ndarray, Dict[str, float]]] = None,
    ) -> np.ndarray:
        """
        Get transform between two frames.

        Args:
            frame_to: Target frame (link name)
            frame_from: Source frame (link name or "world")
            cfg: Joint configuration

        Returns:
            4x4 transformation matrix from frame_from to frame_to
        """
        fk = self.link_fk(cfg, use_names=True)

        if frame_to not in fk:
            raise ValueError(f"Unknown frame: {frame_to}")

        T_to = fk[frame_to]

        if frame_from == "world":
            return T_to

        if frame_from not in fk:
            raise ValueError(f"Unknown frame: {frame_from}")

        T_from = fk[frame_from]
        return np.linalg.inv(T_from) @ T_to

    # ==================== ManipulaPy Integration ====================

    def extract_screw_axes(
        self, tip_link: Optional[str] = None, *, strict: bool = False
    ) -> Dict[str, np.ndarray]:
        """
        Extract screw axis parameters for ManipulaPy.

        Only the actuated, non-mimic joints on the chain from the primary root
        to the tip become columns, in chain order. Joints on other branches
        (e.g. a Panda's finger joints when the tip is panda_grasptarget) are
        excluded, so every per-joint output has one entry per chain joint.

        With the default tip, ``G_list`` and ``Mlist_per_link`` of the last
        joint also include a gripper behind it, as it stands with all joints at
        0. With an explicit ``tip_link`` links behind other moving joints are
        left out.

        Args:
            tip_link: Optional link name to use as end-effector. Defaults to
                ``end_effector_link`` (see its docstring for the rule).
            strict: Reject a default tip behind a mimic joint instead of
                warning. This conversion does not require inertial data.

        Returns:
            Dict with keys: M, S_list, B_list, G_list, omega_list, r_list,
            joint_limits, Mlist_per_link, joint_names (chain joint names, in
            column order)

        Mimic joints have no column. An explicit ``tip_link`` behind a mimic
        joint is rejected. The default tip avoids mimic chains where it can;
        otherwise the default behavior is to warn and hold the mimic joints
        at their home positions (see ``end_effector_link``).

        Raises:
            ValueError: if the robot has no actuated joints, or ``tip_link``
                is unknown, unreachable from the root, has no actuated joint
                on its chain, or has a mimic joint on its chain.
        """
        return self._extract_screw_axes(tip_link, strict=strict)

    def _extract_screw_axes(
        self,
        tip_link: Optional[str] = None,
        *,
        strict: bool = False,
        for_dynamics: bool = False,
        stacklevel: int = 3,
    ) -> Dict[str, np.ndarray]:
        """Check the selected chain before computing FK for dynamics callers."""
        from ..backend import get_backend
        from ..utils import adjoint_transform

        if not self.actuated_joints:
            raise ValueError("No actuated joints found")

        # End-effector selectable; the chain to it defines the columns
        ee_link = self.end_effector_link.name if tip_link is None else tip_link
        allow_mimic = tip_link is None and not strict
        actuated = self._actuated_chain(ee_link, allow_mimic=allow_mimic)
        if allow_mimic:
            mimics = self._mimic_joints(self._links[ee_link])
            if mimics:
                import warnings

                warnings.warn(
                    f"Default end effector '{ee_link}' depends on "
                    f"{self._describe_mimics(mimics)}; the screw-axis model "
                    "holds mimic joints at 0 driver displacement, so kinematics "
                    "and dynamics past them are wrong. Pass tip_link to select "
                    "a link whose chain has no mimic joints or use link_fk "
                    "for native kinematics.",
                    UserWarning,
                    stacklevel=stacklevel,
                )
        n = len(actuated)
        # The default tip stops before a gripper; the last body carries it, as it
        # stands at home. An explicit tip leaves the joints behind it out.
        carrier = actuated[-1].child
        carried_links: List[str] = []
        if tip_link is None:
            body = {carrier, *self._fixed_descendants(carrier)}
            for base in self._grippers():
                if base not in body:
                    continue
                carried_links += [
                    joint.child
                    for joint in self._joints_behind(base)
                    if joint.child not in body
                ]
        if for_dynamics:
            self._check_dynamics(
                [joint.name for joint in actuated], carried_links, strict, stacklevel
            )

        # Compute FK at home position (all zeros)
        home_cfg = {j.name: 0.0 for j in self.actuated_joints}
        fk = self.link_fk(home_cfg, use_names=True)
        M = fk[ee_link].copy()

        # Extract screw axes in space frame
        S_list = np.zeros((6, n), dtype=np.float64)
        omega_list = np.zeros((3, n), dtype=np.float64)
        r_list = np.zeros((3, n), dtype=np.float64)
        G_list = []
        Mlist_per_link = []  # New: per-link CoM transform in zero config

        for i, joint in enumerate(actuated):
            if joint.joint_type in (JointType.PLANAR, JointType.FLOATING):
                raise ValueError(
                    f"Joint '{joint.name}' is {joint.joint_type.name.lower()}, "
                    "which is not supported for SerialManipulator conversion. "
                    "Select a different tip or exclude planar/floating joints."
                )
            # Get joint position in world frame
            parent_T = fk[joint.parent]
            joint_T = parent_T @ joint.origin.matrix

            # Joint axis in world frame
            w = joint_T[:3, :3] @ joint.axis
            w = w / np.linalg.norm(w)

            # Point on joint axis
            p = joint_T[:3, 3]

            # Compute screw axis
            if joint.joint_type in (JointType.REVOLUTE, JointType.CONTINUOUS):
                # Revolute: S = [w; -w x p]
                v = -np.cross(w, p)
                S_list[:3, i] = w
                S_list[3:, i] = v
            else:
                # Prismatic: S = [0; v]
                S_list[:3, i] = 0
                S_list[3:, i] = w

            omega_list[:, i] = w
            r_list[:, i] = p

            # Spatial inertia
            # Per-link CoM transform in Zero config (for mass matrix)
            child_link = self._links[joint.child]
            child_link_T = fk[joint.child]  # link frame in zero config
            # Links fixed below the child (a tool, a flange, a payload) move
            # with it, so their inertia belongs to this joint's body.
            names = self._fixed_descendants(joint.child)
            if i == n - 1:
                names += carried_links
            attached = [
                self._links[name]
                for name in names
                if self._links[name].inertial is not None
            ]
            if attached:
                com_T, G = self._merged_inertia(child_link, attached, fk)
                Mlist_per_link.append(com_T)
                G_list.append(G)
                continue
            if child_link.inertial and child_link.inertial.origin is not None:
                # CoM offset within link frame
                com_local = child_link.inertial.origin.matrix
                Mlist_per_link.append(child_link_T @ com_local)
            else:
                Mlist_per_link.append(child_link_T.copy())

            # The dynamics evaluate G_k in the CoM frame Mlist_per_link[k]
            # (inertial origin xyz + rpy), so use the URDF tensor as given
            # there, not the parallel-axis shift to the link origin.
            if child_link.inertial:
                G_list.append(child_link.inertial.spatial_inertia_at_com)
            else:
                G_list.append(np.eye(6, dtype=np.float64))

        # Body-frame screw axes: B = Ad(M^-1) * S
        M_inv = np.linalg.inv(M)
        # The result has the active backend's array type; URDF data stays NumPy.
        Ad_M_inv = get_backend().to_numpy(adjoint_transform(M_inv))
        B_list = Ad_M_inv @ S_list

        return {
            "M": M,
            "S_list": S_list,
            "B_list": B_list,
            "G_list": G_list,
            "omega_list": omega_list,
            "r_list": r_list,
            "joint_limits": [self._joint_limit(j) for j in actuated],
            "Mlist_per_link": Mlist_per_link,
            "joint_names": [j.name for j in actuated],
        }

    def to_serial_manipulator(
        self, tip_link: Optional[str] = None, *, strict: bool = False
    ) -> "SerialManipulator":
        """
        Convert to ManipulaPy SerialManipulator.

        Args:
            tip_link: Optional link name to use as end-effector. Defaults to
                ``end_effector_link`` (see its docstring for the rule).
            strict: Reject a default tip behind a mimic joint instead of warning.

        Returns:
            SerialManipulator instance ready for IK/FK
        """
        from ..kinematics import SerialManipulator
        from ..utils import extract_omega_list

        params = self._extract_screw_axes(tip_link, strict=strict)

        return SerialManipulator(
            M_list=params["M"],
            omega_list=extract_omega_list(params["S_list"]),
            S_list=params["S_list"],
            B_list=params["B_list"],
            G_list=params["G_list"],
            joint_limits=params["joint_limits"],
        )

    def validate_physics(
        self,
        expected_mass: Optional[float] = None,
        mass_tolerance: float = 0.1,
        check_meshes: bool = True,
        *,
        load_collision_meshes: bool = False,
        check_model: bool = False,
    ) -> PhysicsValidationResult:
        """Check the whole robot. No model is constructed by default.

        Args:
            expected_mass: Optional reference mass in kg, including the base
                and all attachments represented in this model.
            mass_tolerance: Relative tolerance for the reference mass.
            check_meshes: Check that referenced mesh files exist.
            load_collision_meshes: Also load collision meshes and check
                their convex hulls, their size against the mass data, and
                the home pose for collisions. Requires ``check_meshes=True``.
            check_model: Also compare the default serial model at fixed joint
                positions with references computed from the URDF alone.

        Returns:
            A report with issues and separate readiness checks for
            kinematics, dynamics and simulation.
        """
        return validate_physics(
            self,
            expected_mass=expected_mass,
            mass_tolerance=mass_tolerance,
            check_meshes=check_meshes,
            load_collision_meshes=load_collision_meshes,
            check_model=check_model,
        )

    def _check_dynamics(
        self,
        joint_names: List[str],
        carried_links: List[str],
        strict: bool,
        stacklevel: int,
    ) -> None:
        """Validate only the bodies used by the selected screw-axis chain."""
        report = validate_physics(self, check_meshes=False, joint_names=joint_names)
        # Like a fixed attachment: its place and mass data have to be sound.
        for joint in self._kinematic_chain:
            if joint.child in carried_links:
                _check_joint(joint, self._joints, report)
                _check_link(self._links[joint.child], report)
        errors = report.dynamics_errors
        if not errors:
            return

        details = " ".join(str(issue) for issue in errors)
        message = f"Dynamics of '{self.name}' are not reliable. {details}"
        if strict or any(
            issue.code
            in {"invalid_inertial", "invalid_axis", "invalid_origin", "invalid_mimic"}
            for issue in errors
        ):
            raise ValueError(message)

        import warnings

        if any(issue.code == "massless_body" for issue in errors):
            message += (
                " For a moving body without any <inertial> block, "
                "1 kg at the joint is assumed."
            )
        warnings.warn(
            message + " Do not send torques computed from it to a robot. "
            "Kinematics are not affected.",
            UserWarning,
            stacklevel=stacklevel + 1,
        )

    def to_manipulator_dynamics(
        self, tip_link: Optional[str] = None, *, strict: bool = False
    ) -> "ManipulatorDynamics":
        """
        Convert to ManipulaPy ManipulatorDynamics.

        Args:
            tip_link: Optional end effector on a chain without mimic joints.
            strict: Reject default tips behind mimic joints. Also raise
                instead of warning if a moving body on the selected
                chain lacks mass or has missing or impossible inertia. Fixed
                attachments are included in their moving body's checks.

        Returns:
            ManipulatorDynamics instance ready for dynamics computation.

        Raises:
            ValueError: If a mass is negative, mass data is nonfinite, joint
                geometry is invalid, or the strict checks fail.
        """
        from ..dynamics import ManipulatorDynamics
        from ..utils import extract_omega_list, extract_r_list

        params = self._extract_screw_axes(tip_link, strict=strict, for_dynamics=True)

        return ManipulatorDynamics(
            M_list=params["M"],
            omega_list=extract_omega_list(params["S_list"]),
            r_list=extract_r_list(params["S_list"]),
            b_list=None,
            S_list=params["S_list"],
            B_list=params["B_list"],
            Glist=params["G_list"],
            # G_list holds each inertia in its CoM frame; without these frames
            # the dynamics fall back to the link-origin path and lose the
            # CoM offsets.
            Mlist_per_link=params["Mlist_per_link"],
        )

    # ==================== Visualization ====================

    def show(
        self,
        cfg: Optional[Union[np.ndarray, Dict[str, float]]] = None,
        use_collision: bool = False,
    ) -> None:
        """
        Visualize the robot.

        Args:
            cfg: Joint configuration
            use_collision: Show collision geometry instead of visual
        """
        from .visualization import show_robot

        show_robot(self, cfg, use_collision)

    def animate(
        self,
        cfg_trajectory: Union[Dict[str, np.ndarray], np.ndarray],
        loop_time: float = 3.0,
        use_collision: bool = False,
    ) -> None:
        """
        Animate robot along trajectory.

        Args:
            cfg_trajectory: Joint trajectories {joint_name: array} or (N, DOF) array
            loop_time: Animation duration in seconds
            use_collision: Use collision geometry
        """
        from .visualization import animate_robot

        animate_robot(self, cfg_trajectory, loop_time, use_collision)

    # ==================== Utilities ====================

    def get_link(self, name: str) -> Optional[Link]:
        """Get link by name."""
        return self._links.get(name)

    def get_joint(self, name: str) -> Optional[Joint]:
        """Get joint by name."""
        return self._joints.get(name)

    def get_chain(self, root: str, tip: str) -> List[Joint]:
        """
        Get joint chain between two links.

        Args:
            root: Root link name
            tip: Tip link name

        Returns:
            List of joints from root to tip
        """
        # Build child->parent mapping
        child_to_joint = {j.child: j for j in self._joints.values()}

        chain = []
        current = tip

        while current != root:
            if current not in child_to_joint:
                raise ValueError(f"No path from {root} to {tip}")

            joint = child_to_joint[current]
            chain.append(joint)
            current = joint.parent

        return list(reversed(chain))

    def copy(self) -> "URDF":
        """Create a deep copy of the URDF."""
        import copy

        return copy.deepcopy(self)

    def __repr__(self) -> str:
        """Return a compact debug representation."""
        return (
            f"URDF(name='{self.name}', "
            f"links={len(self._links)}, "
            f"joints={len(self._joints)}, "
            f"dofs={self.num_dofs})"
        )

    def __str__(self) -> str:
        """Return a human-readable URDF summary."""
        lines = [
            f"URDF: {self.name}",
            f"  Links: {len(self._links)}",
            f"  Joints: {len(self._joints)}",
            f"  Actuated DOFs: {self.num_dofs}",
            f"  Root link: {self._root_link_name}",
            f"  End links: {self._end_link_names}",
        ]
        return "\n".join(lines)
