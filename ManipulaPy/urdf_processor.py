#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
URDF Processor Module - ManipulaPy

This module provides comprehensive URDF (Unified Robot Description Format) processing
capabilities including conversion to SerialManipulator objects, extraction of kinematic
and dynamic parameters, and integration with PyBullet for simulation and visualization.

The processor uses the native ManipulaPy URDF parser which provides:
- NumPy 2.0+ compatibility
- Direct SerialManipulator/ManipulatorDynamics conversion
- Batch forward kinematics support
- Multi-robot scene management
- URDF modification and calibration

Copyright (c) 2025 Mohamed Aboelnasr

This file is part of ManipulaPy.

ManipulaPy is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

ManipulaPy is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License
along with ManipulaPy. If not, see <https://www.gnu.org/licenses/>.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

# PyBullet is optional - only needed for PyBullet-based joint limits
try:
    import pybullet as p
    import pybullet_data

    PYBULLET_AVAILABLE = True
except ImportError:
    PYBULLET_AVAILABLE = False
    p = None
    pybullet_data = None

from . import utils
from .dynamics import ManipulatorDynamics
from .kinematics import SerialManipulator
from .urdf import URDF, Scene, URDFModifier, validate_urdf
from .urdf._pybullet import load_urdf


class URDFToSerialManipulator:
    """
    A class to convert URDF files to SerialManipulator objects and simulate them using PyBullet.

    Supports multiple URDF parser backends:
        - "builtin": Native ManipulaPy parser (NumPy 2.0 compatible, default)
        - "pybullet": PyBullet-based parser (requires pybullet)

    Features:
        - Direct conversion to SerialManipulator and ManipulatorDynamics
        - Forward kinematics (single and batch)
        - URDF validation
        - Optional PyBullet joint limit extraction
        - Visualization and animation

    Example:
        >>> processor = URDFToSerialManipulator("robot.urdf")
        >>> manipulator = processor.serial_manipulator
        >>> T_ee = manipulator.forward_kinematics([0, 0, 0, 0, 0, 0])

        >>> # Batch FK for trajectory
        >>> # Configurations are always the screw-axis chain vector:
        >>> # num_dofs values in joint_names order (robot_data["joint_names"]).
        >>> configs = np.random.uniform(-np.pi, np.pi, (100, 6))
        >>> transforms = processor.batch_forward_kinematics(configs)
    """

    def __init__(
        self,
        urdf_name: Union[str, Path],
        use_pybullet_limits: bool = False,
        backend: str = "builtin",
        load_meshes: bool = False,
        validate: bool = False,
        *,
        strict: bool = False,
        tip_link: Optional[str] = None,
    ) -> None:
        """
        Initializes the object with the given urdf_name.

        Parameters:
            urdf_name (str | Path): Path to the URDF file.
            use_pybullet_limits (bool): Whether to override URDF limits with PyBullet's.
                                        Default False (use URDF limits directly).
            backend (str): Parser backend - "builtin" (default) or "pybullet"
            load_meshes (bool): Whether to load mesh geometry. Default False.
            validate (bool): Whether to validate URDF structure. Default False.
            strict (bool): Reject a default tip behind mimic joints and
                unreliable mass and inertia data on the dynamics chain.
                Independent of structural validation. Default False.
            tip_link (str): Select an explicit end effector whose chain has
                no mimic joints. Defaults to the robot's end effector.
        """
        self.urdf_name = str(urdf_name)
        self.backend = backend
        self._tip_link = tip_link
        self._strict = strict
        self.robot = URDF.load(urdf_name, backend=backend, load_meshes=load_meshes)

        # Optionally validate
        if validate:
            result = validate_urdf(self.robot)
            if not result.valid:
                import warnings

                warnings.warn(
                    f"URDF validation issues: {[str(i) for i in result.issues]}",
                    UserWarning,
                )

        # 1. Load URDF data (Slist, Blist, M, etc.) using native parser
        self.robot_data = self._extract_robot_data()

        # 2. Optionally retrieve limits from PyBullet and override. Step 1
        # already set the URDF limits of the chain joints (one per screw
        # column); robot.joint_limits would add joints on other branches.
        if use_pybullet_limits:
            if not PYBULLET_AVAILABLE:
                import warnings

                warnings.warn(
                    "PyBullet not available, using URDF joint limits instead.",
                    UserWarning,
                )
            else:
                pyb_joint_limits = self._get_joint_limits_from_pybullet()
                self.robot_data["joint_limits"] = pyb_joint_limits

        # 3. Create SerialManipulator and dynamics
        self.serial_manipulator = self.initialize_serial_manipulator()
        self.dynamics = self.initialize_manipulator_dynamics()

    @staticmethod
    def transform_to_xyz(T: np.ndarray) -> np.ndarray:
        """
        Extracts the XYZ position from a 4x4 transformation matrix.
        Returns a 3-element NumPy array (x, y, z).
        """
        return np.array(T[0:3, 3])

    @staticmethod
    def get_link(robot: URDF, link_name: str) -> Any:
        """
        Given a robot URDF and a link name, returns the link associated with that name.
        Returns None if not found.
        """
        return robot.get_link(link_name)

    @staticmethod
    def w_p_to_slist(w: np.ndarray, p: np.ndarray, robot_dof: int) -> np.ndarray:
        """
        Convert angular velocity (w) and position (p) vectors into screw axes (Slist).
        Slist has shape (6, robot_dof).
        """
        Slist = []
        for i in range(robot_dof):
            w_ = w[i]
            p_ = p[i]
            v_ = np.cross(-1 * w_, p_)
            Slist.append([w_[0], w_[1], w_[2], v_[0], v_[1], v_[2]])
        return np.transpose(Slist)

    def _extract_robot_data(self) -> Dict[str, Any]:
        """
        Extract kinematic/dynamic parameters from the loaded URDF.

        Uses the native parser's extract_screw_axes() method which provides:
          - Home position matrix M
          - Slist (space-frame screw axes)
          - Blist (body-frame screw axes)
          - Glist (inertia/mass)
          - DOF count

        Returns:
            dict: Robot kinematic/dynamic parameters
        """
        # Use native parser's screw axis extraction
        params = self.robot._extract_screw_axes(
            self._tip_link, strict=self._strict, for_dynamics=True, stacklevel=4
        )

        return {
            "M": params["M"],
            "omega_list": params["S_list"][:3, :],
            "Slist": params["S_list"],
            "Blist": params["B_list"],
            "Glist": params["G_list"],
            "actuated_joints_num": len(params["joint_names"]),
            "joint_names": params["joint_names"],
            "joint_limits": params["joint_limits"],
            "Mlist_per_link": params.get("Mlist_per_link"),
        }

    def load_urdf(self, urdf_name: str) -> Dict[str, Any]:
        """
        Load the URDF file and extract the necessary info for the robot model.

        DEPRECATED: Use _extract_robot_data() instead. This method is kept for
        backward compatibility but now delegates to the native parser.

        Parameters:
            urdf_name (str): Path to URDF file (ignored, uses self.robot)

        Returns:
            dict: Robot kinematic/dynamic parameters
        """
        import warnings

        warnings.warn(
            "load_urdf() is deprecated. Use _extract_robot_data() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._extract_robot_data()

    def _get_joint_limits_from_pybullet(self) -> List[Tuple[float, float]]:
        """
        Connect to PyBullet (in DIRECT mode, so no GUI),
        load the URDF, and retrieve the limits of the screw-axis chain joints.

        Limits are matched to ``robot_data["joint_names"]`` by joint name, so
        joints on other branches and mimic joints are ignored. A chain joint
        PyBullet does not report keeps its URDF limit.

        Returns:
            List of (lower, upper) tuples, one per screw-axis column, in
            column order.

        Raises:
            RuntimeError: If PyBullet is not available.
        """
        if not PYBULLET_AVAILABLE:
            raise RuntimeError(
                "PyBullet not available. Install with: pip install pybullet"
            )

        # Connect in DIRECT mode so we don't open a GUI
        cid = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        try:
            # Load the URDF in PyBullet
            robot_id = load_urdf(p, self.urdf_name, useFixedBase=True)

            limits_by_name = {}

            total_joints = p.getNumJoints(robot_id)
            for i in range(total_joints):
                joint_info = p.getJointInfo(robot_id, i)
                joint_type = joint_info[2]  # e.g. p.JOINT_REVOLUTE, p.JOINT_FIXED, etc.
                if joint_type == p.JOINT_REVOLUTE or joint_type == p.JOINT_PRISMATIC:
                    lower_limit = joint_info[8]
                    upper_limit = joint_info[9]
                    # If invalid (e.g., continuous), set to (-π, π)
                    if lower_limit > upper_limit:
                        lower_limit = -np.pi
                        upper_limit = np.pi
                    limits_by_name[joint_info[1].decode()] = (lower_limit, upper_limit)

        finally:
            p.disconnect(cid)

        return [
            limits_by_name.get(name, urdf_limit)
            for name, urdf_limit in zip(
                self.robot_data["joint_names"], self.robot_data["joint_limits"]
            )
        ]

    def initialize_serial_manipulator(self) -> SerialManipulator:
        """
        Initializes a SerialManipulator object using the extracted URDF data.
        Overwrites the example joint limits with PyBullet-based ones if available.
        """
        data = self.robot_data

        # If we previously stored them from PyBullet, e.g. data["joint_limits"],
        # use them. Otherwise default to e.g. (-π, π).
        if "joint_limits" in data:
            jlimits = data["joint_limits"]
        else:
            jlimits = [(-np.pi, np.pi)] * data["actuated_joints_num"]

        return SerialManipulator(
            M_list=data["M"],
            omega_list=data["omega_list"],
            S_list=data["Slist"],
            B_list=data["Blist"],
            G_list=data["Glist"],
            joint_limits=jlimits,
        )

    def initialize_manipulator_dynamics(self) -> ManipulatorDynamics:
        """
        Initializes the ManipulatorDynamics object using the extracted URDF data.
        """
        data = self.robot_data
        self.manipulator_dynamics = ManipulatorDynamics(
            M_list=data["M"],
            omega_list=data["omega_list"],
            r_list=utils.extract_r_list(data["Slist"]),
            b_list=None,  # If needed, define or extract from URDF
            S_list=data["Slist"],
            B_list=data["Blist"],
            Glist=data["Glist"],
            Mlist_per_link=data.get("Mlist_per_link"),  # ← ADD THIS LINE
        )
        return self.manipulator_dynamics

    def _robot_cfgs(self, cfgs: Union[np.ndarray, List[float]]) -> np.ndarray:
        """
        Expand chain configurations to whole-robot configurations.

        Columns are matched by joint name; actuated joints off the chain
        (other branches) are set to 0.

        Parameters:
            cfgs: (num_dofs,) or (N, num_dofs) chain configuration(s)

        Returns:
            (N, robot.num_dofs) array in robot.actuated_joint_names order
        """
        cfgs = np.atleast_2d(np.asarray(cfgs, dtype=np.float64))
        if cfgs.ndim != 2 or cfgs.shape[1] != self.num_dofs:
            raise ValueError(
                f"Expected configurations with {self.num_dofs} columns "
                f"({self.joint_names}), got shape {cfgs.shape}"
            )
        robot_names = self.robot.actuated_joint_names
        full = np.zeros((cfgs.shape[0], len(robot_names)), dtype=np.float64)
        full[:, [robot_names.index(name) for name in self.joint_names]] = cfgs
        return full

    def _robot_cfg(
        self, cfg: Optional[Union[np.ndarray, List[float], Dict[str, float]]]
    ) -> Optional[Union[np.ndarray, Dict[str, float]]]:
        """Map one chain configuration to a whole-robot one; dicts/None pass."""
        if cfg is None or isinstance(cfg, dict):
            return cfg
        return self._robot_cfgs(cfg)[0]

    def visualize_robot(
        self, cfg: Optional[Union[np.ndarray, Dict[str, Any]]] = None
    ) -> None:
        """
        Visualizes the URDF model.

        Parameters:
            cfg: Optional joint configuration: (num_dofs,) chain array, or
                dict {joint_name: value}
        """
        self.robot.show(cfg=self._robot_cfg(cfg))

    def visualize_trajectory(
        self,
        cfg_trajectory: Optional[Union[np.ndarray, Dict[str, np.ndarray]]] = None,
        loop_time: float = 3.0,
        use_collision: bool = False,
    ) -> None:
        """
        Animate robot along a trajectory.

        Parameters:
            cfg_trajectory: Joint trajectories as (N, num_dofs) chain array or
                dict {joint_name: array} over all actuated joints
            loop_time: Animation duration in seconds
            use_collision: Use collision geometry instead of visual
        """
        actuated_joints = self.robot.actuated_joints

        # If a NumPy array, convert to a dictionary of joint_name -> configurations
        if cfg_trajectory is not None:
            if isinstance(cfg_trajectory, np.ndarray):
                expected_columns = self.num_dofs
                if cfg_trajectory.shape[1] != expected_columns:
                    raise ValueError(
                        f"Expected cfg_trajectory with {expected_columns} cols, got {cfg_trajectory.shape[1]}"
                    )
                # Joints off the chain are absent and animate at 0.
                cfg_trajectory = {
                    name: cfg_trajectory[:, i]
                    for i, name in enumerate(self.joint_names)
                }
            elif isinstance(cfg_trajectory, dict):
                if len(cfg_trajectory) != len(actuated_joints):
                    raise ValueError(
                        f"Expected {len(actuated_joints)} keys in cfg_trajectory, got {len(cfg_trajectory)}"
                    )
            else:
                raise TypeError(
                    "cfg_trajectory must be a numpy array or dict {joint_name: array([...])}."
                )
        else:
            # Default small motion
            cfg_trajectory = {joint.name: [0, np.pi / 2] for joint in actuated_joints}

        self.robot.animate(
            cfg_trajectory=cfg_trajectory,
            loop_time=loop_time,
            use_collision=use_collision,
        )

    def print_joint_info(self) -> Dict[str, Union[int, List[str]]]:
        """
        Returns the joint names instead of printing them to console.

        Returns:
            dict: Contains 'num_joints' and 'joint_names'
        """
        joint_names = [joint.name for joint in self.robot.joints]
        return {"num_joints": len(joint_names), "joint_names": joint_names}

    def get_serial_manipulator(self) -> SerialManipulator:
        """
        Get SerialManipulator directly from native URDF parser.

        This is a convenience method that uses the native parser's
        to_serial_manipulator() method directly.

        Returns:
            SerialManipulator instance
        """
        return self.robot.to_serial_manipulator(self._tip_link, strict=self._strict)

    def get_manipulator_dynamics(self) -> ManipulatorDynamics:
        """
        Get ManipulatorDynamics directly from native URDF parser.

        This is a convenience method that uses the native parser's
        to_manipulator_dynamics() method directly.

        Returns:
            ManipulatorDynamics instance
        """
        return self.robot.to_manipulator_dynamics(self._tip_link, strict=self._strict)

    # ==================== New Methods for Enhanced Functionality ====================

    def forward_kinematics(
        self,
        cfg: Union[np.ndarray, List[float]],
        frame: str = "space",
    ) -> np.ndarray:
        """
        Compute forward kinematics using SerialManipulator.

        Parameters:
            cfg: Joint configuration array
            frame: Reference frame ("space" or "body")

        Returns:
            4x4 transformation matrix of end-effector
        """
        return self.serial_manipulator.forward_kinematics(cfg, frame=frame)

    def link_fk(
        self,
        cfg: Optional[Union[np.ndarray, List[float], Dict[str, float]]] = None,
        use_names: bool = True,
    ) -> Dict[str, np.ndarray]:
        """
        Compute forward kinematics for all links using native URDF parser.

        This is faster for getting transforms of all links, not just end-effector.

        Parameters:
            cfg: (num_dofs,) chain configuration (joints off the chain at 0),
                dict {joint_name: value}, or None (uses current config)
            use_names: Return dict with string keys (always True for compatibility)

        Returns:
            Dict mapping link names to 4x4 transformation matrices
        """
        return self.robot.link_fk(self._robot_cfg(cfg), use_names=use_names)

    def batch_forward_kinematics(
        self,
        cfgs: np.ndarray,
        link_name: Optional[str] = None,
    ) -> Union[np.ndarray, Dict[str, np.ndarray]]:
        """
        Compute forward kinematics for multiple configurations (vectorized).

        This is 50x+ faster than calling forward_kinematics in a loop.

        Parameters:
            cfgs: Chain configurations with shape (N, num_dofs), columns in
                joint_names order; joints off the chain are held at 0
            link_name: If provided, return only transforms for this link.
                       If None, return transforms for all links.

        Returns:
            If link_name is provided: (N, 4, 4) array of transforms
            If link_name is None: Dict mapping link names to (N, 4, 4) arrays

        Example:
            >>> configs = np.random.uniform(-np.pi, np.pi, (100, 6))
            >>> ee_transforms = processor.batch_forward_kinematics(configs, "ee_link")
            >>> all_transforms = processor.batch_forward_kinematics(configs)
        """
        batch_fk = self.robot.link_fk_batch(self._robot_cfgs(cfgs))

        if link_name is not None:
            if link_name not in batch_fk:
                raise ValueError(
                    f"Unknown link: {link_name}. Available: {list(batch_fk.keys())}"
                )
            return batch_fk[link_name]

        return batch_fk

    def get_end_effector_transforms(self, cfgs: np.ndarray) -> np.ndarray:
        """
        Get end-effector transforms for multiple configurations.

        Convenience method for batch FK of end-effector only.

        Parameters:
            cfgs: Array of configurations with shape (N, num_dofs)

        Returns:
            (N, 4, 4) array of end-effector transforms
        """
        return self.batch_forward_kinematics(cfgs, link_name=self.end_effector_name)

    def jacobian(
        self,
        cfg: Union[np.ndarray, List[float]],
        frame: str = "space",
    ) -> np.ndarray:
        """
        Compute the Jacobian matrix at given configuration.

        Parameters:
            cfg: Joint configuration array
            frame: Reference frame ("space" or "body")

        Returns:
            6xN Jacobian matrix
        """
        return self.serial_manipulator.jacobian(cfg, frame=frame)

    def inverse_kinematics(
        self,
        T_desired: np.ndarray,
        initial_guess: Optional[np.ndarray] = None,
        method: str = "robust",
        **kwargs: Any,
    ) -> Tuple[np.ndarray, bool, int]:
        """
        Compute inverse kinematics to reach desired pose.

        Parameters:
            T_desired: Desired 4x4 transformation matrix
            initial_guess: Starting joint configuration (None = zeros)
            method: IK method - "robust" (default), "smart", or "iterative"
            **kwargs: Additional arguments passed to IK solver

        Returns:
            Tuple of (theta, success, iterations)
        """
        if initial_guess is None:
            initial_guess = np.zeros(self.num_dofs)

        if method == "robust":
            theta, success, iters, _ = (
                self.serial_manipulator.robust_inverse_kinematics(T_desired, **kwargs)
            )
            return theta, success, iters
        elif method == "smart":
            return self.serial_manipulator.smart_inverse_kinematics(T_desired, **kwargs)
        else:  # iterative
            return self.serial_manipulator.iterative_inverse_kinematics(
                T_desired, initial_guess, **kwargs
            )

    @property
    def num_dofs(self) -> int:
        """Number of screw-axis chain joints (Slist columns).

        Joints on other branches are excluded; this is the length of every
        configuration vector the processor accepts.
        """
        return len(self.robot_data["joint_names"])

    @property
    def joint_names(self) -> List[str]:
        """Names of the screw-axis chain joints, in configuration order."""
        return self.robot_data["joint_names"]

    @property
    def link_names(self) -> List[str]:
        """Names of all links."""
        return [link.name for link in self.robot.links]

    @property
    def end_effector_name(self) -> str:
        """Name of the end-effector link."""
        if self._tip_link is not None:
            return self._tip_link
        return self.robot.end_effector_link.name

    @property
    def joint_limits_array(self) -> np.ndarray:
        """
        Joint limits as (N, 2) array.

        Returns:
            Array with shape (num_dofs, 2) where [:, 0] is lower and [:, 1] is upper,
            rows in joint_names order
        """
        return np.array(self.robot_data["joint_limits"])

    def get_torque_limits(self) -> np.ndarray:
        """
        Symmetric actuator limits from the URDF ``<limit effort>`` values.

        Opt-in: pass the result as ``torque_limits`` to a controller such as
        ``MPCController``. Nothing applies it by default.

        Returns:
            (num_dofs, 2) array of (-effort, effort) pairs in joint_names
            order, in N m for revolute and continuous joints and N for
            prismatic joints.

        Raises:
            ValueError: A chain joint has no effort rating: no ``<limit>``, or
                an effort that is zero, negative or not finite.
        """
        efforts, unknown = [], []
        for name in self.joint_names:
            limit = self.robot.get_joint(name).limit
            effort = None if limit is None else limit.effort
            if effort is None or not np.isfinite(effort) or effort <= 0:
                unknown.append(name)
            else:
                efforts.append(effort)
        if unknown:
            raise ValueError(
                "Unknown URDF effort limit for joint(s) "
                f"{', '.join(map(repr, unknown))}. Supply torque limits by hand."
            )
        return np.array([(-e, e) for e in efforts], dtype=np.float64)

    def get_transform(
        self,
        frame_to: str,
        frame_from: str = "world",
        cfg: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Get transform between two frames.

        Parameters:
            frame_to: Target frame (link name)
            frame_from: Source frame (link name or "world")
            cfg: (num_dofs,) chain configuration (joints off the chain at 0),
                dict {joint_name: value}, or None (current config)

        Returns:
            4x4 transformation matrix from frame_from to frame_to
        """
        return self.robot.get_transform(frame_to, frame_from, self._robot_cfg(cfg))

    def create_modifier(self) -> URDFModifier:
        """
        Create a URDFModifier for calibration and payload simulation.

        The modifier creates a deep copy of the URDF, so modifications
        don't affect the original robot.

        Returns:
            URDFModifier instance

        Example:
            >>> modifier = processor.create_modifier()
            >>> modifier.offset_joint_zero("joint1", 0.01)
            >>> modifier.add_payload("ee_link", mass=1.0, com=[0, 0, 0.1])
            >>> calibrated_robot = modifier.urdf
        """
        return URDFModifier(self.robot)

    def validate(self) -> Dict[str, Any]:
        """
        Validate the URDF structure.

        Returns:
            Dict with 'valid' (bool) and 'issues' (list) keys
        """
        result = validate_urdf(self.robot)
        return {
            "valid": result.valid,
            "issues": [
                {"severity": i.severity.name, "message": i.message}
                for i in result.issues
            ],
        }

    def __repr__(self) -> str:
        """Return a concise representation for debugging."""
        return (
            f"URDFToSerialManipulator(urdf='{self.urdf_name}', "
            f"dofs={self.num_dofs}, backend='{self.backend}')"
        )


# ==================== Convenience Functions ====================


def load_robot(
    urdf_path: Union[str, Path],
    backend: str = "builtin",
    use_pybullet_limits: bool = False,
) -> URDFToSerialManipulator:
    """
    Load a robot from URDF file.

    Convenience function that creates a URDFToSerialManipulator.

    Parameters:
        urdf_path: Path to URDF file
        backend: Parser backend ("builtin" or "pybullet")
        use_pybullet_limits: Whether to use PyBullet for joint limits

    Returns:
        URDFToSerialManipulator instance

    Example:
        >>> robot = load_robot("panda.urdf")
        >>> T = robot.forward_kinematics([0, 0, 0, -1.57, 0, 1.57, 0])
    """
    return URDFToSerialManipulator(
        urdf_path,
        backend=backend,
        use_pybullet_limits=use_pybullet_limits,
    )


def create_multi_robot_scene(
    name: str = "scene",
) -> Scene:
    """
    Create a multi-robot scene for managing multiple robots in a shared workspace.

    Parameters:
        name: Name for the scene

    Returns:
        Scene instance

    Example:
        >>> scene = create_multi_robot_scene("workcell")
        >>> scene.add_robot("left_arm", left_robot.robot, base_xyz=[0, 0.5, 0])
        >>> scene.add_robot("right_arm", right_robot.robot, base_xyz=[0, -0.5, 0])
        >>> world_fk = scene.world_link_fk({"left_arm": cfg1, "right_arm": cfg2})
    """
    return Scene(name)
