"""Controller concern definitions for the simulation class."""

# ruff: noqa: UP006, UP035 - annotations are frozen by the historical API.

from typing import Any, List, Optional, Sequence

import numpy as np

from ManipulaPy.control import ManipulatorController
from ManipulaPy.path_planning import TrajectoryPlanning as tp

from . import _runtime


class _ControlConcern:
    def set_robot_models(self, robot: Any, dynamics: Any) -> None:
        """
        Set pre-existing robot models to avoid reprocessing.

        Args:
            robot: SerialManipulator instance
            dynamics: ManipulatorDynamics instance
        """
        self.robot = robot
        self.dynamics = dynamics
        self.logger.info("Pre-existing robot models set successfully.")

    def initialize_planner_and_controller(self) -> None:
        """
        Initializes the trajectory planner and the manipulator controller.
        """
        self.trajectory_planner = tp(
            self.robot,
            self.urdf_file_path,
            self.dynamics,
            self.joint_limits,
            self.torque_limits,
        )
        self.controller = ManipulatorController(self.dynamics)

    def add_joint_parameters(self) -> None:
        """
        Adds GUI sliders for each joint.
        """
        _runtime._check_pybullet_available()
        from ._safety import client, slider_ranges, widget_ranges

        pb = client(self)
        if not self.joint_params:
            ranges = widget_ranges(slider_ranges(self))
            for i, joint_index in enumerate(self.non_fixed_joints):
                param_id = pb.addUserDebugParameter(
                    f"Joint {joint_index}",
                    ranges[i][0],
                    ranges[i][1],
                    min(max(0, ranges[i][0]), ranges[i][1]),
                )
                self.joint_params.append(param_id)

    def add_reset_button(self) -> None:
        """
        Adds a reset button to the simulation.
        """
        _runtime._check_pybullet_available()
        from ._safety import client

        pb = client(self)
        if self.reset_button is None:
            try:
                self.reset_button = pb.addUserDebugParameter("Reset", 1, 0, 1)
            except Exception as e:
                self.logger.error(f"Failed to add reset button: {e}")

    def set_joint_positions(
        self, joint_positions: Sequence[float], forces: Optional[Sequence[float]] = None
    ) -> None:
        """
        Sets the joint positions of the robot.

        Drives the non-fixed joints toward ``joint_positions`` using PyBullet's
        ``POSITION_CONTROL`` mode.

        Args:
            joint_positions: Target angles for the non-fixed joints, in radians,
                one entry per non-fixed joint.
            forces: Optional nonnegative per-motor caps, N or N m. They cannot
                exceed ``torque_limits`` or the URDF effort ratings. Asymmetric
                torque pairs use the smaller magnitude because the motor cap is
                symmetric. A joint without any rating gets 1000 and a warning.

        Raises:
            ValueError: Wrong number of values, or values that are not finite. In
                strict mode also a position outside the limits, which is
                otherwise clipped, or a missing effort rating.
        """
        _runtime._check_pybullet_available()
        from ._safety import send_positions

        send_positions(self, joint_positions, forces)

    def get_joint_positions(self) -> np.ndarray:
        """
        Gets the current joint positions of the robot.
        """
        _runtime._check_pybullet_available()
        from ._safety import client

        pb = client(self)
        joint_positions = [
            pb.getJointState(self.robot_id, i)[0] for i in self.non_fixed_joints
        ]
        return np.array(joint_positions)

    def get_joint_parameters(self) -> List[float]:
        """
        Gets the current values of the GUI sliders.
        """
        _runtime._check_pybullet_available()
        from ._safety import client, undo_widget_rounding

        pb = client(self)
        return undo_widget_rounding(
            self,
            [pb.readUserDebugParameter(param_id) for param_id in self.joint_params],
        )

    def add_additional_parameters(self) -> None:
        """
        Adds additional GUI parameters for controlling physics properties like gravity and time step.
        """
        _runtime._check_pybullet_available()
        from ._safety import client

        pb = client(self)
        if not hasattr(self, "gravity_param"):
            self.gravity_param = pb.addUserDebugParameter("Gravity", -20, 20, -9.81)
        if not hasattr(self, "time_step_param"):
            self.time_step_param = pb.addUserDebugParameter(
                "Time Step", 0.001, 0.1, self.time_step
            )

    def update_simulation_parameters(self) -> None:
        """
        Updates simulation parameters from GUI controls.
        """
        _runtime._check_pybullet_available()
        from ._safety import client

        pb = client(self)
        gravity = pb.readUserDebugParameter(self.gravity_param)
        time_step = pb.readUserDebugParameter(self.time_step_param)
        if not np.isfinite(gravity) or not np.isfinite(time_step) or time_step <= 0:
            self.logger.warning("Ignoring invalid gravity or time step from the GUI")
            return
        pb.setGravity(0, 0, gravity)
        pb.setTimeStep(time_step)
        self.time_step = time_step

    def save_joint_states(self, filename: str = "joint_states.csv") -> None:
        """
        Saves the joint states to a CSV file.

        Args:
            filename (str): The filename for the CSV file.
        """
        _runtime._check_pybullet_available()
        from ._safety import client

        pb = client(self)
        joint_states = [
            pb.getJointState(self.robot_id, i) for i in self.non_fixed_joints
        ]
        positions = [state[0] for state in joint_states]
        velocities = [state[1] for state in joint_states]

        data = np.column_stack((positions, velocities))
        np.savetxt(
            filename, data, delimiter=",", header="Position,Velocity", comments=""
        )
        self.logger.info(f"Joint states saved to {filename}.")
