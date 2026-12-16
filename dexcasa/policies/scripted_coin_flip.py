"""Fixed-palm servo shared with the original coin-flip experiments."""

import numpy as np
from scipy.spatial.transform import Rotation

from dexcasa.policies.base import Policy


class _FixedPalmPolicy(Policy):
    """Servo the initial end-effector pose using the existing OSC action units."""

    def reset(self, obs, env):
        self._spec = env.action_spec
        self._home_pos = env._home_pos.copy()
        self._home_rot = env._home_rot.copy()
        controller = env._robot.part_controllers[env.arm_name]
        self._reference_rotation = (np.asarray(controller.origin_ori).copy()
                                    if controller.input_ref_frame == "base" else np.eye(3))

    def _arm_action(self, obs):
        dp = self._reference_rotation.T @ (self._home_pos - obs.eef_pos)
        rot = Rotation.from_quat(obs.eef_quat).as_matrix()
        dr = self._reference_rotation.T @ Rotation.from_matrix(self._home_rot @ rot.T).as_rotvec()
        return np.clip(np.r_[dp, dr], self._spec.arm_output_min, self._spec.arm_output_max)
