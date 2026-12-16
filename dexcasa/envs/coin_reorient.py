"""Directed 60-degree task with a goal anchored to the settled coin face."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from dexcasa.envs.coin_flip import CoinFlipEnv
from dexcasa.envs.coin_task import CoinReorientConfig, CoinReorientTracker, projected_goal_axis


class CoinReorientEnv(CoinFlipEnv):
    """Reuse the selected physical reset; replace only target and task tracker."""

    def __init__(self, config=None, **kwargs):
        if config is not None and not isinstance(config, CoinReorientConfig):
            raise TypeError("CoinReorientEnv requires a CoinReorientConfig")
        super().__init__(config=config or CoinReorientConfig(), **kwargs)

    def _make_task_tracker(self, normal, center):
        return CoinReorientTracker(self.config, normal, center)

    def _target_palm_rotation(self, start_rotation):
        axis = projected_goal_axis(start_rotation[:, 2], self.config.goal_axis_hint)
        delta = Rotation.from_rotvec(axis * np.radians(self.config.goal_rotation_degrees)).as_matrix()
        return delta @ start_rotation
