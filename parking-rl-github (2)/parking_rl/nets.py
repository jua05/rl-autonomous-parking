"""Feature extractor for the v2 ray-based policy: turns the HER Dict observation into the
30 sensor-agnostic inputs [24 rays, v, steer, goal-in-ego-frame (dx, dy, cos, sin)].
The goal is expressed relative to the car INSIDE the network, so HER's goal relabelling stays
consistent and no absolute coordinate reaches the MLP."""
from __future__ import annotations

import gymnasium as gym
import torch as th
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class RelGoalExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Dict, pos_scale: float = 5.0, rel_scale: float = 3.0):
        n_obs = observation_space["observation"].shape[0]
        self.n_keep = n_obs - 4                         # rays + v + steer
        super().__init__(observation_space, features_dim=self.n_keep + 4)
        self.k = pos_scale / rel_scale                  # goal dx in units of rel_scale metres

    def forward(self, obs: dict) -> th.Tensor:
        o, g = obs["observation"], obs["desired_goal"]
        keep, pose = o[:, : self.n_keep], o[:, self.n_keep:]
        dx, dy = g[:, 0] - pose[:, 0], g[:, 1] - pose[:, 1]
        c, s = pose[:, 2], pose[:, 3]
        ex = (c * dx + s * dy) * self.k                 # rotate into the ego frame
        ey = (-s * dx + c * dy) * self.k
        gc = g[:, 2] * c + g[:, 3] * s                  # cos(goal_yaw - yaw)
        gs = g[:, 3] * c - g[:, 2] * s                  # sin(goal_yaw - yaw)
        rel = th.stack([ex.clamp(-3, 3), ey.clamp(-3, 3), gc, gs], 1)
        return th.cat([keep, rel], 1)
