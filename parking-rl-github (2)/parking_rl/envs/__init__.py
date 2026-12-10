"""Gymnasium environments. ``ParkingEnv`` is also registered as ``ParkingRL-v0``."""
import gymnasium as gym

from .nav_env import NavEnv
from .lot_env import LotEnv
from .parking_env import ParkingEnv

if "ParkingRL-v0" not in gym.registry:
    gym.register(id="ParkingRL-v0", entry_point="parking_rl.envs.parking_env:ParkingEnv")

__all__ = ["ParkingEnv", "NavEnv", "LotEnv"]
