"""SB3 helpers shared by train.py / evaluate.py / eval_slot_sweep.py."""
from __future__ import annotations

import csv
import json
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv

from .envs import ParkingEnv


def pick_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def make_vec(cfg: dict, stage: int, n_envs: int, seed: int, slot_factor: Optional[float] = None,
             train_mix: bool = False):
    return make_vec_env(ParkingEnv, n_envs=n_envs, seed=seed, vec_env_cls=DummyVecEnv,
                        env_kwargs=dict(config=cfg, stage=stage, slot_factor=slot_factor, train_mix=train_mix))


def build_sac(cfg: dict, env, seed: int, device: str, tb_log: Optional[str]) -> SAC:
    s, h = cfg["sac"], cfg["her"]
    return SAC(
        "MultiInputPolicy", env,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=dict(n_sampled_goal=h["n_sampled_goal"], goal_selection_strategy=h["goal_selection_strategy"]),
        learning_rate=s["learning_rate"], buffer_size=s["buffer_size"], batch_size=s["batch_size"],
        gamma=s["gamma"], tau=s["tau"], learning_starts=s["learning_starts"], train_freq=s["train_freq"],
        gradient_steps=s["gradient_steps"], ent_coef=s["ent_coef"],
        policy_kwargs=dict(net_arch=list(s["net_arch"])),
        tensorboard_log=tb_log, seed=seed, device=device, verbose=1,
    )


class SuccessCurriculumCallback(BaseCallback):
    """Logs rolling success/collision rates; in stage 2 shrinks the slot when success is high."""

    def __init__(self, cfg: dict, stage: int, verbose: int = 1):
        super().__init__(verbose)
        cc = cfg["curriculum"]
        self.enabled = stage == 2 and cc["enabled"]
        self.window = int(cc["window"])
        self.succ = deque(maxlen=self.window)
        self.coll = deque(maxlen=self.window)
        # initial_factor lets a warm-started run resume the curriculum at a narrow slot;
        # the anti-forgetting wide mix still samples up to start_factor.
        self.factor = float(cc.get("initial_factor") or cc["start_factor"])
        self.min_factor, self.step_size = float(cc["min_factor"]), float(cc["step"])
        self.thr, self.min_eps = float(cc["success_threshold"]), int(cc["min_episodes_per_level"])
        self.eps_at_level = 0

    def _on_training_start(self) -> None:
        if self.enabled:
            self.training_env.env_method("set_slot_factor", self.factor)

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if not done:
                continue
            if self.enabled and abs(info.get("episode_factor", self.factor) - self.factor) > 1e-6:
                continue  # anti-forgetting episode at a wider slot: not part of the level statistics
            self.succ.append(float(info.get("is_success", False)))
            self.coll.append(float(info.get("collision", False)))
            self.eps_at_level += 1
        if self.succ:
            self.logger.record("rollout/success_rate_rolling", np.mean(self.succ))
            self.logger.record("rollout/collision_rate_rolling", np.mean(self.coll))
        if self.enabled:
            self.logger.record("curriculum/slot_factor", self.factor)
            if (self.eps_at_level >= self.min_eps and len(self.succ) >= self.window
                    and np.mean(self.succ) >= self.thr and self.factor > self.min_factor + 1e-9):
                self.factor = max(self.min_factor, round(self.factor - self.step_size, 4))
                self.training_env.env_method("set_slot_factor", self.factor)
                if self.verbose:
                    print(f"[curriculum] success {np.mean(self.succ):.2f} -> slot factor {self.factor:.2f}")
                self.succ.clear(); self.coll.clear(); self.eps_at_level = 0
        return True


def direction_changes(v: np.ndarray, eps: float = 0.05) -> int:
    """Number of forward<->reverse switches in a speed profile (|v| < eps is ignored)."""
    sgn = np.sign(v[np.abs(v) >= eps])
    return int(np.sum(sgn[1:] != sgn[:-1])) if len(sgn) > 1 else 0


def steer_flips(steer: np.ndarray, eps: float = 0.035) -> int:
    """Number of left<->right steering sign changes (|steer| < eps ~ 2 deg is ignored)."""
    sgn = np.sign(steer[np.abs(steer) >= eps])
    return int(np.sum(sgn[1:] != sgn[:-1])) if len(sgn) > 1 else 0


def count_moves(v: np.ndarray, dt: float, min_len: float = 0.03) -> int:
    """Number of driving 'moves' in a speed profile. 1 = parked in a single move, 2+ = multi-point.

    Same-direction segments shorter than ``min_len`` metres are treated as jitter and dropped;
    neighbouring segments of the same direction are then merged before counting."""
    segs: list[list] = []  # [sign, length]
    for vi in v:
        sg = int(np.sign(vi)) if abs(vi) >= 1e-3 else 0
        if sg == 0:
            continue
        if segs and segs[-1][0] == sg:
            segs[-1][1] += abs(vi) * dt
        else:
            segs.append([sg, abs(vi) * dt])
    signs = [sg for sg, ln in segs if ln >= min_len]
    return int(sum(1 for i, sg in enumerate(signs) if i == 0 or sg != signs[i - 1]))


def run_episode(model, env: ParkingEnv, deterministic: bool = True, seed: Optional[int] = None,
                options: Optional[dict] = None):
    """Roll out one episode. Returns (info_last, trajectory array with columns t,x,y,yaw,steer,v)."""
    obs, info = env.reset(seed=seed, options=options)
    c = env.car
    traj = [[0.0, c.x, c.y, c.yaw, c.steer, c.v]]
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, _, term, trunc, info = env.step(action)
        traj.append([env.steps * env.dt, c.x, c.y, c.yaw, c.steer, c.v])
        done = term or trunc
    return info, np.array(traj)


def save_trajectory(path: Path, traj: np.ndarray, scene: dict, meta: dict) -> None:
    """Write CSV (t,x,y,yaw,steer,v; rear-axle pose, SI units) + JSON sidecar with the scene."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "x", "y", "yaw", "steer", "v"])
        for row in traj:
            w.writerow([f"{v:.6f}" for v in row])
    with open(path.with_suffix(".json"), "w") as f:
        json.dump({"scene": scene, **meta}, f, indent=2)


def load_model(path: str, cfg: dict, stage: int = 1, device: str = "auto") -> SAC:
    """Load a SAC+HER model. HER needs an env at load time; a tiny replay buffer keeps it light."""
    env = make_vec(cfg, stage, 1, 0)
    return SAC.load(path, env=env, device=pick_device(device), custom_objects={"buffer_size": 1000})
