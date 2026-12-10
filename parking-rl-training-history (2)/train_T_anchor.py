"""c1_T: anchored fine-tuning of the T parking model (b5_T stays untouched). Copy of train_par_anchor.py; the ONE change:
30% of the training episodes start almost inside the slot but 5-10 cm off sideways (+-5 deg), so the policy learns to
pull out and re-enter instead of shuffling (the T timeouts seen on 11-27). Reward / config unchanged (b5_T config).
Original c1 description:

SAC + HER as before, warm-started from par_best_159x (actor + critics), with
  * an anchor term in the actor loss: bc_coef * || mu_student(s) - mu_teacher(s) ||^2, teacher = frozen par_best_159x,
    bc_coef decays linearly bc0 -> bc_min over bc_decay steps (keeps the policy close to what already works),
  * low learning rate, FIXED small entropy coefficient,
  * the replay buffer is pre-filled by the current policy (no random actions at learning start),
  * slot / episode length unchanged (d fixed, no curriculum steps); the only reward change is in the config
    (config_c1par.yaml: gear_change_penalty 0.1 -> 0.3),
  * every eval_every steps: 100 deterministic episodes (shield ON, randomized car, seeds 70000-70099, never the
    evaluation seeds) -> models/<run>/best.zip keeps the best checkpoint (success, then fewer collisions).

    python train_par_anchor.py --run-name c1_par --timesteps 3000000
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch as th
import torch.nn.functional as F
import yaml
from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.utils import polyak_update

from parking_rl.config import load_config, resolve_path
from train_nav import load_nav_model, make_env, policy_kwargs

TEACHER = "models/b5_T/final.zip"
SCENE, DIFF = "perp", 1.0


import gymnasium as gym


class NearLateralStart(gym.Wrapper):
    """With probability p: car placed at the T goal moved 0-25 cm out of the slot and 5-10 cm sideways, +-5 deg."""

    def __init__(self, env, p=0.3):
        super().__init__(env); self.p = p

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        e = self.env.unwrapped
        rng = e.np_random
        if rng.random() >= self.p:
            return obs, info
        from parking_rl.geometry import polygons_overlap
        gx, gy, gyaw = e.goal
        h = np.array([np.cos(gyaw), np.sin(gyaw)]); n = np.array([-h[1], h[0]])
        for _ in range(20):
            p = np.array([gx, gy]) + h * rng.uniform(0.0, 0.25) + n * rng.choice([-1, 1]) * rng.uniform(0.05, 0.10)
            yaw = gyaw + np.radians(rng.uniform(-5, 5))
            body = e._body(p[0], p[1], yaw, 0.03)
            if not any(polygons_overlap(body, o) for o in e.walls + e.obstacles):
                e.car.reset(p[0], p[1], yaw, v=0.0)
                e.steps = 0; e._trail = [[p[0], p[1], yaw]]; e._obs_hist, e._scan_hist = [], []
                e._prev_cmd = np.zeros(2); e._prev_action = np.zeros(2); e._last_dir = 0
                e.odom_err = np.zeros(3); e.travelled = 0.0
                return e._get_obs(), info
        return obs, info
EVAL_SEED = 70000


class AnchoredSAC(SAC):
    teacher = None
    bc0, bc_min, bc_decay = 20.0, 2.0, 2_000_000

    def bc_coef(self):
        f = min(1.0, self.num_timesteps / max(self.bc_decay, 1))
        return self.bc0 + (self.bc_min - self.bc0) * f

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        # always the current (stochastic) policy, also before learning_starts -> buffer pre-filled by the current model
        unscaled_action, _ = self.predict(self._last_obs, deterministic=False)
        scaled_action = self.policy.scale_action(unscaled_action)
        return self.policy.unscale_action(scaled_action), scaled_action

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        self.policy.set_training_mode(True)
        optimizers = [self.actor.optimizer, self.critic.optimizer]
        self._update_learning_rate(optimizers)
        actor_losses, critic_losses, bc_losses = [], [], []
        ent_coef = self.ent_coef_tensor
        lam = self.bc_coef()
        for gradient_step in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma
            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)
            with th.no_grad():
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q_values
            current_q_values = self.critic(replay_data.observations, replay_data.actions)
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            critic_losses.append(critic_loss.item())
            self.critic.optimizer.zero_grad(); critic_loss.backward(); self.critic.optimizer.step()
            q_values_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)
            actor_loss = (ent_coef * log_prob - min_qf_pi).mean()
            # anchor: stay close to the teacher's deterministic action
            with th.no_grad():
                t_act = self.teacher.actor(replay_data.observations, deterministic=True)
            s_act = self.actor(replay_data.observations, deterministic=True)
            bc = ((s_act - t_act) ** 2).sum(-1).mean()
            bc_losses.append(bc.item())
            actor_loss = actor_loss + lam * bc
            actor_losses.append(actor_loss.item())
            self.actor.optimizer.zero_grad(); actor_loss.backward(); self.actor.optimizer.step()
            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)
        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", float(ent_coef))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        self.logger.record("train/bc_loss", np.mean(bc_losses))
        self.logger.record("train/bc_coef", lam)


def _eval_chunk(args):
    path, cfg_path, seeds = args
    import torch
    torch.set_num_threads(1)
    from parking_rl.envs.lot_env import LotEnv
    cfg = load_config(cfg_path, stage="nav")
    m = load_nav_model(path, cfg, "cpu", env="lot")
    env = LotEnv(cfg, shield=True, scene=SCENE, difficulty=DIFF, task="park"); env.set_start_level(1.0)
    s = c = 0
    for sd in seeds:
        o, _ = env.reset(seed=sd); info = {}
        for _ in range(int(env.lot["max_episode_steps"])):
            a, _ = m.predict(o, deterministic=True)
            o, _, _, _, info = env.step(a)
            if info["is_success"] or info["collision"]:
                break
        s += bool(info.get("is_success")); c += bool(info.get("collision"))
    return s, c


def evaluate(path, cfg_path, n=100, workers=10):
    seeds = list(range(EVAL_SEED, EVAL_SEED + n))
    chunks = [(str(path), cfg_path, seeds[i::workers]) for i in range(workers)]
    import multiprocessing as mp
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        out = list(ex.map(_eval_chunk, chunks))
    return sum(o[0] for o in out) / n, sum(o[1] for o in out) / n


class BestCallback(BaseCallback):
    def __init__(self, model_dir, cfg_path, every):
        super().__init__(0)
        self.dir, self.cfg_path, self.every = Path(model_dir), cfg_path, every
        self.next = every; self.best = (-1.0, 1.0); self.hist = []

    def _check(self):
        p = self.dir / f"eval_{self.num_timesteps}.zip"
        self.model.save(p)
        s, c = evaluate(p, self.cfg_path)
        self.hist.append(dict(t=self.num_timesteps, success=s, collision=c))
        better = (s > self.best[0]) or (s == self.best[0] and c < self.best[1])
        if better:
            self.best = (s, c); shutil.copy(p, self.dir / "best.zip")
        p.unlink()
        print(f"[eval] t={self.num_timesteps} success {s:.2f} collision {c:.2f} bc_coef {self.model.bc_coef():.2f}"
              f" {'-> NEW BEST' if better else ''} (best {self.best[0]:.2f}/{self.best[1]:.2f})", flush=True)
        (self.dir / "eval_history.json").write_text(json.dumps(self.hist, indent=1))
        self.logger.record("eval/success", s); self.logger.record("eval/collision", c)

    def _on_step(self):
        if self.num_timesteps >= self.next:
            self.next += self.every
            self._check()
        return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", default="c1_T")
    ap.add_argument("--config", default="models/b5_T/config.yaml")
    ap.add_argument("--near-p", type=float, default=0.3)
    ap.add_argument("--timesteps", type=int, default=3_000_000)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--ent-coef", type=float, default=None, help="fixed; default = half of the teacher's learned value")
    ap.add_argument("--bc0", type=float, default=20.0)
    ap.add_argument("--bc-min", type=float, default=2.0)
    ap.add_argument("--bc-decay", type=int, default=2_000_000)
    ap.add_argument("--prefill", type=int, default=50_000, help="steps collected by the current policy before updates")
    ap.add_argument("--eval-every", type=int, default=100_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config(args.config, stage="nav")
    model_dir = resolve_path(cfg, "models") / args.run_name
    model_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, model_dir / "config.yaml")
    (model_dir / "args.yaml").write_text(yaml.safe_dump(vars(args)))
    sp = float((cfg["nav"].get("shield") or {}).get("train_prob", 1.0))
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from parking_rl.envs.lot_env import LotEnv
    env = make_vec_env(LotEnv, n_envs=args.n_envs, seed=args.seed, vec_env_cls=SubprocVecEnv,
                       env_kwargs=dict(config=cfg, scene=SCENE, train_mix=True, shield=True, shield_prob=sp, task="park"),
                       wrapper_class=NearLateralStart, wrapper_kwargs=dict(p=args.near_p))
    env.env_method("set_difficulty", DIFF); env.env_method("set_start_level", 1.0)
    s, h = cfg["sac"], cfg["her"]
    if args.ent_coef is None:
        _t = load_nav_model(TEACHER, load_config(str(Path(TEACHER).parent / "config.yaml"), stage="nav"), "cpu", env="lot")
        args.ent_coef = float(th.exp(_t.log_ent_coef).item()) * 0.5; del _t
    model = AnchoredSAC("MultiInputPolicy", env, replay_buffer_class=HerReplayBuffer,
                        replay_buffer_kwargs=dict(n_sampled_goal=h["n_sampled_goal"], goal_selection_strategy=h["goal_selection_strategy"]),
                        learning_rate=args.lr, buffer_size=s["buffer_size"], batch_size=s["batch_size"], gamma=s["gamma"],
                        tau=s["tau"], learning_starts=args.prefill, train_freq=s["train_freq"], gradient_steps=s["gradient_steps"],
                        ent_coef=args.ent_coef, policy_kwargs=policy_kwargs(cfg), tensorboard_log=str(resolve_path(cfg, "runs")),
                        seed=args.seed, device="cuda", verbose=1)
    src = load_nav_model(TEACHER, load_config(str(Path(TEACHER).parent / "config.yaml"), stage="nav"), "cuda", env="lot")
    model.policy.load_state_dict(src.policy.state_dict())
    src.policy.set_training_mode(False)
    for p in src.policy.parameters():
        p.requires_grad_(False)
    model.teacher = src.policy
    model.bc0, model.bc_min, model.bc_decay = args.bc0, args.bc_min, args.bc_decay
    print(f"warm-started from {TEACHER}; fixed ent_coef {args.ent_coef}; lr {args.lr}; bc {args.bc0}->{args.bc_min} over {args.bc_decay}")
    best = BestCallback(model_dir, str(model_dir / "config.yaml"), args.eval_every)
    s0, c0 = evaluate(TEACHER, str(model_dir / "config.yaml"))
    best.best = (s0, c0); shutil.copy(TEACHER, model_dir / "best.zip")
    best.hist.append(dict(t=0, success=s0, collision=c0, note="teacher (start)"))
    print(f"[eval] t=0 (teacher) success {s0:.2f} collision {c0:.2f}", flush=True)
    cbs = CallbackList([CheckpointCallback(save_freq=max(250_000 // args.n_envs, 1), save_path=str(model_dir), name_prefix="ckpt"), best])
    t0 = time.time()
    model.learn(total_timesteps=args.timesteps, callback=cbs, tb_log_name=args.run_name, progress_bar=False)
    model.save(model_dir / "final.zip")
    print(f"done in {(time.time() - t0) / 60:.1f} min; best {best.best}")


if __name__ == "__main__":
    main()
