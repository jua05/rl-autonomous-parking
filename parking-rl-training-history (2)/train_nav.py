"""v2: train the ray-based goal-reaching policy (SAC + HER, sensor-agnostic 30-dim input).

    python train_nav.py --timesteps 1000000 --run-name nav1                      # step 1: no obstacles
    python train_nav.py --timesteps 1000000 --run-name nav2_obs --obstacles 0 5 \\
        --init-model models/nav1/final.zip                                       # step 2: 0-5 boxes
"""
from __future__ import annotations

import argparse
import shutil
import time

import torch as th
import yaml
from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from parking_rl.config import DEFAULT_CONFIG_PATH, load_config, resolve_path
from collections import deque

from stable_baselines3.common.callbacks import BaseCallback

from parking_rl.envs import LotEnv, NavEnv
from parking_rl.nets import RelGoalExtractor
from parking_rl.rl import SuccessCurriculumCallback, pick_device


def make_mixed_env(cfg, n_envs, n_zone, seed, obstacles, shield, shield_prob, zone_difficulty=0.6):
    """r1 A4: n_envs - n_zone NavEnv (waypoints, obstacles) + n_zone LotEnv(task='to_zone')."""
    from stable_baselines3.common.monitor import Monitor
    def f_nav(i):
        def _f():
            e = Monitor(NavEnv(cfg, n_obstacles=obstacles, shield=shield, shield_prob=shield_prob)); e.reset(seed=seed + i); return e
        return _f
    def f_zone(i):
        def _f():
            e = LotEnv(cfg, task="to_zone", difficulty=zone_difficulty, shield=shield, shield_prob=shield_prob)
            e.set_start_level(1.0); e = Monitor(e); e.reset(seed=seed + 1000 + i); return e
        return _f
    fns = [f_nav(i) for i in range(n_envs - n_zone)] + [f_zone(i) for i in range(n_zone)]
    return SubprocVecEnv(fns)


def make_env(cfg, n_envs, seed, obstacles=None, domain_rand=None, env="nav", scene=None, train_mix=False, shield=None,
             shield_prob=1.0, task="park"):
    if env == "lot":
        return make_vec_env(LotEnv, n_envs=n_envs, seed=seed, vec_env_cls=SubprocVecEnv if n_envs > 1 else DummyVecEnv,
                            env_kwargs=dict(config=cfg, domain_rand=domain_rand, scene=scene, train_mix=train_mix,
                                            shield=shield, shield_prob=shield_prob, task=task))
    return make_vec_env(NavEnv, n_envs=n_envs, seed=seed, vec_env_cls=DummyVecEnv,
                        env_kwargs=dict(config=cfg, n_obstacles=obstacles, domain_rand=domain_rand, shield=shield,
                                        shield_prob=shield_prob))


class LotCurriculum(BaseCallback):
    """Raise lot difficulty by `step` when rolling success (episodes at the current level) >= threshold."""

    def __init__(self, cfg, start=0.0, start_level=1.0, scene=None):
        super().__init__(0)
        c = cfg["lot"]["curriculum"]
        # a2: gate on a periodic DETERMINISTIC eval of parking-only episodes with the shield on (the training
        # stats mix exploration noise and 20% drive scenes; a1_par never passed although eval was 94%/0%)
        self.cfg, self.scene = cfg, scene
        self.eval_gate = c.get("gate") == "eval"
        self.eval_every, self.eval_eps = int(c.get("eval_every", 100_000)), int(c.get("eval_episodes", 100))
        self._next_eval, self._n_eval = self.eval_every, 0
        self.min_stage_steps, self._stage_t0 = int(c.get("min_steps_per_stage", 0)), 0   # a7: dwell time per stage
        # a10: also require the bare policy (shield OFF) to be safe, and cap the final difficulty
        self.off_max_coll = c.get("shield_off_max_collision")          # e.g. 0.05; None = not checked
        self.max_d = float(c.get("max_difficulty", 1.0))
        self.d, self.step_, self.thr = float(start), float(c["step"]), float(c["success_threshold"])
        self.max_coll = float(c.get("max_collision_rate", 1.0))
        self.sl, self.sl_step = float(start_level), float(c.get("start_level_step", 0.1))
        self.coll = deque(maxlen=int(c["window"]))
        self.gate_shield_only = bool(c.get("gate_on_shield_episodes", False))
        self.win, self.min_eps = int(c["window"]), int(c["min_episodes_per_level"])
        self.succ = deque(maxlen=self.win); self.n = 0
        self.all_s = deque(maxlen=self.win); self.all_c = deque(maxlen=self.win)

    def _on_training_start(self):
        self.training_env.env_method("set_difficulty", self.d)
        self.training_env.env_method("set_start_level", self.sl)

    def _gate_eval(self, shield=True):
        from parking_rl.envs.lot_env import LotEnv
        env = LotEnv(self.cfg, shield=shield, scene=self.scene, difficulty=self.d)
        env.set_start_level(self.sl)
        s = c = 0
        for ep in range(self.eval_eps):
            o, _ = env.reset(seed=900_000 + 1000 * self._n_eval + ep); d = False
            while not d:
                a, _ = self.model.predict(o, deterministic=True)
                o, _, t, tr, info = env.step(a); d = t or tr
            s += info["is_success"]; c += info["collision"]
        env.close(); self._n_eval += 1
        return s / self.eval_eps, c / self.eval_eps

    def _advance(self):
        if self.sl < 1.0:
            self.sl = min(1.0, round(self.sl + self.sl_step, 6))
            self.training_env.env_method("set_start_level", self.sl)
        elif self.d < self.max_d - 1e-9:
            self.d = min(self.max_d, round(self.d + self.step_, 6))
            self.training_env.env_method("set_difficulty", self.d)

    def _on_step(self):
        if self.eval_gate:
            for info, done in zip(self.locals["infos"], self.locals["dones"]):
                if done:
                    self.all_s.append(info["is_success"]); self.all_c.append(info["collision"])
            if self.num_timesteps >= self._next_eval:
                self._next_eval += self.eval_every
                es, ec = self._gate_eval()
                passed = es >= self.thr and ec <= self.max_coll and self.num_timesteps - self._stage_t0 >= self.min_stage_steps
                off = ""
                if self.off_max_coll is not None:
                    self._n_eval -= 1                      # same seeds for the shield-off eval
                    so, co = self._gate_eval(shield=False)
                    passed = passed and co <= float(self.off_max_coll)
                    off = f" | shield OFF success {so:.2f} collision {co:.2f}"
                    self.logger.record("curriculum/eval_off_success", so); self.logger.record("curriculum/eval_off_collision", co)
                print(f"[gate] t={self.num_timesteps} d={self.d:.3f} sl={self.sl:.2f} eval success {es:.2f} collision {ec:.2f}{off} -> {'PASS' if passed else 'stay'}", flush=True)
                self.logger.record("curriculum/eval_success", es); self.logger.record("curriculum/eval_collision", ec)
                if passed:
                    self._advance(); self._stage_t0 = self.num_timesteps
            if self.all_s:
                self.logger.record("curriculum/difficulty", self.d)
                self.logger.record("curriculum/start_level", self.sl)
                self.logger.record("rollout/success_rate_rolling", sum(self.all_s) / len(self.all_s))
                self.logger.record("rollout/collision_rate_rolling", sum(self.all_c) / len(self.all_c))
            return True
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if not done:
                continue
            self.all_s.append(info["is_success"]); self.all_c.append(info["collision"])
            # gate on the DEPLOYED configuration: only episodes with the shield on count for the level stats
            if abs(info.get("episode_factor", self.d) - self.d) < 1e-6 and (info.get("shield_on", True) or not self.gate_shield_only):
                self.succ.append(info["is_success"]); self.coll.append(info["collision"]); self.n += 1
        if self.n >= self.min_eps and len(self.succ) >= self.win and sum(self.succ) / len(self.succ) >= self.thr \
                and sum(self.coll) / len(self.coll) <= self.max_coll:
            if self.sl < 1.0:          # first widen the start distribution (reverse-start curriculum)
                self.sl = min(1.0, self.sl + self.sl_step)
                self.training_env.env_method("set_start_level", self.sl)
            elif self.d < 1.0:         # then narrow the slots
                self.d = min(1.0, self.d + self.step_)
                self.training_env.env_method("set_difficulty", self.d)
            self.n = 0; self.succ.clear(); self.coll.clear()
        if self.all_s:
            self.logger.record("curriculum/difficulty", self.d)
            self.logger.record("curriculum/start_level", self.sl)
            self.logger.record("rollout/success_rate_rolling", sum(self.all_s) / len(self.all_s))
            self.logger.record("rollout/collision_rate_rolling", sum(self.all_c) / len(self.all_c))
        return True


def policy_kwargs(cfg):
    return dict(net_arch=list(cfg["sac"]["net_arch"]), features_extractor_class=RelGoalExtractor,
                features_extractor_kwargs=dict(pos_scale=float(cfg["observation"]["pos_scale"]),
                                               rel_scale=float(cfg["observation"].get("goal_rel_scale") or cfg["nav"]["rays"]["max_range"])),   # a7: goal input scale
                share_features_extractor=False)


def load_nav_model(path, cfg, device="auto", env="nav"):
    return SAC.load(path, env=make_env(cfg, 1, 0, env=env), device=pick_device(device), custom_objects={"buffer_size": 1000})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timesteps", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    ap.add_argument("--n-envs", type=int, default=None)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--obstacles", type=int, nargs=2, default=None, help="min max random boxes per episode")
    ap.add_argument("--init-model", default=None)
    ap.add_argument("--env", choices=["nav", "lot"], default="nav")
    ap.add_argument("--task", choices=["park", "to_zone"], default="park", help="lot: park, or n1 drive to the handover zone")
    ap.add_argument("--scene", choices=["parallel", "perp"], default=None, help="lot: only this scene type")
    ap.add_argument("--difficulty-start", type=float, default=0.0)
    ap.add_argument("--start-level", type=float, default=1.0, help="lot: reverse-start curriculum level to begin with")
    ap.add_argument("--shield", action="store_true", help="train with the ray-based safety layer on")
    ap.add_argument("--zone-envs", type=int, default=0, help="nav: number of envs running LotEnv(task='to_zone') (A4)")
    args = ap.parse_args()

    cfg = load_config(args.config, stage="nav")
    device = pick_device(args.device)
    model_dir = resolve_path(cfg, "models") / args.run_name
    model_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, model_dir / "config.yaml")
    with open(model_dir / "args.yaml", "w") as f:
        yaml.safe_dump(vars(args), f)
    n_envs = args.n_envs or cfg["train"]["n_envs"]
    sp = float((cfg["nav"].get("shield") or {}).get("train_prob", 1.0))
    if args.env == "nav" and args.zone_envs > 0:
        env = make_mixed_env(cfg, n_envs, args.zone_envs, args.seed, args.obstacles, args.shield or None, sp)
    else:
        env = make_env(cfg, n_envs, args.seed, args.obstacles, env=args.env, scene=args.scene,
                       train_mix=args.env == "lot" and args.task == "park", shield=args.shield or None, shield_prob=sp, task=args.task)
    if args.task == "to_zone":   # n1: fixed lot difficulty, no curriculum
        env.env_method("set_difficulty", args.difficulty_start)
    s, h = cfg["sac"], cfg["her"]
    model = SAC("MultiInputPolicy", env, replay_buffer_class=HerReplayBuffer,
                replay_buffer_kwargs=dict(n_sampled_goal=h["n_sampled_goal"], goal_selection_strategy=h["goal_selection_strategy"]),
                learning_rate=s["learning_rate"], buffer_size=s["buffer_size"], batch_size=s["batch_size"],
                gamma=s["gamma"], tau=s["tau"], learning_starts=s["learning_starts"], train_freq=s["train_freq"],
                gradient_steps=s["gradient_steps"], ent_coef=s["ent_coef"], policy_kwargs=policy_kwargs(cfg),
                tensorboard_log=str(resolve_path(cfg, "runs")), seed=args.seed, device=device, verbose=1)
    if args.init_model:
        src = load_nav_model(args.init_model, cfg, device)
        model.policy.load_state_dict(src.policy.state_dict())
        with th.no_grad():  # carry over the learned entropy coefficient (lesson from v1 run strict5)
            model.log_ent_coef.copy_(src.log_ent_coef.detach().to(model.log_ent_coef.device))
        print(f"warm-started from {args.init_model} (ent_coef {float(th.exp(model.log_ent_coef)):.4f})")
    cbs = CallbackList([CheckpointCallback(save_freq=max(cfg["train"]["checkpoint_freq"] // n_envs, 1),
                                           save_path=str(model_dir), name_prefix="ckpt"),
                        *([] if args.task == "to_zone" else
                          [LotCurriculum(cfg, args.difficulty_start, args.start_level, args.scene) if args.env == "lot" else SuccessCurriculumCallback(cfg, 1)])])
    t0 = time.time()
    model.learn(total_timesteps=args.timesteps, callback=cbs, tb_log_name=args.run_name, progress_bar=False)
    model.save(model_dir / "final.zip")
    print(f"done in {(time.time() - t0) / 60:.1f} min; saved {model_dir / 'final.zip'}")


if __name__ == "__main__":
    main()
