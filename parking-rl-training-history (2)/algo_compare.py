"""2026-12-02 learning-curve comparison on T parking: PPO vs SAC (no HER) vs SAC + HER, all trained FROM SCRATCH
under one fixed condition (no curriculum, so the curves are comparable):
  * env / reward / random car / shield prob / 30 inputs / net 256x3 = the first T run lot16_T (config_lot15.yaml,
    scene perp, difficulty 0.6, start_level 0.5, train_mix as in train_nav.py, shield on with train_prob from config)
  * every 100k steps: 100 deterministic episodes, same seeds 50000-50099 for every algorithm, shield ON,
    success (5 cm / 5 deg / stopped) and collision rate + wall-clock minutes -> models/<run>/curve.json
Models go to models/ac_<algo>_T (new names; nothing existing is touched).

    python algo_compare.py --algo sacher --run-name ac_sacher_T --timesteps 1000000
    python algo_compare.py --algo sac    --run-name ac_sac_T    --timesteps 1000000
    python algo_compare.py --algo ppo    --run-name ac_ppo_T    --timesteps 1000000 --n-envs 16
"""
from __future__ import annotations

import argparse
import json
import shutil
import time

import yaml
from stable_baselines3 import PPO, SAC, HerReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback

from parking_rl.config import load_config, resolve_path
from parking_rl.envs.lot_env import LotEnv
from train_nav import make_env, policy_kwargs

CONFIG, SCENE, DIFF, START_LEVEL = "config_lot15.yaml", "perp", 0.6, 0.5
EVAL_SEEDS = range(50000, 50100)


class EvalCurve(BaseCallback):
    def __init__(self, cfg, out, every):
        super().__init__(0)
        self.cfg, self.out, self.every = cfg, out, every
        self.next, self.rows, self.t0 = 0, [], None

    def _evaluate(self):
        env = LotEnv(self.cfg, shield=True, scene=SCENE, difficulty=DIFF, task="park")
        env.set_start_level(START_LEVEL)
        s = c = 0
        for sd in EVAL_SEEDS:
            o, _ = env.reset(seed=sd); d = False; info = {}
            while not d:
                a, _ = self.model.predict(o, deterministic=True)
                o, _, t, tr, info = env.step(a); d = t or tr
            s += bool(info.get("is_success")); c += bool(info.get("collision"))
        env.close()
        n = len(EVAL_SEEDS)
        return s / n, c / n

    def _log(self):
        t_eval = time.time()
        s, c = self._evaluate()
        self.eval_time += time.time() - t_eval
        row = dict(step=int(self.num_timesteps), success=s, collision=c,
                   train_minutes=(time.time() - self.t0 - self.eval_time) / 60, wall_minutes=(time.time() - self.t0) / 60)
        self.rows.append(row)
        self.logger.record("eval/success", s); self.logger.record("eval/collision", c)
        print(f"[eval] {row}", flush=True)
        self.out.write_text(json.dumps(self.rows, indent=1))

    def _on_training_start(self):
        self.t0, self.eval_time = time.time(), 0.0
        self.training_env.env_method("set_difficulty", DIFF)
        self.training_env.env_method("set_start_level", START_LEVEL)
        self._log(); self.next = self.every

    def _on_step(self):
        if self.num_timesteps >= self.next:
            self.next += self.every
            self._log()
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["ppo", "sac", "sacher"], required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--timesteps", type=int, default=1_000_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config(CONFIG, stage="nav")
    d = resolve_path(cfg, "models") / args.run_name
    if d.exists():
        raise SystemExit(f"{d} exists - pick a new run name")
    d.mkdir(parents=True)
    shutil.copy(CONFIG, d / "config.yaml")
    sp = float((cfg["nav"].get("shield") or {}).get("train_prob", 1.0))
    env = make_env(cfg, args.n_envs, args.seed, env="lot", scene=SCENE, train_mix=True, shield=True, shield_prob=sp, task="park")
    s, h = cfg["sac"], cfg["her"]
    tb = str(resolve_path(cfg, "runs"))
    if args.algo == "ppo":
        pk = policy_kwargs(cfg); pk["net_arch"] = dict(pi=list(s["net_arch"]), vf=list(s["net_arch"]))
        hp = dict(learning_rate=3e-4, n_steps=1024, batch_size=512, n_epochs=10, gamma=s["gamma"], gae_lambda=0.95,
                  clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5)
        model = PPO("MultiInputPolicy", env, policy_kwargs=pk, tensorboard_log=tb, seed=args.seed, device="cuda", verbose=0, **hp)
    else:
        hp = dict(learning_rate=s["learning_rate"], buffer_size=s["buffer_size"], batch_size=s["batch_size"], gamma=s["gamma"],
                  tau=s["tau"], learning_starts=s["learning_starts"], train_freq=s["train_freq"], gradient_steps=s["gradient_steps"],
                  ent_coef=s["ent_coef"])
        extra = dict(replay_buffer_class=HerReplayBuffer, replay_buffer_kwargs=dict(
            n_sampled_goal=h["n_sampled_goal"], goal_selection_strategy=h["goal_selection_strategy"])) if args.algo == "sacher" else {}
        model = SAC("MultiInputPolicy", env, policy_kwargs=policy_kwargs(cfg), tensorboard_log=tb, seed=args.seed, device="cuda",
                    verbose=0, **hp, **extra)
        if args.algo == "sacher":
            hp.update(her=dict(n_sampled_goal=h["n_sampled_goal"], goal_selection_strategy=h["goal_selection_strategy"]))
    (d / "args.yaml").write_text(yaml.safe_dump(dict(vars(args), config=CONFIG, scene=SCENE, difficulty=DIFF,
                                                     start_level=START_LEVEL, shield_train_prob=sp, hyperparams=hp)))
    cb = EvalCurve(cfg, d / "curve.json", args.eval_every)
    t0 = time.time()
    model.learn(total_timesteps=args.timesteps, callback=cb, tb_log_name=args.run_name, progress_bar=False)
    if cb.rows[-1]["step"] < model.num_timesteps:
        cb._log()
    model.save(d / "final.zip")
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
