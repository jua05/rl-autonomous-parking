"""Train SAC + HER on the parking env.

Examples:
    python train.py --stage 1 --timesteps 150000
    python train.py --stage 2 --timesteps 500000 --init-model models/stage1_seed0/final.zip
"""
from __future__ import annotations

import argparse

import torch as th
import shutil
import time

import yaml
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback

from parking_rl.config import DEFAULT_CONFIG_PATH, load_config, resolve_path
from parking_rl.rl import SuccessCurriculumCallback, build_sac, load_model, make_vec, pick_device


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, default=1, choices=[1, 2])
    ap.add_argument("--timesteps", type=int, default=150_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    ap.add_argument("--n-envs", type=int, default=None, help="override train.n_envs")
    ap.add_argument("--run-name", default=None, help="default: stage{N}_seed{S}")
    ap.add_argument("--init-model", default=None, help="warm-start policy weights from a saved .zip (e.g. stage 1)")
    ap.add_argument("--curriculum-start", type=float, default=None,
                    help="stage 2: start the curriculum at this slot factor (e.g. resume a warm-started run at 1.6)")
    args = ap.parse_args()

    cfg = load_config(args.config, stage=args.stage)
    if args.curriculum_start is not None:
        cfg["curriculum"]["initial_factor"] = args.curriculum_start
    device = pick_device(args.device)
    run = args.run_name or f"stage{args.stage}_seed{args.seed}"
    model_dir = resolve_path(cfg, "models") / run
    model_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, model_dir / "config.yaml")
    with open(model_dir / "args.yaml", "w") as f:
        yaml.safe_dump(vars(args), f)

    n_envs = args.n_envs or cfg["train"]["n_envs"]
    env = make_vec(cfg, args.stage, n_envs, args.seed, train_mix=True)
    model = build_sac(cfg, env, args.seed, device, str(resolve_path(cfg, "runs")))
    if args.init_model:
        src = load_model(args.init_model, cfg, args.stage, device)
        model.policy.load_state_dict(src.policy.state_dict())
        # Also carry over the learned entropy coefficient. Otherwise ent_coef 'auto' restarts at
        # 1.0 and the very noisy first episodes wreck a fine-tuned policy when training starts
        # directly in a hard (narrow) slot (run stage2_strict5: 0% success throughout).
        if getattr(src, "log_ent_coef", None) is not None and getattr(model, "log_ent_coef", None) is not None:
            with th.no_grad():
                model.log_ent_coef.copy_(src.log_ent_coef.detach().to(model.log_ent_coef.device))
            print(f"  ent_coef carried over: {float(th.exp(model.log_ent_coef)):.4f}")
        print(f"warm-started policy from {args.init_model}")

    callbacks = CallbackList([
        CheckpointCallback(save_freq=max(cfg["train"]["checkpoint_freq"] // n_envs, 1),
                           save_path=str(model_dir), name_prefix="ckpt"),
        SuccessCurriculumCallback(cfg, args.stage),
    ])
    print(f"training stage {args.stage} on {device} with {n_envs} envs for {args.timesteps} steps -> {model_dir}")
    t0 = time.time()
    model.learn(total_timesteps=args.timesteps, callback=callbacks, tb_log_name=run, progress_bar=False)
    dt = time.time() - t0
    model.save(model_dir / "final")
    print(f"done in {dt / 60:.1f} min; saved {model_dir / 'final.zip'}")


if __name__ == "__main__":
    main()
