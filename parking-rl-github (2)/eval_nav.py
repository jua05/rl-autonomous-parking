"""v2: evaluate a ray-based nav policy. Reports success / collision / timeout for nominal
vehicle parameters vs domain-randomised ones, optional GIF, optional pygame window.

    python eval_nav.py --model models/nav1/final.zip --episodes 200
    python eval_nav.py --model models/nav2/final.zip --obstacles 0 5 --render --episodes 5 --fps 5
    python eval_nav.py --model models/nav1/final.zip --gif results/nav1.gif --episodes 4
"""
from __future__ import annotations

import argparse

import numpy as np

from parking_rl.config import load_config
from parking_rl.envs import LotEnv, NavEnv
from train_nav import load_nav_model


def run(model, cfg, episodes, seed, obstacles, domain_rand, render_mode=None, frames=None, shield=False,
        env_kind="nav", scene=None, difficulty=1.0, start_level=1.0, task="park"):
    if env_kind == "lot":
        env = LotEnv(cfg, render_mode=render_mode, domain_rand=domain_rand, shield=shield, scene=scene, difficulty=difficulty, task=task)
        env.set_start_level(start_level)
    else:
        env = NavEnv(cfg, render_mode=render_mode, n_obstacles=obstacles, domain_rand=domain_rand, shield=shield)
    s = c = 0; steps = []; pe = []; ye = []; gears = []; s_in3 = 0; prot = []
    for ep in range(episodes):
        o, _ = env.reset(seed=seed + ep); d = False; g = 0
        if frames is not None:
            frames.append(env.render())
        while not d:
            a, _ = model.predict(o, deterministic=True)
            o, r, t, tr, info = env.step(a); d = t or tr; g += int(info.get("gear_change", False))
            if frames is not None:
                frames.append(env.render())
        if frames is not None:
            frames.extend([frames[-1]] * 6)
        s += info["is_success"]; c += info["collision"]; gears.append(g)
        if info["is_success"] and hasattr(env, "protrusion"):
            pr = env.protrusion(); prot.append(pr); s_in3 += pr <= 0.03
        if info["is_success"]:
            steps.append(env.steps); pe.append(info["pos_err"]); ye.append(np.degrees(info["yaw_err"]))
        if render_mode == "human":
            print(f"  ep {ep}: {'SUCCESS' if info['is_success'] else 'COLLISION' if info['collision'] else 'timeout'}"
                  f"  L={env.vp.wheelbase:.3f} max_steer={np.degrees(env.vp.max_steer):.1f} bias={np.degrees(env.car.steer_bias):+.1f}")
    env.close()
    n = episodes
    interv = env.shield_count / max(env.total_steps, 1)
    return {"success": s / n, "collision": c / n, "timeout": 1 - (s + c) / n,
            "time_s": float(np.mean(steps)) * env.dt if steps else float("nan"),
            "shield_rate": interv, "gears": float(np.mean(gears)),
            "success_in3": s_in3 / n, "prot_mean_cm": 100 * float(np.mean(prot)) if prot else float("nan"),
            "prot_max_cm": 100 * float(np.max(prot)) if prot else float("nan"), "pos_cm": 100 * float(np.mean(pe)) if pe else float("nan"), "yaw_deg": float(np.mean(ye)) if ye else float("nan")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", default=None, help="default: the model's own config.yaml")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=10_000)
    ap.add_argument("--obstacles", type=int, nargs=2, default=None)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--fps", type=int, default=None)
    ap.add_argument("--gif", default=None)
    ap.add_argument("--nominal-only", action="store_true")
    ap.add_argument("--shield", action="store_true", help="enable the ray-based safety layer")
    ap.add_argument("--env", choices=["nav", "lot"], default="nav")
    ap.add_argument("--scene", choices=["parallel", "perp"], default=None)
    ap.add_argument("--task", choices=["park", "to_zone"], default="park")
    ap.add_argument("--difficulty", type=float, default=1.0)
    ap.add_argument("--start-level", type=float, default=1.0, help="lot: 0 = standard approach starts (parallel) / near starts, 1 = full start mix")
    args = ap.parse_args()
    from pathlib import Path
    cfg_path = args.config or str(Path(args.model).parent / "config.yaml")
    cfg = load_config(cfg_path, stage="nav")
    if args.fps:
        cfg["render"]["fps"] = args.fps
    model = load_nav_model(args.model, cfg, "cpu", env=args.env)
    kw = dict(shield=args.shield, env_kind=args.env, scene=args.scene, difficulty=args.difficulty, start_level=args.start_level, task=args.task)
    if args.render or args.gif:
        frames = [] if args.gif else None
        r = run(model, cfg, args.episodes, args.seed, args.obstacles, True,
                "human" if args.render else "rgb_array", frames, **kw)
        print(r)
        if args.gif:
            from PIL import Image
            ims = [Image.fromarray(f) for f in frames[::2]]
            ims[0].save(args.gif, save_all=True, append_images=ims[1:], duration=200, loop=0)
            print("saved", args.gif)
        return
    for name, dr in ([("nominal", False)] if args.nominal_only else [("nominal", False), ("randomized", True)]):
        r = run(model, cfg, args.episodes, args.seed, args.obstacles, dr, **kw)
        print(f"{name:>10}: success {r['success']:.1%}  collision {r['collision']:.1%}  timeout {r['timeout']:.1%}  "
              f"success(+inside 3cm) {r['success_in3']:.1%}  protrusion mean/max {r['prot_mean_cm']:.1f}/{r['prot_max_cm']:.1f}cm  gear switches {r['gears']:.1f}  shield {100 * r['shield_rate']:.1f}% of steps  time {r['time_s']:.1f}s  pos err {r['pos_cm']:.1f}cm  yaw err {r['yaw_deg']:.1f}deg  ({args.episodes} eps)")


if __name__ == "__main__":
    main()
