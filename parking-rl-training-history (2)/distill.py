"""d1: distil the two parking teachers into ONE student policy (no slot-type input).

Teachers (frozen): T = models/b5_T/final.zip, parallel = models/c1_par/best.zip (user choice, 91% alone).
Student: same SAC actor architecture / same 30 inputs, initialised from the parallel teacher's actor.
  round 0 : teachers drive (action noise 0.05 on the executed action), states labelled with the teacher's
            deterministic action
  DAgger  : the student drives (with prob beta the teacher's action is executed instead), every visited state is
            labelled by the teacher of that scene type; data aggregated, student retrained (MSE on actions)
Each scene type runs in its own teacher's training conditions (b5_T config perp d 1.0 with boxes / par config
parallel d 0.825, zone starts, randomized car, shield in 50% of episodes). Episode seeds 80000+ (not eval seeds).
Result: models/d1_park/model.zip = a SAC file (c1_par critics, student actor) usable by every script.

    python distill.py --rounds 5 --episodes 300 --workers 20
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import time
from pathlib import Path

import numpy as np
import torch as th

import os
T_PATH = os.environ.get("DISTILL_T_TEACHER", "models/b5_T/final.zip")   # spawned workers read it from the environment
P_PATH = "models/c1_par/best.zip"   # user: parallel teacher = c1_par
SCENES = {"perp": (T_PATH, 1.0), "parallel": (P_PATH, 0.825)}


def _cfg(path):
    from parking_rl.config import load_config
    return load_config(str(Path(path).parent / "config.yaml"), stage="nav")


def _actor_act(policy, obs):
    with th.no_grad():
        o = {k: th.as_tensor(v[None], dtype=th.float32) for k, v in obs.items()}
        return policy.actor(o, deterministic=True)[0].numpy()


def worker(args):
    """Roll out episodes of one scene type. driver: 'teacher' or path of a student actor state_dict."""
    scene, seeds, driver, beta, noise, shield_p = args
    th.set_num_threads(1)
    from parking_rl.envs.lot_env import LotEnv
    from train_nav import load_nav_model
    tpath, diff = SCENES[scene]
    cfg = _cfg(tpath)
    cfg["lot"]["drive_mix"] = 0.0
    teacher = load_nav_model(tpath, cfg, "cpu", env="lot").policy
    student = None
    if driver != "teacher":
        student = load_nav_model(P_PATH, _cfg(P_PATH), "cpu", env="lot").policy
        student.actor.load_state_dict(th.load(driver, map_location="cpu"))
    out = {"observation": [], "achieved_goal": [], "desired_goal": [], "action": []}
    stats = {"success": 0, "collision": 0, "n": 0}
    for s in seeds:
        rng = np.random.default_rng(s + 5)
        env = LotEnv(cfg, shield=bool(rng.random() < shield_p), scene=scene, difficulty=diff, task="park", train_mix=True)
        env.set_start_level(1.0)
        o, _ = env.reset(seed=s); info = {}
        use_teacher = student is None or rng.random() < beta
        for _ in range(int(env.lot["max_episode_steps"])):
            ta = _actor_act(teacher, o)
            for k in ("observation", "achieved_goal", "desired_goal"):
                out[k].append(o[k].copy())
            out["action"].append(ta)
            a = ta if use_teacher else _actor_act(student, o)
            if noise > 0:
                a = np.clip(a + rng.normal(0, noise, 2), -1, 1)
            o, _, _, _, info = env.step(a)
            if info["is_success"] or info["collision"]:
                break
        stats["success"] += bool(info.get("is_success")); stats["collision"] += bool(info.get("collision")); stats["n"] += 1
        env.close()
    return {k: np.array(v, dtype=np.float32) for k, v in out.items()}, stats


def collect(pool, scene, seeds, driver, beta, noise, workers, shield_p=0.5):
    chunks = [(scene, seeds[i::workers], driver, beta, noise, shield_p) for i in range(workers) if seeds[i::workers]]
    res = pool.map(worker, chunks)
    data = {k: np.concatenate([r[0][k] for r in res]) for k in res[0][0]}
    st = {k: sum(r[1][k] for r in res) for k in res[0][1]}
    return data, st


def train_student(policy, data, epochs, lr, batch=2048, device="cuda"):
    actor = policy.actor.to(device)
    opt = th.optim.Adam(actor.parameters(), lr=lr)
    N = len(data["action"])
    T = {k: th.as_tensor(v, device=device) for k, v in data.items()}
    losses = []
    for ep in range(epochs):
        perm = th.randperm(N, device=device); tot = 0.0
        for i in range(0, N, batch):
            idx = perm[i:i + batch]
            obs = {k: T[k][idx] for k in ("observation", "achieved_goal", "desired_goal")}
            pred = actor(obs, deterministic=True)
            loss = ((pred - T["action"][idx]) ** 2).sum(-1).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
        losses.append(tot / N)
    actor.to("cpu")
    return losses


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", default="d1_park")
    ap.add_argument("--rounds", type=int, default=5, help="1 teacher round + (rounds-1) DAgger rounds")
    ap.add_argument("--episodes", type=int, default=300, help="per scene type and round")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--t-teacher", default=None, help="T teacher (default models/b5_T/final.zip)")
    args = ap.parse_args()
    if args.t_teacher:
        os.environ["DISTILL_T_TEACHER"] = args.t_teacher
        globals()["T_PATH"] = args.t_teacher; SCENES["perp"] = (args.t_teacher, 1.0)
    from train_nav import load_nav_model
    out_dir = Path("models") / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args)))
    shutil.copy(Path(P_PATH).parent / "config.yaml", out_dir / "config.yaml")
    base = load_nav_model(P_PATH, _cfg(P_PATH), "cpu", env="lot")     # student = c1_par file, actor retrained
    actor_path = out_dir / "student_actor.pt"
    th.save(base.policy.actor.state_dict(), actor_path)
    pool = mp.get_context("spawn").Pool(args.workers)
    data = None; hist = []
    betas = [None] + [0.5, 0.25] + [0.0] * max(0, args.rounds - 3)
    for r in range(args.rounds):
        t0 = time.time(); round_data = []; info = {"round": r}
        for k, scene in enumerate(("perp", "parallel")):
            seeds = list(range(80000 + 100000 * k + r * args.episodes, 80000 + 100000 * k + (r + 1) * args.episodes))
            if r == 0:
                d, st = collect(pool, scene, seeds, "teacher", 1.0, 0.05, args.workers)
            else:
                d, st = collect(pool, scene, seeds, str(actor_path), betas[r], 0.0, args.workers)
            round_data.append(d)
            info[scene] = dict(samples=len(d["action"]), success=st["success"] / st["n"], collision=st["collision"] / st["n"],
                               driver="teacher" if r == 0 else f"student (beta {betas[r]})")
        new = {k: np.concatenate([x[k] for x in round_data]) for k in round_data[0]}
        data = new if data is None else {k: np.concatenate([data[k], new[k]]) for k in data}
        losses = train_student(base.policy, data, args.epochs, args.lr)
        th.save(base.policy.actor.state_dict(), actor_path)
        info.update(total_samples=len(data["action"]), loss_first=losses[0], loss_last=losses[-1], minutes=(time.time() - t0) / 60)
        hist.append(info)
        print(json.dumps(info), flush=True)
        (out_dir / "history.json").write_text(json.dumps(hist, indent=1))
        base.save(out_dir / f"model_round{r}.zip")
    base.save(out_dir / "model.zip")
    pool.close()
    print("saved", out_dir / "model.zip")


if __name__ == "__main__":
    main()
