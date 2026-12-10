"""Full pipeline: target slot -> Hybrid A* waypoints -> nav model drives to the handover zone -> parking model parks.
    python full_demo.py --scene perp --render                 # watch
    python full_demo.py --scene parallel --episodes 100       # headless success rate of the whole chain
The scene comes from LotEnv(task="to_zone"): the car starts >= 2 m away from the target slot. Shield on (as on the car).
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from parking_rl.config import load_config
from parking_rl.envs.lot_env import LotEnv
from train_nav import load_nav_model

# per slot type: (parking model, slot difficulty, nav model). The nav model's config also sets the handover rule:
# T: n3_nav hands over within 25 cm while still moving; parallel: n4_nav within 15 cm and stopped (c3).
# 2026-11-27 final setup (one nav + one parking model):
#   python full_demo.py --scene perp|parallel [--boxes] --replan-fallback --zone --park models/d2_park/model.zip
DEFAULTS = {"perp": ("models/b5_T/final.zip", 1.0, "models/n3_nav/final.zip"),
            "parallel": ("models/par_best_159x/model.zip", 0.825, "models/n4_nav/final.zip")}


def drive(env, model, max_steps, render):
    o = env._get_obs(); env.steps = 0; info = {}
    for _ in range(max_steps):
        a, _ = model.predict(o, deterministic=True)
        o, _, t, tr, info = env.step(a)
        if render:
            env.render()
        if info["is_success"] or info["collision"]:
            break
    return info


HANDOVER = None


def zone_goal(env, k):
    """Handover pose (rear axle) for free slot k, as LotEnv(task="to_zone") builds it for slot 0."""
    tgt = env.slots[k]; g = env._goal_from_centre(*tgt["centre"], tgt["yaw"])[2]
    if tgt["type"] == "parallel":
        u = np.array([np.cos(g), np.sin(g)]); n = np.array([0.0, -float(tgt["side"])])
        zp = np.array(tgt["centre"]) + u * (tgt["length"] / 2 + env.vp.length / 2 + 0.15) + n * 0.65; zyaw = g
    else:
        dirx = np.sign(tgt["centre"][0] - env.car.x) or 1.0
        zp = np.array([tgt["centre"][0] + dirx * 0.6, 0.0]); zyaw = 0.0 if dirx > 0 else np.pi
    c = env.vp.center_offset
    return np.array([zp[0] - c * np.cos(zyaw), zp[1] - c * np.sin(zyaw), zyaw])


def blocked(env, k):
    from parking_rl.geometry import polygons_overlap
    man = env.manoeuvre_zone(env.slots[k])
    return any(polygons_overlap(b, man) for b in env.obstacles[len(env.statics):])


def episode(env, nav, park, seed, render):
    env.task = "to_zone"          # phase 2 switches it to "park"
    env.reset(seed=seed)
    if HANDOVER is not None:      # c5: handover region (pos m, yaw rad, need_stop) instead of the nav config's point
        env.tol_override = HANDOVER
    if render:
        env.render()
    # c1: a box in the turning space of the target slot -> nearest other free slot of the same type with a clear
    # turning space (on the car: "no space, parking in the next slot"); none -> no_space
    k = 0; alt = False
    if blocked(env, 0):
        c0 = np.array(env.slots[0]["centre"])
        cands = sorted((float(np.linalg.norm(np.array(sl["centre"]) - c0)), i) for i, sl in enumerate(env.slots)
                       if i > 0 and sl["type"] == env.slots[0]["type"] and not blocked(env, i))
        if not cands:
            return "no_space"
        k = cands[0][1]; alt = True
        env.goal = zone_goal(env, k)
        if env._make_wps() is False:
            return "no_space"
    info = drive(env, nav, int(env.lot["max_episode_steps"]), render)          # phase 1: to the handover zone
    if not info.get("is_success"):
        return ("alt_" if alt else "") + ("nav_collision" if info.get("collision") else "nav_timeout")
    # phase 2: hand over to the parking model (same car state, target = the slot)
    env.task = "park"; env.tol_override = None
    env.wps, env.wp_dirs, env._path = None, None, None
    env.set_goal_slot(k)
    env._sudden_step = -1          # c2 fix: the "sudden box" event belongs to the drive phase, never drop it while parking
    env._obs_hist = []
    info = drive(env, park, int(env.lot["max_episode_steps"]), render)
    if info.get("is_success"):
        return "alt_success" if alt else "success"
    return ("alt_" if alt else "") + ("park_collision" if info.get("collision") else "park_timeout")


# ------------------------------------------------------------------ 2026-11-27: handover ZONE (--zone)
# T: aisle rectangle past the slot, driving direction = the side that gives the shorter Hybrid A* path (both allowed);
# parallel: lane rectangle around the usual handover pose, car must stop inside. Zone = where the BODY CENTRE must be,
# inside the parking models' trained start range (T: <= 2 m / +-30 deg, parallel: <= 1 m / +-20 deg, lane only).
# user (11-27): same zone for both types: radius 1 m around the usual handover pose (body centre), heading +-20 deg.
# Speed at the handover <= 0.3 m/s (the parking models were trained with starts moving at up to 0.3 m/s).
ZONE = dict(radius=1.0, yaw_tol_deg=20, vmax=0.3)


def zone_spec(env, k, dirx=None):
    """(rear-axle goal pose at the zone centre, zone dict) for slot k."""
    tgt = env.slots[k]; g = env._goal_from_centre(*tgt["centre"], tgt["yaw"])[2]
    if tgt["type"] == "parallel":
        u = np.array([np.cos(g), np.sin(g)]); n = np.array([0.0, -float(tgt["side"])])
        zp = np.array(tgt["centre"]) + u * (tgt["length"] / 2 + env.vp.length / 2 + 0.15) + n * 0.65; zyaw = g
    else:
        zp = np.array([tgt["centre"][0] + dirx * 0.6, getattr(env, "_aisle_y", 0.0)]); zyaw = 0.0 if dirx > 0 else np.pi
    c = env.vp.center_offset
    goal = np.array([zp[0] - c * np.cos(zyaw), zp[1] - c * np.sin(zyaw), zyaw])
    R = ZONE["radius"]
    poly = [(zp + R * np.array([np.cos(t), np.sin(t)])).tolist() for t in np.linspace(0, 2 * np.pi, 48, endpoint=False)]
    return goal, dict(centre=zp, yaw=zyaw, poly=poly, radius=R, yaw_tol=np.radians(ZONE["yaw_tol_deg"]), vmax=ZONE["vmax"])


ZONE_LINE = None         # --zone-line exit|centre: stop line across the zone (exit edge / through the centre); cross -> brake
ZONE_BRAKE = False       # --zone-brake: inside the zone (position + heading) -> rule-based brake to a stop, then hand over


def in_zone(env, zone, ignore_speed=False):
    x, y, yaw = env._odom_pose()                     # what the car knows (odometry)
    c = env.vp_nominal.center_offset
    d = np.array([x + c * np.cos(yaw), y + c * np.sin(yaw)]) - zone["centre"]
    yerr = abs((yaw - zone["yaw"] + np.pi) % (2 * np.pi) - np.pi)
    return float(np.hypot(*d)) <= zone["radius"] and yerr <= zone["yaw_tol"] and (ignore_speed or abs(env.car.v) <= zone["vmax"])


def _path_len(env):
    if not env.wps:
        return np.inf
    p = np.array([[env.car.x, env.car.y]] + [w[:2] for w in env.wps])
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))


def set_zone(env, k):
    """Choose the zone (T: the direction with the shorter planned path), set env.goal to its centre, plan waypoints."""
    ax, ay = env.lot["arena"]
    if env.slots[k]["type"] == "parallel":
        goal, zone = zone_spec(env, k)
        env.goal = goal
        return zone if env._make_wps() is not False else None
    best = None
    for dirx in (1.0, -1.0):
        goal, zone = zone_spec(env, k, dirx)
        body = env._body(*goal, 0.03)
        if not (np.all(np.abs(body[:, 0]) < ax - 0.03)):
            continue
        env.goal = goal
        if env._make_wps() is False:
            continue
        L = _path_len(env)
        if best is None or L < best[0]:
            best = (L, goal, zone)
    if best is None:
        return None
    env.goal = best[1]; env._make_wps()
    return best[2]


# ------------------------------------------------------------------ 2026-11-30: zone centred on the TARGET SLOT (--zone-slot-d)
# Zone = circle of radius ZONE_SLOT_R (3 m) around the slot centre, drawn only inside the aisle / lane. The car drives past
# the slot and stops when its body centre is d m past the slot centre along the driving direction (d = 3 -> just before
# leaving the zone), then the parking model takes over. Heading +-20 deg kept.
ZONE_SLOT_D = None
ZONE_SLOT_R = 3.0         # stop never later than leaving this circle
ZONE_SLOT_R_SET = False   # --zone-slot-r given: draw this radius; otherwise the circle is drawn with radius d


def set_zone_slot(env, k, d):
    tgt = env.slots[k]; g = env._goal_from_centre(*tgt["centre"], tgt["yaw"])[2]
    sc = np.array(tgt["centre"], float); ax, ay = env.lot["arena"]; c = env.vp.center_offset
    if tgt["type"] == "parallel":
        n = np.array([0.0, -float(tgt["side"])]); lane = sc + n * 0.65               # usual lane line beside the row
        dirs = [g]
        inner = env.lot["parallel"]["curb_y"] - env.lot["parallel"]["curb_gap"] - env.vp.width   # inner edge of the parked rows
        band = (-inner, inner)
    else:
        lane = np.array([sc[0], getattr(env, "_aisle_y", 0.0)]); dirs = [0.0, np.pi]
        aisle = float(env.lot["perp"]["aisle_easy"] + env.difficulty * (env.lot["perp"]["aisle_hard"] - env.lot["perp"]["aisle_easy"]))
        band = (lane[1] - aisle / 2, lane[1] + aisle / 2)
    lat = float(np.hypot(*(lane - sc)))
    d_exit = np.sqrt(max(ZONE_SLOT_R ** 2 - lat ** 2, 0.0)) - 0.05
    best = None
    for yaw in dirs:
        h = np.array([np.cos(yaw), np.sin(yaw)])
        dd = min(d, d_exit)
        lim = ax - env.vp.length / 2 - 0.25                                          # stay inside the arena
        while dd > 0 and abs((lane + h * dd)[0]) > lim:
            dd -= 0.05
        P = lane + h * dd
        goalP = P + h * 0.3
        env.goal = np.array([goalP[0] - c * np.cos(yaw), goalP[1] - c * np.sin(yaw), yaw])
        if env._make_wps() is False:
            continue
        L = _path_len(env)
        if best is None or L < best[0]:
            best = (L, env.goal.copy(), yaw, dd)
    if best is None:
        return None
    env.goal = best[1]; env._make_wps(); yaw, dd = best[2], best[3]
    Rd = ZONE_SLOT_R if ZONE_SLOT_R_SET else d                                       # drawn radius (default = d)
    if ZONE_SLOT_R_SET:        # 11-30 user: whole circle, no arrows
        poly = [[sc[0] + Rd * np.cos(t), sc[1] + Rd * np.sin(t)] for t in np.linspace(0, 2 * np.pi, 72, endpoint=False)]
    else:
        poly = [[sc[0] + Rd * np.cos(t), float(np.clip(sc[1] + Rd * np.sin(t), *band))]
                for t in np.linspace(0, 2 * np.pi, 72, endpoint=False)]
    stop = lane + np.array([np.cos(yaw), np.sin(yaw)]) * dd
    return dict(centre=sc, yaw=yaw, poly=poly, radius=ZONE_SLOT_R, yaw_tol=np.radians(ZONE["yaw_tol_deg"]), vmax=ZONE["vmax"],
                line=float(dd), stop_pt=stop.tolist(), arrows=not ZONE_SLOT_R_SET)


def display_path(env, k, zone):
    """Display only (no effect on driving): the nav waypoints up to the stop point + a Hybrid A* path from the stop
    pose into the slot (baseline_classic planner). Returns (drive_pts, park_pts, park_goal) - park_pts None if not found."""
    c = env.vp.center_offset; yaw = zone["yaw"]
    sp = np.array(zone["stop_pt"])
    stop_pose = np.array([sp[0] - c * np.cos(yaw), sp[1] - c * np.sin(yaw), yaw])          # rear axle
    tgt = env.slots[k]; park_goal = env._goal_from_centre(*tgt["centre"], tgt["yaw"])
    drive = [[env.car.x, env.car.y]] + [list(w[:2]) for w in (env.wps or [])]
    # cut the drive part at the stop line (nav target is 0.3 m beyond it)
    h = np.array([np.cos(yaw), np.sin(yaw)]); cut = []
    for p in drive:
        if (np.array(p) - sp) @ h > 0:
            cut.append(list(stop_pose[:2])); break
        cut.append(p)
    park = None
    try:
        from baseline_classic import Planner
        pl = Planner(env.vp_nominal, env._plan_bounds())
        P, _, _ = pl.plan(stop_pose, park_goal, list(env.walls) + list(env.statics), exact=True, exit_pose=tuple(stop_pose))
        if P is not None:
            park = P[:, :2].tolist()
    except Exception:
        park = None
    return cut, park, park_goal


def _along_across(env, zone):
    x, y, yaw = env._odom_pose()
    c = env.vp_nominal.center_offset
    d = np.array([x + c * np.cos(yaw), y + c * np.sin(yaw)]) - zone["centre"]
    h = np.array([np.cos(zone["yaw"]), np.sin(zone["yaw"])])
    return float(d @ h), float(d @ np.array([-h[1], h[0]])), abs((yaw - zone["yaw"] + np.pi) % (2 * np.pi) - np.pi)


def crossed_line(env, zone):
    along, across, yerr = _along_across(env, zone)
    if "line" in zone:                                  # zone around the slot: d m past the slot centre
        return along >= zone["line"] and yerr <= zone["yaw_tol"]
    line = zone["radius"] if ZONE_LINE == "exit" else 0.0
    return along >= line and abs(across) <= zone["radius"] and yerr <= zone["yaw_tol"]


def episode_zone(env, nav, park, seed, render):
    """Like episode(), but the handover is a ZONE: hand over to the parking model as soon as the car is inside it."""
    env.task = "to_zone"
    env.reset(seed=seed)
    k = 0; alt = False
    if blocked(env, 0):
        c0 = np.array(env.slots[0]["centre"])
        cands = sorted((float(np.linalg.norm(np.array(sl["centre"]) - c0)), i) for i, sl in enumerate(env.slots)
                       if i > 0 and sl["type"] == env.slots[0]["type"] and not blocked(env, i))
        if not cands:
            return {"result": "no_space"}
        k = cands[0][1]; alt = True
    zone = set_zone_slot(env, k, ZONE_SLOT_D) if ZONE_SLOT_D is not None else set_zone(env, k)
    if zone is None:
        return {"result": "no_space"}
    if ZONE_LINE and ZONE_SLOT_D is None:                                       # drive THROUGH the zone: nav target 0.3 m beyond the stop line
        line = zone["radius"] if ZONE_LINE == "exit" else 0.0
        g = env.goal.copy(); h = np.array([np.cos(g[2]), np.sin(g[2])])
        env.goal = np.array([g[0] + (line + 0.3) * h[0], g[1] + (line + 0.3) * h[1], g[2]])
        env._make_wps()
    env.tol_override = (-1.0, 0.0, True)              # the env itself never ends the drive phase; the zone does
    orig_scene = env.get_scene
    extra = {"zone": zone}
    if render and ZONE_SLOT_R_SET:                     # 11-30: draw the whole path to the parking pose (display only)
        dpath, ppath, pgoal = display_path(env, k, zone)
        extra.update(path_drive=dpath, path_park=ppath, stop_pt=zone["stop_pt"], wps=[])
        extra_goal = [float(v) for v in pgoal]
    else:
        extra_goal = None

    def _scene():
        sc_ = {**orig_scene(), **extra}
        if extra_goal is not None and env.task == "to_zone":
            sc_["goal"] = extra_goal                    # show the parking target, not the nav target
        if env.task == "park":
            sc_["wps"] = []
        return sc_
    env.get_scene = _scene
    try:
        if render:
            env.render()
        o = env._get_obs(); env.steps = 0; info = {}; inside = False; gears = 0
        for _ in range(int(env.lot["max_episode_steps"])):
            a, _ = nav.predict(o, deterministic=True)
            o, _, _, _, info = env.step(a); gears += int(info.get("gear_change", False))
            if render:
                env.render()
            if info["collision"]:
                break
            if ((ZONE_LINE or ZONE_SLOT_D is not None) and crossed_line(env, zone)) or (ZONE_BRAKE and not ZONE_LINE and in_zone(env, zone, ignore_speed=True)):
                for _b in range(30):                   # brake: keep the steering, speed command 0 (shield/blend still apply)
                    if abs(env.car.v) < 0.05:
                        break
                    o, _, _, _, info = env.step(np.array([env.car.steer / env.vp_nominal.max_steer, 0.0]))
                    if render:
                        env.render()
                    if info["collision"]:
                        break
                inside = not info.get("collision", False); break
            if not ZONE_LINE and ZONE_SLOT_D is None and in_zone(env, zone):
                inside = True; break
        nav_steps = env.steps
        pre = "alt_" if alt else ""
        if not inside:
            return {"result": pre + ("nav_collision" if info.get("collision") else "nav_timeout"), "nav_steps": nav_steps, "gears": gears}
        env.task = "park"; env.tol_override = None
        env.wps, env.wp_dirs, env._path = None, None, None
        env.set_goal_slot(k)
        env._sudden_step = -1
        env._obs_hist = []
        o = env._get_obs(); env.steps = 0; info = {}
        for _ in range(int(env.lot["max_episode_steps"])):
            a, _ = park.predict(o, deterministic=True)
            o, _, _, _, info = env.step(a); gears += int(info.get("gear_change", False))
            if render:
                env.render()
            if info["is_success"] or info["collision"]:
                break
        park_steps = env.steps
        r = "success" if info.get("is_success") else ("park_collision" if info.get("collision") else "park_timeout")
        return {"result": (pre + r) if r != "success" else ("alt_success" if alt else "success"), "nav_steps": nav_steps,
                "park_steps": park_steps, "gears": gears}
    finally:
        env.get_scene = orig_scene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", choices=["perp", "parallel"], required=True)
    ap.add_argument("--nav", default=None, help="default: per slot type (see DEFAULTS)")
    ap.add_argument("--park", default=None)
    ap.add_argument("--difficulty", type=float, default=None)
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=30000)
    ap.add_argument("--boxes", action="store_true", help="unknown random boxes in the aisle (nav replans around them)")
    ap.add_argument("--keepout", action=argparse.BooleanOptionalAction, default=True,
                    help="no boxes in the target slot's turning space (default on)")
    ap.add_argument("--keepout-m", type=float, default=1.5, help="turning space beyond each slot end [m]")
    ap.add_argument("--replan-fallback", action="store_true", help="c4 replanning fallback (default off)")
    ap.add_argument("--handover", default=None, help="handover region 'pos_m,yaw_deg,stop(0/1)' (default: nav config)")
    ap.add_argument("--zone", action="store_true", help="2026-11-27: handover ZONE (drawn; T both directions) instead of a point; "
                    "default nav model = n3_nav for both slot types")
    ap.add_argument("--zone-r", type=float, default=1.0, help="--zone radius [m] (body centre)")
    ap.add_argument("--zone-yaw", type=float, default=20.0, help="--zone heading tolerance [deg]")
    ap.add_argument("--zone-vmax", type=float, default=0.3, help="--zone max speed at the handover [m/s] (0.05 = stopped)")
    ap.add_argument("--zone-slot-d", type=float, default=None,
                    help="2026-11-30: zone = 3 m circle around the target slot; stop d m past the slot centre, then hand over")
    ap.add_argument("--zone-slot-r", type=float, default=None,
                    help="--zone-slot-d: zone radius around the slot centre [m]; stop at the latest just before leaving it "
                         "(default: drawn with radius d, stop limit 3 m)")
    ap.add_argument("--zone-brake", action="store_true", help="--zone: brake to a stop as soon as the car is inside, then hand over")
    ap.add_argument("--zone-line", choices=["exit", "centre", "none"], default="centre",
                    help="--zone: drive through, brake when the body centre crosses the stop line (default centre = the old "
                         "handover point; none = hand over on entering the zone)")
    ap.add_argument("--out", default=None, help="--zone: per-episode results (json)")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--fps", type=int, default=10)
    args = ap.parse_args()
    global HANDOVER
    if args.handover:
        hp, hy, hs = args.handover.split(","); HANDOVER = (float(hp), np.radians(float(hy)), hs.strip() == "1")
    park_path, d, nav_path = DEFAULTS[args.scene]
    if args.zone:
        nav_path = "models/n3_nav/final.zip"          # one nav model for both slot types (--nav to override)
        ZONE["radius"], ZONE["yaw_tol_deg"], ZONE["vmax"] = args.zone_r, args.zone_yaw, args.zone_vmax
        global ZONE_BRAKE, ZONE_LINE, ZONE_SLOT_D
        global ZONE_SLOT_R, ZONE_SLOT_R_SET
        ZONE_SLOT_D = args.zone_slot_d
        if args.zone_slot_r is not None:
            ZONE_SLOT_R, ZONE_SLOT_R_SET = args.zone_slot_r, True
        ZONE_BRAKE, ZONE_LINE = args.zone_brake, (None if args.zone_line == "none" else args.zone_line)
    args.nav = args.nav or nav_path
    park_path = args.park or park_path
    d = args.difficulty if args.difficulty is not None else d
    cfg = load_config(str(Path(args.nav).parent / "config.yaml"), stage="nav")
    cfg["render"]["fps"] = args.fps
    if args.boxes and args.keepout:
        cfg["lot"]["manoeuvre_keepout"] = args.keepout_m   # c1: boxes are not placed in the target slot's turning space
    if args.replan_fallback:
        cfg["nav"]["waypoints"]["replan_fallback"] = True   # c4: smaller margin / back-off when a replan fails
    if not args.boxes:
        cfg["lot"]["random_obstacles"] = [0, 0]; cfg["nav"]["sudden_obstacle_prob"] = 0.0
    nav = load_nav_model(args.nav, cfg, "cpu", env="lot")
    park = load_nav_model(park_path, load_config(str(Path(park_path).parent / "config.yaml"), stage="nav"), "cpu", env="lot")
    env = LotEnv(cfg, render_mode="human" if args.render else None, shield=True, scene=args.scene, difficulty=d, task="to_zone")
    if args.zone:
        import json
        rows = []
        for ep in range(args.episodes):
            r = episode_zone(env, nav, park, args.seed + ep, args.render); r["seed"] = args.seed + ep; rows.append(r)
            if args.render or args.episodes <= 10:
                print(f"seed {args.seed + ep}: {r['result']}  drive {0.1 * r.get('nav_steps', 0):.1f}s  park {0.1 * r.get('park_steps', 0):.1f}s")
        tried = [r for r in rows if r["result"] != "no_space"]
        c = Counter(r["result"].replace("alt_", "") for r in tried)
        succ = [r for r in tried if r["result"].endswith("success")]
        print(f"{args.scene} zone: tried {len(tried)}/{len(rows)}  " + "  ".join(f"{k} {100 * v / max(len(tried), 1):.1f}%" for k, v in sorted(c.items()))
              + (f"  | success: drive {0.1 * np.mean([r['nav_steps'] for r in succ]):.1f}s park {0.1 * np.mean([r['park_steps'] for r in succ]):.1f}s" if succ else ""))
        if args.out:
            Path(args.out).write_text(json.dumps(rows))
        return
    res = Counter()
    for ep in range(args.episodes):
        r = episode(env, nav, park, args.seed + ep, args.render)
        res[r] += 1
        if args.render or args.episodes <= 10:
            print(f"seed {args.seed + ep}: {r}")
    n = args.episodes
    tried = n - res["no_space"]
    res["success"] += res.get("alt_success", 0)
    print(f"{args.scene} d={d}: no space (slot blocked, skipped) {res['no_space']}/{n};  of the {tried} tried: "
          f"success {100 * res['success'] / max(tried, 1):.1f}%  " +
          "  ".join(f"{k} {100 * v / max(tried, 1):.1f}%" for k, v in sorted(res.items()) if k not in ("success", "no_space")))


if __name__ == "__main__":
    main()
