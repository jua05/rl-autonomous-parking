"""v2: sensor-agnostic, ray-based goal-reaching environment (GoalEnv / HER compatible).

What the POLICY sees (after ``RelGoalExtractor`` in ``parking_rl/nets.py``):
    24 ray distances  (72 rays every 5 deg from the body centre, min-pooled by 3, / max_range)
     2 own motion     (v / max_speed, steer / max_steer)
     4 goal in ego frame (dx / max_range, dy / max_range, cos dyaw, sin dyaw)
  = 30 numbers. No absolute coordinates reach the network.

What the ENV returns (Dict, so HER can relabel goals consistently):
    observation   (30,) = [24 rays, v, steer, x/s, y/s, cos yaw, sin yaw]  (odometry pose; the
                   pose part is only used by the extractor to express the goal in the ego frame)
    achieved_goal (4,)  = [x/s, y/s, cos yaw, sin yaw]   odometry frame (start pose = origin-ish)
    desired_goal  (4,)  = same for the goal
Odometry noise (drift growing with distance travelled) is applied to the pose in
``observation`` / ``achieved_goal``; collisions and success use the TRUE pose.
"""
from __future__ import annotations

from typing import Any, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..config import load_config
from ..geometry import polygons_overlap, rect_corners, wrap_angle
import dataclasses

from ..vehicle import KinematicBicycle, VehicleParams

N_POOLED_MAX = 64


def cast_rays(origin: np.ndarray, yaw: float, angles: np.ndarray, segs: np.ndarray, max_range: float) -> np.ndarray:
    """Distance along each ray (world angle yaw + angles) to the nearest segment, capped at max_range.
    segs: (M, 4) = x1, y1, x2, y2."""
    if len(segs) == 0:
        return np.full(len(angles), max_range)
    th = yaw + angles
    d = np.stack([np.cos(th), np.sin(th)], 1)                     # (R, 2)
    p = segs[:, :2]; e = segs[:, 2:] - segs[:, :2]                # (M, 2)
    w = p - origin                                                # (M, 2)
    den = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]   # (R, M)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[None, :, 0] * e[None, :, 1] - w[None, :, 1] * e[None, :, 0]) / den   # along ray
        u = (w[None, :, 0] * d[:, None, 1] - w[None, :, 1] * d[:, None, 0]) / den   # along segment
    ok = (np.abs(den) > 1e-12) & (t >= 0) & (u >= 0) & (u <= 1)
    t = np.where(ok, t, np.inf)
    return np.minimum(t.min(1), max_range)


def inflate_rect(poly: np.ndarray, pad: float) -> np.ndarray:
    """Grow a rectangle (4 corners, CCW from rect_corners) by ``pad`` on every side."""
    if pad <= 0:
        return poly
    ex = (poly[0] - poly[1]); ex /= np.linalg.norm(ex)   # length axis
    ey = (poly[1] - poly[2]); ey /= np.linalg.norm(ey)   # width axis
    sgn = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])
    return poly + pad * (sgn[:, :1] * ex + sgn[:, 1:] * ey)


def poly_segments(polys) -> np.ndarray:
    out = []
    for p in polys:
        p = np.asarray(p)
        q = np.roll(p, -1, 0)
        out.append(np.concatenate([p, q], 1))
    return np.concatenate(out, 0) if out else np.zeros((0, 4))


class NavEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(self, config: Optional[dict] = None, render_mode: Optional[str] = None,
                 n_obstacles: Optional[tuple] = None, domain_rand: Optional[bool] = None,
                 shield: Optional[bool] = None, shield_prob: float = 1.0, **_ignored):
        super().__init__()
        self.cfg = config if config is not None else load_config(stage="nav")
        self.render_mode = render_mode
        nv = self.cfg["nav"]
        self.nav = nv
        self.vp_nominal = VehicleParams.from_config(self.cfg["vehicle"])
        self.vp = self.vp_nominal
        dr = nv.get("domain_randomization") or {}
        self.pad = float(nv.get("collision_padding", 0.0))
        sh = nv.get("shield") or {}
        self.shield = bool(sh.get("enabled", False) if shield is None else shield)
        self.shield_horizon = float(sh.get("horizon_s", 0.5))
        self.shield_margin = float(sh.get("margin", 0.03))
        self.shield_count = 0
        self.shield_prob = float(shield_prob)   # training: shield only in this share of episodes
        self.shield_active = self.shield
        self.total_steps = 0
        self.shield_penalty = float(sh.get("penalty", 0.0))
        self.shield_noise_buffer = float(sh.get("noise_buffer", 0.015))
        self.shield_project = bool(sh.get("project", False))
        self.shield_slow_steps = tuple(sh.get("slow_steps", []))
        self.shield_creep = float(sh.get("creep_speed", 0.0))            # [m/s]
        self.shield_contact_buffer = float(sh.get("contact_buffer", 0.005))
        cb = sh.get("creep_bold")      # [speed_threshold, buffer]: bold margins when creeping
        self.creep_bold = None if cb is None else (float(cb[0]), float(cb[1]))
        # the shield uses a dense scan (a real lidar gives 360-720 points); the policy keeps 72 -> 24
        self.shield_angles = np.arange(int(sh.get("n_rays", 360))) * 2 * np.pi / int(sh.get("n_rays", 360))
        self._fired = False
        self.dr = dr if (domain_rand if domain_rand is not None else dr.get("enabled", False)) else None
        self.dt = float(self.cfg["sim"]["dt"])
        self.n_sub = int(self.cfg["sim"].get("collision_substeps", 1))
        self.car = KinematicBicycle(self.vp, self.dt)
        self.pos_scale = float(self.cfg["observation"]["pos_scale"])
        r = self.cfg["reward"]
        self.w = np.asarray(r["weights"], dtype=np.float64)
        self.p = float(r["p"])
        self.collision_penalty = float(r["collision_penalty"])
        self.steer_change_penalty = float(r.get("steer_change_penalty", 0.0) or 0.0)
        self.gear_change_penalty = float(r.get("gear_change_penalty", 0.0) or 0.0)
        # proximity: penalise SPEED when close to something (nav3 crashed at ~1 m/s, 0.3-0.45 m from the
        # nearest obstacle). pen = k * max(0, 1 - d_min / d_safe) * |v| / v_max per step (goal-independent)
        self.prox_k = float(r.get("proximity_penalty", 0.0) or 0.0)
        self.prox_d = float(r.get("proximity_distance", 0.6))
        self.prox_directional = bool(r.get("proximity_directional", False))
        self.prox_free_speed = float(r.get("proximity_free_speed", 0.0))
        self.blend = float(nv.get("action_blend", 1.0))
        self.wp_cfg = nv.get("waypoints") or {}
        self.sudden_p = float(nv.get("sudden_obstacle_prob", 0.0))
        self.wps = None
        self.gear_near_extra = float(r.get("gear_near_extra", 0.0))
        self.stall_k = float(r.get("stall_penalty", 0.0))
        # a5: success bonus (HER-consistent: success recomputed from achieved/desired goal + speed) and a small
        # penalty for moving within near_move_dist of the goal (parallel: creeping at 0.05-0.07 m/s, never "stopped")
        self.succ_bonus = float(r.get("success_bonus", 0.0) or 0.0)
        self.near_move_k = float(r.get("near_move_penalty", 0.0) or 0.0)
        self.near_move_d = float(r.get("near_move_dist", 0.15))
        # p1: "progress" reward (parking). Markov for HER: the previous achieved goal travels in info["prev_ag"].
        pr = r.get("progress") or {}
        self.progress = bool(pr.get("enabled", False))
        if self.progress:
            self.pg_k = float(pr.get("k", 1.0))                       # per metre of error reduction
            self.pg_yaw_m = float(pr.get("yaw_m_per_rad", 0.573))     # 10 deg ~ 10 cm
            self.pg_bonus = [tuple(b) for b in pr.get("bonuses", [[0.2, 2.0], [0.1, 3.0]])]   # (pos radius, bonus) once
            self.pg_success = float(pr.get("success", 10.0))
            self.pg_collision = float(pr.get("collision", -20.0))
            self.pg_time = float(pr.get("time", 0.01))
            self.pg_steer = float(pr.get("steer_change", 0.1))
            self.pg_gear_free = int(pr.get("gear_free", 10))
            self.pg_gear = float(pr.get("gear", 0.1))
            self.pg_stuck_steps = int(pr.get("stuck_steps", 50))      # no improvement of the best error for 5 s
            self.pg_stuck_eps = float(pr.get("stuck_eps", 0.01))
            self.pg_stuck = float(pr.get("stuck", -10.0))
        # r2: potential-based shaping with the GEODESIC (obstacle-avoiding) distance to the goal.
        # Only added to the env reward of real transitions (not in compute_reward / HER relabels).
        self.geo_k = float(r.get("geodesic_shaping", 0.0))
        # n1: progress along the planned (Hybrid A*) path + small penalty for reversing where the plan goes forward.
        # Env reward only (not in compute_reward / HER relabels), like the geodesic shaping.
        self.path_k = float(r.get("path_progress", 0.0))
        self.unplanned_rev_k = float(r.get("unplanned_reverse_penalty", 0.0))
        self._path = None
        self.geo_gamma = float(self.cfg["sac"]["gamma"])
        yn = r.get("yaw_weight_near")
        self.yaw_w_near = None if yn is None else float(yn)
        self.yaw_near_d = float(r.get("yaw_near_distance", 0.5))
        self.pos_tol, self.yaw_tol = float(r["pos_tol"]), float(r["yaw_tol"])
        sm = r.get("success_max_speed")
        self.stop_speed = None if sm is None else float(sm)
        rc = nv["rays"]
        self.n_rays, self.pool, self.max_range = int(rc["n_rays"]), int(rc["pool"]), float(rc["max_range"])
        self.ray_noise = float(rc.get("noise_std", 0.0))
        self.obs_avg = int(rc.get("avg_frames", 1))
        self.angles = np.arange(self.n_rays) * 2 * np.pi / self.n_rays
        # body-clearance mode: each ray value = gap between the (padded) car body and the obstacle
        self.body_clearance = bool(rc.get("body_clearance", False))
        sc = nv.get("speed_cap") or {}
        self.speed_cap = sc if sc.get("enabled", False) else None
        self.n_pooled = self.n_rays // self.pool
        self.obs_dim = self.n_pooled + 2 + 4
        self.n_obstacles = tuple(n_obstacles) if n_obstacles is not None else tuple(nv["obstacles"]["count_range"])
        self.max_steps = int(nv["max_episode_steps"])
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Dict({
            "observation": spaces.Box(-10.0, 10.0, shape=(self.obs_dim,), dtype=np.float32),
            "achieved_goal": spaces.Box(-10.0, 10.0, shape=(4,), dtype=np.float32),
            "desired_goal": spaces.Box(-10.0, 10.0, shape=(4,), dtype=np.float32),
        })
        self.obstacles: list[np.ndarray] = []
        self.goal = np.zeros(3)
        self._renderer = None
        self._last_success = False
        self.delay = 0.0

    # ------------------------------------------------------------------ scene
    def _body(self, x, y, yaw, margin=0.0):
        c = self.vp.center_offset
        return rect_corners(x + c * np.cos(yaw), y + c * np.sin(yaw), yaw, self.vp.length + 2 * margin,
                            self.vp.width + 2 * margin)

    def _sample_pose(self, h):
        return np.array([*self.np_random.uniform(-h, h, 2), self.np_random.uniform(-np.pi, np.pi)])

    def _randomize_vehicle(self):
        """Per-episode wheelbase / max steer / steering bias (not observed by the policy)."""
        nom = self.vp_nominal
        if not self.dr:
            self.vp, self.car.p, self.car.steer_bias, self.delay = nom, nom, 0.0, 0.0
            return
        L = self.np_random.uniform(*self.dr["wheelbase_range"])
        ms = np.radians(self.np_random.uniform(*self.dr["max_steer_range_deg"]))
        # body rectangle fixed (0.53 x 0.42); axles stay centred in the body: overhangs = (length - L) / 2
        kw = dict(wheelbase=float(L), max_steer=float(ms), rear_overhang=(nom.length - L) / 2.0)
        if self.dr.get("steer_rate_range_deg"):
            kw["max_steer_rate"] = float(np.radians(self.np_random.uniform(*self.dr["steer_rate_range_deg"])))
        if self.dr.get("accel_range"):
            kw["max_accel"] = float(self.np_random.uniform(*self.dr["accel_range"]))
        self.delay = float(self.np_random.uniform(*self.dr["delay_range_s"])) if self.dr.get("delay_range_s") else 0.0
        vp = dataclasses.replace(nom, **kw)
        self.vp, self.car.p = vp, vp
        self.car.steer_bias = float(np.radians(self.np_random.uniform(-1, 1) * self.dr["steer_bias_deg"]))

    def _setup(self):
        nv = self.nav
        self._randomize_vehicle()
        H = float(nv["arena_half_extent"])
        self.H = H
        t = 0.2
        self.walls = [rect_corners(0, H + t / 2, 0, 2 * H + 2 * t, t), rect_corners(0, -H - t / 2, 0, 2 * H + 2 * t, t),
                      rect_corners(H + t / 2, 0, 0, t, 2 * H), rect_corners(-H - t / 2, 0, 0, t, 2 * H)]
        h = H - float(nv["spawn_margin"])
        while True:
            start, goal = self._sample_pose(h), self._sample_pose(h)
            if np.linalg.norm(start[:2] - goal[:2]) >= nv["min_start_goal_dist"]:
                break
        self.goal = goal
        self.car.reset(*start)
        oc = nv["obstacles"]
        lo, hi = self.n_obstacles
        n = int(self.np_random.integers(lo, hi + 1)) if hi > 0 else 0
        m = float(oc["clear_margin"])
        keep = [self._body(*start, m), self._body(*goal, m)]
        boxes = []
        # with probability blocking_prob the first box sits on the straight line start -> goal,
        # so the policy must learn to detour (nav2 got stuck shuttling in front of such boxes)
        if self.np_random.random() < float(oc.get("wall_prob", 0.0)):
            mid = (start[:2] + goal[:2]) / 2; d = goal[:2] - start[:2]
            ang = np.arctan2(d[1], d[0]) + np.pi / 2
            wall = rect_corners(mid[0], mid[1], ang, self.np_random.uniform(1.4, 2.4), self.np_random.uniform(0.1, 0.2))
            if not any(polygons_overlap(wall, k) for k in keep):
                boxes.append(wall)
        block = n > 0 and self.np_random.random() < float(oc.get("blocking_prob", 0.0))
        for k in range(n):
            for _try in range(100):
                w, l = self.np_random.uniform(*oc["size_range"], 2)
                if block and k == 0 and _try < 50:
                    a = self.np_random.uniform(0.3, 0.7)
                    cx, cy = start[:2] + a * (goal[:2] - start[:2]) + self.np_random.normal(0, 0.05, 2)
                else:
                    cx, cy = self.np_random.uniform(-H + 0.2, H - 0.2, 2)
                b = rect_corners(cx, cy, self.np_random.uniform(0, np.pi), w, l)
                if not any(polygons_overlap(b, k) for k in keep):
                    boxes.append(b)
                    break
        self.obstacles = boxes
        self._segs = poly_segments(self.walls + self.obstacles)
        # odometry: believed pose = true pose + drift that grows with distance travelled
        self.odom_err = np.zeros(3)
        self.travelled = 0.0

    # ------------------------------------------------------------------ obs
    def _odom_pose(self):
        return np.array([self.car.x, self.car.y, self.car.yaw]) + self.odom_err

    def _pose_vec(self, x, y, yaw):
        return np.array([x / self.pos_scale, y / self.pos_scale, np.cos(yaw), np.sin(yaw)], dtype=np.float32)

    def _body_extent(self) -> np.ndarray:
        """Distance from the body centre to the padded body edge along each ray direction."""
        hl, hw = self.vp.length / 2 + self.pad, self.vp.width / 2 + self.pad
        c, s = np.abs(np.cos(self.angles)), np.abs(np.sin(self.angles))
        return np.minimum(hl / np.maximum(c, 1e-9), hw / np.maximum(s, 1e-9))

    def clearances(self, noisy=True) -> np.ndarray:
        """Measured gap between the padded body and the nearest obstacle along each ray [m]."""
        return np.clip(self.rays(noisy) - self._body_extent(), 0.0, self.max_range)

    def directional_clearance(self, direction: float, noisy=True, half_width=np.radians(60)) -> float:
        """Smallest body clearance within +-half_width around the driving direction
        (direction > 0: forward sector, < 0: rear sector)."""
        c = self.clearances(noisy)
        ang = np.arctan2(np.sin(self.angles), np.cos(self.angles))
        sector = np.abs(ang) <= half_width if direction >= 0 else np.abs(np.pi - np.abs(ang)) <= half_width
        return float(c[sector].min())

    def rays(self, noisy=True) -> np.ndarray:
        # r1: one noisy scan per control step, shared by the observation and the shield
        key = (self.steps, id(self._segs), self.car.x, self.car.y, self.car.yaw)
        if noisy and getattr(self, "_scan_key", None) == key:
            return self._scan_cache
        bx, by = self.car.body_center()
        d = cast_rays(np.array([bx, by]), self.car.yaw, self.angles, self._segs, self.max_range)
        if noisy and self.ray_noise > 0:
            d = d + self.np_random.normal(0, self.ray_noise, d.shape)
        d = np.clip(d, 0.0, self.max_range)
        if noisy:
            self._scan_key, self._scan_cache = key, d
        return d

    def _get_obs(self):
        c = self.car
        raw = self.clearances() if self.body_clearance else self.rays()
        if self.obs_avg > 1:   # r1: average the last frames (sensor noise -> jitter)
            self._obs_hist = (getattr(self, "_obs_hist", []) + [raw])[-self.obs_avg:]
            raw = np.mean(self._obs_hist, 0)
        d = raw.reshape(self.n_pooled, self.pool).min(1) / self.max_range
        op = self._odom_pose()
        o = np.concatenate([d, [c.v / self.vp.max_speed, c.steer / self.vp_nominal.max_steer], self._pose_vec(*op)]).astype(np.float32)
        tgt = self.wps[self.wp_i] if self.wps else self.goal
        return {"observation": o, "achieved_goal": self._pose_vec(*op), "desired_goal": self._pose_vec(*tgt)}

    # ------------------------------------------------------------------ reward (HER-compatible)
    def _errors(self, achieved, desired):
        dd = achieved - desired
        pos_err = np.linalg.norm(dd[..., :2], axis=-1) * self.pos_scale
        cross = achieved[..., 3] * desired[..., 2] - achieved[..., 2] * desired[..., 3]
        dot = achieved[..., 2] * desired[..., 2] + achieved[..., 3] * desired[..., 3]
        return pos_err, np.abs(np.arctan2(cross, dot))

    @staticmethod
    def _info_array(info, key, shape, default=0.0):
        if isinstance(info, dict):
            return float(info.get(key, default))
        if info is None:
            return default
        a = np.array([float(i.get(key, default)) if i is not None else default for i in np.ravel(info)])
        return a.reshape(shape) if shape else a.item()

    def _pg_err(self, ag, dg):
        pos, yaw = self._errors(ag, dg)
        return pos, pos + self.pg_yaw_m * yaw, yaw

    def _progress_reward(self, ag, dg, info):
        if isinstance(info, dict):
            prev = np.asarray(info.get("prev_ag", ag), dtype=np.float64)
        else:   # a missing prev_ag (should not happen) counts as no progress
            flat_ag = ag.reshape(-1, ag.shape[-1])
            prev = np.array([np.asarray(i.get("prev_ag", flat_ag[j]) if i is not None else flat_ag[j], dtype=np.float64)
                             for j, i in enumerate(np.ravel(info))]).reshape(ag.shape)
            self._pg_missing = getattr(self, "_pg_missing", 0) + sum(1 for i in np.ravel(info) if i is None or "prev_ag" not in i)
        pos, e, yaw = self._pg_err(ag, dg)
        ppos, pe, _ = self._pg_err(prev, dg)
        r = self.pg_k * (pe - e)
        for rad, b in self.pg_bonus:      # crossing inwards +b, outwards -b (no farming)
            r = r + b * ((ppos >= rad) & (pos < rad)) - b * ((ppos < rad) & (pos >= rad))
        shp = r.shape if np.ndim(r) else ()
        spd = self._info_array(info, "speed", shp)
        succ = (pos < self.pos_tol) & (yaw < self.yaw_tol) & (spd < (self.stop_speed if self.stop_speed is not None else 1e9))
        r = r + self.pg_success * succ - self.pg_time
        r = r + self.pg_collision * self._info_array(info, "collision", shp)
        r = r - self.pg_steer * self._info_array(info, "steer_change", shp)
        r = r - self.pg_gear * self._info_array(info, "gear_excess", shp)
        r = r + self.pg_stuck * self._info_array(info, "stuck", shp)
        return r

    def compute_reward(self, achieved_goal, desired_goal, info):
        ag = np.asarray(achieved_goal, dtype=np.float64); dg = np.asarray(desired_goal, dtype=np.float64)
        if self.progress:
            return self._progress_reward(ag, dg, info)
        w = self.w
        if self.yaw_w_near is not None:   # larger heading weight close to the goal (final alignment)
            pos = np.linalg.norm((ag - dg)[..., :2], axis=-1) * self.pos_scale
            k = np.clip(1.0 - pos / self.yaw_near_d, 0.0, 1.0)[..., None]
            w = self.w + k * np.array([0.0, 0.0, 1.0, 1.0]) * (self.yaw_w_near - self.w[2])
        dist = np.sum(np.abs((ag - dg) * w), axis=-1)
        reward = -np.power(dist, self.p)
        shp = reward.shape if reward.ndim else ()
        reward = reward + self.collision_penalty * self._info_array(info, "collision", shp)
        reward = reward - self.steer_change_penalty * self._info_array(info, "steer_change", shp)
        g = self._info_array(info, "gear_change", shp)
        if self.gear_near_extra or self.stall_k:
            pos = np.linalg.norm((ag - dg)[..., :2], axis=-1) * self.pos_scale
        if self.gear_near_extra:   # r1: switching direction close to the goal costs more (final shuffling)
            g = g * (1.0 + self.gear_near_extra * np.clip(1.0 - pos / 0.5, 0.0, 1.0))
        reward = reward - self.gear_change_penalty * g
        if self.stall_k:           # r1: standing still while far from the goal (freezing)
            spd = self._info_array(info, "speed", shp)
            reward = reward - self.stall_k * ((spd < 0.03) & (pos > 0.3))
        reward = reward - self.prox_k * self._info_array(info, "proximity", shp)
        reward = reward - self.shield_penalty * self._info_array(info, "shield", shp)
        if self.succ_bonus or self.near_move_k:
            pos_e, yaw_e = self._errors(ag, dg)
            spd = self._info_array(info, "speed", shp)
            if self.succ_bonus:
                stop_ok = (spd < self.stop_speed) if self.stop_speed is not None else True
                reward = reward + self.succ_bonus * ((pos_e < self.pos_tol) & (yaw_e < self.yaw_tol) & stop_ok)
            if self.near_move_k:
                reward = reward - self.near_move_k * (pos_e < self.near_move_d) * spd / self.vp.max_speed
        return reward

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._setup()
        self.shield_active = self.shield and (self.shield_prob >= 1.0 or self.np_random.random() < self.shield_prob)
        self.steps = 0
        self._last_dir = 0
        self._scan_hist = []
        self._obs_hist = []
        self._prev_cmd = np.zeros(2)
        self._prev_action = np.zeros(2)
        self._trail = [[self.car.x, self.car.y, self.car.yaw]]
        self._last_success = False
        self.wps, self.wp_i = None, 0
        self.wp_dirs, self._path = None, None
        self._known_boxes = set()
        if self.wp_cfg and self._wp_allowed() and self.np_random.random() < float(self.wp_cfg.get("prob", 0.0)):
            self._make_wps()
        self._sudden_step = int(self.np_random.integers(10, 60)) if (self._sudden_allowed() and self.np_random.random() < self.sudden_p) else -1
        self._geo_reset()
        obs = self._get_obs()
        if self.progress:
            self._prev_ag = obs["achieved_goal"].copy()
            self._gear_n, self._best_e, self._since_best, self._pg_wp = 0, np.inf, 0, self.wp_i
        return obs, self._info(obs, False)

    def _wp_allowed(self):
        return True

    def _sudden_allowed(self):
        return True

    def _geo_reset(self):
        if not self.geo_k:
            return
        from ..planner import distance_field, field_value
        # r2b: small inflation only - with the full half-width the rear axle often sat in a "blocked" cell
        # near walls, the field returned 1e6 and the shaping produced huge spikes (wall test: 0% success)
        self._geo = distance_field(self.goal[:2], self.walls + self.obstacles, self._plan_bounds(), res=0.05,
                                   inflate=0.05)
        self._phi = -field_value(self._geo, self.car.x, self.car.y)

    def _make_wps(self):
        """Plan waypoints from the current pose to the goal. planner 'hybrid' (n1): Hybrid A* with the turning
        radius, waypoints carry a driving direction; otherwise the r1 grid A*."""
        start = (self.car.x, self.car.y, self.car.yaw)
        if self.wp_cfg.get("planner") == "hybrid":
            from ..planner import plan_hybrid
            def ph(st, mg):
                return plan_hybrid(st, tuple(self.goal), self._plan_polys(), self._plan_bounds(), self.vp.length,
                                   self.vp.width, self.vp.center_offset, radius=float(self.wp_cfg.get("radius", 0.86)),
                                   margin=mg, spacing=float(self.wp_cfg.get("spacing", 0.5)))
            m0 = float(self.wp_cfg.get("margin", 0.05))
            w = ph(start, m0)
            self.replan_stats = getattr(self, "replan_stats", {"calls": 0, "fail_first": 0, "fail_all": 0})
            self.replan_stats["calls"] += 1
            if not w and self.wp_cfg.get("replan_fallback", False):
                # c4: the car is often already inside the planning margin of a just-seen box (start pose collides
                # with the inflated map -> no expansion is valid). 1) smaller margins, 2) back off 0.3 m and plan.
                self.replan_stats["fail_first"] += 1
                for mg in (0.05, 0.02):
                    if mg < m0 and not w:
                        w = ph(start, mg)
                if not w:
                    from ..geometry import polygons_overlap
                    for back in (0.3, 0.5):
                        bx = (start[0] - back * np.cos(start[2]), start[1] - back * np.sin(start[2]), start[2])
                        body = self._body(*bx, 0.02)
                        if any(polygons_overlap(body, o) for o in self.walls + self.obstacles):
                            continue
                        w2 = ph(bx, 0.05)
                        if w2:
                            w = [(bx[0], bx[1], bx[2], -1)] + list(w2); break
            if not w:
                self.replan_stats["fail_all"] += 1
                return False
            self.wps = [np.array(p[:3]) for p in w]; self.wp_dirs = [int(p[3]) for p in w]
        else:
            from ..planner import plan
            w = plan(start, tuple(self.goal), self.walls + self.obstacles, self._plan_bounds(),
                     inflate=float(self.wp_cfg.get("inflate", 0.28)), spacing=float(self.wp_cfg.get("spacing", 0.5)))
            if not w or len(w) < 2:
                return False
            self.wps = [np.array(p) for p in w]; self.wp_dirs = [1] * len(w)
        self.wp_i = 0
        pts = np.array([start[:2]] + [p[:2] for p in self.wps])
        seg = np.diff(pts, axis=0)
        self._path = {"p": pts, "seg": seg, "len": np.linalg.norm(seg, axis=1),
                      "cum": np.concatenate([[0.0], np.cumsum(np.linalg.norm(seg, axis=1))]), "dir": np.array(self.wp_dirs)}
        self._path_s, self._path_k = 0.0, 0
        self._best_path_s, self._stall_n = 0.0, 0
        return True

    def _plan_polys(self):
        """n2: with wp 'unknown_boxes' the planner only knows the map (walls + parked cars) plus boxes the sensors have
        already seen; otherwise every obstacle."""
        if not self.wp_cfg.get("unknown_boxes", False):
            return self.walls + self.obstacles
        statics = getattr(self, "statics", [])
        return self.walls + list(statics) + [self.obstacles[i] for i in sorted(self._known_boxes)]

    def _replan_triggers(self):
        """n2: replan when an unseen box comes within sensing range near the remaining path, or when there was no
        progress along the path for `stall_replan_s`."""
        if self._path is None or not self.wp_cfg.get("unknown_boxes", False):
            return False
        statics_ids = {id(o) for o in getattr(self, "statics", [])}
        P = self._path; k0 = self._path_k
        rem = np.vstack([[self.car.x, self.car.y], P["p"][k0 + 1:]])
        trig = False
        for i, ob in enumerate(self.obstacles):
            if i in self._known_boxes or id(ob) in statics_ids:
                continue
            ob = np.asarray(ob)
            if np.min(np.hypot(ob[:, 0] - self.car.x, ob[:, 1] - self.car.y)) > float(self.wp_cfg.get("sense_range", 1.5)):
                continue
            q = np.vstack([ob, ob.mean(0)])
            dmin = np.inf
            for a, b in zip(rem[:-1], rem[1:]):
                e = b - a; L2 = max(e @ e, 1e-9)
                t = np.clip(((q - a) @ e) / L2, 0, 1)
                dmin = min(dmin, float(np.min(np.linalg.norm(a + t[:, None] * e - q, axis=1))))
            if dmin < self.vp.width / 2 + float(self.wp_cfg.get("path_clearance", 0.15)):
                self._known_boxes.add(i); trig = True
        if self._path_s > self._best_path_s + 0.05:
            self._best_path_s, self._stall_n = self._path_s, 0
        else:
            self._stall_n += 1
        if self._stall_n >= int(float(self.wp_cfg.get("stall_replan_s", 2.0)) / self.dt):
            self._stall_n = 0; trig = True
        return trig

    def _path_project(self):
        """Arc length of the car's projection on the planned path (search near the last segment) and its direction."""
        P = self._path; x = np.array([self.car.x, self.car.y]); best = (np.inf, self._path_s, self._path_k)
        for k in range(max(0, self._path_k - 1), min(len(P["seg"]), self._path_k + 3)):
            L = P["len"][k]
            t = 0.0 if L < 1e-9 else float(np.clip((x - P["p"][k]) @ P["seg"][k] / (L * L), 0.0, 1.0))
            d = float(np.linalg.norm(P["p"][k] + t * P["seg"][k] - x))
            if d < best[0]:
                best = (d, P["cum"][k] + t * L, k)
        return best[1], best[2], int(P["dir"][best[2]])

    def _replan(self):
        if self._make_wps():
            self.replans = getattr(self, "replans", 0) + 1

    def _plan_bounds(self):
        H = self.H
        return (-H, H, -H, H)

    def _maybe_sudden_obstacle(self):
        """r1: drop a box 0.6-1.0 m ahead of the car (on the path) at a random moment."""
        c = self.car
        for _ in range(20):
            dist = self.np_random.uniform(0.6, 1.0)
            heading = c.yaw if c.v >= 0 else c.yaw + np.pi
            px, py = c.x + dist * np.cos(heading), c.y + dist * np.sin(heading)
            w, l = self.np_random.uniform(0.15, 0.35, 2)
            b = rect_corners(px, py, self.np_random.uniform(0, np.pi), w, l)
            if not polygons_overlap(b, self._body(c.x, c.y, c.yaw, 0.2)) and not polygons_overlap(b, self._body(*self.goal, 0.15)):
                self.obstacles = self.obstacles + [b]
                self._segs = poly_segments(self.walls + self.obstacles)
                if self.wps and self.wp_cfg.get("replan", True) and not self.wp_cfg.get("unknown_boxes", False):
                    self._replan()   # r1b: route around the new obstacle (like re-running A* when the sensors see it)
                self._geo_reset()
                return

    def _true_errors(self):
        a = self._pose_vec(self.car.x, self.car.y, self.car.yaw).astype(np.float64)
        return self._errors(a, self._pose_vec(*self.goal).astype(np.float64))

    def _info(self, obs, collision, steer_change=0.0, gear_change=False):
        pos_err, yaw_err = self._true_errors()
        tol = getattr(self, "tol_override", None)      # (pos, yaw, need_stop) for handover-zone driving (A4)
        ptol, ytol, need_stop = tol if tol else (self.pos_tol, self.yaw_tol, True)
        stopped = (not need_stop) or self.stop_speed is None or abs(self.car.v) < self.stop_speed
        success = bool(pos_err < ptol and yaw_err < ytol and stopped)
        return {"is_success": success, "collision": bool(collision), "pos_err": float(pos_err),
                "yaw_err": float(yaw_err), "steer_change": float(steer_change), "gear_change": bool(gear_change),
                "speed": float(abs(self.car.v))}

    def _collides(self, poly):
        cands = self.walls + self.obstacles
        if not hasattr(self, "_ob_cache") or self._ob_cache[0] is not self._segs:
            cen = np.array([o.mean(0) for o in cands]); rad = np.array([np.linalg.norm(o - o.mean(0), axis=1).max() for o in cands])
            self._ob_cache = (self._segs, cen, rad)
        _, cen, rad = self._ob_cache
        c = poly.mean(0); r = np.linalg.norm(poly - c, axis=1).max()
        close = np.linalg.norm(cen - c, axis=1) <= rad + r
        return any(polygons_overlap(poly, cands[i]) for i in np.nonzero(close)[0])

    # ------------------------------------------------------------------ dense scan, swept clearance
    def _dense_scan_points(self) -> np.ndarray:
        """Hit points of a dense 360-ray scan (3-scan average), world frame. Deployable: a 2D lidar."""
        bx, by = self.car.body_center()
        if len(self.shield_angles) == len(self.angles):
            dd = self.rays(noisy=True)
        else:
            dd = cast_rays(np.array([bx, by]), self.car.yaw, self.shield_angles, self._segs, self.max_range)
            if self.ray_noise > 0:
                dd = np.clip(dd + self.np_random.normal(0, self.ray_noise, dd.shape), 0, self.max_range)
        self._scan_hist = (getattr(self, "_scan_hist", []) + [dd])[-3:]
        d = np.mean(self._scan_hist, 0)
        th = self.car.yaw + self.shield_angles
        hit = d < self.max_range - 1e-6
        P_all = np.stack([bx + d * np.cos(th), by + d * np.sin(th)], 1)
        pts = [P_all[hit]]
        nb = np.roll(np.arange(len(d)), -1)
        pair = hit & hit[nb] & (np.linalg.norm(P_all - P_all[nb], axis=1) < 0.2)
        for f in (0.25, 0.5, 0.75):
            pts.append(P_all[pair] * (1 - f) + P_all[nb][pair] * f)
        return np.concatenate(pts, 0)

    @staticmethod
    def _poly_clearance(poly, pts) -> float:
        """Signed distance from the (unpadded) body polygon to the nearest scan point (<0 = inside)."""
        if len(pts) == 0:
            return np.inf
        e = np.roll(poly, -1, 0) - poly
        rel = pts[:, None, :] - poly[None, :, :]
        t = np.clip((rel * e[None]).sum(-1) / (e * e).sum(-1)[None], 0, 1)
        dist = np.linalg.norm(rel - t[..., None] * e[None], axis=-1).min(1)
        cr = e[None, :, 0] * rel[:, :, 1] - e[None, :, 1] * rel[:, :, 0]
        inside = (cr >= 0).all(1)
        return float(np.where(inside, -dist, dist).min())

    @staticmethod
    def _polys_clearance(polys, pts) -> np.ndarray:
        """Vectorised _poly_clearance for K polygons at once -> (K,)."""
        if len(pts) == 0:
            return np.full(len(polys), np.inf)
        P = np.asarray(polys)                                  # (K,4,2)
        # only points that can matter: within 1.2 m of any polygon centre
        cen = P.mean(1)
        near = (np.linalg.norm(pts[None, :, :] - cen[:, None, :], axis=-1) < 1.2).any(0)
        q = pts[near]
        if len(q) == 0:
            return np.full(len(P), np.inf)
        e = np.roll(P, -1, 1) - P                              # (K,4,2)
        rel = q[None, :, None, :] - P[:, None, :, :]           # (K,N,4,2)
        t = np.clip((rel * e[:, None]).sum(-1) / (e * e).sum(-1)[:, None], 0, 1)
        dist = np.linalg.norm(rel - t[..., None] * e[:, None], axis=-1).min(-1)   # (K,N)
        cr = e[:, None, :, 0] * rel[..., 1] - e[:, None, :, 1] * rel[..., 0]
        inside = (cr >= 0).all(-1)
        return np.where(inside, -dist, dist).min(1)

    def _swept(self, cmd, n_steps):
        """Body polygons along the predicted path (nominal model) for n_steps control steps."""
        sim = KinematicBicycle(self.vp_nominal, self.dt)
        sim.reset(self.car.x, self.car.y, self.car.yaw, self.car.v, self.car.steer)
        out = []
        for _ in range(n_steps):
            out += sim.step(cmd, 2)
        return out

    def _swept_clearance(self, cmd, pts, horizon_s) -> float:
        polys = self._swept(cmd, max(1, int(np.ceil(horizon_s / self.dt))))
        return float(self._polys_clearance(polys, pts).min())

    def _shield(self, action):
        """Sensor-based safety layer acting as a SPEED LIMITER (uses only the dense scan points).
        1. If the commanded motion keeps the swept body (over the stopping horizon) farther than the
           margin from every point - or does not reduce the current clearance - it passes unchanged.
        2. Otherwise try the same command slower (slow_steps).
        3. Otherwise creep (creep_speed) if the car is already slow and the whole stop horizon stays
           contact-free (padding + contact_buffer).
        4. Otherwise brake (v command 0). Steering is always kept."""
        a = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        pts = self._scan_pts if getattr(self, "_scan_pts", None) is not None else self._dense_scan_points()
        if len(pts) == 0:
            return a, False
        margin = self.pad + self.shield_noise_buffer + self.shield_margin * float(np.clip(abs(self.car.v) / 0.3, 0.0, 1.0))
        c_now = self._poly_clearance(self.car.corners(), pts)
        a_min = 1.5 if self.dr else (self.vp_nominal.max_accel or 2.0)
        n_h = max(1, int(np.ceil(max(self.shield_horizon, abs(self.car.v) / a_min + 0.2) / self.dt)))

        hard = self.pad + self.shield_contact_buffer   # never allowed, even moving "away" (noise!)
        if self.creep_bold is not None and abs(self.car.v) <= self.creep_bold[0]:
            # creeping: stopping distance ~0, allow getting right up to the padding (+ small buffer)
            hard = self.pad + self.creep_bold[1]
            margin = hard
        # a2 note: an "escape" rule (allow creeping when already inside the hard floor) was tested and dropped:
        # the parallel freeze came from handover starts 2-3 cm from a car (fixed in the start sampler) and the
        # rule added ~1% collisions on T.
        escape = False
        def unsafe(cmd, thr):
            c = self._polys_clearance(self._swept(cmd, n_h), pts)
            return bool(((c < hard) | ((c < thr) & (c < c_now - 1e-3))).any())

        if not unsafe(a, margin):
            return a, bool(escape)
        for f in self.shield_slow_steps:
            cand = np.array([a[0], a[1] * f])
            if abs(cand[1]) > 1e-3 and not unsafe(cand, margin):
                return cand, True
        if self.shield_creep > 0 and abs(a[1]) > 1e-3 and abs(self.car.v) <= self.shield_creep + 0.05:
            cand = np.array([a[0], np.sign(a[1]) * min(abs(a[1]), self.shield_creep / self.vp.max_speed)])
            if not unsafe(cand, hard):
                return cand, True
        return np.array([a[0], 0.0]), True

    def _apply_speed_cap(self, action):
        """Limit the speed command by the clearance along the PREDICTED SWEPT PATH of the commanded
        motion (corners and sides included; obstacles the body does not move towards do not count)
        and by the odometry distance to the goal. cap = v_min .. v_max, linear between lo and hi."""
        sc = self.speed_cap
        a = np.clip(np.asarray(action, dtype=np.float64), -1, 1).copy()
        if sc.get("swept", False):
            probe = np.array([a[0], np.sign(a[1]) * float(sc.get("v_max", 0.5)) / self.vp.max_speed]) if abs(a[1]) > 1e-6 \
                else np.array([a[0], 0.0])
            clr = self._swept_clearance(probe, self._scan_pts, float(sc.get("swept_horizon_s", 0.5))) \
                if abs(a[1]) > 1e-6 and len(self._scan_pts) else np.inf
        elif sc.get("directional", False):
            clr = self.directional_clearance(np.sign(a[1]) if abs(a[1]) > 1e-6 else 1.0)
        else:
            clr = float(self.clearances(noisy=True).min())
        op = self._odom_pose()
        gd = float(np.hypot(self.goal[0] - op[0], self.goal[1] - op[1]))
        f = lambda x, lo, hi: np.clip((x - lo) / (hi - lo), 0.0, 1.0)
        frac = min(f(clr, sc["clear_lo"], sc["clear_hi"]), f(gd, sc["goal_lo"], sc["goal_hi"]))
        v_top = min(float(sc.get("v_max", self.vp.max_speed)), self.vp.max_speed)
        cap = (sc["v_min"] + (v_top - sc["v_min"]) * frac) / self.vp.max_speed
        a[1] = np.clip(a[1], -cap, cap)
        return a

    def step(self, action):
        if self.blend < 1.0:   # r1: applied command = blend * new + (1 - blend) * previous applied
            a = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
            action = self.blend * a + (1.0 - self.blend) * self._prev_cmd
            self._prev_cmd = action.copy()
        need_scan = self.shield_active or (self.speed_cap and self.speed_cap.get("swept", False))
        self._scan_pts = self._dense_scan_points() if need_scan else None
        if self.speed_cap:
            action = self._apply_speed_cap(action)
        self.total_steps += 1
        if self.shield_active:
            action, fired = self._shield(action)
            self.shield_count += int(fired)
            self._fired = fired
        prev_steer, prev = self.car.steer, (self.car.x, self.car.y)
        if self.delay > 1e-9:  # latency: the previous command keeps acting for `delay` seconds
            dt = self.dt
            self.car.dt = self.delay
            swept = self.car.step(self._prev_action, 1)
            self.car.dt = dt - self.delay
            swept += self.car.step(action, self.n_sub)
            self.car.dt = dt
        else:
            swept = self.car.step(action, self.n_sub)
        self._prev_action = np.asarray(action, dtype=np.float64)
        self.steps += 1
        self._trail.append([self.car.x, self.car.y, self.car.yaw])
        collision = any(self._collides(inflate_rect(p, self.pad)) for p in swept)
        moved = float(np.hypot(self.car.x - prev[0], self.car.y - prev[1]))
        on = self.nav.get("odom_noise") or {}
        if moved > 0 and on:
            self.odom_err += self.np_random.normal(0, 1, 3) * np.array(
                [on["pos_std_per_m"], on["pos_std_per_m"], on["yaw_std_per_m"]]) * np.sqrt(moved)
        gear = False
        if abs(self.car.v) >= 0.05:
            d = 1 if self.car.v > 0 else -1
            gear = self._last_dir != 0 and d != self._last_dir
            self._last_dir = d
        if self.steps == getattr(self, "_sudden_step", -1):
            self._maybe_sudden_obstacle()
        if self.wps and self.wp_i < len(self.wps) - 1:
            if np.hypot(self.car.x - self.wps[self.wp_i][0], self.car.y - self.wps[self.wp_i][1]) < float(self.wp_cfg.get("switch_dist", 0.3)):
                self.wp_i += 1    # no stop at intermediate points
        obs = self._get_obs()
        info = self._info(obs, collision, abs(self.car.steer - prev_steer) / self.vp_nominal.max_steer, gear)
        if collision:   # a4: a step that collides is never a success (eval counted 1 episode as both)
            info["is_success"] = False
        info["shield"] = bool(self.shield_active and self._fired)
        info["shield_on"] = bool(self.shield_active)
        if self.progress:
            info["prev_ag"] = self._prev_ag
            self._prev_ag = obs["achieved_goal"].copy()
            self._gear_n += int(gear)
            info["gear_excess"] = bool(gear and self._gear_n > self.pg_gear_free)
            if self.wp_i != self._pg_wp:   # new waypoint target -> restart the no-progress timer
                self._pg_wp, self._best_e, self._since_best = self.wp_i, np.inf, 0
            e = self._pg_err(obs["achieved_goal"].astype(np.float64), obs["desired_goal"].astype(np.float64))[1]
            # p1b: "stuck" = not MOVING for stuck_steps (parallel parking must move away from the goal for
            # several seconds; the p1 rule "best error not improved for 5 s" killed those episodes -> 0% success)
            if abs(self.car.v) >= self.pg_stuck_eps:
                self._since_best = 0
            else:
                self._since_best += 1
            info["stuck"] = bool(self._since_best >= self.pg_stuck_steps and not info["is_success"] and not collision)
        self._fired = False
        if self.prox_k:
            if self.prox_directional and self.body_clearance:
                dmin = self.directional_clearance(np.sign(self.car.v) if abs(self.car.v) > 1e-6 else 1.0, noisy=False)
            else:
                dmin = float(obs["observation"][: self.n_pooled].min()) * self.max_range
            v = abs(self.car.v)
            if v <= self.prox_free_speed:      # being close while slow is fine (parallel parking)
                v = 0.0
            info["proximity"] = max(0.0, 1.0 - dmin / self.prox_d) * v / self.vp.max_speed
        reward = float(self.compute_reward(obs["achieved_goal"], obs["desired_goal"], info))
        if self.geo_k:
            from ..planner import field_value
            phi = -field_value(self._geo, self.car.x, self.car.y)
            # NOTE r2: (gamma*phi' - phi) with phi<0 pays (1-gamma)*|phi| for standing still -> the wall test
            # policy learned to stall (0% success). Plain progress k*(phi' - phi) is used instead.
            dphi = float(np.clip(phi - self._phi, -0.15, 0.15)) if abs(phi) < 1e5 and abs(self._phi) < 1e5 else 0.0
            sh = self.geo_k * dphi
            self._phi = phi
            info["geo_shaping"] = float(sh)
            reward += sh
        if self._path is not None and (self.path_k or self.unplanned_rev_k):
            s_now, k_now, d_now = self._path_project()
            ds = float(np.clip(s_now - self._path_s, -0.15, 0.15))
            self._path_s, self._path_k = s_now, k_now
            sh = self.path_k * ds
            if self.car.v < -0.02 and d_now > 0:      # reversing where the plan drives forward
                sh -= self.unplanned_rev_k * moved
            info["path_shaping"] = float(sh)
            reward += sh
            if self._replan_triggers():
                self._replan()
                info["replan"] = True
        terminated = bool(info["is_success"] or collision or info.get("stuck", False))
        truncated = self.steps >= self.max_steps
        self._last_success = info["is_success"]
        if self.render_mode == "human":
            self.render()
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------ rendering
    def get_scene(self) -> dict:
        return {"stage": "nav", "length": self.vp.length, "width": self.vp.width, "wheelbase": self.vp.wheelbase,
                "center_offset": self.vp.center_offset, "goal": [float(v) for v in self.goal],
                "ego": [self.car.x, self.car.y, self.car.yaw, self.car.steer],
                "obstacles": [ob.tolist() for ob in self.obstacles], "curb_y": None,
                "drive_bounds": [-self.H, self.H, -self.H, self.H], "success": self._last_success}

    def render(self):
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from ..render import Renderer
            m = 0.3
            self._renderer = Renderer((-self.H - m, self.H + m, -self.H - m, self.H + m),
                                      self.cfg["render"]["px_per_m"] * 0.8, self.render_mode, self.cfg["render"]["fps"])
        scene = self.get_scene()
        bx, by = self.car.body_center()
        d = self.rays(noisy=False)
        th = self.car.yaw + self.angles
        scene["rays"] = [[bx, by, bx + di * np.cos(t), by + di * np.sin(t)] for di, t in zip(d[::5], th[::5])]
        scene["wps"] = [list(w[:2]) for w in self.wps] if self.wps else []
        c = self.car
        txt = f"nav  t={self.steps * self.dt:4.1f}s  v={c.v:+.2f}  steer={np.degrees(c.steer):+5.1f}deg  obstacles={len(self.obstacles)}"
        return self._renderer.draw(scene, np.array(self._trail), txt)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
