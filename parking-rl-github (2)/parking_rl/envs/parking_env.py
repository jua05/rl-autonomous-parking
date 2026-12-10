"""Goal-conditioned parking environment (GoalEnv-style Dict observation, HER compatible).

Frames
------
World frame == slot frame. In stage 2 the slot centre is the origin, the curb runs along
the x axis below the slot, and the parked car is expected to face +x.

Observation dict
----------------
* ``observation`` (13,):
    [0:2]  ego rear-axle x, y / pos_scale            (world/slot frame)
    [2:4]  cos(yaw), sin(yaw)
    [4]    v / max_speed
    [5]    steer / max_steer
    [6:8]  front parked car centre in the EGO frame / pos_scale   (stage 2, else 0)
    [8:10] rear parked car centre in the EGO frame / pos_scale    (stage 2, else 0)
    [10]   slot length / pos_scale                                (stage 2, else 0)
    [11]   (ego y - curb y) / pos_scale                           (stage 2, else 0)
    [12]   1.0 if obstacles are present (stage 2) else 0.0
  The layout is identical for both stages so a stage-1 policy can warm-start stage 2.
* ``achieved_goal`` / ``desired_goal`` (4,): [x / pos_scale, y / pos_scale, cos(yaw), sin(yaw)]
  of the rear-axle pose. Obstacle info lives ONLY in ``observation``, so HER goal
  relabelling stays valid.

Action: [steer_cmd, speed_cmd] in [-1, 1]^2 -> steer in [-max_steer, max_steer],
speed in [-max_speed, max_speed] (negative = reverse).

Reward (vectorised in ``compute_reward``):
    r = -(sum |w * (achieved - desired)|)^p + success_bonus * success + collision_penalty * collision
"""
from __future__ import annotations

from typing import Any, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..config import load_config
from ..geometry import points_outside_box, polygons_overlap, rect_corners, world_to_local, wrap_angle
from ..vehicle import KinematicBicycle, VehicleParams

OBS_DIM = 13


class ParkingEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(self, config: Optional[dict] = None, stage: int = 1, render_mode: Optional[str] = None,
                 slot_factor: Optional[float] = None, train_mix: bool = False,
                 variation: Optional[dict] = None):
        """``config``: dict from ``load_config(stage=...)`` (loaded automatically if None).
        ``train_mix``: stage 2 training only - draw ``curriculum.wide_fraction`` of the episodes
        from wider slots in [slot_factor, start_factor] so easier levels are not forgotten."""
        super().__init__()
        # Evaluation-only scene randomisation for stage 2 (default: none = training distribution).
        # Keys: factor_range [a, b], parked_dx (m, each car independently), parked_dy (m),
        # parked_dyaw (rad), slot_shift (m, whole scene along the road), start_x_range,
        # start_y_range, start_yaw_range (override stage2.*). See _setup_stage2.
        self.variation = dict(variation or {})
        self.display_top = False
        assert stage in (1, 2), "stage must be 1 (free space) or 2 (parallel parking)"
        self.cfg = config if config is not None else load_config(stage=stage)
        self.train_mix = train_mix
        self.stage = stage
        self.render_mode = render_mode
        self.vp = VehicleParams.from_config(self.cfg["vehicle"])
        self.dt = self.cfg["sim"]["dt"]
        self.car = KinematicBicycle(self.vp, self.dt)
        self.n_sub = int(self.cfg["sim"].get("collision_substeps", 1))
        self.pos_scale = float(self.cfg["observation"]["pos_scale"])
        r = self.cfg["reward"]
        self.w = np.asarray(r["weights"], dtype=np.float64)
        self.p = float(r["p"])
        self.success_bonus = float(r["success_bonus"])
        self.collision_penalty = float(r["collision_penalty"])
        # penalty per unit of |delta steer| / max_steer between consecutive steps (anti-jitter)
        self.steer_change_penalty = float(r.get("steer_change_penalty", 0.0) or 0.0)
        # penalty per forward<->reverse switch (|v| < 0.05 m/s counts as standing still)
        self.gear_change_penalty = float(r.get("gear_change_penalty", 0.0) or 0.0)
        self.pos_tol, self.yaw_tol = float(r["pos_tol"]), float(r["yaw_tol"])
        self.stop_speed = r.get("success_max_speed")      # None = no stop requirement
        self.stop_speed = None if self.stop_speed is None else float(self.stop_speed)
        self.require_inside = bool(r.get("success_inside_slot", False))
        self.inside_margin_y = float(r.get("inside_slot_margin_y", 0.0))
        self.s1, self.s2 = self.cfg["stage1"], self.cfg["stage2"]
        self.max_steps = int(self.s2.get("max_episode_steps") or self.cfg["sim"]["max_episode_steps"]) \
            if stage == 2 else int(self.cfg["sim"]["max_episode_steps"])
        self.slot_factor = float(slot_factor if slot_factor is not None else self.cfg["curriculum"]["start_factor"])
        self.metadata["render_fps"] = self.cfg["render"]["fps"]

        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        # finite bounds: positions are scaled by pos_scale so |values| stay well below 10
        self.observation_space = spaces.Dict({
            "observation": spaces.Box(-10.0, 10.0, shape=(OBS_DIM,), dtype=np.float32),
            "achieved_goal": spaces.Box(-10.0, 10.0, shape=(4,), dtype=np.float32),
            "desired_goal": spaces.Box(-10.0, 10.0, shape=(4,), dtype=np.float32),
        })
        self._renderer = None
        self._trail: list = []
        self.obstacles: list[np.ndarray] = []
        self.curb_y: Optional[float] = None
        self.goal = np.zeros(3)
        self.steps = 0

    # ------------------------------------------------------------------ curriculum hook
    def set_slot_factor(self, factor: float) -> None:
        """Called by the curriculum callback (stage 2). Takes effect on the next reset."""
        self.slot_factor = float(factor)

    # ------------------------------------------------------------------ scene setup
    def _setup_stage1(self) -> None:
        h = self.s1["spawn_half_extent"]
        b = self.s1["bounds_half_extent"]
        self.bounds = (-b, b, -b, b)
        self.obstacles, self.curb_y, self.slot_length = [], None, 0.0
        while True:
            start = np.array([*self.np_random.uniform(-h, h, 2), self.np_random.uniform(-np.pi, np.pi)])
            goal = np.array([*self.np_random.uniform(-h, h, 2), self.np_random.uniform(-np.pi, np.pi)])
            if np.linalg.norm(start[:2] - goal[:2]) >= self.s1["min_start_goal_dist"]:
                break
        self.goal = goal
        self.car.reset(*start)

    def _setup_stage2(self) -> None:
        s2, vp = self.s2, self.vp
        f = self.slot_factor
        cc = self.cfg["curriculum"]
        if self.train_mix and self.np_random.random() < cc.get("wide_fraction", 0.0):
            f = self.np_random.uniform(min(f, cc["start_factor"]), max(f, cc["start_factor"]))
        var = self.variation
        if var.get("factor_range"):
            f = self.np_random.uniform(*var["factor_range"])
        f += self.np_random.uniform(-1, 1) * s2["slot_factor_jitter"]
        pl, pw = s2["parked_car_length"], s2["parked_car_width"]
        # parked-car centres (independent jitter changes both the gap and the slot centre)
        dx, dy, dyaw = var.get("parked_dx", 0.0), var.get("parked_dy", 0.0), var.get("parked_dyaw", 0.0)
        min_gap = float(self.cfg["curriculum"]["min_factor"]) * vp.length
        for _ in range(100):
            jf, jr = self.np_random.uniform(-dx, dx, 2) if dx else (0.0, 0.0)
            gap = f * vp.length + jf - jr
            if gap >= min_gap - 1e-9 or not dx:
                break
        self.slot_length = gap
        self.episode_factor = gap / vp.length
        shift = self.np_random.uniform(-1, 1) * var["slot_shift"] if var.get("slot_shift") else 0.0
        fy, ry = self.np_random.uniform(-dy, dy, 2) if dy else (0.0, 0.0)
        fyaw, ryaw = self.np_random.uniform(-dyaw, dyaw, 2) if dyaw else (0.0, 0.0)
        base = f * vp.length
        self.front_center = np.array([shift + base / 2 + pl / 2 + jf, fy])
        self.rear_center = np.array([shift - base / 2 - pl / 2 + jr, ry])
        self.obstacles = [rect_corners(*self.front_center, fyaw, pl, pw), rect_corners(*self.rear_center, ryaw, pl, pw)]
        self.curb_y = -(max(pw, vp.width) / 2 + s2["curb_gap"])
        x0, x1 = s2["x_bounds"]
        self.bounds = (x0 + min(shift, 0.0), x1 + max(shift, 0.0), self.curb_y, s2["lane_top"])
        # goal: body centre at the centre of the gap between the two parked cars, heading +x
        # -> rear axle is centre_offset behind (without variation: slot centre == origin)
        gx = (self.front_center[0] - pl / 2 + self.rear_center[0] + pl / 2) / 2
        self.goal = np.array([gx - vp.center_offset, 0.0, 0.0])
        # start pose. start_side 'left' mirrors the start (behind the rear car instead of ahead of
        # the front car); with any variation the start is resampled until it is collision-free.
        side = var.get("start_side", "right")
        for _ in range(100):
            sx = self.front_center[0] + self.np_random.uniform(*var.get("start_x_range", s2["start_x_range"]))
            sy = self.np_random.uniform(*var.get("start_y_range", s2["start_y_range"]))
            syaw = self.np_random.uniform(*var.get("start_yaw_range", s2["start_yaw_range"]))
            s_side = side if side != "random" else ("left" if self.np_random.random() < 0.5 else "right")
            if s_side == "left":  # mirror the body centre about the slot centre, keep heading +x
                bc = sx + vp.center_offset - shift
                sx = shift - bc - vp.center_offset
            self.car.reset(sx, sy, syaw)
            if not var or not self._check_collision():
                break
        # display only: draw the scene mirrored so the slot is on the TOP side of the road.
        # Physics and observation are unchanged (mirror-symmetric problem).
        ts = var.get("top_side", False)
        self.display_top = bool(ts if ts != "random" else self.np_random.random() < 0.5)

    # ------------------------------------------------------------------ obs / goal
    def _pose_to_goal(self, x, y, yaw) -> np.ndarray:
        return np.array([x / self.pos_scale, y / self.pos_scale, np.cos(yaw), np.sin(yaw)], dtype=np.float32)

    def _get_obs(self) -> dict:
        c = self.car
        o = np.zeros(OBS_DIM, dtype=np.float32)
        o[0:6] = [c.x / self.pos_scale, c.y / self.pos_scale, np.cos(c.yaw), np.sin(c.yaw),
                  c.v / self.vp.max_speed, c.steer / self.vp.max_steer]
        if self.stage == 2:
            rel = world_to_local(np.stack([self.front_center, self.rear_center]), c.x, c.y, c.yaw) / self.pos_scale
            o[6:10] = rel.reshape(-1)
            o[10] = self.slot_length / self.pos_scale
            o[11] = (c.y - self.curb_y) / self.pos_scale
            o[12] = 1.0
        return {"observation": o, "achieved_goal": self._pose_to_goal(c.x, c.y, c.yaw),
                "desired_goal": self._pose_to_goal(*self.goal)}

    # ------------------------------------------------------------------ reward (HER-compatible)
    def _errors(self, achieved, desired):
        d = achieved - desired
        pos_err = np.linalg.norm(d[..., :2], axis=-1) * self.pos_scale
        # heading error from the (cos, sin) pairs
        cross = achieved[..., 3] * desired[..., 2] - achieved[..., 2] * desired[..., 3]
        dot = achieved[..., 2] * desired[..., 2] + achieved[..., 3] * desired[..., 3]
        yaw_err = np.abs(np.arctan2(cross, dot))
        return pos_err, yaw_err

    def _is_success(self, achieved, desired):
        pos_err, yaw_err = self._errors(achieved, desired)
        return (pos_err < self.pos_tol) & (yaw_err < self.yaw_tol)

    @staticmethod
    def _info_array(info, key, shape, default=0.0):
        if isinstance(info, dict):
            return float(info.get(key, default))
        if info is None:
            return default
        a = np.array([float(i.get(key, default)) if i is not None else default for i in np.ravel(info)])
        return a.reshape(shape) if shape else a.item()

    def compute_reward(self, achieved_goal, desired_goal, info) -> np.ndarray:
        """Vectorised reward: works on single goals (4,) or batches (N, 4). ``info`` may be a
        dict or an array/list of dicts (as passed by SB3's HerReplayBuffer)."""
        achieved_goal = np.asarray(achieved_goal, dtype=np.float64)
        desired_goal = np.asarray(desired_goal, dtype=np.float64)
        dist = np.sum(np.abs((achieved_goal - desired_goal) * self.w), axis=-1)
        reward = -np.power(dist, self.p)
        succ = self._is_success(achieved_goal, desired_goal)
        if self.stop_speed is not None and self.success_bonus:
            # bonus only when (relabelled) pose matches AND the car is stopped; speed comes from
            # info, which does not depend on the goal -> HER-consistent
            succ = succ & (self._info_array(info, "speed", reward.shape if reward.ndim else ()) < self.stop_speed)
        reward = reward + self.success_bonus * succ
        if isinstance(info, dict):
            collision = float(info.get("collision", False))
        elif info is None:
            collision = 0.0
        else:
            collision = np.array([float(i.get("collision", False)) if i is not None else 0.0 for i in np.ravel(info)])
            collision = collision.reshape(reward.shape) if reward.ndim else collision.item()
        reward = reward + self.collision_penalty * collision
        if self.steer_change_penalty:
            if isinstance(info, dict):
                ds = float(info.get("steer_change", 0.0))
            elif info is None:
                ds = 0.0
            else:
                ds = np.array([float(i.get("steer_change", 0.0)) if i is not None else 0.0 for i in np.ravel(info)])
                ds = ds.reshape(reward.shape) if reward.ndim else ds.item()
            reward = reward - self.steer_change_penalty * ds
        if self.gear_change_penalty:
            if isinstance(info, dict):
                gc = float(info.get("gear_change", False))
            elif info is None:
                gc = 0.0
            else:
                gc = np.array([float(i.get("gear_change", False)) if i is not None else 0.0 for i in np.ravel(info)])
                gc = gc.reshape(reward.shape) if reward.ndim else gc.item()
            reward = reward - self.gear_change_penalty * gc
        return reward

    def _inside_slot(self) -> bool:
        """Whole car body between the two parked cars (x), and between the curb and the parked
        cars' outer side (+ ``inside_slot_margin_y``) (y)."""
        c = self.car.corners()
        pl, pw = self.s2["parked_car_length"], self.s2["parked_car_width"]
        x_lo = self.rear_center[0] + pl / 2
        x_hi = self.front_center[0] - pl / 2
        y_hi = pw / 2 + self.inside_margin_y
        return bool(c[:, 0].min() >= x_lo and c[:, 0].max() <= x_hi and c[:, 1].min() >= self.curb_y and c[:, 1].max() <= y_hi)

    # ------------------------------------------------------------------ collisions
    def _check_collision(self, poly: Optional[np.ndarray] = None) -> bool:
        poly = self.car.corners() if poly is None else poly
        x0, x1, y0, y1 = self.bounds
        if points_outside_box(poly, x0, x1, y0, y1):  # boundary or curb (curb == lower bound)
            return True
        return any(polygons_overlap(poly, ob) for ob in self.obstacles)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if options and "slot_factor" in options:
            self.slot_factor = float(options["slot_factor"])
        self._setup_stage1() if self.stage == 1 else self._setup_stage2()
        self.steps = 0
        self._trail = [[self.car.x, self.car.y, self.car.yaw]]
        self._last_success = False
        self._last_dir = 0  # last driving direction (+1 forward, -1 reverse, 0 none yet)
        obs = self._get_obs()
        if self.render_mode == "human":
            self.render()
        return obs, self._info(obs, collision=False)

    def _info(self, obs, collision: bool, steer_change: float = 0.0, gear_change: bool = False) -> dict[str, Any]:
        pos_err, yaw_err = self._errors(obs["achieved_goal"].astype(np.float64), obs["desired_goal"].astype(np.float64))
        pose_ok = bool(pos_err < self.pos_tol and yaw_err < self.yaw_tol)
        # Extra env-side success conditions (NOT part of the goal vector, so HER relabelling
        # stays consistent: "inside" only decides termination / reported success; the stop
        # condition also gates success_bonus inside compute_reward via info["speed"]).
        stopped = self.stop_speed is None or abs(self.car.v) < self.stop_speed
        inside = (not self.require_inside) or self.stage != 2 or self._inside_slot()
        success = bool(pose_ok and stopped and inside)
        info = {"is_success": success, "pose_ok": pose_ok, "stopped": bool(stopped), "inside": bool(inside), "collision": bool(collision), "pos_err": float(pos_err), "yaw_err": float(yaw_err),
                "steer_change": float(steer_change), "gear_change": bool(gear_change),
                "speed": float(abs(self.car.v))}
        if self.stage == 2:
            info["slot_factor"] = self.slot_factor
            info["episode_factor"] = self.episode_factor
            info["lateral_err"] = float(self.car.y - self.goal[1])  # + = sticking out into the road
        return info

    def step(self, action):
        prev_steer = self.car.steer
        swept = self.car.step(action, self.n_sub)
        self.steps += 1
        self._trail.append([self.car.x, self.car.y, self.car.yaw])
        collision = any(self._check_collision(poly) for poly in swept)
        obs = self._get_obs()
        gear_change = False
        if abs(self.car.v) >= 0.05:
            d = 1 if self.car.v > 0 else -1
            gear_change = self._last_dir != 0 and d != self._last_dir
            self._last_dir = d
        info = self._info(obs, collision, abs(self.car.steer - prev_steer) / self.vp.max_steer, gear_change)
        reward = float(self.compute_reward(obs["achieved_goal"], obs["desired_goal"], info))
        r = self.cfg["reward"]
        terminated = bool((info["is_success"] and r["terminate_on_success"]) or (collision and r["terminate_on_collision"]))
        truncated = self.steps >= self.max_steps
        self._last_success = info["is_success"]
        if self.render_mode == "human":
            self.render()
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------ rendering
    def get_scene(self) -> dict:
        """Everything the renderer (and the trajectory JSON sidecar) needs to draw the scene."""
        return {
            "stage": self.stage, "length": self.vp.length, "width": self.vp.width, "wheelbase": self.vp.wheelbase,
            "center_offset": self.vp.center_offset, "goal": [float(v) for v in self.goal],
            "ego": [self.car.x, self.car.y, self.car.yaw, self.car.steer],
            "obstacles": [ob.tolist() for ob in self.obstacles], "curb_y": self.curb_y,
            "drive_bounds": list(self.bounds), "slot_length": float(self.slot_length),
            "slot_factor": self.slot_factor if self.stage == 2 else None, "success": self._last_success,
        }

    def view_bounds(self):
        x0, x1, y0, y1 = self.bounds
        m = 0.3
        return (x0 - m, x1 + m, y0 - m, y1 + m)

    def render(self):
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from ..render import Renderer
            self._renderer = Renderer(self.view_bounds(), self.cfg["render"]["px_per_m"], self.render_mode,
                                      self.cfg["render"]["fps"])
        c = self.car
        txt = f"stage {self.stage}  t={self.steps * self.dt:4.1f}s  v={c.v:+.2f}  steer={np.degrees(c.steer):+5.1f}deg"
        if self.stage == 2:
            txt += f"\nslot {self.slot_length:.2f} m ({self.slot_factor:.2f}x)"
        scene, trail = self.get_scene(), np.array(self._trail)
        if self.display_top:  # mirror about the lane centre line (slot drawn on the top side)
            scene, trail = self._mirror_scene(scene, trail)
            txt += "  [slot on top side: mirrored view]"
        return self._renderer.draw(scene, trail, txt)

    def _mirror_scene(self, scene, trail):
        x0, x1, y0, y1 = self.bounds
        yc = (y0 + y1) / 2
        my = lambda pts: [[p[0], 2 * yc - p[1]] for p in pts]
        sc = dict(scene)
        sc["obstacles"] = [my(o) for o in scene["obstacles"]]
        sc["goal"] = [scene["goal"][0], 2 * yc - scene["goal"][1], -scene["goal"][2]]
        e = scene["ego"]
        sc["ego"] = [e[0], 2 * yc - e[1], -e[2], -e[3]]
        sc["curb_y"] = None
        sc["curb_top_y"] = 2 * yc - scene["curb_y"]
        tr = trail.copy()
        tr[:, 1] = 2 * yc - tr[:, 1]
        tr[:, 2] = -tr[:, 2]
        return sc, tr

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
