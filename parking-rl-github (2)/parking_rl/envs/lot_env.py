"""v2 step 3: realistic parking-lot scenes on top of NavEnv (same 30-dim ray observation).

Scene types (per episode):
  parallel : road along x, curbs at y = +-curb_y, a row of parked cars along one or both curbs.
             Target = a gap of length factor * car_length; goal heading = traffic direction
             (bottom side +x, top side -x).
  perp     : T-parking. A row of perpendicular slots (width = w * car_width) against a back
             wall, aisle in front, optional opposite row. Target = a free slot, REVERSE-in:
             goal heading points out of the slot towards the aisle.
Difficulty d in [0, 1] (curriculum) narrows the slots/aisle. Every free slot that is large
enough is listed in ``self.slots`` so a viewer can let the user click one (``set_goal_slot``).
"""
from __future__ import annotations

import numpy as np

from ..geometry import polygons_overlap, rect_corners
from .nav_env import NavEnv, poly_segments


class LotEnv(NavEnv):
    def __init__(self, config=None, render_mode=None, difficulty: float = 0.0, scene: str | None = None,
                 train_mix: bool = False, task: str = "park", **kw):
        super().__init__(config, render_mode, **kw)
        self.lot = self.cfg["lot"]
        self.max_steps = int(self.lot["max_episode_steps"])
        self.difficulty = float(difficulty)
        self.scene_type = scene
        self.train_mix = train_mix
        self.slots: list[dict] = []
        self.start_level = 1.0
        self.task = task          # "park" | "to_zone" (r1 A4: drive along the aisle to the slot's handover zone)
        # parking needs to get within a few cm of cars/curb: lot-specific (tighter) shield settings
        ls = self.lot.get("shield") or {}
        self.shield_margin = float(ls.get("margin", self.shield_margin))
        self.shield_horizon = float(ls.get("horizon_s", self.shield_horizon))

    def set_difficulty(self, d: float) -> None:
        self.difficulty = float(np.clip(d, 0.0, 1.0))

    def set_start_level(self, s: float) -> None:
        """Reverse-start curriculum: 0 = always start half-in with small offsets, 1 = normal mix."""
        self.start_level = float(np.clip(s, 0.0, 1.0))

    # ------------------------------------------------------------------ helpers
    def _goal_from_centre(self, cx, cy, yaw):
        c = self.vp.center_offset
        return np.array([cx - c * np.cos(yaw), cy - c * np.sin(yaw), yaw])

    def _row_parallel(self, side, target_len, with_target, x_lo, x_hi):
        """Parked cars along the curb on `side` (+1 top, -1 bottom). Returns cars, free slots."""
        P = self.lot["parallel"]
        L, W = self.vp.length, self.vp.width
        y = side * (P["curb_y"] - P["curb_gap"] - W / 2)
        cars, slots = [], []
        x = x_lo + self.np_random.uniform(0, 0.4)
        tgt_x = self.np_random.uniform(-1.2, 1.2) if with_target else None
        gap_start = None if tgt_x is None else tgt_x - target_len / 2
        placed = gap_start is None
        while x + L < x_hi:
            if not placed and x + L > gap_start - 0.02:
                placed = True
                # BUGFIX (lot20): place the target gap exactly at tgt_x. Before, it was inserted as soon as the
                # next car would reach it, which often put the target slot right at the arena wall
                # (no room to pull past it and reverse in).
                x = max(x, gap_start)
                slots.append({"type": "parallel", "side": side, "centre": (x + target_len / 2, y), "length": target_len,
                              "yaw": 0.0 if side < 0 else np.pi})
                x += target_len
                cars.append(rect_corners(x + L / 2, y, 0.0, L, W)); x += L
                x += self.np_random.uniform(0.05, 0.35)
                continue
            if self.np_random.random() < 0.85:
                cars.append(rect_corners(x + L / 2, y, 0.0, L, W)); x += L
            else:  # a random free gap (may itself be a valid slot)
                g = self.np_random.uniform(0.3, 1.6)
                if not placed and x + g > gap_start - 0.02:
                    g = max(0.0, gap_start - 0.02 - x)
                if g >= 1.4 * L and x + g < x_hi:
                    slots.append({"type": "parallel", "side": side, "centre": (x + g / 2, y), "length": g,
                                  "yaw": 0.0 if side < 0 else np.pi, "extra": True})
                x += g
            x += self.np_random.uniform(0.05, 0.35)
        # target gap must be bounded by a car on the left too
        tg = [q for q in slots if not q.get("extra")]
        if tg:
            s0 = tg[0]
            bx = s0["centre"][0] - s0["length"] / 2 - L / 2
            if bx - L / 2 > x_lo:
                cars = [c for c in cars if not (abs(c.mean(0)[0] - bx) < L)] + [rect_corners(bx, y, 0.0, L, W)]
        # the target must be slots[0]
        slots.sort(key=lambda q: q.get("extra", False))
        return cars, slots

    def _setup_parallel(self, d):
        P = self.lot["parallel"]
        f = P["factor_easy"] + d * (P["factor_hard"] - P["factor_easy"])
        side = -1 if self.np_random.random() < 0.5 else 1
        ax, ay = self.lot["arena"]
        cars, slots = self._row_parallel(side, f * self.vp.length, True, -ax, ax)
        if self.np_random.random() < P["other_side_prob"]:
            c2, s2 = self._row_parallel(-side, 0, False, -ax, ax)
            cars += c2; slots += s2
        cy = P["curb_y"]
        curbs = [rect_corners(0, cy + (ay - cy) / 2, 0, 2 * ax, ay - cy), rect_corners(0, -cy - (ay - cy) / 2, 0, 2 * ax, ay - cy)]
        tgt = slots[0]
        goal = self._goal_from_centre(*tgt["centre"], tgt["yaw"])
        lane = (-cy + 2 * P["curb_gap"] + self.vp.width + 0.3, cy - 2 * P["curb_gap"] - self.vp.width - 0.3)
        return cars + curbs, slots, goal, lane

    def _setup_perp(self, d):
        Q = self.lot["perp"]
        L, W = self.vp.length, self.vp.width
        ax, ay = self.lot["arena"]
        sw = (Q["width_easy"] + d * (Q["width_hard"] - Q["width_easy"])) * W
        aisle = Q["aisle_easy"] + d * (Q["aisle_hard"] - Q["aisle_easy"])
        depth = L + Q["depth_extra"]
        side = -1 if self.np_random.random() < 0.5 else 1
        # geometry in a frame where the row is at the bottom, then mirrored for side = +1
        y_back = -(aisle / 2 + depth)
        walls = [rect_corners(0, y_back - 0.1, 0, 2 * ax, 0.2)]
        n = int((2 * ax - 0.2) // sw)
        x0 = -n * sw / 2
        tgt = int(self.np_random.integers(max(1, n // 2 - 3), min(n - 1, n // 2 + 3)))
        cars, slots = [], []
        for k in range(n):
            cx = x0 + (k + 0.5) * sw
            cy = y_back + depth / 2
            occupied = k != tgt and (self.np_random.random() < (Q["neighbour_prob"] if abs(k - tgt) == 1 else 0.7))
            if occupied:
                cars.append(rect_corners(cx + self.np_random.uniform(-0.03, 0.03), cy, np.pi / 2, L, W))
            else:
                slots.append({"type": "perp", "side": side, "centre": (cx, cy), "width": sw, "yaw": np.pi / 2,
                              "extra": k != tgt})
        # opposite side: another row of parked cars or a wall
        y_opp = aisle / 2
        if self.np_random.random() < 0.6:
            for k in range(n):
                if self.np_random.random() < 0.7:
                    cars.append(rect_corners(x0 + (k + 0.5) * sw, y_opp + depth / 2, np.pi / 2, L, W))
        walls.append(rect_corners(0, y_opp + depth + 0.1, 0, 2 * ax, 0.2))
        slots.sort(key=lambda s: s.get("extra", False))
        if side > 0:  # mirror y
            mir = lambda p: p * np.array([1, -1])
            cars = [mir(c)[::-1] for c in cars]; walls = [mir(w)[::-1] for w in walls]
            for s in slots:
                s["centre"] = (s["centre"][0], -s["centre"][1]); s["yaw"] = -np.pi / 2
        t = slots[0]
        goal = self._goal_from_centre(*t["centre"], t["yaw"])
        lane = (-aisle / 2 + 0.3, aisle / 2 - 0.3)
        return cars + walls, slots, goal, lane

    def _setup(self):
        self._randomize_vehicle()
        ax, ay = self.lot["arena"]
        self.H = ax
        t = 0.2
        self.walls = [rect_corners(0, ay + t / 2, 0, 2 * ax + 2 * t, t), rect_corners(0, -ay - t / 2, 0, 2 * ax + 2 * t, t),
                      rect_corners(ax + t / 2, 0, 0, t, 2 * ay), rect_corners(-ax - t / 2, 0, 0, t, 2 * ay)]
        d = self.difficulty
        if self.train_mix and self.np_random.random() < self.lot["curriculum"]["easy_fraction"]:
            d = self.np_random.uniform(0, d)
        self.episode_difficulty = d
        kind = self.scene_type or ("parallel" if self.np_random.random() < self.lot["scene_probs"]["parallel"] else "perp")
        self.kind = kind
        self.drive_task = bool(self.train_mix and self.np_random.random() < float(self.lot.get("drive_mix", 0.0)))
        for _attempt in range(50):
            statics, slots, goal, lane = (self._setup_parallel if kind == "parallel" else self._setup_perp)(d)
            goal_body = self._body(*goal)
            if any(polygons_overlap(goal_body, o) for o in statics):
                continue
            # start pose in the lane, heading along the road (either direction) +- noise
            ok = False
            # "wedged" starts: with probability near_start_prob begin half-way into the slot (offset
            # outwards / along the slot and rotated) so the policy practises correcting and pulling out
            sl = self.start_level
            p_near = max(float(self.lot.get("near_start_prob", 0.0)), 1.0 - 0.7 * sl) if sl < 1.0 else float(self.lot.get("near_start_prob", 0.0))
            k = 0.25 + 0.75 * sl          # offsets grow with the start level
            zc = self.lot.get("zone")
            if zc and kind in ("parallel", "perp") and self.np_random.random() >= float(zc.get("aisle_start_prob", 0.0)):
                # r1 handover-zone starts: around the standard approach pose of the target slot.
                # zone radius / heading spread grow with the start level; sometimes already moving.
                tgt = slots[0]; g = goal[2]
                r_z = float(zc["r0"]) + (float(zc["r1"]) - float(zc["r0"])) * sl
                yw = np.radians(float(zc["yaw0_deg"]) + (float(zc["yaw1_deg"]) - float(zc["yaw0_deg"])) * sl)
                if kind == "parallel":
                    u = np.array([np.cos(g), np.sin(g)]); n = np.array([0.0, -float(tgt["side"])])
                    base = np.array(tgt["centre"]) + u * (tgt["length"] / 2 + self.vp.length / 2 + 0.15) + n * 0.65
                    base_yaw = g
                else:   # T: aisle centre line, a little past the slot, driving along the aisle (either way)
                    dirx = 1.0 if self.np_random.random() < 0.5 else -1.0
                    base = np.array([tgt["centre"][0] + dirx * 0.6, 0.0 if not hasattr(self, "_aisle_y") else self._aisle_y])
                    base_yaw = 0.0 if dirx > 0 else np.pi
                for _s in range(80):
                    rr = r_z * np.sqrt(self.np_random.random()); ang = self.np_random.uniform(0, 2 * np.pi)
                    sx, sy = base + rr * np.array([np.cos(ang), np.sin(ang)])
                    syaw = base_yaw + self.np_random.uniform(-yw, yw)
                    body = self._body(sx, sy, syaw, 0.06)   # a2: was 0.03 (2.5 cm real gap < shield floor)
                    inside = np.all(np.abs(body[:, 0]) < ax - 0.05) and np.all(np.abs(body[:, 1]) < ay - 0.05)   # fix: zone starts could fall outside the arena walls
                    if inside and kind == "parallel" and zc.get("parallel_lane_only", False):
                        # a10: the handover pose is in the driving lane, never inside the parked row (a8: starts
                        # in line with the parked cars, ~13 cm off the slot line -> reversing straight into the
                        # front car; with the shield: frozen). Whole body must be road-side of the row edge.
                        nn = np.array([0.0, -float(tgt["side"])])
                        lat = (body - np.array(tgt["centre"])) @ nn
                        inside = bool(lat.min() >= self.vp.width / 2 + float(zc.get("lane_clearance", 0.05)))
                    if inside and not any(polygons_overlap(body, o) for o in statics + self.walls) and np.hypot(sx - goal[0], sy - goal[1]) > 0.1:
                        ok = True
                        break
                if ok:
                    self._start_speed = float(self.np_random.uniform(0.1, 0.3)) if self.np_random.random() < float(zc.get("moving_prob", 0.0)) * sl else 0.0
                    break
            pa = self.lot.get("parallel_approach")
            if kind == "parallel" and pa:
                # lot22: half-in starts with a LATERAL offset are the hardest parallel poses (sideways
                # shuffle), so they are rare and small; the curriculum instead starts from the standard
                # parallel-parking approach (alongside, just past the front car, like v1) and widens it
                p_near, k = float(pa.get("near_prob", 0.1)), float(pa.get("near_scale", 0.4))
                if self.np_random.random() < 1.0 - float(pa.get("drop_per_level", 0.6)) * sl:
                    tgt = slots[0]; g = goal[2]; u = np.array([np.cos(g), np.sin(g)])
                    n = np.array([0.0, -float(tgt["side"])])       # towards the road centre
                    fc = np.array(tgt["centre"]) + u * (tgt["length"] / 2 + self.vp.length / 2)
                    for _s in range(60):
                        p0 = fc + u * self.np_random.uniform(0.0, 0.3 + 1.2 * sl) + n * self.np_random.uniform(0.5, 0.8)
                        sx, sy = p0
                        syaw = g + self.np_random.uniform(-1, 1) * (0.17 + 0.17 * sl)
                        body = self._body(sx, sy, syaw, 0.05)
                        if not any(polygons_overlap(body, o) for o in statics + self.walls):
                            ok = True
                            break
                    if ok:
                        break
            if self.np_random.random() < p_near:
                tgt = slots[0]
                for _s in range(60):
                    out = self.np_random.uniform(0.05, 0.05 + 0.4 * k)         # outwards from the curb/row [m]
                    along = self.np_random.uniform(-0.4, 0.4) * k
                    dyaw = self.np_random.uniform(-0.8, 0.8) * k               # up to ~45 deg
                    gy = goal[2]
                    if tgt["type"] == "parallel":
                        nx, ny = 0.0, -float(tgt["side"])                      # towards the road centre
                        ax_, ay_ = np.cos(gy), np.sin(gy)
                    else:
                        nx, ny = np.cos(gy), np.sin(gy)                         # out of the slot
                        ax_, ay_ = -np.sin(gy), np.cos(gy)
                    sx = goal[0] + out * nx + along * ax_
                    sy = goal[1] + out * ny + along * ay_
                    syaw = gy + dyaw
                    body = self._body(sx, sy, syaw, 0.02)
                    if not any(polygons_overlap(body, o) for o in statics + self.walls) and \
                            np.hypot(sx - goal[0], sy - goal[1]) > 0.08:
                        ok = True
                        break
                if ok:
                    break
            for _s in range(100):
                sx = self.np_random.uniform(-ax + 0.5, ax - 0.5)
                sy = self.np_random.uniform(*lane) if lane[1] > lane[0] else 0.0
                if kind == "parallel" and self.lot.get("parallel_start_with_traffic", False):
                    base = goal[2]   # drive in the traffic direction of the target row (a U-turn in a 1.3 m lane is not parking)
                else:
                    base = 0.0 if self.np_random.random() < 0.5 else np.pi
                syaw = base + self.np_random.uniform(-1, 1) * self.lot["start_yaw_noise"]
                body = self._body(sx, sy, syaw, float(self.lot.get("start_clearance", 0.05)))
                if not any(polygons_overlap(body, o) for o in statics + self.walls) and \
                        np.hypot(sx - goal[0], sy - goal[1]) > 0.6:
                    ok = True
                    break
            if ok:
                break
        if self.drive_task:   # r1: plain driving scene in the lot (keeps the avoidance skill), goal = free lane pose
            ax_, ay_ = self.lot["arena"]
            for _g in range(100):
                gx = self.np_random.uniform(-ax_ + 0.5, ax_ - 0.5)
                gy = self.np_random.uniform(*lane) if lane[1] > lane[0] else 0.0
                gyaw = self.np_random.uniform(-np.pi, np.pi)
                if not any(polygons_overlap(self._body(gx, gy, gyaw, 0.05), o) for o in statics + self.walls) \
                        and np.hypot(gx - sx, gy - sy) > 1.0:
                    goal = np.array([gx, gy, gyaw]); break
        self.tol_override = None
        if self.task == "to_zone":
            tgt = slots[0]; g = goal[2]
            if kind == "parallel":
                u = np.array([np.cos(g), np.sin(g)]); n = np.array([0.0, -float(tgt["side"])])
                zp = np.array(tgt["centre"]) + u * (tgt["length"] / 2 + self.vp.length / 2 + 0.15) + n * 0.65; zyaw = g
            else:
                dirx = np.sign(tgt["centre"][0] - sx) or 1.0    # arrive driving away from the start, past the slot
                zp = np.array([tgt["centre"][0] + dirx * 0.6, 0.0]); zyaw = 0.0 if dirx > 0 else np.pi
            zr = float(self.lot.get("zone", {}).get("handover_pos_tol", 0.25))
            zy = np.radians(float(self.lot.get("zone", {}).get("handover_yaw_tol_deg", 20)))
            goal = np.array([zp[0] - self.vp.center_offset * np.cos(zyaw), zp[1] - self.vp.center_offset * np.sin(zyaw), zyaw])
            self.tol_override = (zr, zy, bool(self.lot.get("zone", {}).get("handover_stop", False)))   # n4: optionally stopped
            # start far from the zone (>= 2 m), heading roughly towards it
            ax_, ay_ = self.lot["arena"]
            for _s in range(150):
                tx = self.np_random.uniform(-ax_ + 0.5, ax_ - 0.5)
                ty = self.np_random.uniform(*lane) if lane[1] > lane[0] else 0.0
                if np.hypot(tx - goal[0], ty - goal[1]) < float(self.lot.get("zone", {}).get("to_zone_min_dist", 2.0)):
                    continue
                tyaw = np.arctan2(goal[1] - ty, goal[0] - tx) + self.np_random.uniform(-0.5, 0.5)
                if not any(polygons_overlap(self._body(tx, ty, tyaw, 0.1), o) for o in statics + self.walls):
                    sx, sy, syaw = tx, ty, tyaw; break
        self.statics, self.slots, self.goal = statics, slots, goal
        self.car.reset(sx, sy, syaw, v=getattr(self, "_start_speed", 0.0))
        self._start_speed = 0.0
        # random boxes in the lane/aisle
        lo, hi = self.lot["random_obstacles"]
        n = int(self.np_random.integers(lo, hi + 1))
        if hi > 0 and self.np_random.random() < float(self.lot.get("box_free_prob", 0.0)):
            n = 0                                   # b5: share of box-free episodes (keeps the old skill)
        man = self.manoeuvre_zone(slots[0]) if self.lot.get("manoeuvre_keepout") else None
        keep = [self._body(sx, sy, syaw, 0.15), self._body(*goal, self.lot["goal_keepout"])]
        boxes = []
        for _ in range(n):
            for _t in range(50):
                w, l = self.np_random.uniform(0.1, 0.3, 2)
                b = rect_corners(self.np_random.uniform(-ax + 0.3, ax - 0.3), self.np_random.uniform(*lane) if lane[1] > lane[0] else 0,
                                 self.np_random.uniform(0, np.pi), w, l)
                if not any(polygons_overlap(b, k) for k in keep + statics) and \
                        (man is None or not polygons_overlap(b, man)):
                    boxes.append(b); break
        wpc = self.nav.get("waypoints") or {}
        if boxes and self.task == "to_zone" and wpc.get("unknown_boxes", False) and wpc.get("solvable_only", False):
            # n3: never leave the aisle fully blocked (n2: ~5% of episodes had no path at all -> forced timeouts)
            from ..planner import plan_hybrid
            while boxes and plan_hybrid((sx, sy, syaw), tuple(goal), self.walls + statics + boxes, self._plan_bounds(),
                                        self.vp.length, self.vp.width, self.vp.center_offset,
                                        margin=float(wpc.get("margin", 0.05))) is None:
                boxes = boxes[:-1]
        self.obstacles = statics + boxes
        self.n_random = len(boxes)
        self._segs = poly_segments(self.walls + self.obstacles)
        self.odom_err = np.zeros(3)
        self.travelled = 0.0

    def manoeuvre_zone(self, slot) -> np.ndarray:
        """b5: the turning space in front of a slot: the aisle/lane strip along the slot, extended
        `manoeuvre_keepout` m (default 1.0) beyond both slot ends. Boxes are never placed there (parking B4);
        full_demo reports a slot whose zone is blocked as 'no space'."""
        ext = float(self.lot.get("manoeuvre_keepout") or 1.0)
        cx, cy = slot["centre"]
        if slot["type"] == "parallel":
            half_len = slot["length"] / 2 + ext
            n = -float(slot["side"])                      # towards the road centre
            y0 = cy + n * (self.vp.width / 2)              # row edge
            y1 = y0 + n * 1.0                              # 1 m into the lane
            return np.array([[cx - half_len, y0], [cx + half_len, y0], [cx + half_len, y1], [cx - half_len, y1]])
        half_w = slot["width"] / 2 + ext
        a = getattr(self, "_aisle_y", 0.0)
        aw = float(self.lot["perp"]["aisle_easy"])        # generous: whole aisle height
        return np.array([[cx - half_w, a - aw / 2], [cx + half_w, a - aw / 2], [cx + half_w, a + aw / 2], [cx - half_w, a + aw / 2]])

    def protrusion(self) -> float:
        """How far [m] the (unpadded) body sticks out of the target slot rectangle
        (parallel: gap between the parked cars x (car width + 3 cm); perp: (length + 12 cm) x slot width)."""
        sl = self.slots[0]
        c = np.array(sl["centre"]); L, W = self.vp.length, self.vp.width
        if sl["type"] == "parallel":
            hx, hy, yaw = sl["length"] / 2, W / 2 + 0.03, 0.0
        else:
            hx, hy, yaw = (L + self.lot["perp"]["depth_extra"]) / 2, sl["width"] / 2, np.pi / 2
        R = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        loc = (self.car.corners() - c) @ R.T
        return float(max(0.0, (np.abs(loc[:, 0]) - hx).max(), (np.abs(loc[:, 1]) - hy).max()))

    def _wp_allowed(self):
        # BUGFIX r1b: parking episodes must target the SLOT, not planner waypoints
        return self.task == "to_zone" or getattr(self, "drive_task", False)

    def _sudden_allowed(self):
        return self.task == "to_zone" or getattr(self, "drive_task", False) or bool(self.lot.get("park_sudden", False))

    def _plan_bounds(self):
        ax, ay = self.lot["arena"]
        return (-ax, ax, -ay, ay)

    def set_goal_slot(self, k: int) -> None:
        """Make free slot k the target (used by the click viewer)."""
        s = self.slots[k]
        self.goal = self._goal_from_centre(*s["centre"], s["yaw"])

    def _info(self, obs, collision, steer_change=0.0, gear_change=False):
        info = super()._info(obs, collision, steer_change, gear_change)
        info["scene"] = getattr(self, "kind", "")
        info["episode_factor"] = getattr(self, "episode_difficulty", 0.0)
        return info

    def get_scene(self) -> dict:
        sc = super().get_scene()
        ax, ay = self.lot["arena"]
        sc["drive_bounds"] = [-ax, ax, -ay, ay]
        sc["slots"] = [s["centre"] for s in self.slots]
        return sc

    def render(self):
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from ..render import Renderer
            ax, ay = self.lot["arena"]
            m = 0.2
            self._renderer = Renderer((-ax - m, ax + m, -ay - m, ay + m), self.cfg["render"]["px_per_m"],
                                      self.render_mode, self.cfg["render"]["fps"])
        scene = self.get_scene()
        bx, by = self.car.body_center()
        dd = self.rays(noisy=False)
        th = self.car.yaw + self.angles
        scene["rays"] = [[bx, by, bx + di * np.cos(t), by + di * np.sin(t)] for di, t in zip(dd[::5], th[::5])]
        scene["wps"] = [list(w[:2]) for w in self.wps] if self.wps else []
        c = self.car
        txt = (f"{self.kind}  difficulty={self.episode_difficulty:.2f}  t={self.steps * self.dt:4.1f}s  v={c.v:+.2f}  "
               f"steer={np.degrees(c.steer):+5.1f}deg")
        return self._renderer.draw(scene, np.array(self._trail), txt)
