"""Pygame renderer shared by the env and ``scripts/replay_csv.py``.

Headless-safe: when ``mode == 'rgb_array'`` and no display is available, the SDL dummy
video driver is selected automatically (you can also export SDL_VIDEODRIVER=dummy).
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

from .geometry import rect_corners

COLORS = {
    "bg": (235, 235, 235), "grid": (215, 215, 215), "curb": (120, 120, 120),
    "obstacle": (90, 110, 160), "goal": (40, 170, 70), "ego": (220, 70, 60),
    "ego_ok": (40, 170, 70), "trail": (230, 150, 50), "bounds": (60, 60, 60), "text": (20, 20, 20),
}


class Renderer:
    """Draws a ``scene`` dict (see ``ParkingEnv.get_scene``) with pygame."""

    def __init__(self, bounds, px_per_m: float = 120, mode: str = "human", fps: int = 10):
        if mode == "rgb_array" and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame  # imported lazily so training never needs a display

        self.pg = pygame
        self.mode, self.fps, self.ppm = mode, fps, px_per_m
        self.xmin, self.xmax, self.ymin, self.ymax = bounds
        self.size = (int((self.xmax - self.xmin) * px_per_m), int((self.ymax - self.ymin) * px_per_m))
        pygame.init()
        if mode == "human":
            self.screen = pygame.display.set_mode(self.size)
            pygame.display.set_caption("parking_rl")
        else:
            self.screen = pygame.Surface(self.size)
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("monospace", 14)

    def _px(self, pts) -> list[tuple[int, int]]:
        pts = np.atleast_2d(pts)
        u = (pts[:, 0] - self.xmin) * self.ppm
        v = (self.ymax - pts[:, 1]) * self.ppm  # y axis up
        return [(int(a), int(b)) for a, b in zip(u, v)]

    def _arrow(self, x, y, yaw, length, color, width=3):
        """World-space arrow from (x, y) pointing along yaw."""
        tx, ty = x + length * np.cos(yaw), y + length * np.sin(yaw)
        self.pg.draw.line(self.screen, color, *self._px([[x, y], [tx, ty]]), width)
        h = 0.07
        left = [tx - h * np.cos(yaw - 0.5), ty - h * np.sin(yaw - 0.5)]
        right = [tx - h * np.cos(yaw + 0.5), ty - h * np.sin(yaw + 0.5)]
        self.pg.draw.polygon(self.screen, color, self._px([[tx, ty], left, right]))

    def draw(self, scene: dict, trail: Optional[np.ndarray] = None, text: str = ""):
        pg, s = self.pg, self.screen
        if self.mode == "human":
            for event in pg.event.get():
                if event.type == pg.QUIT:
                    self.close()
                    raise SystemExit
        s.fill(COLORS["bg"])
        for gx in np.arange(np.ceil(self.xmin), self.xmax, 0.5):
            pg.draw.line(s, COLORS["grid"], *self._px([[gx, self.ymin], [gx, self.ymax]]))
        for gy in np.arange(np.ceil(self.ymin), self.ymax, 0.5):
            pg.draw.line(s, COLORS["grid"], *self._px([[self.xmin, gy], [self.xmax, gy]]))
        if scene.get("curb_y") is not None:
            cy = scene["curb_y"]
            pg.draw.polygon(s, COLORS["curb"], self._px([[self.xmin, cy], [self.xmax, cy], [self.xmax, self.ymin], [self.xmin, self.ymin]]))
        if scene.get("curb_top_y") is not None:
            cy = scene["curb_top_y"]
            pg.draw.polygon(s, COLORS["curb"], self._px([[self.xmin, cy], [self.xmax, cy], [self.xmax, self.ymax], [self.xmin, self.ymax]]))
        if scene.get("drive_bounds") is not None and not scene.get("curb_top_y"):
            x0, x1, y0, y1 = scene["drive_bounds"]
            pg.draw.lines(s, COLORS["bounds"], True, self._px([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), 2)
        for r in scene.get("rays", []) or []:  # v2 ray sensor (thin lines)
            pg.draw.line(s, (200, 200, 120), *self._px([[r[0], r[1]], [r[2], r[3]]]), 1)
        for w in scene.get("wps", []) or []:   # r1 waypoints
            u, v = self._px([w])[0]
            pg.draw.circle(s, (230, 120, 0), (u, v), 4)
        for poly in scene.get("obstacles", []):
            pg.draw.polygon(s, COLORS["obstacle"], self._px(poly))
        zone = scene.get("zone")      # 2026-11-27: handover zone (only drawn when given; full_demo --zone)
        if zone is not None:
            pts = self._px(zone["poly"])
            surf = pg.Surface(s.get_size(), pg.SRCALPHA)
            pg.draw.polygon(surf, (60, 140, 230, 60), pts)
            s.blit(surf, (0, 0))
            pg.draw.polygon(s, (40, 110, 220), pts, 2)
            if zone.get("arrows", True):
                zc = np.mean(np.asarray(zone["poly"]), 0)
                for dy in (-zone.get("yaw_tol", 0.0), 0.0, zone.get("yaw_tol", 0.0)):
                    self._arrow(zc[0], zc[1], zone["yaw"] + dy, 0.35, (40, 110, 220), 3 if dy == 0 else 1)
        # 2026-11-30: full planned path (only drawn when given): drive part solid orange, parking part dashed purple
        pd = scene.get("path_drive")
        if pd is not None and len(pd) > 1:
            pg.draw.lines(s, (230, 120, 0), False, self._px(np.asarray(pd)[:, :2]), 3)
        pp = scene.get("path_park")
        if pp is not None and len(pp) > 1:
            q = self._px(np.asarray(pp)[:, :2])
            for i in range(0, len(q) - 1, 2):
                pg.draw.line(s, (150, 60, 200), q[i], q[i + 1], 3)
        sp = scene.get("stop_pt")
        if sp is not None:
            u, v = self._px([sp[:2]])[0]
            pg.draw.circle(s, (20, 20, 20), (u, v), 6, 2)
        L, W, c = scene["length"], scene["width"], scene["center_offset"]
        g = scene["goal"]
        goal_poly = rect_corners(g[0] + c * np.cos(g[2]), g[1] + c * np.sin(g[2]), g[2], L, W)
        pg.draw.polygon(s, COLORS["goal"], self._px(goal_poly), 2)
        # goal heading: arrow along the slot's required facing direction (rear -> front)
        self._arrow(g[0] - (L / 2 - c) * 0.6 * np.cos(g[2]), g[1] - (L / 2 - c) * 0.6 * np.sin(g[2]),
                    g[2], 0.55 * L, COLORS["goal"], 3)
        gfx, gfy = g[0] + (c + L / 2) * np.cos(g[2]), g[1] + (c + L / 2) * np.sin(g[2])
        # "FRONT" label above the goal box's front end (outside the box, clear of parked cars)
        lx, ly = self._px([[gfx - 0.15 * np.cos(g[2]), gfy - 0.15 * np.sin(g[2])]])[0]
        lbl = self.font.render("FRONT", True, COLORS["goal"])
        s.blit(lbl, (lx - lbl.get_width() // 2, ly - int(0.5 * W * self.ppm) - lbl.get_height() - 4))
        if trail is not None and len(trail) > 1:
            pg.draw.lines(s, COLORS["trail"], False, self._px(trail[:, :2]), 2)
        e = scene["ego"]  # (x, y, yaw, steer)
        ego_poly = rect_corners(e[0] + c * np.cos(e[2]), e[1] + c * np.sin(e[2]), e[2], L, W)
        color = COLORS["ego_ok"] if scene.get("success") else COLORS["ego"]
        pg.draw.polygon(s, color, self._px(ego_poly))
        # heading marker: line from rear axle to front axle, plus a steered front-wheel tick
        wb = scene["wheelbase"]
        fx, fy = e[0] + wb * np.cos(e[2]), e[1] + wb * np.sin(e[2])
        pg.draw.line(s, (255, 255, 255), *self._px([[e[0], e[1]], [fx, fy]]), 2)
        # front bumper marked with a filled triangle so the car's facing is obvious in videos
        cf = c + L / 2
        bx, by = e[0] + cf * np.cos(e[2]), e[1] + cf * np.sin(e[2])
        nx, ny = -np.sin(e[2]), np.cos(e[2])
        tri = [[bx - 0.12 * np.cos(e[2]) + nx * 0.12, by - 0.12 * np.sin(e[2]) + ny * 0.12],
               [bx - 0.12 * np.cos(e[2]) - nx * 0.12, by - 0.12 * np.sin(e[2]) - ny * 0.12],
               [bx - 0.01 * np.cos(e[2]), by - 0.01 * np.sin(e[2])]]
        pg.draw.polygon(s, (255, 230, 90), self._px(tri))
        a = e[2] + e[3]
        pg.draw.line(s, (20, 20, 20), *self._px([[fx - 0.06 * np.cos(a), fy - 0.06 * np.sin(a)], [fx + 0.06 * np.cos(a), fy + 0.06 * np.sin(a)]]), 3)
        yaw_err = np.degrees(np.arctan2(np.sin(e[2] - g[2]), np.cos(e[2] - g[2])))
        text += (f"\nheading  goal {np.degrees(g[2]):+.1f}  car {np.degrees(e[2]):+.1f}  err {yaw_err:+.1f} deg"
                 f"\ngreen arrow = goal facing, yellow = car front")
        for i, line in enumerate(text.split("\n")):
            s.blit(self.font.render(line, True, COLORS["text"]), (6, 6 + 16 * i))
        if self.mode == "human":
            pg.display.flip()
            self.clock.tick(self.fps)
            return None
        return np.transpose(pg.surfarray.array3d(s), (1, 0, 2)).copy()

    def close(self):
        self.pg.display.quit()
        self.pg.quit()
