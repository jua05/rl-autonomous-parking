"""Kinematic bicycle model with the rear-axle centre as reference point.

    x'   = v cos(theta)
    y'   = v sin(theta)
    theta' = v / L * tan(delta)

Integration uses the exact arc solution for piecewise-constant (v, delta) over dt,
so a constant steering input traces a circle of radius R = L / tan(delta) exactly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .geometry import rect_corners, wrap_angle


@dataclass
class VehicleParams:
    length: float
    width: float
    wheelbase: float
    rear_overhang: float
    max_steer: float
    max_speed: float
    max_steer_rate: Optional[float] = None
    max_accel: Optional[float] = None

    @classmethod
    def from_config(cls, veh: dict) -> "VehicleParams":
        ro = veh.get("rear_overhang")
        if ro is None:
            ro = (veh["length"] - veh["wheelbase"]) / 2.0
        return cls(
            length=veh["length"], width=veh["width"], wheelbase=veh["wheelbase"], rear_overhang=ro,
            max_steer=veh["max_steer"], max_speed=veh["max_speed"],
            max_steer_rate=veh.get("max_steer_rate"), max_accel=veh.get("max_accel"),
        )

    @property
    def center_offset(self) -> float:
        """Distance from rear axle centre to body centre along heading [m]."""
        return self.length / 2.0 - self.rear_overhang

    @property
    def min_turning_radius(self) -> float:
        return self.wheelbase / np.tan(self.max_steer)


def bicycle_step(x, y, yaw, v, steer, wheelbase, dt):
    """One exact-arc integration step of the kinematic bicycle model (pure function)."""
    k = np.tan(steer) / wheelbase  # curvature
    dyaw = v * k * dt
    if abs(k) < 1e-9:
        x_n = x + v * np.cos(yaw) * dt
        y_n = y + v * np.sin(yaw) * dt
    else:
        r = 1.0 / k
        x_n = x + r * (np.sin(yaw + dyaw) - np.sin(yaw))
        y_n = y - r * (np.cos(yaw + dyaw) - np.cos(yaw))
    return x_n, y_n, float(wrap_angle(yaw + dyaw))


class KinematicBicycle:
    """Stateful vehicle: maps normalised actions in [-1, 1]^2 to (steer, speed) and integrates."""

    def __init__(self, params: VehicleParams, dt: float):
        self.p = params
        self.dt = dt
        self.steer_bias = 0.0  # unmodelled steering offset [rad] (domain randomisation)
        self.reset(0.0, 0.0, 0.0)

    def reset(self, x: float, y: float, yaw: float, v: float = 0.0, steer: float = 0.0) -> None:
        self.x, self.y, self.yaw, self.v, self.steer = float(x), float(y), float(yaw), float(v), float(steer)

    def step(self, action, n_sub: int = 1) -> list[np.ndarray]:
        """action = [steer_cmd, speed_cmd] in [-1, 1]; speed < 0 means reverse.

        The step is integrated in ``n_sub`` equal sub-steps (same final pose, since the arc
        solution is exact); the body corners after every sub-step are returned so callers
        can check collisions along the swept path, not only at the end of dt.
        """
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        steer_t = a[0] * self.p.max_steer
        v_t = a[1] * self.p.max_speed
        if self.p.max_steer_rate is not None:
            d = self.p.max_steer_rate * self.dt
            steer_t = float(np.clip(steer_t, self.steer - d, self.steer + d))
        if self.p.max_accel is not None:
            d = self.p.max_accel * self.dt
            v_t = float(np.clip(v_t, self.v - d, self.v + d))
        self.steer, self.v = float(steer_t), float(v_t)
        swept = []
        for _ in range(n_sub):
            self.x, self.y, self.yaw = bicycle_step(self.x, self.y, self.yaw, self.v, self.steer + self.steer_bias,
                                                    self.p.wheelbase, self.dt / n_sub)
            swept.append(self.corners())
        return swept

    @property
    def pose(self) -> np.ndarray:
        return np.array([self.x, self.y, self.yaw])

    def body_center(self) -> tuple[float, float]:
        c = self.p.center_offset
        return self.x + c * np.cos(self.yaw), self.y + c * np.sin(self.yaw)

    def corners(self) -> np.ndarray:
        cx, cy = self.body_center()
        return rect_corners(cx, cy, self.yaw, self.p.length, self.p.width)
