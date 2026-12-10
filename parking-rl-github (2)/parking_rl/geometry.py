"""2D geometry helpers: oriented rectangles and Separating-Axis-Theorem (SAT) collision."""
from __future__ import annotations

import numpy as np


def wrap_angle(a):
    """Wrap angle(s) to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


def rect_corners(cx: float, cy: float, yaw: float, length: float, width: float) -> np.ndarray:
    """Corners (4, 2) of a rectangle centred at (cx, cy), rotated by yaw, counter-clockwise order."""
    hl, hw = length / 2.0, width / 2.0
    local = np.array([[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw]])
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    return local @ rot.T + np.array([cx, cy])


def _axes(poly: np.ndarray) -> np.ndarray:
    """Unit normals of each polygon edge (candidate separating axes)."""
    edges = np.roll(poly, -1, axis=0) - poly
    normals = np.stack([-edges[:, 1], edges[:, 0]], axis=1)
    return normals / np.linalg.norm(normals, axis=1, keepdims=True)


def polygons_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """SAT test for two convex polygons given as (N, 2) vertex arrays.

    Returns True if they overlap (touching edges count as overlap).
    """
    for axis in np.vstack([_axes(a), _axes(b)]):
        pa, pb = a @ axis, b @ axis
        if pa.max() < pb.min() or pb.max() < pa.min():
            return False  # found a separating axis
    return True


def points_outside_box(points: np.ndarray, xmin: float, xmax: float, ymin: float, ymax: float) -> bool:
    """True if any point lies outside the axis-aligned box."""
    x, y = points[:, 0], points[:, 1]
    return bool(np.any((x < xmin) | (x > xmax) | (y < ymin) | (y > ymax)))


def world_to_local(points: np.ndarray, x: float, y: float, yaw: float) -> np.ndarray:
    """Transform world points (N, 2) into a frame located at (x, y) with heading yaw."""
    c, s = np.cos(yaw), np.sin(yaw)
    d = np.atleast_2d(points) - np.array([x, y])
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=1)
