"""Simple grid A* path planner (r1): plans an obstacle-free polyline for the car's reference point
on an occupancy grid with obstacles inflated by the car's half-width + margin, then shortcuts the
path and resamples it into waypoints (x, y, heading) every `spacing` metres. Heading of a waypoint
= direction to the next one (last waypoint keeps the goal heading)."""
from __future__ import annotations

import heapq

import numpy as np


def _rasterize(polys, bounds, res, inflate):
    x0, x1, y0, y1 = bounds
    nx, ny = int(np.ceil((x1 - x0) / res)), int(np.ceil((y1 - y0) / res))
    xs = x0 + (np.arange(nx) + 0.5) * res
    ys = y0 + (np.arange(ny) + 0.5) * res
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel()], 1)
    occ = np.zeros(len(P), bool)
    for poly in polys:
        poly = np.asarray(poly, float)
        e = np.roll(poly, -1, 0) - poly
        rel = P[:, None, :] - poly[None, :, :]
        t = np.clip((rel * e[None]).sum(-1) / (e * e).sum(-1)[None], 0, 1)
        dist = np.linalg.norm(rel - t[..., None] * e[None], axis=-1).min(1)
        cr = e[None, :, 0] * rel[:, :, 1] - e[None, :, 1] * rel[:, :, 0]
        inside = (cr >= 0).all(1) | (cr <= 0).all(1)
        occ |= inside | (dist < inflate)
    return occ.reshape(nx, ny), xs, ys


def plan(start, goal, polys, bounds, res=0.1, inflate=0.28, spacing=0.5):
    """start/goal = (x, y, yaw). Returns list of waypoints (x, y, yaw) ending with the goal, or None."""
    occ, xs, ys = _rasterize(polys, bounds, res, inflate)
    nx, ny = occ.shape
    def idx(p):
        return (int(np.clip((p[0] - bounds[0]) / res, 0, nx - 1)), int(np.clip((p[1] - bounds[2]) / res, 0, ny - 1)))
    s, g = idx(start), idx(goal)
    occ[s] = False; occ[g] = False
    # free a small disc around start/goal (the car body may be inside the inflation)
    for c in (s, g):
        for i in range(-3, 4):
            for j in range(-3, 4):
                if 0 <= c[0] + i < nx and 0 <= c[1] + j < ny and i * i + j * j <= 9:
                    occ[c[0] + i, c[1] + j] = False
    nbr = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
    h = lambda a: np.hypot(a[0] - g[0], a[1] - g[1])
    openq = [(h(s), 0.0, s)]; came = {s: None}; cost = {s: 0.0}
    while openq:
        _, c, cur = heapq.heappop(openq)
        if cur == g:
            break
        if c > cost.get(cur, np.inf):
            continue
        for dx, dy, w in nbr:
            nb = (cur[0] + dx, cur[1] + dy)
            if not (0 <= nb[0] < nx and 0 <= nb[1] < ny) or occ[nb]:
                continue
            nc = c + w
            if nc < cost.get(nb, np.inf):
                cost[nb] = nc; came[nb] = cur; heapq.heappush(openq, (nc + h(nb), nc, nb))
    if g not in came:
        return None
    cells = []; cur = g
    while cur is not None:
        cells.append(cur); cur = came[cur]
    cells.reverse()
    pts = np.array([[xs[i], ys[j]] for i, j in cells])
    pts[0] = start[:2]; pts[-1] = goal[:2]

    def free(a, b):   # straight segment collision-free on the grid?
        n = int(np.ceil(np.linalg.norm(b - a) / (res * 0.5))) + 1
        for t in np.linspace(0, 1, n):
            i, j = idx(a + t * (b - a))
            if occ[i, j]:
                return False
        return True
    # greedy shortcut
    out = [pts[0]]; k = 0
    while k < len(pts) - 1:
        j = len(pts) - 1
        while j > k + 1 and not free(pts[k], pts[j]):
            j -= 1
        out.append(pts[j]); k = j
    out = np.array(out)
    # resample every `spacing`
    seg = np.linalg.norm(np.diff(out, axis=0), axis=1); L = seg.sum()
    if L < 1e-6:
        return [tuple(goal)]
    n = max(1, int(np.ceil(L / spacing)))
    cum = np.concatenate([[0], np.cumsum(seg)])
    wps = []
    for k in range(1, n + 1):
        sdist = min(L, k * L / n)
        i = min(np.searchsorted(cum, sdist) - 1, len(seg) - 1); i = max(i, 0)
        t = (sdist - cum[i]) / max(seg[i], 1e-9)
        p = out[i] + t * (out[i + 1] - out[i])
        wps.append(p)
    res_wp = []
    for k, p in enumerate(wps):
        if k == len(wps) - 1:
            res_wp.append((float(goal[0]), float(goal[1]), float(goal[2])))
        else:
            q = wps[k + 1]; res_wp.append((float(p[0]), float(p[1]), float(np.arctan2(q[1] - p[1], q[0] - p[0]))))
    return res_wp


def distance_field(goal_xy, polys, bounds, res=0.05, inflate=0.25):
    """Geodesic (obstacle-avoiding) distance from every grid cell to the goal (8-connected Dijkstra).
    Returns (field, x0, y0, res); blocked / unreachable cells get a large value."""
    occ, xs, ys = _rasterize(polys, bounds, res, inflate)
    nx, ny = occ.shape
    gi = (int(np.clip((goal_xy[0] - bounds[0]) / res, 0, nx - 1)), int(np.clip((goal_xy[1] - bounds[2]) / res, 0, ny - 1)))
    # the goal pose itself may sit inside the inflation (slot between cars): free a disc around it
    r = int(np.ceil(0.35 / res))
    for i in range(-r, r + 1):
        for j in range(-r, r + 1):
            if i * i + j * j <= r * r and 0 <= gi[0] + i < nx and 0 <= gi[1] + j < ny:
                occ[gi[0] + i, gi[1] + j] = False
    INF = 1e6
    dist = np.full((nx, ny), INF)
    dist[gi] = 0.0
    pq = [(0.0, gi)]
    nbr = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142)]
    while pq:
        d, (i, j) = heapq.heappop(pq)
        if d > dist[i, j]:
            continue
        for di, dj, w in nbr:
            a, b = i + di, j + dj
            if 0 <= a < nx and 0 <= b < ny and not occ[a, b]:
                nd = d + w * res
                if nd < dist[a, b]:
                    dist[a, b] = nd; heapq.heappush(pq, (nd, (a, b)))
    return dist, bounds[0] + 0.5 * res, bounds[2] + 0.5 * res, res


def field_value(field, x, y):
    """Bilinear interpolation of a distance field at (x, y); falls back to the nearest finite value."""
    dist, x0, y0, res = field
    nx, ny = dist.shape
    fx, fy = (x - x0) / res, (y - y0) / res
    i, j = int(np.clip(np.floor(fx), 0, nx - 2)), int(np.clip(np.floor(fy), 0, ny - 2))
    tx, ty = np.clip(fx - i, 0, 1), np.clip(fy - j, 0, 1)
    c = dist[i:i + 2, j:j + 2]
    if (c >= 1e5).any():
        finite = c[c < 1e5]
        return float(finite.min()) if len(finite) else float(dist[min(max(int(round(fx)), 0), nx - 1), min(max(int(round(fy)), 0), ny - 1)])
    return float((1 - tx) * (1 - ty) * c[0, 0] + tx * (1 - ty) * c[1, 0] + (1 - tx) * ty * c[0, 1] + tx * ty * c[1, 1])


# ---------------------------------------------------------------------------------------------- Hybrid A*
def plan_hybrid(start, goal, polys, bounds, length, width, center_offset, radius=0.86, res=0.1, yaw_bins=72,
                step=0.25, margin=0.05, reverse_cost=2.0, switch_cost=1.0, steer_cost=0.05,
                goal_pos_tol=0.2, goal_yaw_tol=np.radians(15), spacing=0.5, max_expansions=150_000):
    """Kinematically feasible path for the rear-axle reference point (x, y, yaw), respecting the minimum
    turning radius. Motion primitives: arcs of length `step` with curvature in {-1/R, -1/2R, 0, 1/2R, 1/R},
    forward or reverse. Forward is preferred: reverse costs `reverse_cost` x length, each direction switch
    `switch_cost`. Collision check: car body (length x width, centre `center_offset` ahead of the reference
    point) + `margin` against an occupancy grid. Heuristic: obstacle-aware 2D distance (Dijkstra) to the goal.
    Returns waypoints [(x, y, yaw, dir)] every ~`spacing` m (dir +1 forward / -1 reverse, a waypoint is also
    kept at every direction change) ending at the goal pose, or None."""
    occ, xs, ys = _rasterize(polys, bounds, res, margin)
    nx, ny = occ.shape
    x0, y0 = bounds[0], bounds[2]
    field = distance_field(goal[:2], polys, bounds, res=res, inflate=max(margin, width / 2 - 0.02))
    # body sample points in the car frame (perimeter + centre line), relative to the reference point
    L, W = length, width
    us = np.linspace(-L / 2, L / 2, 6) + center_offset
    vs = np.linspace(-W / 2, W / 2, 4)
    pts = np.array([(u, v) for u in us for v in (vs[0], vs[-1])] + [(us[0], v) for v in vs] + [(us[-1], v) for v in vs]
                   + [(u, 0.0) for u in us])

    def wrap(a):
        return (a + np.pi) % (2 * np.pi) - np.pi

    def h(x, y):
        d = field_value(field, x, y)
        return d if d < 1e5 else np.hypot(x - goal[0], y - goal[1]) * 3.0

    # precomputed primitives in the start frame (speed: one vectorised collision check per expansion)
    kmax = 1.0 / radius
    prims = [(d, k) for d in (1, -1) for k in (-kmax, -kmax / 2, 0.0, kmax / 2, kmax)]
    n_sub = 3
    sub = np.zeros((len(prims), n_sub, 3))          # local (dx, dy, dyaw) after each sub-step
    for pi_, (d, k) in enumerate(prims):
        for si in range(1, n_sub + 1):
            sarc = d * step * si / n_sub
            if abs(k) < 1e-9:
                sub[pi_, si - 1] = (sarc, 0.0, 0.0)
            else:
                th = sarc * k
                sub[pi_, si - 1] = (np.sin(th) / k, (1 - np.cos(th)) / k, th)
    c_, s_ = np.cos(sub[..., 2]), np.sin(sub[..., 2])
    Q = np.stack([sub[..., 0][..., None] + c_[..., None] * pts[:, 0] - s_[..., None] * pts[:, 1],
                  sub[..., 1][..., None] + s_[..., None] * pts[:, 0] + c_[..., None] * pts[:, 1]], -1)   # (P, S, N, 2)
    end = sub[:, -1]                                 # (P, 3)
    p_dir = np.array([d for d, _ in prims]); p_k = np.array([k for _, k in prims])
    p_cost = step * np.where(p_dir < 0, reverse_cost, 1.0) + steer_cost * np.abs(p_k) * radius

    def key(x, y, yaw):
        return (int((x - x0) / res), int((y - y0) / res), int(round((yaw % (2 * np.pi)) / (2 * np.pi) * yaw_bins)) % yaw_bins)

    sx, sy, syaw = start
    nodes = [(sx, sy, syaw, 0, -1, 0.0)]
    best = {key(sx, sy, syaw): 0.0}
    openq = [(h(sx, sy), 0.0, 0)]
    goal_node = None; n_exp = 0
    while openq and n_exp < max_expansions:
        f, g, ni = heapq.heappop(openq)
        x, y, yaw, dprev, _, _ = nodes[ni]
        if g > best.get(key(x, y, yaw), np.inf) + 1e-9:
            continue
        n_exp += 1
        if np.hypot(x - goal[0], y - goal[1]) < goal_pos_tol and abs(wrap(yaw - goal[2])) < goal_yaw_tol:
            goal_node = ni; break
        c, s = np.cos(yaw), np.sin(yaw)
        wx = x + c * Q[..., 0] - s * Q[..., 1]; wy = y + s * Q[..., 0] + c * Q[..., 1]
        ii = np.floor((wx - x0) / res).astype(int); jj = np.floor((wy - y0) / res).astype(int)
        inb = (ii >= 0) & (jj >= 0) & (ii < nx) & (jj < ny)
        hit = ~inb
        hit[inb] = occ[ii[inb], jj[inb]]
        ok = ~hit.reshape(len(prims), -1).any(1)
        ex = x + c * end[:, 0] - s * end[:, 1]; ey = y + s * end[:, 0] + c * end[:, 1]; eyaw = yaw + end[:, 2]
        for pi_ in np.nonzero(ok)[0]:
            d = int(p_dir[pi_])
            ng = g + p_cost[pi_] + (switch_cost if dprev != 0 and d != dprev else 0.0)
            kk = key(ex[pi_], ey[pi_], eyaw[pi_])
            if ng < best.get(kk, np.inf):
                best[kk] = ng
                nodes.append((float(ex[pi_]), float(ey[pi_]), float(eyaw[pi_]), d, ni, float(p_k[pi_])))
                heapq.heappush(openq, (ng + h(ex[pi_], ey[pi_]), ng, len(nodes) - 1))
    if goal_node is None:
        return None
    path = []
    i = goal_node
    while i >= 0:
        x, y, yaw, d, p, _ = nodes[i]
        path.append((x, y, yaw, d)); i = p
    path = path[::-1]
    # waypoints: every ~spacing m, plus every direction change (cusp), plus the exact goal
    wps = []; acc = 0.0
    for a, b in zip(path[:-1], path[1:]):
        acc += np.hypot(b[0] - a[0], b[1] - a[1])
        cusp = b[3] != a[3] and a[3] != 0
        if acc >= spacing or cusp:
            wps.append((a[0], a[1], a[2], a[3]) if cusp else (b[0], b[1], b[2], b[3])); acc = 0.0
    last_dir = path[-1][3] if path[-1][3] != 0 else 1
    wps.append((float(goal[0]), float(goal[1]), float(goal[2]), last_dir))
    return [tuple(float(v) for v in w[:3]) + (int(w[3]),) for w in wps]
