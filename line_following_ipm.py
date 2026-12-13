# -------------------------------------------------------------------------
# What this file does:
# Traces connected tape and aligned gaps in a bird’s-eye mask and returns
# an ordered floor route for the standalone geometric IPM checks.
# -------------------------------------------------------------------------
"""Line route in the bird's-eye (floor) frame.

route(bev) -> (N,2) ground points [X forward, Y left] in cm, ordered from the robot outward.
Same idea as the image-space version (nearest tape blob -> skeleton -> ordered shortest-path trace), but
"nearest" and every threshold are real floor distances, and short gaps are bridged when the next piece
continues the current direction.
"""
import heapq
import math

import cv2
import numpy as np

import config as C
from thinning import skeletonize

_N8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def _origin(shape):
    """Robot axle midpoint in bird's-eye pixel coordinates (below the image)."""
    h, w = shape
    return np.array([w / 2., h + C.BEV_X_MIN_CM / C.BEV_RES_CM])


def _trace(sk, start):
    """Ordered skeleton path from pixel nearest `start` (col,row) to the farthest reachable skeleton pixel."""
    ys, xs = np.nonzero(sk)
    if len(xs) < 2:
        return np.empty((0, 2))
    pts = list(zip(xs.tolist(), ys.tolist()))
    index = {p: i for i, p in enumerate(pts)}
    s = int(np.argmin((xs - start[0]) ** 2 + (ys - start[1]) ** 2))
    d = [float('inf')] * len(pts); prev = [-1] * len(pts); d[s] = 0.
    heap = [(0., s)]; end = s
    while heap:
        du, u = heapq.heappop(heap)
        if du > d[u]:
            continue
        end = u
        x, y = pts[u]
        for dx, dy in _N8:
            v = index.get((x + dx, y + dy))
            if v is not None:
                nd = du + (1.41421356 if dx and dy else 1.)
                if nd < d[v]:
                    d[v] = nd; prev[v] = u; heapq.heappush(heap, (nd, v))
    out = []
    while end >= 0:
        out.append(pts[end]); end = prev[end]
    return np.asarray(out[::-1], float)


def route(bev, ipm):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bev.astype(np.uint8), connectivity=8)
    min_px = C.BEV_MIN_AREA_CM2 / C.BEV_RES_CM ** 2
    comps = {i: np.column_stack(np.nonzero(labels == i)[::-1]).astype(float)
             for i in range(1, count) if stats[i, 4] >= min_px}
    if not comps:
        return np.empty((0, 2))
    o = _origin(bev.shape)
    # Choose the tape nearest the projected axle before looking for a continuation.
    first = min(comps, key=lambda i: np.min(np.sum((comps[i] - o) ** 2, axis=1)))
    path = _trace(skeletonize(labels == first), o)
    used = {first}
    gap_px = C.GAP_MAX_CM / C.BEV_RES_CM
    # Bridge gaps: next piece must start near the path end and lie ahead of its direction.
    for _ in range(4):
        if len(path) < 4:
            break
        end = path[-1]
        back = path[max(0, len(path) - int(4. / C.BEV_RES_CM)) - 1]
        heading = end - back
        if np.linalg.norm(heading) < 1e-6:
            break
        heading /= np.linalg.norm(heading)
        best = None
        for i, p in comps.items():
            if i in used:
                continue
            dv = p - end
            dist = np.hypot(dv[:, 0], dv[:, 1])
            j = int(np.argmin(dist))
            if dist[j] > gap_px or dist[j] < 1e-6:
                continue
            ang = math.degrees(math.acos(np.clip(np.dot(dv[j], heading) / dist[j], -1., 1.)))
            if ang <= C.GAP_MAX_ANGLE_DEG and (best is None or dist[j] < best[1]):
                best = (i, dist[j], p[j])
        if best is None:
            break
        used.add(best[0])
        nxt = _trace(skeletonize(labels == best[0]), best[2])
        if len(nxt) < 2:
            break
        path = np.vstack((path, nxt))
    return ipm.bev_to_ground(path) if len(path) else np.empty((0, 2))
