# -------------------------------------------------------------------------
# What this file does:
# Builds the tape graph from a bird’s-eye mask and junction detections.
# Provides the original route planner and shared machinery for Planner2.
# -------------------------------------------------------------------------
"""Minimal bird's-eye line planner.

Per frame:
  1. Bird's-eye mask -> skeleton -> graph: junction nodes + segments between them.
  2. Start on the segment nearest the robot. Every frame is planned from scratch: no memory.
  3. At each junction along it, choose ONE exit:
       squares before the junction: left only -> LEFT, right only -> RIGHT, both -> U_TURN,
       none -> STRAIGHT (exit within 45 deg of the arrival direction; a plain corner takes its only exit).
  4. The path is drawn ONLY on the chosen segments; every other segment is ignored.
Ground frame: X forward, Y left, cm, origin = wheel axle midpoint.
"""
import math

import cv2
import numpy as np

import config as C
from thinning import skeletonize
from line_following_ipm import _trace

NODE_R_CM = 3.5        # segments are cut this far from a junction centre
ATTACH_CM = 6.5        # a segment end this close to a junction centre belongs to it
T_GAP_CM = 6.5         # a segment ending this close to another segment's middle forms a T
MIN_SEG_CM = 2.0       # shorter skeleton pieces are noise
CONNECTOR_MAX_CM = 25.  # unmarked junction: a shorter exit ending at another junction is a connector (never taken)
SIDE_MIN_CM = 0.8      # a square must be at least this far to one side of the incoming line
MARKER_CM = 9.0        # a square this close to a junction belongs to it
STRAIGHT_DEG = 45.     # robot_tracking's forward-continuation rule
STUB_CM = 7.0          # an exit ending inside the view shorter than this is a dead end
SQUARE_ONLY_MIN_CM = 15.  # a square with no detected junction marks one only this far ahead (near ones: the junction just taken)
CLOSE_CM = 1.2          # morphological closing of the mask (fills breaks/holes, keeps tape width)
MIN_TAPE_WIDTH_CM = 1.0  # tape is 1.9 cm wide; thinner blobs are floor seams
CORRIDOR_CM, SAME_DIR_DEG = 2.5, 30.
CORRIDOR_SLOPE = math.tan(math.radians(15.))   # corridor widens with distance (heading error while coasting)
#  # long-gap pieces must lie on the line's extension and run the same way
AHEAD_DEG = 15.        # nothing near the robot: aim at tape straight ahead within this angle (long gaps)
GAP_CM = 12.0          # bridge a tape gap up to this long ...
GAP_FAR_CM, GAP_FAR_DEG = 30., 15.      # ... else a long gap straight ahead
GAP_TURN_CM, GAP_TURN_DEG, GAP_TURN_MIN_LEN_CM = 12., 100., 5.   # ... else a corner with missed tape
GAP_DEG = 45.          # ... if the next piece lies within this angle of the path direction
EXIT_CM = 20.          # exit drawn when a decided turn's exit segment is not visible yet
U_FIRE_CM = C.BEV_X_MIN_CM + 4.
SK_F = 2                                   # skeleton graph runs at 1/SK_F of the bird's-eye resolution
PT_CM = C.BEV_RES_CM * SK_F                # skeleton point spacing (cm)
N15, N46, N77 = (int(round(d / PT_CM)) for d in (1.5, 4.6, 7.7))   # point counts for 1.5 / 4.6 / 7.7 cm


def to_cm(ipm, px):
    return ipm.bev_to_ground(np.asarray(px, float) * SK_F + (SK_F - 1) / 2.)


def to_px(ipm, cm):
    return (ipm.ground_to_bev(cm) - (SK_F - 1) / 2.) / SK_F   # hand the U-turn to the stop-and-spin when its junction is this close


def unit(v):
    n = float(np.hypot(v[0], v[1]))
    return np.asarray(v, float) / n if n > 1e-9 else np.zeros(2)


def length(p):
    return float(np.sum(np.hypot(*np.diff(p, axis=0).T))) if len(p) > 1 else 0.


def direction_at(p, from_end, d=5.):
    """Unit direction of polyline p over its last (from_end) or first d cm, pointing outward."""
    q = p[::-1] if from_end else p
    s = np.r_[0., np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    k = min(int(np.searchsorted(s, d)), len(q) - 1)
    return unit(q[0] - q[k]) if from_end else unit(q[k] - q[0])


def signed_deg(a, b):
    return math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], float(np.dot(a, b))))


def tape_only(mask):
    """Close breaks up to CLOSE_CM, then drop mask blobs that are not tape: smaller than BEV_MIN_AREA_CM2, or thinner than MIN_TAPE_WIDTH_CM at
    their widest point (floor seams / board joints the model marks as hairlines)."""
    m = mask.astype(np.uint8)
    k = int(round(CLOSE_CM / C.BEV_RES_CM)) | 1                   # close small breaks / holes in the YOLO mask
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return mask.astype(bool)
    half = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    widest = np.zeros(n)
    for i in range(1, n):          # per blob, inside its bounding box (np.maximum.at over the image was ~25 % of a frame)
        x, y, w, h = st[i, 0], st[i, 1], st[i, 2], st[i, 3]
        sub = lab[y:y + h, x:x + w] == i
        widest[i] = float(half[y:y + h, x:x + w][sub].max())
    keep = (st[:, 4] * C.BEV_RES_CM ** 2 >= C.BEV_MIN_AREA_CM2) & (2. * widest * C.BEV_RES_CM >= MIN_TAPE_WIDTH_CM)
    keep[0] = False
    return keep[lab]


# Combine the tape skeleton and detected junction positions before cutting the graph into segments.
def build_graph(mask, ipm, junctions_cm):
    """-> nodes (cm centres), segments (dict pts=(N,2) cm, ends=[node index or None]*2, inside=[bool]*2).
    A junction is a skeleton branch point or a model junction box with at least 3 real segments, or a place where
    a segment ends against the middle of another (a T whose tape doesn't touch)."""
    mask = tape_only(mask)
    small = cv2.resize(mask.astype(np.uint8) * 255, (mask.shape[1] // SK_F, mask.shape[0] // SK_F), interpolation=cv2.INTER_AREA) >= 96
    sk = skeletonize(small)                                  # graph at half resolution (4x fewer pixels)
    if sk.sum() < 3:
        return [], []
    ys, xs = branch_points(sk)
    cand = list(to_cm(ipm, np.column_stack((xs, ys))) if len(xs) else []) + list(junctions_cm)
    nodes, segs = _graph(sk, ipm, cluster(cand))
    count = [0] * len(nodes)
    for t in segs:
        if length(t['pts']) >= 3. or not all(t['inside']):
            for e in t['ends']:
                if e is not None:
                    count[e] += 1
    boxed = [any(np.hypot(*(n - q)) < 4. for q in junctions_cm) for n in nodes]      # model junction boxes
    keep = [n for n, c, b in zip(nodes, count, boxed) if c >= 3 or (c >= 2 and (b or n[0] < C.BEV_X_MIN_CM + 8.))]
    if len(keep) < len(nodes):
        nodes, segs = _graph(sk, ipm, keep)
    extra = []
    for a, s in enumerate(segs):
        for j in (0, 1):
            if s['ends'][j] is not None or not s['inside'][j]:
                continue
            p = s['pts'][-j]
            for b, t in enumerate(segs):
                if b == a:
                    continue
                d = np.hypot(*(t['pts'] - p).T); i = int(np.argmin(d))
                if d[i] > T_GAP_CM:
                    continue
                va = direction_at(s['pts'], j == 1)
                vb = unit(t['pts'][min(i + N15, len(d) - 1)] - t['pts'][max(i - N15, 0)])
                if abs(float(np.dot(va, vb))) < math.cos(math.radians(STRAIGHT_DEG)):   # meets it across
                    extra.append(.5 * (p + t['pts'][i]))
    return _graph(sk, ipm, cluster(keep + extra)) if extra else (nodes, segs)


def branch_points(sk, r=4):
    """Skeleton junction pixels: >= 3 skeleton neighbours (candidates), confirmed when the ring of radius r around
    the pixel is crossed by the skeleton in >= 3 separate places. (A per-pixel crossing number misses real crossings,
    where thinning leaves a small pixel cluster; a staircase on a thin line crosses the ring only twice.)"""
    k = np.ones((3, 3), np.float32); k[1, 1] = 0
    nb = cv2.filter2D(sk.astype(np.uint8), -1, k, borderType=cv2.BORDER_CONSTANT)
    cy, cx = np.nonzero(sk & (nb >= 3))
    if not len(cy):
        return cy, cx
    ring = [(-r, d) for d in range(-r, r)] + [(d, r) for d in range(-r, r)] + \
           [(r, -d) for d in range(-r, r)] + [(-d, -r) for d in range(-r, r)]   # closed square ring, in order
    p = np.pad(sk.astype(np.uint8), r, mode='constant')
    keep = []
    for y, x in zip(cy, cx):
        v = [p[y + r + dy, x + r + dx] for dy, dx in ring]
        runs = sum(1 for i in range(len(v)) if v[i] and not v[i - 1])
        keep.append(runs >= 3)
    keep = np.array(keep)
    return cy[keep], cx[keep]


def crossings(sk):
    """Crossing number: 0->1 transitions around each pixel's 8-neighbourhood (>= 3 = a real branch point)."""
    p = np.pad(sk.astype(np.uint8), 1, mode='constant')
    h, w = sk.shape
    ring = [p[0:h, 1:w + 1], p[0:h, 2:], p[1:h + 1, 2:], p[2:, 2:], p[2:, 1:w + 1], p[2:, 0:w], p[1:h + 1, 0:w], p[0:h, 0:w]]
    return sum(((ring[i] == 0) & (ring[(i + 1) % 8] == 1)).astype(np.uint8) for i in range(8))


def cluster(pts, r=4.):
    out = []
    for p in pts:
        for n in out:
            if np.hypot(*(n[0] / n[1] - p)) < r:
                n[0] += p; n[1] += 1; break
        else:
            out.append([np.array(p, float), 1])
    merged = True
    while merged and getattr(C, 'CLUSTER_MERGE', False):     # greedy running means can leave two centres of ONE junction < r apart
        merged = False
        for a in range(len(out)):
            for b in range(a + 1, len(out)):
                if np.hypot(*(out[a][0] / out[a][1] - out[b][0] / out[b][1])) < r:
                    out[a][0] += out[b][0]; out[a][1] += out[b][1]; del out[b]; merged = True; break
            if merged:
                break
    return [n[0] / n[1] for n in out]


_FOV = {}
UNKNOWN = None          # v18: bird's-eye mask of floor not seen now nor recently (set by rt_ipm every frame)


def _fov_edge(shape, ipm):
    """v18: skeleton-resolution mask of the floor within FOV_EDGE_CM of the camera's blind region (the curved bottom
    and side edges of the bird's-eye view, not only the image rectangle). A line ending there leaves the view; it does
    NOT end on the floor (v11-v17 took it for a real line end and jumped the 'gap' to the next tape: box section)."""
    key = (shape, id(ipm))
    if key not in _FOV:
        vis = ipm.warp_image(np.full((C.LF_PROC_H, C.LF_PROC_W), 255, np.uint8)) >= 128
        vis = cv2.resize(vis.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        r = max(1, int(round(getattr(C, 'FOV_EDGE_CM', 0.) / PT_CM)))
        _FOV[key] = cv2.dilate((vis == 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    return _FOV[key]


def _graph(sk, ipm, nodes):
    """Skeleton cut around the given junctions -> segments."""
    cut = sk.astype(np.uint8).copy()
    r = int(round(NODE_R_CM / PT_CM))
    for c in to_px(ipm, nodes) if nodes else []:
        cv2.circle(cut, (int(round(c[0])), int(round(c[1]))), r, 0, -1)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cut, connectivity=8)
    h, w = sk.shape; edge = 3
    fov = _fov_edge(sk.shape, ipm) if getattr(C, 'FOV_EDGE_CM', 0.) > 0. else None
    if fov is not None and UNKNOWN is not None:             # v18: with the floor memory: the floor not seen recently
        r_ = max(1, int(round(C.FOV_EDGE_CM / PT_CM)))
        un = cv2.resize(UNKNOWN.astype(np.uint8), (sk.shape[1], sk.shape[0]), interpolation=cv2.INTER_NEAREST)
        fov = cv2.dilate(un, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1, 2 * r_ + 1))) > 0
    e = np.ones((3, 3), np.float32)
    segs = []
    for i in range(1, n):
        x0, y0, bw, bh, area = st[i]
        if area * PT_CM < MIN_SEG_CM:
            continue
        comp = np.pad(lab[y0:y0 + bh, x0:x0 + bw] == i, 1, mode='constant')    # work on the segment's own box
        cy, cx = np.nonzero(comp)
        deg = cv2.filter2D(comp.astype(np.uint8), -1, e, borderType=cv2.BORDER_CONSTANT)[cy, cx]
        ends = np.flatnonzero(deg <= 2)
        s0 = ends[0] if len(ends) else 0
        px = _trace(comp, (cx[s0], cy[s0]))
        if len(px) >= 2:
            px = _trace(comp, px[-1])          # second pass from the far end: the segment's full length
        if len(px) < 2:
            continue
        px = px + [x0 - 1, y0 - 1]
        pts = to_cm(ipm, px)
        seg = dict(pts=pts, ends=[None, None], inside=[True, True])
        for j, (ppx, p) in enumerate(((px[0], pts[0]), (px[-1], pts[-1]))):
            seg['inside'][j] = edge <= ppx[0] < w - edge and edge <= ppx[1] < h - edge
            if seg['inside'][j] and getattr(C, 'FOV_EDGE_CM', 0.) > 0. and fov[int(ppx[1]), int(ppx[0])]:
                seg['inside'][j] = False                    # cut by the camera's blind edge: the line goes on
            if nodes:
                d = [np.hypot(*(p - q)) for q in nodes]
                if min(d) <= ATTACH_CM:
                    seg['ends'][j] = int(np.argmin(d))
        segs.append(seg)
    if getattr(C, 'LINK_CLOSE_JUNCTIONS', False) and nodes:
        segs += _close_links(sk, ipm, nodes, segs)
    return nodes, segs


def _close_links(sk, ipm, nodes, segs):
    """Two junctions closer than the cut circles lose the tape between them (the cut eats it), so each looks like a
    2-branch bend and the branch is lost. Restore that tape as a straight link when the skeleton really runs between them.
    Distinct junctions only: farther apart than two tape widths + the position error (one crossing that thinning
    split into two nodes is closer than that)."""
    link_min = 2. * C.RULE_TAPE_MAX_CM + C.PERCEPTION_ERR_CM
    r = int(math.ceil((C.RULE_TAPE_MAX_CM / 2. + C.PERCEPTION_ERR_CM) / PT_CM))   # node centres sit up to that far off the skeleton
    near = cv2.dilate(sk.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    h, w = sk.shape
    have = {tuple(sorted(s['ends'])) for s in segs if None not in s['ends']}
    out = []
    for a in range(len(nodes)):
        for b in range(a + 1, len(nodes)):
            d = float(np.hypot(*(nodes[a] - nodes[b])))
            if not (link_min < d <= 2. * NODE_R_CM + MIN_SEG_CM) or (a, b) in have:
                continue
            pts = np.outer(1. - np.linspace(0., 1., 24), nodes[a]) + np.outer(np.linspace(0., 1., 24), nodes[b])
            q = np.rint(to_px(ipm, pts)).astype(int)
            ok = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
            if ok.all() and near[q[:, 1], q[:, 0]].mean() >= .9:
                out.append(dict(pts=pts, ends=[a, b], inside=[True, True]))
    return out


def sharp_bend(p, deg=60.):
    """Index of the first bend sharper than deg along polyline p (a corner with no junction), or None."""
    w = N46
    for i in range(w, len(p) - w):
        if abs(signed_deg(unit(p[i] - p[i - w]), unit(p[i + w] - p[i]))) > deg:
            j = min(range(i, min(len(p) - w, i + w)), key=lambda q: -abs(signed_deg(unit(p[q] - p[q - w]), unit(p[q + w] - p[q]))))
            return j
    return None


def is_connector(seg, e):
    """A strip between two squares: short, with a junction at its far end (operator rule, 2026-12-06)."""
    return seg['ends'][1 - e] is not None and length(seg['pts']) <= CONNECTOR_MAX_CM


def oriented(seg, from_end):
    """Segment points starting at end `from_end` (0 or 1)."""
    return seg['pts'] if from_end == 0 else seg['pts'][::-1]


class Planner(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.label = ''
        self.no_rule = False        # current frame ended at a junction with no usable continuation
        self.uturn = None            # junction (robot cm) of a decided U-turn on the path
        self.yaw = 0.; self.odo = 0.; self.x = self.y = 0.
        self.line_w = None           # ARRIVAL_MODE 'heading': world direction (deg) of the line last frame
        self.decisions = []          # ARRIVAL_MODE 'decisions': (world xy, action)
        self.turns = []              # TURN_HOLD remember/both: (world xy, LEFT/RIGHT/U_TURN) decided with squares in view
        self.first_turn = None       # (junction cm, side) of the route's first LEFT/RIGHT this frame (TURN_HOLD commit)
        self.held = None             # PATH_HOLD: dict(w=route world pts, turns=turn junctions world, odo=odometer at store)
        self.prior = None            # v12 continuity: (route world pts, odometer) of the last route actually planned
        self.votes = []              # v13 decision voting: dict(w, h, n={action: frames}) per junction + arrival heading

    # ------------------------------------------------------------------ minimal odometry (heading / decisions modes)
    def _pose(self, yaw, odo):
        a = math.radians(.5 * (yaw + self.yaw)); d = odo - self.odo
        self.x += d * math.cos(a); self.y += d * math.sin(a); self.yaw, self.odo = yaw, odo

    def _world(self, p):
        a = math.radians(self.yaw); c, s = math.cos(a), math.sin(a)
        return np.array([self.x + c * p[0] - s * p[1], self.y + s * p[0] + c * p[1]])

    def _to_world(self, p):
        p = np.asarray(p, float).reshape(-1, 2); a = math.radians(self.yaw); c, s_ = math.cos(a), math.sin(a)
        return np.column_stack((self.x + c * p[:, 0] - s_ * p[:, 1], self.y + s_ * p[:, 0] + c * p[:, 1]))

    def _to_robot(self, p):
        p = np.asarray(p, float).reshape(-1, 2) - [self.x, self.y]; a = math.radians(self.yaw); c, s_ = math.cos(a), math.sin(a)
        return np.column_stack((c * p[:, 0] + s_ * p[:, 1], -s_ * p[:, 0] + c * p[:, 1]))

    def arrival(self):
        """Arrival direction (robot frame) at a junction whose incoming line is hidden below the view."""
        if C.ARRIVAL_MODE == 'heading' and self.line_w is not None:
            a = math.radians(self.line_w - self.yaw)
            return np.array([math.cos(a), math.sin(a)])
        return np.array([1., 0.])

    # ------------------------------------------------------------------ decisions
    def decide(self, node, vin, markers, line):
        """line = last point of the incoming segment: square sides are measured from the incoming line itself."""
        if C.TURN_HOLD in ('remember', 'both'):
            w = self._world(node)
            for p, a, *_ in self.turns:
                if np.hypot(*(p - w)) < 6.:
                    return a                                 # held: its squares may have left the view (lap1 15356)
        if C.ARRIVAL_MODE == 'decisions':
            w = self._world(node)
            for p, a in self.decisions:
                if np.hypot(*(p - w)) < 6.:
                    return a
        left = right = False
        for m in markers:
            d = m - node
            if np.hypot(*d) > MARKER_CM or np.dot(d, vin) >= 0:     # only squares before the junction count
                continue
            e = m - line
            side = vin[0] * e[1] - vin[1] * e[0]
            if abs(side) < SIDE_MIN_CM:                     # on the line itself: side is noise (run 112552 f1299)
                continue
            left |= side > 0; right |= side < 0
        a = 'U_TURN' if left and right else 'LEFT' if left else 'RIGHT' if right else 'STRAIGHT'
        if C.TURN_HOLD in ('remember', 'both') and a != 'STRAIGHT':
            self.turns.append((self._world(node), a))         # never STRAIGHT: squares may simply not be visible yet
        if C.ARRIVAL_MODE == 'decisions' and not self._blind_start and node[0] > C.BEV_X_MIN_CM + 6.:
            self.decisions.append((self._world(node), a))         # decided while the incoming line was visible
        return a

    # ------------------------------------------------------------------ path
    # Use the last route to avoid re-acquiring nearby tape from a different line.
    def _continuity_gate(self, odo):
        """v12: the robot is ON a line; the next frame's line must start where the last planned route predicted it
        (moved by odometry). Without this, start() took the nearest tape within 15 cm, so a momentary mask loss
        (glare on glossy tiles, a hand's shadow) or a neighbouring line closer to the view's bottom centre made the robot
        jump to tape that is not connected to its own line. -> gate(point robot cm) or None (no recent route)."""
        if not getattr(C, 'LINE_CONTINUITY', False) or self.prior is None or odo - self.prior[1] > C.CONTINUITY_MAX_CM:
            return None
        if abs(self.yaw - self.prior[2]) > C.CONTINUITY_MAX_YAW_DEG:
            return None          # turning: odometry yaw (from wheel commands) is too uncertain to predict the line
        r = self._to_robot(self.prior[0])
        r = r[r[:, 0] > -5.]
        if len(r) < 2:
            return None
        seg_a, seg_b = r[:-1], r[1:]
        v = seg_b - seg_a; vv = np.maximum((v ** 2).sum(1), 1e-9)

        cum = np.r_[0., np.cumsum(np.sqrt(vv))]

        def gate(q):
            t = np.clip(((q - seg_a) * v).sum(1) / vv, 0., 1.)
            d = np.hypot(*(seg_a + t[:, None] * v - q).T)
            i = int(np.argmin(d))
            if cum[i] + t[i] * (cum[i + 1] - cum[i]) >= cum[-1] - 2.:
                return True      # nearest to the END of the predicted line (line end, gap, corner whose exit tape is
                                 # missing): not beside it, so the gap / corner rules decide there, as before
            return float(d[i]) <= C.CONTINUITY_GATE_CM
        return gate

    # Choose an incoming segment or a near junction when the stem has already left the view.
    def start(self, segs, nodes, gate=None):
        """(segment index, entry end) of the robot's segment, or ('node', k) when a junction sits at the bottom
        of the view and its stem is too short to be a segment.
        gate(point) -> bool (v12 line continuity): only entry points on the line the robot was following count."""
        ok = (lambda q: True) if gate is None else gate
        best, bscore = None, 1e9
        for i, s in enumerate(segs):
            for j in (0, 1):
                p = oriented(s, j)
                score = float(np.hypot(p[0, 0] - C.BEV_X_MIN_CM, p[0, 1]))
                if score > 15. or np.hypot(*p[0]) > np.hypot(*p[-1]) or not ok(p[0]):
                    continue
                if score < bscore:
                    best, bscore = (i, j), score
        q0 = np.array([C.BEV_X_MIN_CM, 0.])               # tape nearest the robot inside a segment: arriving at a junction
        near = min(((float(np.min(np.hypot(*(s['pts'] - q0).T))), k) for k, s in enumerate(segs)
                    if ok(s['pts'][int(np.argmin(np.hypot(*(s['pts'] - q0).T)))])), default=None)
        if near is not None and near[0] < 6.:
            k = near[1]; pts = segs[k]['pts']; idx = int(np.argmin(np.hypot(*(pts - q0).T)))
            if min(idx, len(pts) - 1 - idx) * PT_CM >= 3. and (best is None or near[0] < bscore - 2.):
                return ('mid', k, idx)
        if best is None:                                  # long gap: tape straight ahead anywhere in view
            for i, s in enumerate(segs):
                for j in (0, 1):
                    p = oriented(s, j)
                    ang = abs(math.degrees(math.atan2(p[0, 1], p[0, 0])))
                    if ang <= AHEAD_DEG and np.hypot(*p[0]) <= np.hypot(*p[-1]) and length(p) >= GAP_TURN_MIN_LEN_CM \
                            and abs(p[0, 1]) <= CORRIDOR_CM + max(0., p[0, 0] - C.BEV_X_MIN_CM) * CORRIDOR_SLOPE and abs(signed_deg(np.array([1., 0.]), direction_at(p, False))) <= SAME_DIR_DEG \
                            and np.hypot(*p[0]) < bscore and ok(p[0]):
                        best, bscore = (i, j), float(np.hypot(*p[0]))
            if best is not None:
                return best
        for k, n in enumerate(nodes):
            if n[0] < C.BEV_X_MIN_CM + 6. and abs(n[1]) < 8. and ok(n) and (best is None or segs[best[0]]['ends'][best[1]] == k):
                return ('node', k)
        if best is not None and getattr(C, 'START_AT_ENTRY_NODE', False):
            # the nearest segment starts AT a junction: it is a branch beyond that junction, not the robot's line.
            # The robot's stem was too short to survive the node cut (stem < NODE_R + MIN_SEG past the view's
            # bottom), so the robot is arriving at that junction: decide there.
            k = segs[best[0]]['ends'][best[1]]
            far = oriented(segs[best[0]], best[1])[-1]
            if k is not None and ok(nodes[k]) and nodes[k][0] <= C.BEV_X_MIN_CM + 2. * NODE_R_CM + MIN_SEG_CM and abs(nodes[k][1]) < 8. \
                    and np.hypot(*far) > np.hypot(*nodes[k]) + NODE_R_CM:     # leads away beyond the node (not a stem below it)
                return ('node', k)
        return best

    def walk(self, nodes, segs, first, markers):
        """Follow the chosen segments from the robot outward; returns (path cm, decisions made)."""
        i, j = first[:2]
        labels, consumed = [], set()
        path = np.empty((0, 2))
        used = set() if i == 'node' else {i} if i != 'mid' else {j}
        if i == 'mid':
            node = segs[j]['pts'][first[2]]
            vin0 = self.arrival(); path = np.array([node - 6. * vin0])
            pending = ('mid', j, first[2], node, vin0)
        else:
            pending = ('node', j) if i == 'node' else ('seg', i, j, 0)
        for _ in range(12):
            virtual = False
            if pending[0] == 'mid':                          # the drawn exit crossed a segment: junction there
                _, k, idx, node, vin = pending
                p = segs[k]['pts']; n_ = len(p)
                exits = [(k, e, signed_deg(vin, unit(oriented(segs[k], e)[min(n_ - 1, off + N46)] - node)), off)
                         for e, off in ((0, idx), (1, n_ - 1 - idx)) if n_ - off > 5]
            elif pending[0] == 'node':
                k0 = pending[1]; node = nodes[k0]; vin = self.arrival()
                path = np.array([node - 6. * vin])
                exits = self.exits(k0, node, vin, segs, used)
            else:
                _, k, e, off = pending
                p = oriented(segs[k], e)[off:]
                cut = self.square_beside(p, nodes, markers, consumed)
                if cut is not None:                          # a square beside the line: its junction is just past it
                    path = np.vstack((path, p[:cut]))
                    virtual = True
                    node = p[cut]; vin = direction_at(path, True) if len(path) > 1 else direction_at(p, False)
                    exits = [(k, e, 0., off + cut)] if len(p) - cut > 3 else []
                else:
                    b = sharp_bend(p)
                    if b is not None:                        # unmarked corner: straight ahead across a gap wins
                        head = np.vstack((path, p[:b + 1]))
                        g = self.gap_next(head, direction_at(head, True), segs, used, straight_only=True)
                        if g is not None and np.hypot(*(oriented(segs[g[0]], g[1])[0] - head[-1])) <= GAP_CM:
                            # only across a SHORT gap: a zigzag corner with other tape far ahead keeps following the
                            # zigzag (sec2 f400 jumped 24 cm)
                            path = head; used.add(g[0]); pending = ('seg', g[0], g[1], 0); continue
                    path = np.vstack((path, p)); vin = direction_at(path, True)
                    en, inside = segs[k]['ends'][1 - e], segs[k]['inside'][1 - e]
                    if en is None:
                        if not inside:
                            break                            # leaves the view: continues ahead
                        g = self.gap_next(path, vin, segs, used)
                        sq = [mi for mi, m in enumerate(markers) if mi not in consumed and m[0] >= SQUARE_ONLY_MIN_CM
                              and np.hypot(*(m - path[-1])) <= MARKER_CM
                              and not any(np.hypot(*(m - n)) <= MARKER_CM for n in nodes)]
                        if sq:                               # a square beside a gap: the gap is its junction
                            virtual = True
                            m = markers[min(sq, key=lambda mi: np.hypot(*(markers[mi] - path[-1])))]
                            node = path[-1] + vin * (max(0., float(np.dot(m - path[-1], vin))) + 2.)   # just past the square
                            exits = [(g[0], g[1], 0., 0)] if g is not None else []
                        elif g is None:
                            kn = self.corner_node(path, vin, nodes)        # corner: tape continues at a junction beside
                            if kn is None:
                                break
                            node = nodes[kn]; vin = unit(node - path[-1])
                            exits = self.exits(kn, node, vin, segs, used)
                        else:
                            used.add(g[0]); pending = ('seg', g[0], g[1], 0); continue
                    else:
                        node = nodes[en]; exits = self.exits(en, node, vin, segs, used)
            free = [mi for mi in range(len(markers)) if mi not in consumed]      # each square counts at one junction
            action = self.decide(node, vin, [markers[mi] for mi in free], path[-1] if len(path) else node)
            consumed.update(mi for mi in free if np.hypot(*(markers[mi] - node)) <= MARKER_CM and np.dot(markers[mi] - node, vin) < 0)
            if not labels and action in ('LEFT', 'RIGHT'):
                self.first_turn = (np.array(node, float), action)
            if action in ('LEFT', 'RIGHT'):
                self._turn_nodes.append(np.array(node, float))
            labels.append(action)
            path = np.vstack((path, node))
            if action == 'U_TURN':
                self.uturn = node
                break
            if action == 'STRAIGHT':
                exits = [x for x in exits if not is_connector(segs[x[0]], x[1])]   # unmarked: never take a connector;
                # if every exit looks like one (fragmented mask, floor1 2072/2093), take none: the route ends here
                fwd = [x for x in exits if abs(x[2]) <= STRAIGHT_DEG]
                pick = min(fwd, key=lambda x: abs(x[2])) if fwd else None
                if pick is None:                             # straight ahead across a gap beats a side exit
                    g = self.gap_next(np.vstack((path, node)), vin, segs, used | {x[0] for x in exits}, straight_only=True)
                    if g is not None:
                        used.add(g[0]); pending = ('seg', g[0], g[1], 0); continue
                    pick = min(exits, key=lambda x: abs(x[2])) if exits else None   # forced: least-bending exit
            else:
                target = 90. if action == 'LEFT' else -90.
                side = [x for x in exits if abs(x[2]) > STRAIGHT_DEG and (x[2] > 0) == (action == 'LEFT')]
                pick = min(side, key=lambda x: abs(x[2] - target)) if side else None
                if pick is None:                             # exit not visible: draw it, join a segment it runs into
                    a = math.radians(target); c, s_ = math.cos(a), math.sin(a)
                    ex = np.array([c * vin[0] - s_ * vin[1], s_ * vin[0] + c * vin[1]])
                    tail = node + np.outer(np.linspace(1., EXIT_CM, 20), ex)
                    join = self.join(tail, segs, used)
                    if virtual and join is None:              # a square with no junction tape at all: marker past
                        labels[-1] = 'STRAIGHT'
                        if exits:
                            k, e, _, off = exits[0]; used.add(k); pending = ('seg', k, e, off); continue
                        break
                    if join is None:
                        path = np.vstack((path, tail)); break
                    t, k, idx = join
                    path = np.vstack((path, tail[:t])); used.add(k)
                    n_ = len(segs[k]['pts'])
                    if min(idx, n_ - 1 - idx) * PT_CM < ATTACH_CM:      # reached a segment end: follow it
                        pending = ('seg', k, 0 if idx < n_ / 2 else 1, 0)
                    else:
                        pending = ('mid', k, idx, segs[k]['pts'][idx], ex)
                    continue
            if pick is None:
                break
            k, e, _, off = pick
            used.add(k); pending = ('seg', k, e, off)
        return path, labels

    @staticmethod
    def exits(n, node, vin, segs, used):
        """(segment, entry end, angle from arrival deg, offset) of every non-stub segment leaving junction n."""
        out = []
        for k, s in enumerate(segs):
            if k in used:
                continue
            for e in (0, 1):
                if s['ends'][e] == n:
                    if s['ends'][1 - e] == n:
                        continue                              # both ends on this junction: skeleton loop artifact (lap1 15324)
                    p = oriented(s, e)
                    if s['inside'][1 - e] and s['ends'][1 - e] is None and length(p) < STUB_CM:
                        continue                              # dead-end stub: never a path
                    out.append((k, e, signed_deg(vin, unit(p[min(len(p) - 1, N46)] - node)), 0))
        return out

    @staticmethod
    def gap_next(path, vin, segs, used, straight_only=False):
        """Next tape piece across a gap, in order of preference:
        1. within GAP_CM and GAP_DEG of the path direction;
        2. straight ahead (GAP_FAR_DEG) up to GAP_FAR_CM (a long gap, run 110632);
        3. a corner whose tape the model missed (run 105257): within GAP_TURN_CM, up to GAP_TURN_DEG,
           and at least GAP_TURN_MIN_LEN_CM long (floor-seam specks are excluded)."""
        # (a third tier, "any long piece within 12 cm up to 100 deg", was removed: it jumped onto connectors to the
        #  other square, push f019960. Corners with missed tape are bridged only to a junction: corner_node.)
        tiers = ((GAP_CM, GAP_DEG, 0.), (GAP_FAR_CM, GAP_FAR_DEG, 0.))
        if straight_only:
            tiers = tiers[:2]
        best = [None] * len(tiers)
        for k, s in enumerate(segs):
            if k in used:
                continue
            for e in (0, 1):
                p = oriented(s, e)
                d = float(np.hypot(*(p[0] - path[-1])))
                ang = abs(signed_deg(vin, unit(p[min(len(p) - 1, N15)] - path[-1])))
                rel = p[0] - path[-1]
                ahead = max(0., float(np.dot(rel, vin)))
                in_line = abs(vin[0] * rel[1] - vin[1] * rel[0]) <= CORRIDOR_CM + ahead * CORRIDOR_SLOPE and \
                    abs(signed_deg(vin, direction_at(p, False))) <= SAME_DIR_DEG       # continues the same line
                same_dir = abs(signed_deg(vin, direction_at(p, False))) <= SAME_DIR_DEG
                for t, (dmax, amax, lmin) in enumerate(tiers):
                    if t == 0 and not same_dir:              # short gap: must continue the SAME line (push f019960)
                        continue
                    if t == 1 and not in_line:
                        continue
                    if 1. < d < dmax and ang <= amax and length(p) >= lmin and (best[t] is None or d < best[t][1]):
                        best[t] = ((k, e), d)
        for b in best:
            if b is not None:
                return b[0]
        return None

    @staticmethod
    def corner_node(path, vin, nodes):
        """Junction within GAP_TURN_CM of the line end, up to GAP_TURN_DEG off its direction (a corner whose tape
        near the turn the model missed, run 105257) -> node index, or None."""
        best, bd = None, GAP_TURN_CM
        for k, n in enumerate(nodes):
            d = float(np.hypot(*(n - path[-1])))
            if 1. < d < bd and abs(signed_deg(vin, unit(n - path[-1]))) <= GAP_TURN_DEG:
                best, bd = k, d
        return best

    @staticmethod
    def join(tail, segs, used):
        """First segment the drawn exit passes within 3 cm of -> (tail index, segment, point index on it)."""
        best = None
        start = int(np.ceil(NODE_R_CM / max(1e-6, float(np.hypot(*(tail[1] - tail[0]))))))   # outside the junction itself
        for k, s in enumerate(segs):
            if k in used or (s['ends'][0] is not None and s['ends'][0] == s['ends'][1]):
                continue                                     # skeleton loop on one junction (lap1 15324)
            p = s['pts']
            d = np.hypot(tail[start:, None, 0] - p[None, :, 0], tail[start:, None, 1] - p[None, :, 1])
            if not d.size:
                continue
            t, i = np.unravel_index(int(np.argmin(d)), d.shape)
            if d[t, i] < 3.:
                t = int(np.flatnonzero(d.min(axis=1) < 3.)[0])
                i = int(np.argmin(d[t]))
                if best is None or t + start < best[0]:
                    best = (t + start, k, i)
        return best

    @staticmethod
    def square_beside(p, nodes, markers, consumed):
        """Index on p of the junction marked by a square beside the line where no junction was detected."""
        best = None
        for mi, m in enumerate(markers):
            if mi in consumed or m[0] < SQUARE_ONLY_MIN_CM or any(np.hypot(*(m - n)) <= MARKER_CM for n in nodes):
                continue
            d = np.hypot(*(p - m).T); i = int(np.argmin(d))
            if d[i] <= 5. and 0 < i < len(p) - 1:
                cut = min(len(p) - 1, i + int(2. / PT_CM))
                if best is None or cut < best[0]:
                    best = (cut, mi)
        if best is None:
            return None
        return best[0]                                       # squares are marked used after the decision, not here

    # Optional route holding uses world coordinates and releases stale plans by distance.
    def _path_hold(self, path, odo):
        """PATH_HOLD: a route with a LEFT/RIGHT whose first turn junction is still >= HOLD_GOOD_CM ahead is stored in
        floor coordinates; frames without such a route follow the stored one (moved by odometry) until the robot is
        HOLD_RELEASE_PAST_CM past its last turn junction or HOLD_MAX_TRAVEL_CM after storing. (Section tests
        2026-12-07: the full connector plan is only visible 15-40 cm ahead; closer, the blind zone breaks it.)"""
        # A held route is a blind-zone aid, not a second planner.  If the live
        # frame explicitly reached an impossible/no-forward junction, discard
        # the old route instead of driving through a different physical junction.
        if getattr(self, 'no_rule', False):
            self.held = None
            return path
        tn = self._turn_nodes
        if len(path) > 1 and tn and tn[0][0] >= C.HOLD_GOOD_CM:
            self.held = dict(w=self._to_world(path), turns=self._to_world(np.array(tn)), odo=odo)
            return path
        # A live route is more trustworthy than an old route.  FastFollower has
        # its own odometry-backed corner memory for the short camera blind zone;
        # using the old multi-junction route here was what caused the four-box
        # sequence to be skipped after NO_RULE/STRAIGHT changes.
        if len(path) > 1:
            return path
        H = self.held
        if H is None:
            return path
        last = self._to_robot(H['turns'][-1:])[0]
        if odo - H['odo'] > C.HOLD_MAX_TRAVEL_CM or last[0] < -C.HOLD_RELEASE_PAST_CM:
            self.held = None
            return path
        r = self._to_robot(H['w'])
        k = int(np.argmin(np.hypot(r[:, 0], r[:, 1])))
        if len(r) - k < 2:
            return path
        self.label = (self.label + ' ' if self.label else '') + '(held)'
        return r[k:]

    def step(self, mask, ipm, markers, junctions_cm, yaw=0., odo=0.):
        """-> route (cm, robot frame) or empty. Memory only per C.ARRIVAL_MODE (robot = none)."""
        self.uturn = None
        self.first_turn = None
        self._turn_nodes = []
        self.no_rule = False
        markers = cluster(list(markers), r=3.)                # one square seen twice (model + colour) is one square
        py = getattr(self, '_prev_yaw', None)
        self.rotating = py is not None and abs((yaw - py + 180.) % 360. - 180.) > getattr(C, 'ROTATING_DEG', 1e9)
        self._prev_yaw = yaw
        self._pose(yaw, odo)
        self.decisions = [(p, a) for p, a in self.decisions if np.hypot(p[0] - self.x, p[1] - self.y) < 40.]
        self.turns = [t for t in self.turns if np.hypot(t[0][0] - self.x, t[0][1] - self.y) < 40.]
        self.votes = [v for v in getattr(self, 'votes', []) if np.hypot(v['w'][0] - self.x, v['w'][1] - self.y) < 40.]
        nodes, segs = build_graph(mask, ipm, junctions_cm)
        self.nodes = nodes
        self.diag = []                                        # v21 diagnosis only (CSV 'why'), never read for driving
        gate = self._continuity_gate(odo) if segs else None
        first = self.start(segs, nodes, gate) if segs else None
        if not segs:
            self.diag.append('no-graph')                      # the mask gave no usable line piece
        elif gate is not None:
            free = self.start(segs, nodes, None)              # what the start would be WITHOUT the continuity gate
            if first is None and free is not None:
                self.diag.append('gate-reject')               # the line in view was rejected: not on the previous route
            elif first != free:
                self.diag.append('gate-changed')              # the gate picked another piece than the nearest one
        if first is None and segs and 'gate-reject' not in self.diag:
            self.diag.append('no-start')                      # line pieces in view, none where the robot is
        if first is None:
            self.label = ''
            if C.PATH_HOLD:
                return self._path_hold(np.empty((0, 2)), odo)
            return np.empty((0, 2))
        self._blind_start = first[0] in ('node', 'mid')
        path, labels = self.walk(nodes, segs, first, markers)
        self.label = ' > '.join(labels)
        if len(path) < 2:
            self.diag.append('walk-empty')
        if C.PATH_HOLD:
            path = self._path_hold(path, odo)
        if len(path) > 1 and getattr(C, 'LINE_CONTINUITY', False):
            self.prior = (self._to_world(path), odo, self.yaw)
        if not self._blind_start and len(path) > 1:          # line direction where the robot is (heading mode)
            d = direction_at(path, False)
            self.line_w = self.yaw + math.degrees(math.atan2(d[1], d[0]))
        return path
