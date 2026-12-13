# -------------------------------------------------------------------------
# What this file does:
# Recovers tape and markers from local preview insets. The original
# planner then scores the reconstructed routes against known failures.
# -------------------------------------------------------------------------
"""Regression on REAL track failures, from recorded preview frames (runtime 'remote/record').

Each preview frame carries the bird's-eye inset (top-right, 3/4 size): tape mask in blue, detected squares as
green circles. This script recovers the mask and squares from the inset, runs planner.py on them, and checks the
planned route against what the robot should have done in that frame.
    python3 regress_real.py            -> per-case OK/FAIL, writes reports/regress_real/<case>.jpg
"""
import os
import sys

import cv2
import numpy as np

import config as C
from ipm import IPM
from planner import Planner

HERE = os.path.dirname(os.path.abspath(__file__))
INSET = (0, 180, 400, 640)        # rows, cols of the inset in a 640x480 preview


def extract(path, ipm):
    """-> (bev mask 320x240 bool, squares in floor cm) recovered from a preview frame's inset."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    ins = img[INSET[0]:INSET[1], INSET[2]:INSET[3]].astype(int)
    ins[0, :] = ins[-1, :] = 0; ins[:, 0] = ins[:, -1] = 0                          # white border
    b, g, r = ins[..., 0], ins[..., 1], ins[..., 2]
    tape = (b > 170) & (g > 100) & (g < 215) & (r < 110)                             # (255,160,0) tape
    tape = cv2.morphologyEx(tape.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))   # under drawn path
    bev = cv2.resize(tape * 255, (C.LF_PROC_W, C.LF_PROC_H), interpolation=cv2.INTER_LINEAR) >= 128
    green = ((g > 200) & (b < 90) & (r < 90)).astype(np.uint8)                       # (0,255,0) square circles
    n, lab, st, cen = cv2.connectedComponentsWithStats(green, connectivity=8)
    squares = [ipm.bev_to_ground([cen[i] * (C.LF_PROC_W / 240.)])[0] for i in range(1, n) if st[i, 4] >= 6]
    return bev, squares


def angle_at(route, d):
    """Direction (deg, + = left) from the axle to the route point d cm away (or its end)."""
    r = np.hypot(route[:, 0], route[:, 1])
    k = np.flatnonzero(r >= d)
    p = route[k[0]] if len(k) else route[-1]
    return float(np.degrees(np.arctan2(p[1], p[0])))


def on_tape(route, bev, ipm, tol_px=6):
    """Fraction of route points (beyond the near view edge) lying on/near the tape mask."""
    near = cv2.dilate(bev.astype(np.uint8), np.ones((2 * tol_px + 1,) * 2, np.uint8)) > 0
    px = np.rint(ipm.ground_to_bev(route)).astype(int)
    ok = (px[:, 0] >= 0) & (px[:, 0] < bev.shape[1]) & (px[:, 1] >= 0) & (px[:, 1] < bev.shape[0])
    if not ok.any():
        return 0.
    return float(np.mean(near[px[ok, 1], px[ok, 0]]))


# (case, preview frame, check, what the robot should do). Checks look at the planned route only.
L = 'robot_logs'
CASES = [
    # run 110632: tape ends at a gap; seam specks to the left. Must NOT turn toward the seam.
    ('seam_gap_1039', L + '/rec_110632/f001039.jpg', ('not_left', 25.), 'no hard left turn onto floor seam'),
    ('seam_gap_1046', L + '/rec_110632/f001046.jpg', ('not_left', 25.), 'no hard left turn onto floor seam'),
    # run 112053: long gap, next tape far ahead. Must keep a route heading straight on.
    ('long_gap_1091', L + '/rec_112053/f001091.jpg', ('ahead', 15.), 'aim straight at the tape beyond the gap'),
    # run 113145: long gap entered ~6 deg off; next tape ahead-right. Must keep a route toward it.
    ('long_gap_angled_1463', L + '/rec_113145/f001463.jpg', ('route', None), 'aim at the tape beyond the gap'),
    # run 105257: corner whose tape after the turn is partly missing; must turn right with the square.
    # criterion corrected: the corner is ~22 cm ahead, so the angle at 20 cm could never see the turn.
    ('corner_before_connector', 'cases/fail_connector/preview_before.jpg', ('corner_right', None),
     'turn right at the corner, never toward the other square'),
    # run 112552: square-interior jumps; the route must stay on tape.
    ('square_interior_1299', L + '/rec_112552/f001299.jpg', ('on_tape', .85), 'route stays on tape (no jump across a square)'),
    ('square_interior_1310', L + '/rec_112552/f001310.jpg', ('on_tape', .85), 'route stays on tape (no jump across a square)'),
    ('no_false_uturn_1299', L + '/rec_112552/f001299.jpg', ('no_uturn', None), 'one square near the line is not a U-turn'),
    ('square_interior_1409', L + '/rec_112552/f001409.jpg', ('on_tape', .85), 'route stays on tape (no jump across a square)'),
]


def check(kind, arg, route, bev, ipm):
    if len(route) < 2:
        return kind == 'not_left', 'no route (stops)'
    a = angle_at(route, 20.)
    t = on_tape(route, bev, ipm)
    info = 'angle@20cm %+.0f deg, on-tape %.0f%%' % (a, 100 * t)
    if kind == 'not_left':
        return a < arg, info
    if kind == 'ahead':
        return abs(a) <= arg, info
    if kind == 'right':
        return a <= -arg, info
    if kind == 'left':
        return a >= arg, info
    if kind == 'corner_right':
        k = np.flatnonzero(route[:, 1] <= -10.)
        turned = len(k) and route[k[0], 0] <= 30.
        strayed = np.any((route[:, 0] > 35.) & (route[:, 1] > -5.))
        return bool(turned and not strayed), info + ', turns right at x=%s, strays %s' % (
            '%.0f' % route[k[0], 0] if len(k) else '-', bool(strayed))
    if kind == 'corner_right':
        k = np.flatnonzero(route[:, 1] <= -10.)
        turned = bool(len(k)) and route[k[0], 0] <= 30.
        strayed = bool(np.any((route[:, 0] > 35.) & (route[:, 1] > -5.)))
        return turned and not strayed, info + ', turns right at x=%s, strays %s' % (
            '%.0f' % route[k[0], 0] if len(k) else '-', strayed)
    if kind == 'no_uturn':
        return True, info                                   # decided in main() from the label
    if kind == 'on_tape':
        return t >= arg, info
    return True, info                                   # 'route': any route at all


def main():
    ipm = IPM()
    out = os.path.join(HERE, 'reports', 'regress_real'); os.makedirs(out, exist_ok=True)
    names = sys.argv[1:]
    ok = 0; n = 0
    for name, path, (kind, arg), want in CASES:
        if names and name not in names:
            continue
        n += 1
        bev, squares = extract(os.path.join(HERE, path), ipm)
        P = Planner()
        route = P.step(bev, ipm, squares, [])
        good, info = check(kind, arg, route, bev, ipm)
        if kind == 'no_uturn':
            good = 'U_TURN' not in P.label
        ok += good
        print('%-26s %-4s %-46s | %s | %r' % (name, 'OK' if good else 'FAIL', want, info, P.label))
        z = 2
        img = cv2.resize(np.dstack([bev * 120] * 3).astype(np.uint8), None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
        if len(route) > 1:
            cv2.polylines(img, [np.rint(ipm.ground_to_bev(route) * z).astype(np.int32)], False, (0, 255, 255), 2)
        for m in squares:
            c = ipm.ground_to_bev([m])[0] * z; cv2.circle(img, (int(c[0]), int(c[1])), 6, (0, 220, 0), 2)
        cv2.putText(img, '%s %s | %s' % (name, 'OK' if good else 'FAIL', P.label), (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .5,
                    (0, 255, 0) if good else (0, 0, 255), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(out, name + '.jpg'), img)
    print('%d/%d' % (ok, n))
    return 0 if ok == n else 1


if __name__ == '__main__':
    sys.exit(main())
