# -------------------------------------------------------------------------
# What this file does:
# Replays local camera frames, masks, and detections and checks the
# planned routes against operator-labelled failure cases.
# -------------------------------------------------------------------------
"""Regression on raw recorded frames (exact camera frame + model mask + detections), with operator ground truth.

Recording: robot_logs/rec_push1 (hand-push, motors disarmed, 2026-12-06). Verdicts from the operator.
    python3 regress_push.py      -> per-case OK/FAIL; images in reports/regress_push/
"""
import json
import os
import sys

import cv2
import numpy as np

from ipm import IPM
from rt_ipm import RTPipeline

HERE = os.path.dirname(os.path.abspath(__file__))
REC = os.path.join(HERE, 'robot_logs', 'rec_push1')
FLOOR1 = os.path.join(HERE, 'robot_logs', 'rec_floor1')
LAP1 = os.path.join(HERE, 'robot_logs', 'rec_lap1')
SEC2 = os.path.join(HERE, 'robot_logs', 'rec_sec2')        # section test 2 (2026-12-07): route left the zigzag at 400        # full lap 1, failed around 15324-15367 (operator)    # floor attempt 1 (Fix A+C), operator: stayed on square

# (frame, check, operator verdict)
CASES = [
    ('019104', 'ahead', 'gap: cross it (aim at the tape beyond)'),
    ('019214', 'ahead', 'gap: cross it'),
    ('019318', 'ahead', 'gap: cross it'),
    ('019423', 'first:RIGHT', 'right turn was correct'),
    ('020598', 'first:LEFT', 'first left correct (full plan LEFT > LEFT > RIGHT)'),
    # connector regions marked by the operator (image px, x0 y0 x1 y1): the route must never enter them
    ('019960', 'avoid:470,100,540,240', 'stay on the square; never take the strip to the other square'),
    ('020084', 'avoid:240,240,400,400', 'stay on the square; never take the strip to the other square'),
    # floor attempt 1: robot stayed on the square, but these frames PLANNED across the strip (operator-noted);
    # strip boxes marked by Claude from the grid views, pending operator confirmation
    ('floor1/002072', 'avoid:500,170,570,255', 'planned across the strip: must stay on the square'),
    ('floor1/002093', 'avoid:470,220,560,330', 'planned across the strip: must stay on the square'),
    # lap 1: marked LEFT at the square's bottom edge (operator photo: route LEFT > LEFT > RIGHT)
    ('lap1/015324', 'left_at_first', 'LEFT at the bottom edge junction, route must go left'),
    ('sec2/000400', 'on_tape', 'stay on the zigzag (no jump off the tape)'),
]


def run(n, ipm):
    rec = REC
    if n.startswith('floor1/'):
        rec, n = FLOOR1, n.split('/')[1]
    if n.startswith('lap1/'):
        rec, n = LAP1, n.split('/')[1]
    if n.startswith('sec2/'):
        rec, n = SEC2, n.split('/')[1]
    raw = cv2.imread(os.path.join(rec, 'raw%s.jpg' % n))
    mask = cv2.imread(os.path.join(rec, 'mask%s.png' % n), 0) > 127
    det = json.load(open(os.path.join(rec, 'det%s.json' % n)))
    pipe = RTPipeline(ipm); pipe._cam_mask = mask
    cmd, route, aim, bev, rpx = pipe.step(raw, mask, [tuple(b) for b in det['green']],
                                          [tuple(b) for b in det['junction']], (1., 0., 0., 0., 0.), 0.)
    return raw, route, pipe


def densify(route, step=.5):
    out = [route[0]]
    for a, b in zip(route[:-1], route[1:]):
        k = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
        out.extend(a + (b - a) * t for t in np.linspace(1. / k, 1., k))
    return np.array(out)


def angle_at(route, d):
    r = np.hypot(route[:, 0], route[:, 1]); k = np.flatnonzero(r >= d)
    p = route[k[0]] if len(k) else route[-1]
    return float(np.degrees(np.arctan2(p[1], p[0])))


def check(kind, route, pipe):
    lab = [a for a in pipe.label.split(' > ') if a]
    if kind == 'ahead':
        if len(route) < 2:
            return False, 'no route'
        far = float(np.max(route[:, 0]))
        return abs(angle_at(route, 20.)) <= 15. and far >= 25., 'angle@20 %+.0f, reaches %.0f cm' % (angle_at(route, 20.), far)
    if kind.startswith('first:'):
        return bool(lab) and lab[0] == kind.split(':')[1], 'first decision %s' % (lab[0] if lab else '-')
    if kind == 'on_tape':
        if len(route) < 2:
            return False, 'no route'
        p = np.rint(IPM_.ground_to_image(densify(route))).astype(int)
        mask = pipe._cam_mask
        near = cv2.dilate(mask.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
        ok = (p[:, 0] >= 0) & (p[:, 0] < mask.shape[1]) & (p[:, 1] >= 0) & (p[:, 1] < mask.shape[0])
        frac = float(np.mean(near[p[ok, 1], p[ok, 0]])) if ok.any() else 0.
        return frac >= .9, 'route on/near tape: %.0f%%' % (100 * frac)
    if kind == 'left_at_first':
        if not lab or lab[0] != 'LEFT' or len(route) < 2:
            return False, 'first decision %s' % (lab[0] if lab else '-')
        nodes = pipe.planner.nodes
        d = [np.min(np.hypot(*(route - nd).T)) for nd in nodes] if nodes else []
        j = nodes[int(np.argmin(d))] if d else route[len(route) // 2]
        k = int(np.argmin(np.hypot(*(route - j).T)))
        dy = route[k:, 1] - j[1]
        return dy.max() >= 5. and dy.min() > -5., 'after junction: left %+.1f cm, right %+.1f cm' % (dy.max(), dy.min())
    if kind.startswith('avoid:'):
        x0, y0, x1, y1 = (float(v) for v in kind.split(':')[1].split(','))
        if len(route) < 2:
            return True, 'no route (does not enter)'
        p = IPM_.ground_to_image(densify(route))          # every 0.5 cm: straight jumps store only their two ends
        inside = (p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1)
        return not inside.any(), 'route points inside connector box: %d' % int(inside.sum())
    return True, ''


IPM_ = IPM()


def main():
    ipm = IPM_; out = os.path.join(HERE, 'reports', 'regress_push'); os.makedirs(out, exist_ok=True)
    ok = 0
    for n, kind, want in CASES:
        raw, route, pipe = run(n, ipm)
        good, info = check(kind, route, pipe)
        ok += good
        print('%s %-4s %-60s | %s | %r' % (n, 'OK' if good else 'FAIL', want, info, pipe.label))
        im = raw.copy()
        if len(route) > 1:
            p = np.rint(ipm.ground_to_image(route)).astype(np.int32)
            cv2.polylines(im, [p], False, (0, 0, 0), 7); cv2.polylines(im, [p], False, (0, 255, 255), 4)
        if kind.startswith('avoid:'):
            x0, y0, x1, y1 = (int(v) for v in kind.split(':')[1].split(','))
            cv2.rectangle(im, (x0, y0), (x1, y1), (0, 0, 255), 2)
        cv2.rectangle(im, (0, 0), (640, 34), (0, 0, 0), -1)
        cv2.putText(im, '%s %s | %s' % (n, 'OK' if good else 'FAIL', pipe.label or '-'), (6, 25), 0, .7,
                    (0, 255, 0) if good else (0, 0, 255), 2)
        cv2.imwrite(os.path.join(out, n.replace('/', '_') + '.jpg'), im)
    print('%d/%d' % (ok, len(CASES)))
    return 0 if ok == len(CASES) else 1


if __name__ == '__main__':
    sys.exit(main())
