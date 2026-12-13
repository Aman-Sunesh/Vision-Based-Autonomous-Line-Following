# -------------------------------------------------------------------------
# What this file does:
# Loads saved case inputs and runs one planner step per case. Reports
# the junction decision and writes an annotated preview locally.
# -------------------------------------------------------------------------
"""Replay the captured single frames through the planner.  python3 replay_rt.py  -> writes cases/<name>/plan_rt.jpg"""
import os
import sys

import cv2
import numpy as np

import config as C
from ipm import IPM
from rt_ipm import RTPipeline

EXPECTED = {'right_turn': 'RIGHT', 'left_turn': 'LEFT', 'u_turn': 'U_TURN', 'straight_1': 'STRAIGHT',
            'straight_2': 'STRAIGHT', 'straight_3': 'STRAIGHT', 'straight_4': 'STRAIGHT',
            'multi_left_left_right': 'LEFT > LEFT > RIGHT'}


def load(name):
    import json
    # Each replay needs the original camera frame and its matching mask and detection JSON.
    d = os.path.join(C.HERE, 'cases', name)
    frame = cv2.imread(os.path.join(d, 'frame.jpg'))
    mask = cv2.imread(os.path.join(d, 'mask.png'), 0) > 0
    det = json.load(open(os.path.join(d, 'detections.json')))
    return (frame, mask, [tuple(x['box']) + (x['score'],) for x in det['green']],
            [tuple(x['box']) + (x['score'],) for x in det['junction']])


def run(name, ipm):
    frame, mask, g, j = load(name)
    P = RTPipeline(ipm)
    cmd, route, aim, bev, rpx = P.step(frame, mask, g, j, (1., 0., 0., 0., 0.), 0.)
    z = 2
    img = cv2.resize(np.dstack([bev * 120] * 3).astype(np.uint8), None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
    if len(rpx) > 1:
        cv2.polylines(img, [np.rint(rpx * z).astype(np.int32)], False, (0, 255, 255), 2)
    for m in P.markers:
        c = ipm.ground_to_bev([m])[0] * z; cv2.circle(img, (int(c[0]), int(c[1])), 6, (0, 220, 0), 2)
    for n in P.planner.nodes:
        c = ipm.ground_to_bev([n])[0] * z; cv2.drawMarker(img, (int(c[0]), int(c[1])), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
    cv2.putText(img, '%s | %s' % (P.label, cmd.mode), (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
    cam = cv2.resize(frame, (int(frame.shape[1] * img.shape[0] / frame.shape[0]), img.shape[0]))
    cv2.imwrite(os.path.join(C.HERE, 'cases', name, 'plan_rt.jpg'), np.hstack((cam, img)))
    return P.label, cmd


def main():
    ipm = IPM(); ok = 0
    names = sys.argv[1:] or sorted(EXPECTED)
    for n in names:
        label, cmd = run(n, ipm)
        good = label.startswith(EXPECTED[n]) or (EXPECTED[n] == 'STRAIGHT' and set(label.split(' > ')) <= {'STRAIGHT', ''})
        ok += good
        print('%-24s %-4s expected %-20s got %-30r %s' % (n, 'OK' if good else 'FAIL', EXPECTED[n], label, cmd.mode))
    print('%d/%d' % (ok, len(names)))


if __name__ == '__main__':
    main()
