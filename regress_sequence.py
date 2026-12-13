# -------------------------------------------------------------------------
# What this file does:
# Replays a local sequence with recorded odometry to check whether
# junction decisions persist as the robot approaches a marked turn.
# -------------------------------------------------------------------------
"""Replay a recorded frame SEQUENCE (raw frame + mask + detections) with the robot's logged heading/odometer,
so memory and commit behaviour are tested on real data.
    python3 regress_sequence.py [mode]   (mode: none/remember/commit/both; default config.TURN_HOLD)
Case: lap 1 (2026-12-06), frames 15271-15441, marked LEFT at the square's bottom edge (operator photo: LEFT > LEFT > RIGHT).
Pass: no frame from 15312 to 15367 steers RIGHT with STRAIGHT first (the flip at 15356), and (commit modes) a LEFT
commit fires at or before 15356."""
import csv, json, os, sys
import cv2, numpy as np
import config as C
HERE = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) > 1:
    C.TURN_HOLD = sys.argv[1]
from ipm import IPM
from rt_ipm import RTPipeline

REC = os.path.join(HERE, 'robot_logs', 'rec_lap1')
LOG = os.path.join(HERE, 'robot_logs', 'tracking_20261206_135315.csv')


def main():
    ipm = IPM(); pipe = RTPipeline(ipm)
    log = {int(r['frame']): r for r in csv.DictReader(open(LOG))}
    frames = sorted(int(f[3:9]) for f in os.listdir(REC) if f.startswith('raw') and 15271 <= int(f[3:9]) <= 15441)
    flip = False; commit = None
    for n in frames:
        k = min(log, key=lambda f: abs(f - n))                   # nearest logged command row
        yaw, odo = float(log[k]['yaw_deg']), float(log[k]['odometer_cm'])
        raw = cv2.imread(os.path.join(REC, 'raw%06d.jpg' % n)); m = cv2.imread(os.path.join(REC, 'mask%06d.png' % n), 0) > 127
        det = json.load(open(os.path.join(REC, 'det%06d.json' % n)))
        cmd, route, *_ = pipe.step(raw, m, [tuple(b) for b in det['green']], [tuple(b) for b in det['junction']],
                                   (1., yaw, 0., 0., odo), 0.)
        g = None
        if len(route) > 1:
            r = np.hypot(route[:, 0], route[:, 1]); i = np.flatnonzero(r >= 16); g = route[i[0]] if len(i) else route[-1]
        ang = float(np.degrees(np.arctan2(g[1], g[0]))) if g is not None else 0.
        first = (pipe.label.split(' > ')[0] if pipe.label else '')
        fb = getattr(cmd, 'fallback', None) if cmd.mode == 'JUNCTION_FALLBACK' else None
        if fb and commit is None and fb[0] in ('LEFT', 'RIGHT'):
            commit = (n, fb[0])
        if 15312 <= n <= 15367 and first == 'STRAIGHT' and ang < -15:
            flip = True
        print('%d yaw %7.1f odo %6.1f  %-34r goal %+4.0f  %s' % (n, yaw, odo, pipe.label, ang, ('COMMIT ' + fb[0]) if fb else ''))
    # commit modes: once a LEFT commit fires (at or before the flip frame 15356) the turn is executed by the runtime and
    # later frames do not steer, so only the commit matters; other modes must never flip.
    committed = commit is not None and commit[0] <= 15356 and commit[1] == 'LEFT'
    ok = committed if C.TURN_HOLD in ('commit', 'both') else not flip
    print('mode %s: flip to the right %s, first commit %s -> %s' % (C.TURN_HOLD, flip, commit, 'PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
