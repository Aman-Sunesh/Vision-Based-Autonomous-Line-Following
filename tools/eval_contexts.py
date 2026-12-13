# -------------------------------------------------------------------------
# What this file does:
# Replays a labelled recording one frame at a time, with a fresh planner
# per frame, and reports how often its first decision matches the label.
# -------------------------------------------------------------------------
"""Junction-context test on a hand-push recording: every frame is planned on its own (no memory), and the FIRST
decision is checked against the rule for what the camera sees (labels: <rec>/junction_contexts.json).
Counts and order of junctions are never tested; each context is judged by itself.
    python3 eval_contexts.py [rec_dir] [--planner v1|v2] [--save]
"""
import argparse, glob, json, os, sys
import cv2, numpy as np
import config as C

ap = argparse.ArgumentParser()
ap.add_argument('rec', nargs='?', default='robot_logs/rec_l2push')
ap.add_argument('--planner', default=None)
ap.add_argument('--save', action='store_true')
a = ap.parse_args()
if a.planner:
    C.PLANNER = a.planner
from ipm import IPM
from rt_ipm import RTPipeline

ipm = IPM()
lab = json.load(open(os.path.join(a.rec, 'junction_contexts.json')))
TURNS = ('LEFT', 'RIGHT', 'U_TURN')


def run(n):
    raw = cv2.imread(os.path.join(a.rec, 'raw%06d.jpg' % n))
    mask = cv2.imread(os.path.join(a.rec, 'mask%06d.png' % n), 0) > 127
    det = json.load(open(os.path.join(a.rec, 'det%06d.json' % n)))
    pipe = RTPipeline(ipm)
    cmd, route, aim, bev, _ = pipe.step(raw, mask, [tuple(b) for b in det['green']], [tuple(b) for b in det['junction']],
                                        (0., 0., 0., 0., 0.), 0.)
    labels = [x for x in pipe.label.split(' > ') if x and x != '(held)']
    return labels, route, raw, pipe


frames = sorted(int(os.path.basename(f)[3:9]) for f in glob.glob(os.path.join(a.rec, 'raw*.jpg'))
                if os.path.isfile(f.replace('raw', 'det').replace('.jpg', '.json')))
lo, hi = lab['on_track']; frames = [n for n in frames if lo <= n <= hi]
ev_of = {}
for i, e in enumerate(lab['events']):
    for n in frames:
        if e['frames'][0] <= n <= e['frames'][1]:
            ev_of[n] = i
res = {}
for n in frames:
    res[n] = run(n)[0]
print('planner', C.PLANNER, '| frames on track', len(frames))
tot_ok = tot_wrong = 0
for i, e in enumerate(lab['events']):
    if e.get('observable', True) is False:
        print('SKIP %-8s %5d-%5d  (%s)' % (e['action'], e['frames'][0], e['frames'][1], e.get('note', '')))
        continue
    want = e['action'].split(' ')[0]
    tf = e.get('turn_from', 10 ** 9)                 # frames from here on: the turn is being executed (held), not scored
    got = [res[n][0] if res[n] else '-' for n in frames if ev_of.get(n) == i and n < tf]
    mid = [res[n][0] if res[n] else '-' for n in frames if ev_of.get(n) == i and n >= tf]
    if want == 'STRAIGHT':
        ok = sum(g in ('STRAIGHT', '-') for g in got); wrong = sum(g in TURNS for g in got)
    else:
        ok = sum(g == want for g in got); wrong = sum(g in TURNS and g != want for g in got)
    tot_ok += ok; tot_wrong += wrong
    verdict = 'PASS' if ok > wrong and ok >= len(got) / 3. else 'FAIL'
    print('%-4s %-8s %5d-%5d  ok %2d  wrong %2d  of %2d  | %s' % (verdict, want, e['frames'][0], e['frames'][1], ok, wrong, len(got),
                                                                 ' '.join(g[:2] for g in got))
          + ('   || mid-turn (held, not scored): ' + ' '.join(g[:2] for g in mid) if mid else ''))
# frames outside the labelled events: any turn there is either the next junction coming into view or a wrong turn
outside = [(n, res[n][0]) for n in frames if n not in ev_of and res[n] and res[n][0] in TURNS]
print('turn decisions outside labelled events: %d of %d frames' % (len(outside), sum(1 for n in frames if n not in ev_of)))
print(' '.join('%d:%s' % (n, g[:2]) for n, g in outside))
print('TOTAL event frames ok %d, wrong-turn %d' % (tot_ok, tot_wrong))
