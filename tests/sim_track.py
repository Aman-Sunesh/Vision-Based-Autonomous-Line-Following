# -------------------------------------------------------------------------
# What this file does:
# Uses a local overhead photo and track geometry to simulate a run with
# the planner and controller. Scores checkpoints and draws the trajectory.
# -------------------------------------------------------------------------
"""Digital twin of YOUR field: the real track photo, straightened to a top-down map, driven by the real code.

    python3 sim_track.py                          # box section (starts on the top dashed line), realistic robot
    python3 sim_track.py --start full             # from the pink start mark
    python3 sim_track.py --plant ideal|real|stall --seed 2 --T 200
    python3 sim_track.py --matrix                 # box + full start x 3 robots x 2 seeds: the tuning score
Output: score (checkpoints along the drawn path reached in order, red tile = finished) and a top-down picture
`track/run_<start>_<plant>_<seed>.png` with the driven path, the junction decisions and the checkpoints.

How the twin is built (track/track.json):
  * track/field.jpg is the overhead photo; its 4 field corners give a homography -> 180 x 180 cm map, 4 px/cm;
  * tape  = locally dark (black-hat, 6 cm) and not coloured; board seams removed by a 1.25 cm opening;
  * green = saturated green blobs (their centres also feed the simulated YOLO green boxes); red = end zone;
  * the robot's camera image is rendered from the PHOTO colours (glare, seams and all), the line mask from the tape map.
To change the course: replace field.jpg, click the 4 corners into corners_px, and edit start / checkpoints (cm,
u = right in the photo, v = up in the photo).
"""
import argparse
import json
import math
import os
import random
import sys

import cv2
import numpy as np

import config as C
import sim_ipm
from ipm import IPM
from hardware import Motors, command_to_speed
from messages import Command
from rt_ipm import RTPipeline
from runtime import bridge_gap
from legacy_turn import LegacyTurn
from controller_ipm import FastFollower
import sim_rt

HERE = os.path.dirname(os.path.abspath(__file__))
S = 4                                     # map px per cm (= 1 / sim_ipm.RES)
VISION_S, LATENCY_S = .165, .177          # measured on the robot: frame period, frame arrival -> command
CP_SKIP = 2                               # checkpoints that may be missed in a row (a corner cut) without losing the rest

def _noisy(mask, gb, rnd):
    """v19 'noisy' camera: holes in the tape (blur, glare, seams), false dark specks, ragged edges, now and then a
    frame where most of the line is lost, and green squares missed on some frames."""
    m = mask.astype(np.uint8).copy(); h, w = m.shape
    k = rnd.random()
    if k < .3:
        m = cv2.erode(m, np.ones((3, 3), np.uint8))
    elif k < .6:
        m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    for _ in range(rnd.randint(0, 3)):                    # holes
        cx, cy = rnd.randrange(w), rnd.randrange(h // 3, h); r = rnd.randint(8, 30)
        m[max(0, cy - r):cy + r, max(0, cx - r):cx + r] = 0
    for _ in range(rnd.randint(0, 2)):                    # false specks
        cx, cy = rnd.randrange(w), rnd.randrange(h // 3, h); r = rnd.randint(3, 9)
        cv2.circle(m, (cx, cy), r, 1, -1)
    if rnd.random() < .04:                                # glare: most of the line gone this frame
        m[:, :] = 0
    gb = [b for b in gb if rnd.random() > .15]
    return m.astype(bool), gb


PLANTS = {
    'ideal': dict(deadband=0., rev_deadband=0., gain_l=1., gain_r=1., scale=1., lag_s=0., cam_lat_s=0., noise_cm=0.),
    'real': dict(deadband=.108, rev_deadband=0., gain_l=.96, gain_r=1.04, scale=.95, lag_s=.08, cam_lat_s=.06, noise_cm=.25),
    'stall': dict(deadband=.108, rev_deadband=.13, gain_l=.96, gain_r=1.04, scale=.95, lag_s=.08, cam_lat_s=.06, noise_cm=.25),
    # v19: the 'real' robot with the camera of the real robot: noisy mask, ~0.1 s more delay, odometry 3 % off
    'noisy': dict(deadband=.108, rev_deadband=.13, gain_l=.93, gain_r=1.04, scale=.95, lag_s=.08, cam_lat_s=.06, noise_cm=.35,
                  mask_noise=True, extra_lat_s=.1),
}


def true_speed(cmd, gain, p):
    if abs(cmd) < p['deadband'] or (cmd < 0 and abs(cmd) < p['rev_deadband']):
        return 0.
    return gain * p['scale'] * command_to_speed(cmd)


class Track(object):
    # Use the four photo corners to build a scaled floor map for synthetic camera views.
    def __init__(self, path=os.path.join(HERE, 'track', 'track.json')):
        self.cfg = json.load(open(path))
        d = os.path.dirname(path)
        size = self.cfg['size_cm']
        photo = cv2.imread(os.path.join(d, self.cfg['photo']))
        src = np.float32([[0, size], [size, size], [size, 0], [0, 0]])
        Hm = cv2.getPerspectiveTransform(src, np.float32(self.cfg['corners_px']))
        W = size * S
        u, v = np.meshgrid(np.arange(W) / S, size - np.arange(W) / S)
        p = cv2.perspectiveTransform(np.dstack((u, v)).reshape(-1, 1, 2).astype(np.float32), Hm).reshape(W, W, 2)
        self.top = cv2.remap(photo, p[..., 0].astype(np.float32), p[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                             borderValue=(128, 128, 128))
        self.size = size
        self._classify()
        self._floor()

    def _classify(self):
        top = self.top
        hsv = cv2.cvtColor(top, cv2.COLOR_BGR2HSV); H, Sa, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        g = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
        bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (6 * S + 1, 6 * S + 1)))
        colour = (Sa >= 90) & (V >= 60)             # green / red / pink are bright AND saturated; black tape is dark
        m = ((bh >= 50) & ~colour).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        keep = np.zeros(n, bool); keep[1:] = st[1:, 4] >= int(1.5 * S * S)
        m = keep[lab].astype(np.uint8)
        border = np.zeros_like(m); cv2.rectangle(border, (6, 6), (m.shape[1] - 7, m.shape[0] - 7), 1, -1); m &= border
        for u0, v0, u1, v1 in self.cfg.get('exclude_cm', []):
            m[int((self.size - v1) * S):int((self.size - v0) * S), int(u0 * S):int(u1 * S)] = 0
        self.tape = m
        green = ((H >= 40) & (H <= 90) & (Sa >= 90) & (V >= 50)).astype(np.uint8)
        green = cv2.morphologyEx(green, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        n, lab, st, cen = cv2.connectedComponentsWithStats(green, 8)
        self.squares = [(c[0] / S, self.size - c[1] / S) for i, c in enumerate(cen) if i > 0 and st[i, 4] / S / S > 2.]

    def _floor(self):
        """sim_ipm.Floor canvas (rows = world x, cols = world y; world x = u, y = v) filled from the map."""
        sim_ipm.X0, sim_ipm.X1, sim_ipm.Y0, sim_ipm.Y1 = -15., self.size + 15., -15., self.size + 15.
        f = sim_ipm.Floor()
        rows, cols = np.mgrid[0:f.h, 0:f.w].astype(np.float32)
        uu = sim_ipm.X1 - rows * sim_ipm.RES; vv = sim_ipm.Y1 - cols * sim_ipm.RES
        mx = (uu * S).astype(np.float32); my = ((self.size - vv) * S).astype(np.float32)
        f.img = cv2.remap(self.top, mx, my, cv2.INTER_LINEAR, borderValue=(120, 120, 120))
        f.tape = (cv2.remap(self.tape * 255, mx, my, cv2.INTER_NEAREST, borderValue=0) > 127).astype(np.uint8) * 255
        self.floor = f

    def in_red(self, u, v):
        u0, v0, u1, v1 = self.cfg['red_zone_cm']
        return u0 <= u <= u1 and v0 <= v <= v1


def run(track, ipm, cam, plant, start, T=180., seed=1, cp_radius=5.):
    rnd = random.Random(seed)
    x, y, yaw = start['u'], start['v'], start['yaw']
    motors = Motors(None); pipe = RTPipeline(ipm); fast = FastFollower() if C.FAST_CONTROL else None
    epoch = 1.; completion = 0.; fallback = None; lost = None; queue = []; latest = None
    dt = C.CONTROL_PERIOD_S; next_frame = 0.; traj = []; events = []
    vl = vr = 0.
    cps = track.cfg['checkpoints']; nxt = 0; reached = []; skipped = []
    # start at the first checkpoint ahead of the start pose (the box start skips the early ones)
    while nxt < len(cps) and math.hypot(cps[nxt][1] - x, cps[nxt][2] - y) > 0 and \
            (cps[nxt][1] - x) * math.cos(math.radians(yaw)) + (cps[nxt][2] - y) * math.sin(math.radians(yaw)) < -2. \
            or (nxt < len(cps) and start is not track.cfg['start'] and cps[nxt][1] < x - 2. and abs(cps[nxt][2] - y) > 3.):
        nxt += 1
    first_cp = nxt
    result = 'timeout'; last_lab = ''; odo_mark = (0., 0.)
    for k in range(int(T / dt)):
        now = k * dt
        if now >= next_frame:
            n = plant['noise_cm']; jy = rnd.gauss(0., n) if n else 0.
            a = math.radians(yaw); fx, fy = x - math.sin(a) * jy, y + math.cos(a) * jy
            frame, mask = cam.render(track.floor, fx, fy, yaw)
            gb = sim_rt.boxes(track.squares, fx, fy, yaw, ipm, sim_ipm.SQ / 2)
            if plant.get('mask_noise'):                           # v19: a segmentation mask like the real model's
                mask, gb = _noisy(mask, gb, rnd)
            stamp = now + plant['cam_lat_s']
            cmd, route, *_ = pipe.step(frame, mask, gb, [], (1., motors.yaw_deg, epoch, completion, motors.odometer_cm), stamp)
            queue.append((stamp + LATENCY_S + plant.get('extra_lat_s', 0.), stamp, cmd))
            next_frame += VISION_S + plant.get('extra_lat_s', 0.) + rnd.uniform(-.02, .02)
        new = False
        while queue and queue[0][0] <= now:
            _, t, latest = queue.pop(0); new = True
            if fast is not None:
                fast.update(latest, t - getattr(C, 'CAMERA_LATENCY_S', 0.), motors)
        cmd = latest if latest is not None else Command()
        if fallback is None:
            req = getattr(cmd, 'fallback', None) if cmd.mode == 'JUNCTION_FALLBACK' else None
            if new and req is not None and (req[0] == 'U_TURN' or C.TURN_HOLD in ('commit', 'both')):
                fallback = LegacyTurn(req, motors, now)
        if fallback is not None:
            cmd, done, failed = fallback.step(motors, now)
            if done or failed:
                fallback = None; cmd = Command(mode='FALLBACK_COMPLETE'); epoch += 1.; completion += 1.
            lab = 'LEGACY ' + str(getattr(cmd, 'mode', ''))
        else:
            if fast is not None:
                cmd = fast.command(cmd, motors)
            cmd, lost = bridge_gap(cmd, False, True, True, new, lost, motors.odometer_cm)
            lab = getattr(cmd, 'junction', '') or ''
        vis = getattr(latest, 'junction', '') if latest is not None else ''
        key = lab if lab.startswith(('TURN', 'LEGACY')) else vis
        if key and key != last_lab and not key.startswith('STRAIGHT') and key != 'NO_RULE':
            events.append((x, y, key))
        last_lab = key
        motors.apply(cmd, allowed=cmd.mode in ('FOLLOW', 'DASH_STRAIGHT', 'COAST', 'STRAIGHT', 'SPIN'), now=now)
        tl, tr = true_speed(motors.last[0], plant['gain_l'], plant), true_speed(motors.last[1], plant['gain_r'], plant)
        if plant['lag_s'] > 0:
            f_ = dt / (plant['lag_s'] + dt); vl += f_ * (tl - vl); vr += f_ * (tr - vr)
        else:
            vl, vr = tl, tr
        v = .5 * (vl + vr); w = math.degrees((vr - vl) / C.WHEEL_BASE_CM)
        x += v * math.cos(math.radians(yaw + .5 * w * dt)) * dt; y += v * math.sin(math.radians(yaw + .5 * w * dt)) * dt
        yaw = (yaw + w * dt + 180.) % 360. - 180.
        traj.append((now, x, y, yaw))
        # in order, but a checkpoint may be skipped: reaching one of the next CP_SKIP+1 counts and moves on
        for j in range(nxt, min(len(cps), nxt + CP_SKIP + 1)):
            if math.hypot(cps[j][1] - x, cps[j][2] - y) <= cp_radius:
                skipped.extend(cps[i][0] for i in range(nxt, j))
                reached.append((cps[j][0], now)); nxt = j + 1
                break
        if track.in_red(x, y):
            result = 'finished (red tile)'; break
        if not (-5. < x < track.size + 5. and -5. < y < track.size + 5.):
            result = 'left the field'; break
        if k % int(4. / dt) == 0:                          # no movement for 4 s: stuck
            if k and math.hypot(x - odo_mark[0], y - odo_mark[1]) < 1.:
                result = 'stuck'; break
            odo_mark = (x, y)
    missed = skipped[0] if skipped else (cps[nxt][0] if nxt < len(cps) else None)
    return dict(result=result, reached=len(reached), total=len(cps) - first_cp, first_missed=missed, skipped=skipped,
                reached_names=set(n for n, _ in reached),
                time=traj[-1][0] if traj else 0., traj=np.array(traj), events=events, first_cp=first_cp)


def draw(track, res, path, title=''):
    img = cv2.resize(track.top, (track.size * 4, track.size * 4))
    over = img.copy(); over[cv2.resize(track.tape, (img.shape[1], img.shape[0])) > 0] = (200, 120, 0)
    img = cv2.addWeighted(img, .55, over, .45, 0)
    P = lambda u, v: (int(round(u * 4)), int(round((track.size - v) * 4)))
    tr = res['traj']
    for i in range(1, len(tr), 2):
        c = int(255 * i / max(1, len(tr)))
        cv2.line(img, P(tr[i - 1, 1], tr[i - 1, 2]), P(tr[i, 1], tr[i, 2]), (0, 255 - c // 2, c), 3)
    cps = track.cfg['checkpoints']
    for i, (name, u, v) in enumerate(cps):
        if i < res['first_cp']:
            continue
        ok = name in res.get('reached_names', ())
        cv2.circle(img, P(u, v), 9, (0, 200, 0) if ok else (0, 0, 255), 2)
        cv2.putText(img, str(i), (P(u, v)[0] + 8, P(u, v)[1] - 6), 0, .4, (0, 120, 0) if ok else (0, 0, 255), 1)
    for u, v, lab in res['events']:
        cv2.putText(img, lab[:16], (P(u, v)[0] + 4, P(u, v)[1] + 12), 0, .35, (120, 0, 120), 1)
    if len(tr):
        cv2.circle(img, P(tr[-1, 1], tr[-1, 2]), 6, (0, 0, 0), -1)
    txt = '%s  %s  checkpoints %d/%d  %.0fs' % (title, res['result'], res['reached'], res['total'], res['time'])
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (255, 255, 255), -1)
    cv2.putText(img, txt, (6, 16), 0, .5, (0, 0, 0), 1)
    if res['first_missed']:
        cv2.putText(img, 'first missed: ' + res['first_missed'], (6, img.shape[0] - 8), 0, .5, (0, 0, 255), 1)
    cv2.imwrite(path, img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', default='box', choices=('box', 'full'))
    ap.add_argument('--plant', default='real', choices=sorted(PLANTS))
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--T', type=float, default=None)
    ap.add_argument('--matrix', action='store_true')
    ap.add_argument('--out', default=os.path.join(HERE, 'track'))
    a = ap.parse_args()
    track = Track(); ipm = IPM(); cam = sim_ipm.Camera(ipm)
    runs = [(s, p, sd) for s in ('box', 'full') for p in ('ideal', 'real', 'stall') for sd in (1, 2)] if a.matrix \
        else [(a.start, a.plant, a.seed)]
    score = 0; total = 0
    for s, p, sd in runs:
        st = track.cfg['box_start'] if s == 'box' else track.cfg['start']
        T = a.T or (140. if s == 'box' else 260.)
        res = run(track, ipm, cam, PLANTS[p], st, T=T, seed=sd)
        fn = os.path.join(a.out, 'run_%s_%s_%d.png' % (s, p, sd))
        draw(track, res, fn, '%s/%s/seed%d' % (s, p, sd))
        score += res['reached']; total += res['total']
        print('%-4s %-5s seed %d | %-20s | checkpoints %2d/%2d | %.0f s | missed: %s'
              % (s, p, sd, res['result'], res['reached'], res['total'], res['time'],
                 ', '.join(res['skipped'] + ([res['first_missed']] if res['first_missed'] and res['first_missed'] not in res['skipped'] else [])) or '-'))
    if len(runs) > 1:
        print('TOTAL checkpoints %d/%d' % (score, total))


if __name__ == '__main__':
    main()
