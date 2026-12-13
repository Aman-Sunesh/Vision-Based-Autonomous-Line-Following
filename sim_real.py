# -------------------------------------------------------------------------
# What this file does:
# Feeds synthetic camera data into the controller while simulating motor
# lag, deadband, and other model errors. Reports path and turn performance.
# -------------------------------------------------------------------------
"""Closed-loop simulator with a NON-IDEAL robot (what sim_fast.py assumes away).

sim_fast.py drives the simulated wheels with exactly the speed model the controller's odometry uses, so the
controller and the "real" robot always agree and weaving / early turns cannot appear. Here the plant differs
from the model the way a JetBot does on the floor:

  * motor deadband slightly higher than the calibrated one (a wheel at MIN_MOVING_MOTOR may barely roll)
  * left / right wheel gain mismatch and a battery scale factor (true speed != command_to_speed)
  * first-order motor lag (the wheel does not reach the new speed instantly)
  * camera latency that the runtime does not see (timestamp = frame ARRIVAL, the sensor exposed it earlier)
  * small per-frame perception noise (lateral jitter of the whole view)

    python3 sim_real.py                 # all scenarios, ideal vs realistic plant
    python3 sim_real.py straight        # one scenario
Metrics: straight = lateral error RMS / peak-to-peak after settling and heading reversals per metre (weaving);
turns = where the axle leaves the incoming line relative to the junction (negative = before it) and the worst
distance from the tape while turning.
"""
import math
import random
import sys

import numpy as np

import config as C
from hardware import Motors, command_to_speed
from ipm import IPM
from messages import Command
from rt_ipm import RTPipeline
from runtime import bridge_gap
from legacy_turn import LegacyTurn
from controller_ipm import FastFollower
from sim_ipm import Camera, Floor, SQ, RES
import sim_rt

VISION_S, LATENCY_S = .165, .177          # measured on the robot: frame period, arrival -> command

IDEAL = dict(deadband=0., gain_l=1., gain_r=1., scale=1., lag_s=0., cam_lat_s=0., noise_cm=0.)
REAL = dict(deadband=.108, gain_l=1., gain_r=.93, scale=.90, lag_s=.08, cam_lat_s=.06, noise_cm=.25)


def true_speed(cmd, gain, p):
    if abs(cmd) < p['deadband']:
        return 0.
    if cmd < 0 and abs(cmd) < p.get('rev_deadband', 0.):
        return 0.                     # reverse needs more torque (gearbox + scrub when rotating in place): stalls
    return gain * p['scale'] * command_to_speed(cmd)


def floor_dist(floor, x, y):
    p = floor.px((x, y)); r = 80
    h, w = floor.tape.shape
    x0, x1, y0, y1 = max(0, p[0] - r), min(w, p[0] + r), max(0, p[1] - r), min(h, p[1] + r)
    ys, xs = np.nonzero(floor.tape[y0:y1, x0:x1])
    if not len(xs):
        return 99.
    return float(np.hypot(xs + x0 - p[0], ys + y0 - p[1]).min()) * RES


def run(floor, check, jpts, qpts, ipm, cam, plant, T=25., start=(0., 0., 0.), seed=1, miss=None, dropout=False):
    """miss = (floor without the squares, x_from, x_to): the squares are NOT detected while the robot is in that
    x range (a detector miss / glare on the frames where the junction is first close enough to be decided)."""
    rnd = random.Random(seed)
    x, y, yaw = start
    motors = Motors(None); pipe = RTPipeline(ipm); fast = FastFollower() if C.FAST_CONTROL else None
    epoch = 1.; completion = 0.; fallback = None; lost = None; queue = []; latest = None
    dt = C.CONTROL_PERIOD_S; next_frame = 0.; labels = []; traj = []
    vl_true = vr_true = 0.
    for k in range(int(T / dt)):
        now = k * dt
        if now >= next_frame:
            n = plant['noise_cm']
            jy = rnd.gauss(0., n) if n else 0.
            a = math.radians(yaw)
            fx, fy = x - math.sin(a) * jy, y + math.cos(a) * jy          # perception jitter: view shifted sideways
            hide = miss is not None and miss[1] <= x <= miss[2]
            frame, mask = cam.render(miss[0] if hide else floor, fx, fy, yaw)
            if dropout and 30 < x < 60 and int(round(now / VISION_S)) % 3 == 0:
                mask = np.zeros_like(mask)                              # detector drop-out frames near the junction
            alt_q = miss[3] if (hide and len(miss) > 3) else []
            gb = sim_rt.boxes(alt_q, fx, fy, yaw, ipm, SQ / 2) if hide else sim_rt.boxes(qpts, fx, fy, yaw, ipm, SQ / 2)
            jb = sim_rt.boxes(jpts, fx, fy, yaw, ipm, 3.)
            stamp = now + plant['cam_lat_s']                             # what the runtime believes the capture time is
            cmd, route, *_ = pipe.step(frame, mask, gb, jb, (1., motors.yaw_deg, epoch, completion, motors.odometer_cm), stamp)
            queue.append((stamp + LATENCY_S, stamp, cmd)); next_frame += VISION_S + rnd.uniform(-.02, .02)
        new = False
        while queue and queue[0][0] <= now:
            _, t, latest = queue.pop(0); new = True
            if fast is not None:
                fast.update(latest, t - getattr(C, 'CAMERA_LATENCY_S', 0.), motors)   # as runtime.py
        cmd = latest if latest is not None else Command()
        if fallback is None:
            req = getattr(cmd, 'fallback', None) if cmd.mode == 'JUNCTION_FALLBACK' else None
            if new and req is not None and req[0] == 'U_TURN':
                fallback = LegacyTurn(req, motors, now)
        if fallback is not None:
            cmd, done, failed = fallback.step(motors, now)
            if done or failed:
                fallback = None; cmd = Command(mode='FALLBACK_COMPLETE'); epoch += 1.; completion += 1.
        else:
            if fast is not None:
                cmd = fast.command(cmd, motors)
            cmd, lost = bridge_gap(cmd, False, True, True, new, lost, motors.odometer_cm)
        lab = getattr(latest, 'junction', '') if latest is not None else ''
        if lab and (not labels or labels[-1] != lab):
            labels.append(lab)
        motors.apply(cmd, allowed=cmd.mode in ('FOLLOW', 'DASH_STRAIGHT', 'COAST', 'STRAIGHT', 'SPIN'), now=now)
        # the REAL wheels
        tl, tr = true_speed(motors.last[0], plant['gain_l'], plant), true_speed(motors.last[1], plant['gain_r'], plant)
        if plant['lag_s'] > 0:
            f = dt / (plant['lag_s'] + dt); vl_true += f * (tl - vl_true); vr_true += f * (tr - vr_true)
        else:
            vl_true, vr_true = tl, tr
        v = .5 * (vl_true + vr_true); w = math.degrees((vr_true - vl_true) / C.WHEEL_BASE_CM)
        x += v * math.cos(math.radians(yaw + .5 * w * dt)) * dt; y += v * math.sin(math.radians(yaw + .5 * w * dt)) * dt
        yaw += w * dt; yaw = (yaw + 180.) % 360. - 180.
        traj.append((now, x, y, yaw, motors.last[0], motors.last[1]))
        if not (-35 < x < 155 and -95 < y < 95) or check(x, y, yaw):
            break
    return bool(check(x, y, yaw)), np.array(traj), labels


def weave_metrics(traj, x_from=30.):
    t = traj[traj[:, 1] >= x_from]
    if len(t) < 10:
        return dict(rms=99., p2p=99., rev_per_m=99.)
    yv = t[:, 2]; h = t[:, 3]
    dh = np.diff(h); s = np.sign(dh[np.abs(dh) > 1e-3])
    rev = int(np.sum(s[1:] != s[:-1])) if len(s) > 1 else 0
    dist = max(1e-6, t[-1, 1] - t[0, 1])
    wd = np.diff(t[:, 4] - t[:, 5]); sw = np.sign(wd[np.abs(wd) > 1e-4])
    return dict(rms=float(np.sqrt(np.mean(yv ** 2))), p2p=float(yv.max() - yv.min()),
                rev_per_m=100. * rev / dist, hd_p2p=float(h.max() - h.min()))


def turn_metrics(floor, traj, node_x=50., side=1.):
    """Where the axle leaves the incoming line (|y| > 1.5 cm) relative to the junction (x - node_x), and the worst
    tape distance over the turn."""
    leave = None
    for _, x, y, *_ in traj:
        if x > 20 and abs(y) > 1.5:
            leave = x - node_x; break
    worst = max((floor_dist(floor, x, y) for _, x, y, *_ in traj[::4] if x > 25), default=99.)
    return leave, worst


def scenarios():
    S = {}
    f = Floor(); f.line((-30, 0), (150, 0))
    S['straight'] = (f, lambda x, y, yaw: x > 125, [], [], (0., 2.5, -6.))
    base = sim_rt.scenarios()
    for k in ('left_turn', 'right_turn', 'u_turn', 'straight_marker_past', 'crossing_no_marker', 'multi_left_right',
              'left_left_right_connector', 'left_turn_dropouts', 'right_turn_dropouts', 'right_turn_exit_gap',
              'left_then_connector', 'corner_missing_tape', 't_branch_right', 'straight_unmarked_T',
              'dashed_staggered', 'long_gap_angled'):
        fl, chk, jp, qp = base[k]
        S[k] = (fl, chk, jp, qp, (0., 0., 0.))
    # box tile like the competition field: T junction (marker left) into a box whose side starts 12 cm to the left;
    # a parallel unconnected line 9 cm right of the approach (must never be taken)
    f = Floor(); f.line((-30, 0), (50, 0)); f.line((50, -20), (50, 40)); f.square((50 - 2.6, 2.6))
    f.line((50, 40), (100, 40)); f.line((50, -20), (90, -20))
    f.line((-30, -9), (40, -9))                                     # unconnected neighbour line
    S['box_T_left'] = (f, lambda x, y, yaw: y > 30 and abs(x - 50) < 4, [(50, 0)], [(47.4, 2.6)], (0., 0., 0.))
    # the square is missed until the junction is 18 cm ahead (it is first decided inside the 20 cm
    # STRAIGHT-commit range of v11), then seen normally: the robot must still turn
    fl, chk, jp, qp = base['left_turn']
    f0 = Floor(); f0.line((-30, 0), (150, 0)); f0.line((50, 0), (50, 90))
    S['left_turn_missed_once'] = (fl, chk, jp, qp, (0., 0., 0.), (f0, -50., 32.))
    # the robot's own line vanishes from the mask for ~8 cm (glare / shadow) next to an UNCONNECTED parallel line
    # 7 cm to the right: the robot must not jump onto it
    f = Floor(); f.line((-30, 0), (150, 0)); f.line((20, -7), (150, -7))
    f0 = Floor(); f0.line((20, -7), (150, -7))
    S['dropout_next_to_parallel_line'] = (f, lambda x, y, yaw: x > 110 and abs(y) < 3, [], [], (0., 0., 0.), (f0, 40., 48.))
    # v13 field cases ------------------------------------------------------------------------------------------
    # unmarked T (stub to the left) must be passed STRAIGHT; a green blob is seen on ONE frame only (1.2 cm of travel)
    f = Floor(); f.line((-30, 0), (150, 0)); f.line((50, 0), (50, 30))
    g = Floor(); g.line((-30, 0), (150, 0)); g.line((50, 0), (50, 30)); g.square((47.4, 2.6))
    S['ghost_square_unmarked_T'] = (f, lambda x, y, yaw: x > 110 and abs(y) < 3, [(50, 0)], [], (0., 0., 0.),
                                    (g, 24., 25.2, [(47.4, 2.6)]))
    # unmarked crossing, a square on EACH side seen on one frame only: must not U-turn
    f = Floor(); f.line((-30, 0), (150, 0)); f.line((50, -30), (50, 30))
    g = Floor(); g.line((-30, 0), (150, 0)); g.line((50, -30), (50, 30)); g.square((47.4, 2.6)); g.square((47.4, -2.6))
    S['ghost_uturn_crossing'] = (f, lambda x, y, yaw: x > 110 and abs(y) < 3, [(50, 0)], [], (0., 0., 0.),
                                 (g, 24., 25.2, [(47.4, 2.6), (47.4, -2.6)]))
    # box side: unmarked stub T (stub to the right) 12 cm BEFORE the marked LEFT T -> straight over the stub, then left
    f = Floor(); f.line((-30, 0), (100, 0)); f.line((35, 0), (35, -20)); f.line((47, 0), (47, 40)); f.square((47 - 2.6, 2.6))
    S['box_stub_then_marked_T'] = (f, lambda x, y, yaw: y > 30 and abs(x - 47) < 4, [(35, 0), (47, 0)], [(44.4, 2.6)],
                                   (0., 0., 0.))
    # box area: a plain corner, then a marked RIGHT junction only 14 cm after it (first seen late, ~1 voting frame)
    f = Floor(); f.line((-30, 0), (30, 0)); f.line((30, 0), (30, 50)); f.line((30, 14), (62, 14)); f.square((30 + 2.6, 14 - 2.6))
    S['corner_then_marked_T_14cm'] = (f, lambda x, y, yaw: x > 50 and abs(y - 14) < 4, [(30, 14)], [(32.6, 11.4)],
                                      (0., 0., 0.))
    return S


def main(names):
    ipm = IPM(); cam = Camera(ipm); S = scenarios()
    names = names or list(S)
    res = {}
    for n in names:
        fl, chk, jp, qp, st = S[n][:5]
        miss = S[n][5] if len(S[n]) > 5 else None
        for pname, plant in (('ideal', IDEAL), ('real', REAL)):
            ok, tr, labs = run(fl, chk, jp, qp, ipm, cam, plant, start=st, miss=miss, dropout=n in sim_rt.DROPOUT)
            if n in ('box_stub_then_marked_T',):
                leave, worst = turn_metrics(fl, tr, node_x=47.)
                print('%-26s %-5s %-4s leaves line at %+.1f cm from the marked junction  worst tape dist %.1f cm | %s'
                      % (n, pname, 'OK' if ok else 'FAIL', leave if leave is not None else 99, worst, ' > '.join(labs)[:70]))
                res[(n, pname)] = ok
                continue
            if n == 'straight':
                m = weave_metrics(tr)
                print('%-26s %-5s %-4s lat rms %.2f cm  p2p %.2f cm  heading p2p %.1f deg  steer reversals %.1f /m'
                      % (n, pname, 'OK' if ok else 'FAIL', m['rms'], m['p2p'], m['hd_p2p'], m['rev_per_m']))
            else:
                leave, worst = turn_metrics(fl, tr)
                print('%-26s %-5s %-4s leaves line at %s  worst tape dist %.1f cm | %s'
                      % (n, pname, 'OK' if ok else 'FAIL', 'n/a' if leave is None else '%+.1f cm' % leave, worst, ' > '.join(labs)[:70]))
            res[(n, pname)] = ok
    return res


if __name__ == '__main__':
    main(sys.argv[1:])
