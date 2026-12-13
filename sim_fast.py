# -------------------------------------------------------------------------
# What this file does:
# Compares holding wheel requests between camera frames with re-steering
# at the motor rate on synthetic tracks using a simulated wheel model.
# -------------------------------------------------------------------------
"""sim_rt scenarios with the robot's REAL timing: a camera frame every VISION_S, its plan arriving LATENCY_S after
capture, the motor loop every CONTROL_PERIOD_S. Compares the old loop (each plan's command held until the next plan)
with FAST_CONTROL (re-steer every period on the newest route moved by odometry).
    python3 sim_fast.py [scenario ...]"""
import math, sys
import numpy as np
import config as C
from hardware import Motors, command_to_speed
from ipm import IPM
from messages import Command
from rt_ipm import RTPipeline
from runtime import bridge_gap
from legacy_turn import LegacyTurn
from controller_ipm import FastFollower
from sim_ipm import Camera, SQ
import sim_rt

VISION_S, LATENCY_S = .165, .177            # run 2 log: frame period 165 ms, capture -> command 177 ms (median)


def run(floor, check, jpts, qpts, ipm, cam, fast_on, T=30., start=(0., 0., 0.)):
    x, y, yaw = start; motors = Motors(None); pipe = RTPipeline(ipm); fast = FastFollower() if fast_on else None
    epoch = 1.; completion = 0.; fallback = None; lost = None; queue = []; latest = None
    dt = C.CONTROL_PERIOD_S; next_frame = 0.; xte = []; labels = []
    for k in range(int(T / dt)):
        now = k * dt
        if now >= next_frame:                                   # camera frame captured now, result arrives later
            frame, mask = cam.render(floor, x, y, yaw)
            gb = sim_rt.boxes(qpts, x, y, yaw, ipm, SQ / 2); jb = sim_rt.boxes(jpts, x, y, yaw, ipm, 3.)
            cmd, route, *_ = pipe.step(frame, mask, gb, jb, (1., motors.yaw_deg, epoch, completion, motors.odometer_cm), now)
            queue.append((now + LATENCY_S, now, cmd)); next_frame += VISION_S
        new = False
        while queue and queue[0][0] <= now:
            _, t, latest = queue.pop(0); new = True
            if fast is not None: fast.update(latest, t, motors)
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
        if lab and (not labels or labels[-1] != lab): labels.append(lab)
        motors.apply(cmd, allowed=cmd.mode in ('FOLLOW', 'DASH_STRAIGHT', 'COAST', 'STRAIGHT', 'SPIN'), now=now)
        vl, vr = command_to_speed(motors.last[0]), command_to_speed(motors.last[1])
        v = .5 * (vl + vr); w = math.degrees((vr - vl) / C.WHEEL_BASE_CM)
        x += v * math.cos(math.radians(yaw)) * dt; y += v * math.sin(math.radians(yaw)) * dt; yaw += w * dt
        yaw = (yaw + 180.) % 360. - 180.
        xte.append(floor_dist(floor, x, y))
        if not (-35 < x < 155 and -95 < y < 95) or check(x, y, yaw):
            break
    xte = np.array(xte)
    return bool(check(x, y, yaw)), (x, y, yaw), float(np.percentile(xte, 90)), float(xte.max()), labels


def floor_dist(floor, x, y):
    """Distance (cm) from the axle to the nearest drawn tape."""
    p = floor.px((x, y)); r = 60
    h, w = floor.img.shape[:2]
    x0, x1, y0, y1 = max(0, p[0] - r), min(w, p[0] + r), max(0, p[1] - r), min(h, p[1] + r)
    from sim_ipm import RES
    ys, xs = np.nonzero(floor.tape[y0:y1, x0:x1])
    if not len(xs): return 99.
    return float(np.hypot(xs + x0 - p[0], ys + y0 - p[1]).min()) * RES


if __name__ == '__main__':
    ipm = IPM(); cam = Camera(ipm); S = sim_rt.scenarios()
    from sim_ipm import Floor
    if '--offset' in sys.argv:                       # correction test: straight line, start 3 cm off it, 20 deg off heading
        f = Floor(); f.line((-30, 0), (150, 0))
        for st in ((0., 3., -20.), (0., -3., 20.), (0., 4., 0.)):
            for on in (False, True):
                xs = []
                ok, end, p90, mx, _ = run(f, lambda x, y, yaw: x > 110, [], [], ipm, cam, on, start=st)
                print('offset start %-16s %-4s tape dist p90 %.1f max %.1f end y %.1f yaw %.0f' % (st, 'FAST' if on else 'OLD', p90, mx, end[1], end[2]))
        sys.exit()
    names = sys.argv[1:] or ['left_turn', 'right_turn', 'u_turn', 'left_left_right_connector', 'corner_missing_tape', 'left_then_connector', 'crossing_no_marker', 'long_gap_angled', 'dashed_staggered', 'straight_marker_past']
    for n in names:
        if n not in S: print(n, 'missing'); continue
        f, chk, jp, qp = S[n]
        for on in (False, True):
            C.CORNER_PIVOT = on
            ok, end, p90, mx, labs = run(f, chk, jp, qp, ipm, cam, True)
            print('%-28s %-4s %-4s end (%.0f, %.0f, %.0f)  tape dist p90 %.1f max %.1f | %s' % (n, 'PIV' if on else 'noPV', 'OK' if ok else 'FAIL', *end, p90, mx, ' > '.join(labs)[:60]))
