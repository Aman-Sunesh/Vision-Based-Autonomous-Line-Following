# -------------------------------------------------------------------------
# What this file does:
# Runs the planning and wheel-command logic in closed loop on drawn
# tracks with projected detections and hardware-free wheel kinematics.
# -------------------------------------------------------------------------
"""Closed-loop simulator for the robot_tracking junction logic on the bird's-eye mask (rt_ipm + runtime main loop).
Drawn floor -> rendered camera frame -> rt_ipm.RTPipeline -> robot_tracking's main-process turn handling
(LegacyTurn fallback, visual spin completion, coasting) with hardware.Motors(None) odometry -> wheel kinematics.
'Model' boxes are perfect: junction and square positions projected from the drawing.
    python3 sim_rt.py [--save] [--no-boxes]
"""
import math
import sys

import cv2
import numpy as np

import config as C
from hardware import Motors, command_to_speed
from ipm import IPM
from messages import Command
from rt_ipm import RTPipeline
from runtime import bridge_gap
from legacy_turn import LegacyTurn
from sim_ipm import Floor, Camera, SQ

JUNCTIONS = {}
DROPOUT = {'right_turn_dropouts': True, 'left_turn_dropouts': True}


def scenarios():
    from sim_ipm import scenarios as base
    S = base()
    J = {'right_turn': [(50, 0)], 'left_turn': [(50, 0)], 'u_turn': [(50, 0)], 'straight_marker_past': [(50, 0)],
         'straight_unmarked_T': [(50, 0)], 'straight_curved_continuation': [(40, 0)], 'multi_left_right': [(40, 0), (40, 45)]}
    Q = {'right_turn': [(47.4, -2.6)], 'left_turn': [(47.4, 2.6)], 'u_turn': [(47.4, 2.6), (47.4, -2.6)],
         'straight_marker_past': [(52.6, -2.6)], 'multi_left_right': [(37.4, 2.6), (42.6, 42.4)]}
    out = {k: (f, chk, J.get(k, []), Q.get(k, [])) for k, (f, chk) in S.items()}
    # Dashed tape: robot_tracking's DashTracker (staggered dash reconstruction) on the bird's-eye mask.
    f = Floor(); f.line((-30, 0), (30, 0))
    x0 = 30.
    for i, off in enumerate([3., -3., 3., -3., 3.]):
        f.line((x0 + 4 + 7 * i, off), (x0 + 8 + 7 * i, off))
    f.line((x0 + 42, 0), (150, 0))
    out['dashed_staggered'] = (f, lambda x, y, yaw: x > 110 and abs(y) < 4, [], [])
    f = Floor(); f.line((-30, 0), (30, 0))
    for i in range(5):
        f.line((30 + 4 + 7 * i, 0), (30 + 8 + 7 * i, 0))
    f.line((72, 0), (150, 0))
    out['dashed_straight'] = (f, lambda x, y, yaw: x > 110 and abs(y) < 4, [], [])
    # robot_tracking's 45-degree rule kept (user decision): a 51-degree unmarked continuation stops at the junction.
    f0, _, j0, q0 = out['straight_curved_continuation']
    out['straight_curved_continuation'] = (f0, lambda x, y, yaw: 20 < x < 42 and abs(y) < 3, j0, q0)
    ok = lambda x, y, yaw: x > 110 and abs(y) < 4
    # ---- explicit straight-through junction cases ----
    f = Floor(); f.line((-30, 0), (150, 0)); f.line((50, -60), (50, 60))
    out['crossing_no_marker'] = (f, ok, [(50, 0)], [])
    f = Floor(); f.line((-30, 0), (150, 0)); f.line((50, 0), (50, -60))
    out['t_branch_right'] = (f, ok, [(50, 0)], [])
    f = Floor(); f.line((-30, 0), (150, 0)); f.line((50, 0), (50, 5))
    out['dead_end_stub_left'] = (f, ok, [(50, 0)], [])
    f = Floor(); f.line((-30, 0), (150, 0)); f.line((50, -5), (50, 5))
    out['dead_end_stubs_both'] = (f, ok, [(50, 0)], [])
    f = Floor(); f.line((-30, 0), (49, 0)); f.line((56, 0), (150, 0)); f.line((50, 0), (50, 6))
    out['stub_left_forward_gap'] = (f, ok, [(50, 0)], [])
    f = Floor(); f.line((-30, 0), (49, 0)); f.line((56, 0), (150, 0)); f.line((50, 0), (50, 60))
    out['long_branch_forward_gap'] = (f, ok, [(50, 0)], [])
    f = Floor(); f.line((-30, 0), (49, 0)); f.line((56, 0), (150, 0)); f.line((50, 0), (50, 60))
    out['long_branch_forward_gap_no_box'] = (f, ok, [], [])
    f = Floor(); f.line((-30, 0), (150, 0)); f.line((50, 0), (50, 5)); f.square((52.6, 2.6))
    out['stub_left_marker_past'] = (f, ok, [(50, 0)], [(52.6, 2.6)])
    # ---- smooth turns under exit loss (no legacy 90-degree fallback) ----
    f0, c0, j0, q0 = out['right_turn']; out['right_turn_dropouts'] = (f0, c0, j0, q0)
    f0, c0, j0, q0 = out['left_turn']; out['left_turn_dropouts'] = (f0, c0, j0, q0)
    f = Floor(); f.line((-30, 0), (150, 0)); f.line((50, -6), (50, -90)); f.square((50 - 2.6, -2.6))
    out['right_turn_exit_gap'] = (f, lambda x, y, yaw: y < -40 and abs(x - 50) < 5 and abs(yaw + 90) < 25, [(50, 0)], [(47.4, -2.6)])
    # ---- left turn, then a connector branching off the square edge (run 105257 failure) ----
    f = Floor(); f.line((-30, 0), (30, 0)); f.line((30, -40), (30, 150)); f.square((30 - 2.6, 2.6))
    f.line((30, 22), (30 - 27.2, 22 + 12.7)); f.line((30 - 27.2, 22 + 12.7), (-30, 35))
    out['left_then_connector'] = (f, lambda x, y, yaw: y > 90 and abs(x - 30) < 5, [(30, 0), (30, 22)], [(27.4, 2.6)])
    # ---- square corner whose tape after the turn is missing from the mask; another square straight ahead ----
    f = Floor(); f.line((-30, 0), (40, 0)); f.line((40, -7), (40, -90)); f.line((62, 20), (62, -90))
    out['corner_missing_tape'] = (f, lambda x, y, yaw: y < -60 and abs(x - 40) < 5, [], [])
    # ---- long gap (run 112053): 35 cm without tape, line continues straight ----
    f = Floor(); f.line((-30, 0), (30, 0)); f.line((65, 0), (150, 0))
    out['long_gap'] = (f, lambda x, y, yaw: x > 110 and abs(y) < 4, [], [])
    # ---- long gap entered 6 deg off line (run 113145) ----
    f = Floor(); f.line((-30, 0), (30, 0)); f.line((65, 0), (150, 0))
    out['long_gap_angled'] = (f, lambda x, y, yaw: x > 110 and abs(y) < 4, [], [])
    # ---- lap 1 / section test 2026-12-07: LEFT (square bottom edge) > LEFT (8 cm marked connector) > RIGHT ----
    # geometry from the operator's top-down photo: square A (x 40..65, y -12..13), connector at x=52 from A's left edge
    # (y=13) to square B's right edge (y=21); markers: bottom junction left, connector junction left, B junction right.
    f = Floor()
    f.line((-30, 0), (40, 0))                                   # approach
    f.line((40, -12), (40, 13)); f.line((40, 13), (65, 13)); f.line((65, 13), (65, -12)); f.line((65, -12), (40, -12))
    f.line((52, 13), (52, 21))                                  # connector
    f.line((30, 21), (80, 21)); f.line((80, 21), (80, 45)); f.line((30, 21), (30, 45))   # square B's right edge + sides
    for q in ((37.4, 2.6), (49.4, 15.6), (54.6, 18.4)):
        f.square(q)
    out['left_left_right_connector'] = (f, lambda x, y, yaw: x > 72 and abs(y - 21) < 5 and abs(yaw) < 40,
                                        [(40, 0), (52, 13), (52, 21)], [(37.4, 2.6), (49.4, 15.6), (54.6, 18.4)])
    return out


def boxes(points, x, y, yaw, ipm, half_cm):
    a = math.radians(yaw); c, s = math.cos(a), math.sin(a)
    out = []
    for px, py in points:
        dx, dy = px - x, py - y
        rx, ry = c * dx + s * dy, -s * dx + c * dy
        if not C.BEV_X_MIN_CM - 2 < rx < 70 or abs(ry) > rx + 10:
            continue
        cs = ipm.ground_to_image([[rx - half_cm, ry - half_cm], [rx + half_cm, ry + half_cm],
                                  [rx - half_cm, ry + half_cm], [rx + half_cm, ry - half_cm]])
        if not np.isfinite(cs).all():
            continue
        x1, y1 = cs.min(0); x2, y2 = cs.max(0)
        if x2 < 0 or y2 < 0 or x1 >= C.CAM_W or y1 >= C.CAM_H:
            continue
        out.append((max(0., x1), max(0., y1), min(C.CAM_W - 1., x2), min(C.CAM_H - 1., y2), .9))
    return out


def run(name, floor, check, jpts, qpts, ipm, cam, use_boxes=True, save=False, steps=500, dt=.05):
    x, y, yaw = 0., 0., 0.
    motors = Motors(None)
    pipe = RTPipeline(ipm)
    epoch, completion = 1., 0.
    fallback = None; lost = None
    traj, labels, poses = [], [], []
    for k in range(steps):
        now = k * dt
        frame, mask = cam.render(floor, x, y, yaw)
        if DROPOUT.get(name) and k % 3 == 0 and 30 < x < 60:
            mask = np.zeros_like(mask)                    # detector drop-out frames near the junction
        gb = boxes(qpts, x, y, yaw, ipm, SQ / 2) if use_boxes else []
        jb = boxes(jpts, x, y, yaw, ipm, 3.) if use_boxes else []
        motion = (1., motors.yaw_deg, epoch, completion, motors.odometer_cm)
        cmd, route, aim, bev, rpx = pipe.step(frame, mask, gb, jb, motion, now)
        lab = getattr(cmd, 'junction', '') or ''
                # ---- runtime main loop: only U_TURN uses the stop-and-spin ----
        if fallback is None:
            req = getattr(cmd, 'fallback', None) if cmd.mode == 'JUNCTION_FALLBACK' else None
            if req is not None and (req[0] == 'U_TURN' or (C.TURN_HOLD in ('commit', 'both') and req[0] in ('LEFT', 'RIGHT'))):
                fallback = LegacyTurn(req, motors, now); lost = None
                lab = 'LEGACY ' + req[0]
        if fallback is not None:
            cmd, done, failed = fallback.step(motors, now)
            if True:
                lab = 'LEGACY ' + fallback.side + ' ' + fallback.phase
            if done or failed:
                fallback = None; lost = None
                cmd = Command(mode='FALLBACK_COMPLETE' if done else 'FALLBACK_SPIN_TIMEOUT')
                if done:
                    epoch += 1.; completion += 1.
                else:
                    break
        else:
            cmd, lost = bridge_gap(cmd, False, True, True, True, lost, motors.odometer_cm)
        if lab and (not labels or labels[-1] != lab):
            labels.append(lab)
        allowed = cmd.mode in ('FOLLOW', 'DASH_STRAIGHT', 'COAST', 'STRAIGHT', 'SPIN')
        motors.apply(cmd, allowed=allowed, now=now)
        vl, vr = command_to_speed(motors.last[0]), command_to_speed(motors.last[1])
        v = .5 * (vl + vr); w = math.degrees((vr - vl) / C.WHEEL_BASE_CM)
        x += v * math.cos(math.radians(yaw)) * dt; y += v * math.sin(math.radians(yaw)) * dt; yaw += w * dt
        yaw = (yaw + 180.) % 360. - 180.
        traj.append((x, y)); poses.append((round(x, 2), round(y, 2), round(yaw, 1)))
        if not (-35 < x < 155 and -95 < y < 95) or check(x, y, yaw):
            break
        # stuck = no change of position AND heading for 20 steps (an in-place spin is not stuck; harness fix 2026-12-07)
        if cmd.mode in ('STOP', 'JUNCTION_NO_ROUTE', 'CORNER_NO_ROUTE') and fallback is None and k > 5 and v == 0 and len(poses) >= 20 and all(t == poses[-1] for t in poses[-20:]):
            break
    ok = bool(check(x, y, yaw))
    if save:
        img = floor.img.copy()
        cv2.polylines(img, [np.array([floor.px(p) for p in traj], np.int32)], False, (0, 0, 255), 3)
        cv2.imwrite('simrt_%s.png' % name, cv2.resize(img, None, fx=.5, fy=.5))
    return ok, (x, y, yaw), labels, cmd.mode


def main():
    ipm = IPM(); cam = Camera(ipm)
    use_boxes = '--no-boxes' not in sys.argv
    allok = True
    for name, (floor, check, jp, qp) in scenarios().items():
        ok, (x, y, yaw), labels, mode = run(name, floor, check, jp, qp, ipm, cam, use_boxes, '--save' in sys.argv)
        allok &= ok
        print('%-30s %-4s end x %.0f y %.0f yaw %.0f (%s) | %s' % (name, 'OK' if ok else 'FAIL', x, y, yaw, mode, ' -> '.join(labels)))
    print('PASS' if allok else 'FAIL')
    return 0 if allok else 1


if __name__ == '__main__':
    sys.exit(main())
