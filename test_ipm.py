# -------------------------------------------------------------------------
# What this file does:
# Projects synthetic floor routes into camera images and checks the IPM
# route and steering response in a hardware-free run.
# -------------------------------------------------------------------------
"""Synthetic check (no robot, no model): draw tape on the floor in cm, project it into the camera with the
current homography, run IPM -> route -> pure pursuit, and check the steering sign / route geometry.
    python3 test_ipm.py [--save]   # --save writes test_ipm_<case>.jpg previews
"""
import sys
import cv2
import numpy as np
import config as C
from ipm import IPM
from line_following_ipm import route as floor_route
from controller_ipm import follow

R = 0.1                         # cm per pixel of the synthetic floor canvas
XMAX, YH = 80., 60.


def floor_canvas(polylines, width_cm=1.9, dashes=None):
    h, w = int(XMAX / R), int(2 * YH / R)
    img = np.zeros((h, w), np.uint8)
    for pl in polylines:
        pts = np.array([[(YH - y) / R, (XMAX - x) / R] for x, y in pl], np.int32)
        cv2.polylines(img, [pts], False, 255, max(1, int(width_cm / R)))
    if dashes:                  # blank out gaps along X
        for x0, x1 in dashes:
            img[int((XMAX - x1) / R):int((XMAX - x0) / R)] = 0
    return img


def camera_mask(ipm, canvas):
    # canvas px -> ground cm -> camera px
    u, v = np.meshgrid(np.arange(C.CAM_W, dtype=np.float32), np.arange(C.CAM_H, dtype=np.float32))
    g = ipm.image_to_ground(np.dstack((u, v)).reshape(-1, 2))
    mx = ((YH - g[:, 1]) / R).reshape(C.CAM_H, C.CAM_W); my = ((XMAX - g[:, 0]) / R).reshape(C.CAM_H, C.CAM_W)
    bad = ~np.isfinite(mx) | ~np.isfinite(my) | (g[:, 0].reshape(C.CAM_H, C.CAM_W) <= 0)
    mx[bad] = -1; my[bad] = -1
    cam = cv2.remap(canvas, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderValue=0)
    return cam >= 128


def run(name, polys, dashes=None, save=False):
    ipm = IPM()
    mask = camera_mask(ipm, floor_canvas(polys, dashes=dashes))
    small = cv2.resize(mask.astype(np.uint8) * 255, (C.LF_PROC_W, C.LF_PROC_H), interpolation=cv2.INTER_AREA) >= 128
    bev = ipm.warp(small)
    rt = floor_route(bev, ipm)
    cmd, g, k = follow(rt)
    if save:
        from runtime import draw_preview
        frame = np.full((C.CAM_H, C.CAM_W, 3), 90, np.uint8)
        draw_preview('test_ipm_%s.jpg' % name, frame, mask, bev, rt, g, k, cmd, 0., None, ipm)
    return rt, cmd, g, k


def main():
    save = '--save' in sys.argv
    ys = np.linspace(8, 60, 30)
    cases = {
        'straight': ([[(x, 0.) for x in ys]], None),
        'offset_left': ([[(x, 4.) for x in ys]], None),
        'curve_left': ([[(30 * np.sin(a) + 8, 30 * (1 - np.cos(a))) for a in np.linspace(0, 1.2, 40)]], None),
        'corner_far': ([[(8, 0), (24, 0), (24, -40)]], None),
        'corner_right': ([[(8, 0), (14, 0), (14, -40)]], None),
        'dashed': ([[(x, 0.) for x in ys]], [(14, 19), (26, 31), (38, 43)]),
    }
    ok = True
    for name, (polys, dashes) in cases.items():
        rt, cmd, g, k = run(name, polys, dashes, save)
        span = (rt[:, 0].min(), rt[:, 0].max()) if len(rt) else (0, 0)
        print('%-13s pts %3d  X %.1f..%.1f cm  goal %s  k %+.4f/cm  L %.3f R %.3f %s' % (
            name, len(rt), span[0], span[1], None if g is None else np.round(g, 1), k, cmd.left, cmd.right, cmd.mode))
        if name == 'straight': ok &= abs(k) < .005 and abs(cmd.left - cmd.right) < .01
        if name in ('offset_left', 'curve_left'): ok &= k > 0 and cmd.right > cmd.left
        if name == 'corner_far': ok &= abs(k) < .005
        if name == 'corner_right': ok &= k < 0 and cmd.left > cmd.right
        if name == 'dashed': ok &= span[1] > 40 and abs(k) < .005
    print('PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
