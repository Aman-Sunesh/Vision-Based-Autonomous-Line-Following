# -------------------------------------------------------------------------
# What this file does:
# Draws synthetic tape and green squares on a floor canvas and renders
# them into camera frames and masks for the offline simulators.
# -------------------------------------------------------------------------
"""Simulator floor + camera: drawn floor (tape + green squares) rendered through the calibrated homography.
Used by sim_rt.py. The line mask is the tape itself; squares are found by colour (the HSV backup path)."""
import math
import sys

import cv2
import numpy as np

import config as C
from ipm import IPM

RES = 0.25                      # cm per floor-canvas pixel
X0, X1, Y0, Y1 = -40., 160., -100., 100.
TAPE = 1.9; SQ = 2.5


class Floor(object):
    def __init__(self):
        self.w, self.h = int((Y1 - Y0) / RES), int((X1 - X0) / RES)
        self.img = np.full((self.h, self.w, 3), 225, np.uint8)
        self.tape = np.zeros((self.h, self.w), np.uint8)

    def px(self, p):              # world (x fwd, y left) -> canvas (col,row)
        return int(round((Y1 - p[1]) / RES)), int(round((X1 - p[0]) / RES))

    def line(self, a, b):
        cv2.line(self.tape, self.px(a), self.px(b), 255, int(TAPE / RES))
        cv2.line(self.img, self.px(a), self.px(b), (35, 35, 35), int(TAPE / RES))

    def square(self, c):
        a = self.px((c[0] + SQ / 2, c[1] + SQ / 2)); b = self.px((c[0] - SQ / 2, c[1] - SQ / 2))
        cv2.rectangle(self.img, a, b, (70, 165, 60), -1)
        cv2.rectangle(self.tape, a, b, 0, -1)          # squares are not tape in the model mask


class Camera(object):
    def __init__(self, ipm):
        u, v = np.meshgrid(np.arange(C.CAM_W, dtype=np.float32), np.arange(C.CAM_H, dtype=np.float32))
        g = ipm.image_to_ground(np.dstack((u, v)).reshape(-1, 2)).reshape(C.CAM_H, C.CAM_W, 2)
        fin = np.isfinite(g).all(-1); g = np.nan_to_num(g)
        self.g = g.astype(np.float64)
        self.valid = fin & (g[..., 0] > 0) & (g[..., 0] < 120)

    def render(self, floor, x, y, yaw):
        a = math.radians(yaw); c, s = math.cos(a), math.sin(a)
        wx = x + c * self.g[..., 0] - s * self.g[..., 1]
        wy = y + s * self.g[..., 0] + c * self.g[..., 1]
        mx = ((Y1 - wy) / RES).astype(np.float32); my = ((X1 - wx) / RES).astype(np.float32)
        mx[~self.valid] = -1; my[~self.valid] = -1
        frame = cv2.remap(floor.img, mx, my, cv2.INTER_LINEAR, borderValue=(200, 200, 200))
        mask = cv2.remap(floor.tape, mx, my, cv2.INTER_NEAREST, borderValue=0) > 127
        return frame, mask


def scenarios():
    S = {}
    f = Floor(); f.line((-30, 0), (150, 0)); f.line((50, 0), (50, -90)); f.square((50 - 2.6, -2.6))
    S['right_turn'] = (f, lambda x, y, yaw: y < -40 and abs(x - 50) < 4 and abs(yaw + 90) < 25)
    f = Floor(); f.line((-30, 0), (150, 0)); f.line((50, 0), (50, 90)); f.square((50 - 2.6, 2.6))
    S['left_turn'] = (f, lambda x, y, yaw: y > 40 and abs(x - 50) < 4 and abs(yaw - 90) < 25)
    f = Floor(); f.line((-30, 0), (150, 0)); f.line((50, -60), (50, 60)); f.square((50 - 2.6, 2.6)); f.square((50 - 2.6, -2.6))
    S['u_turn'] = (f, lambda x, y, yaw: x < 15 and abs(y) < 4 and abs(abs(yaw) - 180) < 25)
    f = Floor(); f.line((-30, 0), (150, 0)); f.line((50, -60), (50, 60)); f.square((50 + 2.6, -2.6))
    S['straight_marker_past'] = (f, lambda x, y, yaw: x > 110 and abs(y) < 4)
    f = Floor(); f.line((-30, 0), (150, 0)); f.line((50, 0), (50, 60))
    S['straight_unmarked_T'] = (f, lambda x, y, yaw: x > 110 and abs(y) < 4)
    f = Floor(); f.line((-30, 0), (40, 0)); f.line((40, 0), (60, 25)); f.line((60, 25), (150, 25)); f.line((40, 0), (40, -60))
    S['straight_curved_continuation'] = (f, lambda x, y, yaw: x > 110 and abs(y - 25) < 5)
    f = Floor(); f.line((-30, 0), (150, 0)); f.line((40, -30), (40, 45)); f.square((40 - 2.6, 2.6))
    f.line((40, 45), (40, 95)); f.line((40, 45), (150, 45)); f.square((40 + 2.6, 45 - 2.6))
    S['multi_left_right'] = (f, lambda x, y, yaw: x > 100 and abs(y - 45) < 5)
    return S


