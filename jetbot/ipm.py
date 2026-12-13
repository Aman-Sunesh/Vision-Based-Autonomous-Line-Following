# -------------------------------------------------------------------------
# What this file does:
# Maps camera pixels, ground coordinates, and bird’s-eye grid pixels between
# one another. The vision pipeline uses it for masks and detections.
# -------------------------------------------------------------------------
"""Inverse perspective mapping: camera mask -> bird's-eye mask in floor centimetres.

Ground frame: X forward, Y left (cm), origin at the wheel-axle midpoint.
Bird's-eye image: row 0 = BEV_X_MAX_CM (far), last row = BEV_X_MIN_CM (near);
column 0 = +BEV_Y_HALF_CM (left), last column = -BEV_Y_HALF_CM (right).

    ipm = IPM()                       # loads ipm_calib.json, else the rough default camera
    bev = ipm.warp(mask)              # bool (BEV_H, BEV_W)
    pts_cm = ipm.bev_to_ground(pix)   # (N,2) [col,row] -> (N,2) [X,Y]
    pix_img = ipm.ground_to_image(pts_cm)   # for drawing on the camera frame (CAM_W x CAM_H)
"""
import json
import math
import os

import cv2
import numpy as np

import config as C


def default_image_to_ground():
    """Homography camera pixels -> ground cm from the rough pinhole numbers in config (no distortion)."""
    f = (C.CAM_W / 2.) / math.tan(math.radians(C.CAM_HFOV_DEG) / 2.)
    cx, cy = C.CAM_W / 2., C.CAM_H / 2.
    th, h = math.radians(C.CAM_PITCH_DEG), C.CAM_HEIGHT_CM

    def project(X, Y):
        dx = X - C.CAM_X_CM
        z = dx * math.cos(th) + h * math.sin(th)          # along the optical axis
        yd = -dx * math.sin(th) + h * math.cos(th)        # image-down component
        return cx + f * (-Y) / z, cy + f * yd / z

    ground = np.float32([[C.BEV_X_MIN_CM, 10], [C.BEV_X_MIN_CM, -10], [40, 15], [40, -15]])
    image = np.float32([project(X, Y) for X, Y in ground])
    return cv2.getPerspectiveTransform(image, ground)


# Read the measured point pairs first. The nominal camera geometry supports an uncalibrated fallback.
def load_image_to_ground(path=None):
    path = path or C.IPM_CALIB
    if os.path.isfile(path):
        with open(path) as f:
            d = json.load(f)
        H = cv2.getPerspectiveTransform(np.float32(d['image_px']), np.float32(d['ground_cm']))
        return H, 'calibrated'
    return default_image_to_ground(), 'DEFAULT (uncalibrated)'


class IPM(object):
    """Camera px <-> floor cm. With C.UNDISTORT the lens model is applied first (the 4 calibration
    points were clicked on the distorted image, so they are undistorted before fitting the homography)."""

    def __init__(self, calib=None):
        self.K = np.array(C.CAM_K, float); self.D = np.array(C.CAM_D, float)
        self.undistort = bool(getattr(C, 'UNDISTORT', False))
        H, self.source = load_image_to_ground(calib)
        if self.undistort and self.source == 'calibrated':
            with open(calib or C.IPM_CALIB) as f:
                d = json.load(f)
            pu = cv2.undistortPoints(np.float64(d['image_px']).reshape(-1, 1, 2), self.K, self.D, P=self.K)
            H = cv2.getPerspectiveTransform(np.float32(pu.reshape(-1, 2)), np.float32(d['ground_cm']))
            self.source += ' + undistorted'
        else:
            self.undistort = False
        # measured lateral zero (2026-12-07 static check: robot centred by hand on a straight line, the line read
        # +1.95 cm undistorted / +1.45 cm plain): the floor frame's Y=0 must be the robot's physical centreline
        # Shift the lateral origin to the measured axle centerline before building the grid mapping.
        off = C.CAM_Y_OFFSET_CM_UNDIST if self.undistort else C.CAM_Y_OFFSET_CM_PLAIN
        H = np.array([[1., 0., 0.], [0., 1., -off], [0., 0., 1.]]) @ H
        self.H_ug = H                                            # (undistorted) camera px -> ground cm
        self.H_ig = None if self.undistort else H                # plain homography only when no lens model
        self.r_fold = self._fold_radius()
        r = C.BEV_RES_CM
        self.w = int(round(2 * C.BEV_Y_HALF_CM / r))
        self.h = int(round((C.BEV_X_MAX_CM - C.BEV_X_MIN_CM) / r))
        # ground cm -> bird's-eye px: col = (Ymax - Y)/r, row = (Xmax - X)/r
        self.A = np.array([[0., -1. / r, C.BEV_Y_HALF_CM / r],
                           [-1. / r, 0., C.BEV_X_MAX_CM / r],
                           [0., 0., 1.]])
        self._M = {}                                             # per input mask size

    def _fold_radius(self):
        """Ideal-ray radius where the lens polynomial stops increasing: beyond it the model folds back
        (rays there would land on wrong pixels), so those floor points are treated as not visible."""
        k1, k2, _, _, k3 = self.D
        r = np.linspace(0, 3, 3001)
        dr = 1 + 3 * k1 * r ** 2 + 5 * k2 * r ** 4 + 7 * k3 * r ** 6
        bad = np.flatnonzero(dr <= 0.05)
        return float(r[bad[0]]) if len(bad) else 3.

    def image_to_ground(self, px):
        """(N,2) camera px (640x480, distorted as captured) -> (N,2) floor cm. NaN where the lens model is invalid."""
        px = np.asarray(px, np.float64).reshape(-1, 1, 2)
        if not len(px):
            return np.empty((0, 2))
        if self.undistort:
            u = cv2.undistortPoints(px, self.K, self.D, P=self.K)
            back = self.ground_to_image(cv2.perspectiveTransform(u, self.H_ug).reshape(-1, 2))
            g = cv2.perspectiveTransform(u, self.H_ug).reshape(-1, 2)
            g[np.hypot(*(back - px.reshape(-1, 2)).T) > 2.] = np.nan   # undistortion did not converge
            return g
        return cv2.perspectiveTransform(px, self.H_ig).reshape(-1, 2)

    def ground_to_image(self, pts):
        """(N,2) floor cm -> (N,2) camera px as captured (distorted). NaN where not visible through the lens model."""
        pts = np.asarray(pts, float).reshape(-1, 1, 2)
        if not len(pts):
            return np.empty((0, 2))
        u = cv2.perspectiveTransform(pts, np.linalg.inv(self.H_ug)).reshape(-1, 2)
        if not self.undistort:
            return u
        n = cv2.undistortPoints(u.reshape(-1, 1, 2), self.K, None).reshape(-1, 2)      # ideal normalised rays
        d, _ = cv2.projectPoints(np.column_stack((n, np.ones(len(n)))).reshape(-1, 1, 3),
                                 np.zeros(3), np.zeros(3), self.K, self.D)
        d = d.reshape(-1, 2)
        # the homography is only valid in front of the camera (positive depth) and inside the lens model
        Hi = np.linalg.inv(self.H_ug)                    # homogeneous scale sign is arbitrary: compare with a point ahead
        w = (Hi @ np.column_stack((pts.reshape(-1, 2), np.ones(len(n)))).T)[2] * np.sign((Hi @ [30., 0., 1.])[2])
        d[(np.hypot(n[:, 0], n[:, 1]) >= self.r_fold) | (w <= 0)] = np.nan
        return d

    def _matrix(self, shape):
        """Plain-homography warp matrix (only without the lens model)."""
        key = shape[:2]
        if key not in self._M:
            S = np.diag([C.CAM_W / float(shape[1]), C.CAM_H / float(shape[0]), 1.])   # mask px -> camera px
            self._M[key] = self.A @ self.H_ig @ S
        return self._M[key]

    # Cache the map for each input resolution so repeatedly warping a frame is inexpensive.
    def _maps(self, shape):
        """remap tables: bird's-eye px -> mask px (through ground cm and the lens model)."""
        key = ('map',) + tuple(shape[:2])
        if key not in self._M:
            cols, rows = np.meshgrid(np.arange(self.w), np.arange(self.h))
            p = self.ground_to_image(self.bev_to_ground(np.column_stack((cols.ravel(), rows.ravel()))))
            p[~np.isfinite(p)] = -1e4                       # not visible -> outside the mask (old numpy: no nan=)
            mx = (p[:, 0] * shape[1] / float(C.CAM_W)).reshape(self.h, self.w).astype(np.float32)
            my = (p[:, 1] * shape[0] / float(C.CAM_H)).reshape(self.h, self.w).astype(np.float32)
            self._M[key] = (mx, my)
        return self._M[key]

    def warp_image(self, img, interp=cv2.INTER_LINEAR):
        """Any camera-aligned image (mask, colour frame, any size) -> bird's-eye view."""
        if self.undistort:
            mx, my = self._maps(img.shape)
            return cv2.remap(img, mx, my, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return cv2.warpPerspective(img, self._matrix(img.shape), (self.w, self.h), flags=interp, borderValue=0)

    def warp(self, mask):
        return self.warp_image(mask.astype(np.uint8) * 255) >= 128

    def bev_to_ground(self, pix):
        pix = np.asarray(pix, float).reshape(-1, 2)
        r = C.BEV_RES_CM
        return np.column_stack((C.BEV_X_MAX_CM - pix[:, 1] * r, C.BEV_Y_HALF_CM - pix[:, 0] * r))

    def ground_to_bev(self, pts):
        pts = np.asarray(pts, float).reshape(-1, 2)
        r = C.BEV_RES_CM
        return np.column_stack(((C.BEV_Y_HALF_CM - pts[:, 1]) / r, (C.BEV_X_MAX_CM - pts[:, 0]) / r))
