# -------------------------------------------------------------------------
# What this file does:
# Uses nearby thin, dark pixels in the floor image to repair small holes
# in the model’s tape mask before the planner builds its graph.
# -------------------------------------------------------------------------
"""Classical hole fill for the model's line mask, in the bird's-eye view.

The model decides WHAT is track; dark tape next to it completes the shape. The model leaves junction
centres and stub roots out of its mask even when it is confident (P-02), so the planner sees broken junctions.
  thin dark = black-hat of the bird's-eye grey image (kernel 5 cm: wider shadows do not respond),
              opened at 0.8 cm (tile seams are thinner), green-marker colour removed.
  fill      = the model mask grown INSIDE thin dark only, at most HOLE_FILL_CM from the model mask
              (geodesic growth, so a dark line elsewhere that does not touch the model's tape is never added).
"""
import cv2
import numpy as np

import config as C

_K = {}


def _kernels():
    if not _K:
        r = C.BEV_RES_CM
        px = lambda cm: max(1, int(round(cm / r)))
        _K['bh'] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px(5.) | 1, px(5.) | 1))
        _K['open'] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px(.8) | 1, px(.8) | 1))
        _K['green'] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px(.5) + 1, 2 * px(.5) + 1))
        _K['steps'] = px(C.HOLE_FILL_CM)
    return _K


_VIS = {}


def _vis(shape, ipm):
    """Bird's-eye mask of the camera's field of view (constant: computed once per image size)."""
    key = (shape, id(ipm))
    if key not in _VIS:
        _VIS[key] = ipm.warp_image(np.full(shape, 255, np.uint8)) >= 128
    return _VIS[key]


def thin_dark(frame_small, ipm, green_bev=None):
    """Bird's-eye bool mask of thin dark structures (tape candidates) from a camera frame (any size).
    green_bev: the green-colour bird's-eye mask if already computed for this frame (markers.green_color_bev)."""
    k = _kernels()
    g = ipm.warp_image(cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY))
    vis = _vis(frame_small.shape[:2], ipm)
    if vis.any():
        g[~vis] = int(np.median(g[vis]))          # outside the view = floor, so the view border is not "dark"
    t = (cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, k['bh']) >= C.HOLE_FILL_BLACKHAT).astype(np.uint8)
    green = green_bev if green_bev is not None else \
        ipm.warp_image(cv2.inRange(cv2.cvtColor(frame_small, cv2.COLOR_BGR2HSV), C.GREEN_HSV_LO, C.GREEN_HSV_HI)) >= 128
    t[cv2.dilate(green.astype(np.uint8), k['green']) > 0] = 0
    t = cv2.morphologyEx(t, cv2.MORPH_OPEN, k['open'])
    return (t > 0) & vis


def fill(bev, frame, ipm, small=None, green_bev=None):
    """bev: model mask in the bird's-eye view (bool). Returns bev plus the tape that completes it.
    small / green_bev: the frame already resized to LF_PROC and its green bird's-eye mask (shared with markers)."""
    if frame is None or not bev.any():
        return bev
    if small is None:
        small = cv2.resize(frame, (C.LF_PROC_W, C.LF_PROC_H), interpolation=cv2.INTER_AREA)
    # Limit growth to dark candidates attached to the existing model mask.
    allowed = (thin_dark(small, ipm, green_bev) | bev).astype(np.uint8)
    cur = bev.astype(np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    for _ in range(_kernels()['steps']):
        nxt = cv2.dilate(cur, k3) & allowed
        if np.array_equal(nxt, cur):
            break
        cur = nxt
    return cur > 0
