# -------------------------------------------------------------------------
# What this file does:
# Reduces a tape mask to a one-pixel skeleton. The route builders use
# these centerlines to find branches and trace connected segments.
# -------------------------------------------------------------------------
"""Existing OpenCV topology-preserving thinning, extracted from green_plan.py."""
import cv2
import numpy as np
_SKIMAGE_LUT = np.array([
    0, 0, 0, 1, 0, 0, 1, 3, 0, 0, 3, 1, 1, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 3, 0, 3, 3,
    0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 3, 0, 2, 2,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    2, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 3, 0, 2, 0,
    0, 0, 3, 1, 0, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
    3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    2, 3, 1, 3, 0, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    2, 3, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 0, 1, 0, 0, 0, 0, 2, 2, 0, 0, 2, 0, 0, 0], np.uint8)
_PASS_LUTS = (np.isin(_SKIMAGE_LUT, (1, 3)).astype(np.uint8), np.isin(_SKIMAGE_LUT, (2, 3)).astype(np.uint8))
_NEIGHBOUR_WEIGHTS = np.array([[1, 2, 4], [128, 0, 8], [64, 32, 16]], np.float32)


def skeletonize(image):
    full = np.asarray(image, bool).astype(np.uint8)
    out = np.zeros(full.shape, bool)
    x, y, w, h = cv2.boundingRect(full)                    # only the part that has line pixels
    if w == 0:
        return out
    sk = np.ascontiguousarray(full[y:y + h, x:x + w])
    changed = True
    while changed:
        changed = False
        for lut in _PASS_LUTS:
            code = cv2.filter2D(sk, cv2.CV_16S, _NEIGHBOUR_WEIGHTS, borderType=cv2.BORDER_CONSTANT)
            remove = cv2.LUT(code.astype(np.uint8), lut) & sk
            if cv2.countNonZero(remove):
                sk -= remove
                changed = True
    out[y:y + h, x:x + w] = sk > 0
    return out
