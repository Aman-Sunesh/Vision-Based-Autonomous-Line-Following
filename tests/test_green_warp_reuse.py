# -------------------------------------------------------------------------
# What this file does:
# Checks that the shared green-mask warp gives the same pixels as
# separate warps, then times both using a local or synthetic image.
# -------------------------------------------------------------------------
"""Confirm that sharing the green BEV mask preserves exact pixels and saves work."""
import os
import time

import cv2
import numpy as np

import config as C
import holefill
from ipm import IPM
from markers import green_color_bev


def main():
    path = os.path.join(C.HERE, 'frame.jpg')
    frame = cv2.imread(path) if os.path.isfile(path) else None
    # Build a synthetic frame when the optional local camera fixture is absent.
    if frame is None:
        frame = np.full((C.CAM_H, C.CAM_W, 3), 220, np.uint8)
        cv2.rectangle(frame, (290, 200), (330, 240), (0, 180, 0), -1)
        cv2.line(frame, (320, 240), (320, 470), (15, 15, 15), 14)
    ipm = IPM()

    old = None
    new = None
    for _ in range(2):
        old_small = cv2.resize(frame, (C.LF_PROC_W, C.LF_PROC_H), interpolation=cv2.INTER_AREA)
        old_cbev = green_color_bev(frame, ipm)
        old_dark = holefill.thin_dark(old_small, ipm)
        new_small = cv2.resize(frame, (C.LF_PROC_W, C.LF_PROC_H), interpolation=cv2.INTER_AREA)
        new_cbev = green_color_bev(frame, ipm, new_small)
        new_dark = holefill.thin_dark(new_small, ipm, new_cbev)
        assert np.array_equal(old_cbev, new_cbev)
        assert np.array_equal(old_dark, new_dark)
        old, new = (old_cbev, old_dark), (new_cbev, new_dark)

    def bench(reuse, n=12):
        start = time.perf_counter()
        for _ in range(n):
            small = cv2.resize(frame, (C.LF_PROC_W, C.LF_PROC_H), interpolation=cv2.INTER_AREA)
            if reuse:
                green = green_color_bev(frame, ipm, small)
                holefill.thin_dark(small, ipm, green)
            else:
                green_color_bev(frame, ipm)
                holefill.thin_dark(small, ipm)
        return 1000. * (time.perf_counter() - start) / n

    before, after = bench(False), bench(True)
    print('PASS exact green/dark mask equality; color path %.2f -> %.2f ms (%.1f%% saved)' %
          (before, after, 100. * (before - after) / max(before, 1e-9)))


if __name__ == '__main__':
    main()
