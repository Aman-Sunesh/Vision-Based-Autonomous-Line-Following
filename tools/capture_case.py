# -------------------------------------------------------------------------
# What this file does:
# Captures one JetBot frame and runs TensorRT inference on it. Writes a
# local case folder with the frame, masks, detections, and a preview.
# -------------------------------------------------------------------------
"""Save one labelled test frame + what the model sees, for offline replay of turn logic.
    python3 capture_case.py right_turn        -> cases/right_turn/{frame.jpg,overlay.jpg,bev.png,detections.json}
"""
import json
import os
import sys
import time

import cv2
import numpy as np

import config as C
from camera import Camera
from perception import load_model
from ipm import IPM


def main():
    name = sys.argv[1]
    out = os.path.join(C.HERE, 'cases', name)
    os.makedirs(out, exist_ok=True)
    # Store the model inputs separately so a local replay can skip inference entirely.
    model = load_model('tensorrt'); ipm = IPM()
    cam = Camera()
    try:
        n = 0
        for _ in range(15):                                   # settle exposure
            frame, t, n = cam.newest(after=n, timeout=2.)
    finally:
        cam.close()
    mask, conf = model(frame)
    small = cv2.resize(mask.astype(np.uint8) * 255, (C.LF_PROC_W, C.LF_PROC_H), interpolation=cv2.INTER_AREA) >= 128
    bev = ipm.warp(small)
    cv2.imwrite(os.path.join(out, 'frame.jpg'), frame)
    cv2.imwrite(os.path.join(out, 'mask.png'), mask.astype(np.uint8) * 255)
    cv2.imwrite(os.path.join(out, 'bev.png'), bev.astype(np.uint8) * 255)

    def ground(b):                                            # box bottom-centre on the floor
        g = ipm.image_to_ground([[(b[0] + b[2]) / 2., b[3]]])[0]
        return np.round(g, 1).tolist() if np.all(np.isfinite(g)) else None
    det = dict(case=name, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), line_conf=conf,
               green=[dict(box=list(b[:4]), score=b[4], floor_cm=ground(b)) for b in model.green_boxes],
               junction=[dict(box=list(b[:4]), score=b[4], floor_cm=ground(b)) for b in model.junction_boxes])
    with open(os.path.join(out, 'detections.json'), 'w') as f:
        json.dump(det, f, indent=1)
    ov = frame.copy()
    ov[mask] = (ov[mask] * .6 + np.array([255, 160, 0]) * .4).astype(np.uint8)
    for b in model.green_boxes:
        cv2.rectangle(ov, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 2)
    for b in model.junction_boxes:
        cv2.drawMarker(ov, (int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 16, 2)
    z = 3; ins = cv2.resize(np.dstack([bev * 255] * 3).astype(np.uint8), (bev.shape[1] * z, bev.shape[0] * z),
                            interpolation=cv2.INTER_NEAREST)
    ov[:ins.shape[0], ov.shape[1] - ins.shape[1]:] = ins
    cv2.imwrite(os.path.join(out, 'overlay.jpg'), ov)
    print(json.dumps(det, indent=1))


if __name__ == '__main__':
    main()
