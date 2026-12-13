# -------------------------------------------------------------------------
# What this file does:
# Projects model detections and optional color matches onto the floor.
# Gives the planner square positions and possible junction centers.
# -------------------------------------------------------------------------
"""Green squares and model junction boxes in the floor frame (cm)."""
import cv2
import numpy as np

import config as C


def box_ground_centre(ipm, a, b, c, d):
    """Floor centre (cm) of a flat object from its image box: the mean of the floor points under the box's top-edge
    and bottom-edge midpoints. The image-box CENTRE is not the floor centre: perspective squeezes the far half, so it
    lands ~0.5 cm short for a 6 cm junction box (an early turn). Top and bottom edges map to the far and near edges."""
    g = ipm.image_to_ground([[(a + c) / 2., b], [(a + c) / 2., d]])
    if np.all(np.isfinite(g)):
        return g.mean(axis=0)
    return ipm.image_to_ground([[(a + c) / 2., (b + d) / 2.]])[0]


def green_floor(frame, model_boxes, ipm, color_bev=None):
    """Marker centres in cm: model boxes (projected centre) + HSV colour blobs warped to the floor."""
    out = []
    for a, b, c, d, s in model_boxes:
        if s >= C.GREEN_MODEL_CONF:
            p = box_ground_centre(ipm, a, b, c, d)
            if np.all(np.isfinite(p)):
                out.append(np.array(p, float))
    # Color contours can recover green squares when the segmentation model missed them.
    if frame is not None or color_bev is not None:
        bev = color_bev if color_bev is not None else green_color_bev(frame, ipm)
        n, lab, st, cen = cv2.connectedComponentsWithStats(bev.astype(np.uint8), connectivity=8)
        for i in range(1, n):
            if st[i, 4] * C.BEV_RES_CM ** 2 >= C.GREEN_MIN_AREA_CM2:
                p = ipm.bev_to_ground([cen[i]])[0]
                if not any(np.linalg.norm(p - q) < 3. for q in out):
                    out.append(p)
    return out


def green_color_bev(frame, ipm, small=None):
    """Bird's-eye mask of green-square colour (HSV) from a camera frame (or the frame already resized to LF_PROC)."""
    if small is None:
        small = cv2.resize(frame, (C.LF_PROC_W, C.LF_PROC_H), interpolation=cv2.INTER_AREA)
    g = cv2.inRange(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), C.GREEN_HSV_LO, C.GREEN_HSV_HI)
    return ipm.warp_image(g) >= 128


def junction_boxes_floor(boxes, ipm):
    out = []
    for a, b, c, d, s in boxes:
        if s >= C.JUNCTION_MODEL_CONF:
            # image-box centre kept for junction boxes: the planner's junction clustering was tuned on it (replay_rt
            # straight_3 regresses with the floor centre); the turn executor refines the junction from many frames
            p = ipm.image_to_ground([[(a + c) / 2., (b + d) / 2.]])[0]
            if np.all(np.isfinite(p)) and C.BEV_X_MIN_CM - 6 <= p[0] <= C.BEV_X_MAX_CM and abs(p[1]) <= C.BEV_Y_HALF_CM:
                out.append(np.array(p, float))
    return out
