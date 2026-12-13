# -------------------------------------------------------------------------
# What this file does:
# Finds a wide red stop marking near the bottom of a camera frame and
# returns its box for preview and the stop latch in runtime.py.
# -------------------------------------------------------------------------
"""Red stop line: a wide, horizontal red band near the bottom of the image (teammate's rule from main).

    detect_red(frame) -> True / False          (as run in main)
    find_red_line(frame) -> (x1, y1, x2, y2) in frame pixels, or None
"""
import math

import cv2
import numpy as np


def find_red_line(frame):
    H, W = frame.shape[:2]

    # 1. Only examine the bottom 35% of the image
    bottom_start = int(H * 0.65)
    bottom_region = frame[bottom_start:H, :]

    # Convert to HSV
    # Red wraps around the HSV hue scale, so two hue ranges contribute to the mask.
    hsv = cv2.cvtColor(bottom_region, cv2.COLOR_BGR2HSV)

    # Strict red colour ranges
    lower_red1 = np.array([0, 120, 100])
    upper_red1 = np.array([8, 255, 255])

    lower_red2 = np.array([172, 120, 100])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

    red_mask = mask1 | mask2

    # Remove noise
    kernel = np.ones((3, 3), np.uint8)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)

    # Find red contours ([-2]: works with OpenCV 3 and 4)
    contours = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < 300:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        # 2. Must be sufficiently wide
        if w < 0.35 * W:
            continue

        # 3. Must be a horizontal shape
        if w < 2.5 * h:
            continue

        # 4. Must be near the bottom of the FULL image
        center_y = bottom_start + y + h / 2.0

        if center_y < 0.78 * H:
            continue

        # 5. Check actual orientation using contour points
        points = contour.reshape(-1, 2).astype(np.float32)

        vx, vy, _, _ = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01)

        angle = abs(math.degrees(math.atan2(float(vy[0]), float(vx[0]))))

        # Normalize angle to 0-90 degrees
        angle = min(angle, 180 - angle)

        if angle <= 10:
            return (int(x), int(bottom_start + y), int(x + w), int(bottom_start + y + h))

    return None


def detect_red(frame):
    return find_red_line(frame) is not None
