# -------------------------------------------------------------------------
# What this file does:
# Takes four image points and their measured floor coordinates. Writes the
# calibration JSON read by IPM and a local bird’s-eye preview for inspection.
# -------------------------------------------------------------------------
"""One-time IPM calibration from one camera frame of a known floor rectangle.

1. Put the robot on the floor. Tape (or lay paper of known size) a rectangle in front of it.
2. Measure each corner's ground position in cm: X forward from the wheel-axle midpoint, Y left (+) / right (-).
3. Save one camera frame (640x480), e.g. a preview.jpg from the runtime (preview JPEG = camera frame + overlay;
   a clean frame is better: python3 calibrate_ipm.py --grab frame.jpg on the robot).
4. Give the 4 corners' pixel positions, in the same order as the ground points:

   python3 calibrate_ipm.py --image frame.jpg --click        # click a point, then type its X,Y cm in the terminal
   python3 calibrate_ipm.py --image frame.jpg --click --ground "15,10 15,-10 35,10 35,-10"
   python3 calibrate_ipm.py --image frame.jpg --pixels "200,400 440,400 250,250 390,250" --ground "15,10 15,-10 35,10 35,-10"

Writes ipm_calib.json and ipm_check.jpg (bird's-eye view of the frame: the rectangle must look rectangular
with the right size, and straight tape must look straight and parallel).
"""
import argparse
import json

import cv2
import numpy as np

import config as C


def pairs(text):
    return [[float(v) for v in p.split(',')] for p in text.split()]


WIN = 'click 4 floor points (Esc aborts)'


def click(img, ask=False):
    """Collect 4 clicks (no terminal input inside the GUI callback: that freezes the window on macOS),
    then close the window and ask for each point's floor position in the terminal."""
    pts = []

    def cb(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append([float(x), float(y)])
            cv2.circle(img, (x, y), 4, (0, 0, 255), -1)
            cv2.putText(img, str(len(pts)), (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255), 2)
    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, cb)
    while len(pts) < 4:
        cv2.imshow(WIN, img)
        if cv2.waitKey(30) == 27:
            break
    cv2.imshow(WIN, img); cv2.waitKey(300)
    cv2.destroyAllWindows()
    for _ in range(5):
        cv2.waitKey(1)                     # let macOS actually close the window
    cv2.imwrite('ipm_clicks.jpg', img)
    ground = []
    if ask and len(pts) == 4:
        print('Clicked points are numbered in ipm_clicks.jpg. Enter floor X,Y in cm '
              '(X forward from the axle, Y left +, right -).')
        for i, (x, y) in enumerate(pts, 1):
            while True:
                t = input('  point %d at pixel (%d,%d): ' % (i, x, y))
                try:
                    v = [float(u) for u in t.replace(' ', '').split(',')]
                    if len(v) == 2:
                        ground.append(v); break
                except ValueError:
                    pass
                print('    type two numbers like 20,-1.5')
    return pts, ground


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--grab', help='Save one robot camera frame to this path and exit')
    ap.add_argument('--image')
    ap.add_argument('--pixels', help='"u,v u,v u,v u,v" in 640x480 camera pixels')
    ap.add_argument('--click', action='store_true')
    ap.add_argument('--ground', help='"X,Y X,Y X,Y X,Y" in cm')
    ap.add_argument('--out', default=C.IPM_CALIB)
    a = ap.parse_args()
    if a.grab:
        from camera import Camera
        cam = Camera()
        try:
            for _ in range(20):                      # let exposure settle
                item = cam.newest(after=0 if _ == 0 else item[2], timeout=2.)
            cv2.imwrite(a.grab, item[0]); print('saved', a.grab)
        finally:
            cam.close()
        return
    if not (a.image and (a.click or (a.ground and a.pixels))):
        ap.error('need --image and either --click (asks cm per point if --ground omitted) or --pixels + --ground')
    img = cv2.imread(a.image)
    if img is None:
        ap.error('cannot read ' + a.image)
    if img.shape[:2] != (C.CAM_H, C.CAM_W):
        img = cv2.resize(img, (C.CAM_W, C.CAM_H))
    if a.click:
        px, asked = click(img.copy(), ask=not a.ground)
        gr = pairs(a.ground) if a.ground else asked
    else:
        px, gr = pairs(a.pixels), pairs(a.ground)
    # Keep the image and floor points in the same order so each pair refers to one corner.
    if len(px) != 4 or len(gr) != 4:
        ap.error('need exactly 4 pixel and 4 ground points')
    with open(a.out, 'w') as f:
        json.dump({'image_px': px, 'ground_cm': gr, 'image_size': [C.CAM_W, C.CAM_H]}, f, indent=1)
    print('wrote', a.out)
    from ipm import IPM
    ipm = IPM(a.out)
    bev = ipm.warp_image(img)
    bev = cv2.resize(bev, (ipm.w * 4, ipm.h * 4), interpolation=cv2.INTER_NEAREST)
    for X, Y in gr:
        c, r = ipm.ground_to_bev([[X, Y]])[0] * 4
        cv2.circle(bev, (int(c), int(r)), 5, (0, 0, 255), -1)
    cv2.imwrite('ipm_check.jpg', bev); print('wrote ipm_check.jpg (4 px = %.2f cm)' % C.BEV_RES_CM)


if __name__ == '__main__':
    main()
