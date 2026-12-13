# -------------------------------------------------------------------------
# What this file does:
# Estimates obstacle distance from camera boxes or sonar and tracks when
# the path is blocked or clear. The motor loop uses that state to gate motion.
# -------------------------------------------------------------------------
"""v19 obstacle stop: camera first, sonar as the backup, either one stops the robot.

    camera  best_combined4 class OBSTACLE_CLASS (2 = 'obstacle'), from the SAME inference as the line (no extra model).
            Distance = where the box's bottom edge touches the floor (IPM), minus OBSTACLE_SENSOR_X_CM, minus how far
            the robot drove since the frame was taken (frames are 0.25-0.4 s old when they arrive: ~4-5 cm).
            Only boxes in front of the robot count (OBSTACLE_CORRIDOR_CM to each side), not objects beside the track.
    sonar   the team's sonar, read in its own process (a sonar read busy-waits for the echo: it must not delay the
            40 Hz motor loop). Median of the last 3 valid readings: one bad echo neither stops nor releases.

Rule (ObstacleGuard):
    STOP  when the camera sees an obstacle within OBSTACLE_STOP_CM on OBSTACLE_CAMERA_CONFIRM frames in a row,
          OR the sonar median is within OBSTACLE_STOP_CM. The camera has priority because it knows WHAT it sees and
          where (left/right); when it sees nothing (unknown object, glare, object too close for the view), the sonar
          still stops the robot: one covers the other's failures.
    WAIT  until the obstacle is gone: camera no closer than OBSTACLE_RELEASE_CM for OBSTACLE_CLEAR_FRAMES frames AND
          sonar median beyond OBSTACLE_RELEASE_CM (or no echo = nothing in range), continuously for OBSTACLE_CLEAR_S.
          RELEASE > STOP (hysteresis): an object standing right at the limit does not make the robot creep.
    GO    line following resumes where it stopped (the turn in progress, its votes and the route are kept).
"""
import collections
import importlib
import math
import os
import sys
import time

import numpy as np

import config as C


# ------------------------------------------------------------------------------------------------ camera
import cv2


def red_fraction(frame, box):
    """Fraction of strongly red pixels inside a box (same colour rule as the red stop line, slightly looser)."""
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box[:4]]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return 0.
    hsv = cv2.cvtColor(frame[y0:y1:2, x0:x1:2], cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return float((((hue <= 8) | (hue >= 172)) & (sat >= 100) & (val >= 80)).mean())


def real_object(frame, line_mask, box, floor=None):
    """v20: is this model box a real obstacle? -> (True/False, reason).
    Rejects the RED FINISH TILE: mostly red AND lying flat (in the image much wider than tall). A red object standing
    up (spray can) is taller than wide and stays an obstacle. (A colour test 'object vs floor' was tried and dropped:
    through this camera the floor looks brown-pink and grey / wooden objects differ from it by only 18-34 Lab units,
    so it rejected 58-98 % of test objects. Missing a real obstacle is worse than a false stop.)"""
    x0, y0, x1, y1 = [float(v) for v in box[:4]]
    if red_fraction(frame, box) >= C.OBSTACLE_MAX_RED_FRAC and (x1 - x0) >= C.OBSTACLE_RED_FLAT_RATIO * (y1 - y0):
        return False, 'red tile'
    return True, ''


def camera_obstacle(boxes, ipm, frame_hw=(None, None), frame=None, line_mask=None):
    """Nearest obstacle box in front of the robot -> (x_cm from the IPM origin along the heading, conf, box) or None.
    boxes: [(x0, y0, x1, y1, score)] in camera pixels (640x480, as captured). With frame (+ line mask) the box content
    is checked too (real_object)."""
    h = frame_hw[0] or C.CAM_H
    best = None
    floor = None
    for b in boxes:
        x0, y0, x1, y1, score = [float(v) for v in b[:5]]
        if score < C.OBSTACLE_CONF:
            continue
        if frame is not None and getattr(C, 'OBSTACLE_CHECK_CONTENT', True):
            if not real_object(frame, line_mask, (x0, y0, x1, y1))[0]:
                continue
        if y1 >= h - C.OBSTACLE_EDGE_PX:
            # the object reaches the bottom of the image: its floor contact is below the view = closer than the
            # nearest floor the camera sees. Use that nearest floor point (conservative: counts as very close).
            y1 = h - 1.
        # the bottom edge at 9 points: the wide-angle lens model has no floor position near the image corners (NaN).
        # v19 skipped the whole box then; now the valid points are used (a box is only skipped if none is valid)
        xs = np.linspace(x0, x1, 9)
        g = ipm.image_to_ground(np.c_[xs, np.full(9, y1)])
        g = g[np.isfinite(g).all(1)]
        # v22: the floor projection is only valid below the horizon. A box whose bottom edge is high in the image (an
        # object far away / beyond the field) projects to NEGATIVE distances (row 100: -155 cm, row 40: -173 cm with
        # this lens), which read as 'closer than 10 cm' and stopped the robot for far objects (real run 2026-12-10).
        # Only 0 < x <= OBSTACLE_MAX_RANGE_CM is trusted; a box without such a point is far: ignored.
        # The camera floor projection can fold across the horizon. Discard implausible forward distances.
        g = g[(g[:, 0] > 0.) & (g[:, 0] <= C.OBSTACLE_MAX_RANGE_CM)]
        if not len(g):
            continue
        lat = (float(g[:, 1].min()), float(g[:, 1].max()))
        if lat[1] < -C.OBSTACLE_CORRIDOR_CM or lat[0] > C.OBSTACLE_CORRIDOR_CM:
            continue                                              # beside the robot's path, not in front of it
        x = float(g[:, 0].min())
        if best is None or x < best[0]:
            best = (x, score, (x0, y0, x1, y1))
    return best


# ------------------------------------------------------------------------------------------------ sonar
def _hcsr04_reader():
    """Default reader: HC-SR04 on the Jetson 40-pin header (Jetson.GPIO, BOARD numbering, SONAR_TRIG_PIN /
    SONAR_ECHO_PIN). ECHO is 5 V on an HC-SR04: it needs a voltage divider to 3.3 V on the Jetson.
    If your team's tested sonar code is different, set SONAR_READER instead (see config.py)."""
    if not (C.SONAR_TRIG_PIN and C.SONAR_ECHO_PIN):
        raise RuntimeError('set SONAR_READER (your tested sonar code) or SONAR_TRIG_PIN/SONAR_ECHO_PIN in config.py')
    import Jetson.GPIO as GPIO
    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BOARD)
    GPIO.setup(C.SONAR_TRIG_PIN, GPIO.OUT, initial=GPIO.LOW)
    GPIO.setup(C.SONAR_ECHO_PIN, GPIO.IN)
    time.sleep(0.05)

    def read():
        GPIO.output(C.SONAR_TRIG_PIN, GPIO.HIGH)
        time.sleep(10e-6)
        GPIO.output(C.SONAR_TRIG_PIN, GPIO.LOW)
        t_end = time.perf_counter() + 0.02
        while GPIO.input(C.SONAR_ECHO_PIN) == 0:
            if time.perf_counter() > t_end:
                return None                                       # echo never started: sensor fault
        t0 = time.perf_counter()
        t_end = t0 + 0.03                                         # ~5 m: nothing in range
        while GPIO.input(C.SONAR_ECHO_PIN) == 1:
            if time.perf_counter() > t_end:
                return float('inf')
        return (time.perf_counter() - t0) * 34300. / 2.

    def close():
        GPIO.cleanup([C.SONAR_TRIG_PIN, C.SONAR_ECHO_PIN])
    read.close = close
    return read


# Load the optional team reader by module and function name, or use the built-in GPIO reader.
def load_reader():
    """SONAR_READER = 'module:function' (a .py file in this folder, e.g. 'my_sonar:get_distance') -> that function,
    called with no arguments, returning cm (None / <= 0 = no valid reading). Empty -> the HC-SR04 reader above.
    The module may also define setup() (called once) and cleanup() (called at exit)."""
    spec = getattr(C, 'SONAR_READER', '')
    if not spec:
        return _hcsr04_reader()
    mod_name, fn_name = spec.split(':')
    sys.path.insert(0, C.HERE)
    mod = importlib.import_module(mod_name)
    if hasattr(mod, 'setup'):
        mod.setup()
    fn = getattr(mod, fn_name)
    fn.close = getattr(mod, 'cleanup', lambda: None)
    return fn


# Read sonar separately because waiting for an echo must leave the motor loop free to run.
def sonar_worker(shared, stop):
    """Own process: shared[0] = distance cm (inf = no echo / nothing in range, nan = invalid), shared[1] = time of
    that reading (time.monotonic), shared[2] = 1 running / -1 failed to start, shared[3] = consecutive failures."""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    read = None
    try:
        read = load_reader()
        shared[2] = 1.
        fails = 0
        while not stop.is_set():
            t = time.monotonic()
            try:
                d = read()
            except Exception:
                d = None
            if d is None or (isinstance(d, (int, float)) and not math.isinf(d) and d <= 0):
                fails += 1; d = float('nan')
            else:
                fails = 0; d = float(d)
            with shared.get_lock():
                shared[0] = d; shared[1] = time.monotonic(); shared[3] = fails
            time.sleep(max(0., C.SONAR_PERIOD_S - (time.monotonic() - t)))
    except Exception as e:
        with shared.get_lock():
            shared[2] = -1.
        print('SONAR not available (%s): obstacle stop uses the camera only' % e, flush=True)
    finally:
        if read is not None:
            try: read.close()
            except Exception: pass


# ------------------------------------------------------------------------------------------------ decision
class ObstacleGuard(object):
    """Pure decision logic (no hardware): feed it the camera and sonar every motor period, ask .blocked."""

    def __init__(self):
        self.blocked = False
        self.reason = ''
        self.cam_hits = 0            # consecutive NEW frames with a close obstacle
        self.cam_clear = 0           # consecutive new frames with nothing within RELEASE
        self.cam_seq = None
        self.cam_dist = None         # latest camera distance (cm, from the sensor, latency-corrected)
        self.sonar = collections.deque(maxlen=3)
        self.views = collections.deque(maxlen=3)   # line seen running on ahead, last 3 frames
        self.sonar_t = None
        self.clear_since = None
        self.stopped_at = None

    def camera(self, seq, dist_cm, view_ok=True):
        """One vision frame (seq = frame number): dist_cm of the nearest obstacle in front, None if none.
        view_ok: the line is seen running on >= OBSTACLE_RELEASE_VIEW_CM ahead (nothing fills the view)."""
        if seq == self.cam_seq:
            return
        self.cam_seq = seq; self.cam_dist = dist_cm
        self.views.append(bool(view_ok))
        close = dist_cm is not None and dist_cm <= C.OBSTACLE_STOP_CM
        self.cam_hits = self.cam_hits + 1 if close else 0
        clear = dist_cm is None or dist_cm > C.OBSTACLE_RELEASE_CM
        self.cam_clear = self.cam_clear + 1 if clear else 0

    def sonar_reading(self, d_cm, t):
        """One sonar reading (cm; inf = nothing in range; nan = invalid) taken at time t."""
        if t is None or t == self.sonar_t:
            return
        self.sonar_t = t
        if d_cm is None or math.isnan(d_cm):
            return                                                # invalid echo: ignored, not counted either way
        if not math.isinf(d_cm) and not (C.SONAR_MIN_CM <= d_cm <= C.SONAR_MAX_CM):
            return
        self.sonar.append(d_cm)

    def sonar_dist(self, now):
        """Median of the recent valid readings, None when the sonar is silent/stale (then only the camera counts)."""
        if not self.sonar or self.sonar_t is None or now - self.sonar_t > C.SONAR_STALE_S:
            return None
        return float(np.median(list(self.sonar)))

    # Either sensor can stop motion. Release requires clear camera evidence and a second clearance check.
    def update(self, now):
        s = self.sonar_dist(now)
        cam_close = self.cam_hits >= C.OBSTACLE_CAMERA_CONFIRM
        son_close = s is not None and len(self.sonar) >= min(3, self.sonar.maxlen) and s <= C.OBSTACLE_STOP_CM
        if not self.blocked:
            if cam_close or son_close:
                self.blocked = True; self.stopped_at = now; self.clear_since = None
                self.reason = ('camera %.0f cm' % self.cam_dist) if cam_close else ('sonar %.0f cm' % s)
            return self.blocked
        cam_ok = self.cam_clear >= C.OBSTACLE_CLEAR_FRAMES
        # sonar silent: the camera alone must ALSO see the line going on ahead. An object right in front of the lens can
        # fill the whole view and stop being detected as an object; 'no box' would then look like 'gone'.
        son_ok = (s > C.OBSTACLE_RELEASE_CM) if s is not None else any(self.views)
        if cam_ok and son_ok:
            if self.clear_since is None:
                self.clear_since = now
            if now - self.clear_since >= C.OBSTACLE_CLEAR_S:
                self.blocked = False; self.reason = ''; self.clear_since = None
        else:
            self.clear_since = None
            if self.cam_dist is not None and self.cam_dist <= C.OBSTACLE_RELEASE_CM:
                self.reason = 'camera %.0f cm' % self.cam_dist
            elif s is not None and s <= C.OBSTACLE_RELEASE_CM:
                self.reason = 'sonar %.0f cm' % s
        return self.blocked

    def status(self, now):
        s = self.sonar_dist(now)
        return 'obstacle: %s | camera %s | sonar %s' % (
            ('STOPPED (' + self.reason + ')') if self.blocked else 'clear',
            '-' if self.cam_dist is None else '%.0f cm' % self.cam_dist,
            '-' if s is None else ('no echo' if math.isinf(s) else '%.0f cm' % s))
