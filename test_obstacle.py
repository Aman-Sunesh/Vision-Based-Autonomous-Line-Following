# -------------------------------------------------------------------------
# What this file does:
# Feeds simulated readings and camera boxes through obstacle logic to
# check confirmation, release, and distance filtering without hardware.
# -------------------------------------------------------------------------
"""v19 obstacle-stop logic tests (no hardware): python3 test_obstacle.py"""
import math
import numpy as np
import config as C
from obstacle import ObstacleGuard, camera_obstacle


def run(events, T=6., dt=0.025):
    """events(t) -> (cam_dist or None, view_ok, sonar or None); camera frames every 0.15 s, sonar every 0.06 s.
    Returns the list of (t, blocked)."""
    g = ObstacleGuard(); out = []; seq = 0; t = 0.; next_cam = 0.; next_son = 0.
    while t < T:
        cam, view, son = events(t)
        if t >= next_cam:
            seq += 1; g.camera(seq, cam, view); next_cam += .15
        if t >= next_son:
            if son is not None:
                g.sonar_reading(son, t)
            next_son += .06
        out.append((t, g.update(t))); t += dt
    return out, g


def first(out, val, after=0.):
    for t, b in out:
        if t >= after and b == val:
            return t
    return None


def test_camera_stop_and_release():
    # object seen at 8 cm from t=1 to t=3, sonar sees nothing (no echo)
    ev = lambda t: ((8. if 1 <= t < 3 else None), True, math.inf)
    out, _ = run(ev)
    ts = first(out, True); tr = first(out, False, after=ts)
    assert ts is not None and 1.15 <= ts <= 1.5, ts          # 2 frames to confirm
    assert tr is not None and 3. + C.OBSTACLE_CLEAR_S <= tr <= 3. + C.OBSTACLE_CLEAR_S + .7, tr


def test_one_false_box_does_not_stop():
    ev = lambda t: ((6. if 1.0 <= t < 1.12 else None), True, math.inf)   # a single frame
    out, _ = run(ev)
    assert first(out, True) is None


def test_far_object_does_not_stop():
    ev = lambda t: (25., True, 25.)
    out, _ = run(ev)
    assert first(out, True) is None


def test_sonar_backs_up_camera():
    # camera never sees it (unknown object), sonar does
    ev = lambda t: (None, True, (7. if 1 <= t < 3 else math.inf))
    out, _ = run(ev)
    ts = first(out, True)
    assert ts is not None and 1. <= ts <= 1.3, ts               # median of 3 readings
    assert first(out, False, after=ts) >= 3. + C.OBSTACLE_CLEAR_S


def test_sonar_glitch_ignored():
    # one bad echo of 3 cm every 2 s
    ev = lambda t: (None, True, (3. if abs(t % 2. - 1.) < .012 else 80.))
    out, _ = run(ev)
    assert first(out, True) is None


def test_camera_priority_sonar_noise_cannot_release():
    # object stays; camera sees it at 9 cm; the sonar intermittently reports far (faulty) -> must stay stopped
    ev = lambda t: (9., True, (math.inf if int(t * 10) % 2 else 9.))
    out, _ = run(ev)
    ts = first(out, True)
    assert ts is not None and first(out, False, after=ts) is None


def test_silent_sonar_and_object_filling_view_stays_stopped():
    # stopped by camera, then the object fills the view: no box any more, line not visible, sonar dead
    ev = lambda t: ((8. if t < 1.5 else None), (t < 1.0), None)
    out, _ = run(ev)
    ts = first(out, True)
    assert ts is not None and first(out, False, after=ts) is None


def test_hysteresis_object_at_limit():
    # object at 12 cm (between STOP 10 and RELEASE 14) after a stop: stays stopped
    ev = lambda t: ((8. if t < 1.5 else 12.), True, None)
    out, _ = run(ev)
    ts = first(out, True)
    assert ts is not None and first(out, False, after=ts) is None


class _FakeIPM(object):
    """image row -> floor x like this robot's calibration (bottom 9.1 cm, row 300 = 15.5 cm); column -> lateral."""
    def image_to_ground(self, px):
        px = np.asarray(px, float)
        rows = np.array([479, 440, 400, 360, 300, 240]); xs = np.array([9.1, 10.3, 11.6, 12.9, 15.5, 19.3])
        x = np.interp(-px[:, 1], -rows, xs)
        y = -(px[:, 0] - 320.) / 320. * x * 1.7
        return np.c_[x, y]


def test_camera_geometry():
    ipm = _FakeIPM()
    near = camera_obstacle([(280, 200, 360, 300, .8)], ipm)
    assert near is not None and abs(near[0] - 15.5) < .2
    assert camera_obstacle([(280, 200, 360, 300, .3)], ipm) is None             # low confidence
    assert camera_obstacle([(0, 200, 40, 300, .9)], ipm) is None                # far to the left of the path
    cut = camera_obstacle([(250, 100, 400, 479, .9)], ipm)                      # reaches the image bottom
    assert cut is not None and cut[0] < 9.5
    two = camera_obstacle([(280, 200, 360, 240, .9), (280, 200, 360, 300, .9)], ipm)
    assert abs(two[0] - 15.5) < .2                                              # the nearer one


def test_far_box_with_real_calibration():
    # v22: real IPM of this robot. Boxes whose bottom edge is high in the image project to negative floor distances;
    # they must NOT count as close. A box at the image's lower half (an obstacle ~10 cm ahead) must.
    from ipm import IPM
    ipm = IPM()
    for y1 in (0, 40, 60, 80, 100):
        for x0, x1 in ((40, 200), (250, 390), (440, 600), (0, 640)):
            o = camera_obstacle([(x0, max(0, y1 - 60), x1, y1, .9)], ipm)
            assert o is None or o[0] > 30., (y1, x0, x1, o)          # far (or ignored), never 'close'
    near = camera_obstacle([(260, 180, 380, 300, .9)], ipm)
    assert near is not None and 13. < near[0] < 18., near            # bottom at row 300 = ~15.5 cm
    near = camera_obstacle([(200, 250, 440, 479, .9)], ipm)
    assert near is not None and near[0] < 10., near                  # reaching the image bottom = very close


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_'):
            fn(); print('PASS', name)
