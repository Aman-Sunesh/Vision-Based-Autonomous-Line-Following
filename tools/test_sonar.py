# -------------------------------------------------------------------------
# What this file does:
# Runs the sonar worker on the JetBot and prints live distances and
# stop decisions for manual sensor checks.
# -------------------------------------------------------------------------
"""Live sonar check on the robot (motors are not touched):   python3 test_sonar.py [seconds]

Reads the sonar exactly as the runtime does (config.SONAR_READER or the built-in HC-SR04 reader, own process,
every SONAR_PERIOD_S) and prints each reading, the filtered value the stop logic uses, and whether the robot would
STOP. Put your hand / an obstacle in front at 5, 10, 15, 30 cm and check the numbers. Also try the cases where the
sonar is known to be faulty (soft objects, objects at an angle) and note how it reads them."""
import math
import multiprocessing as mp
import sys
import time

import config as C
from obstacle import ObstacleGuard, sonar_worker


def main():
    T = float(sys.argv[1]) if len(sys.argv) > 1 else 30.
    ctx = mp.get_context('spawn')
    shared = ctx.Array('d', [float('nan'), 0., 0., 0.]); stop = ctx.Event()
    p = ctx.Process(target=sonar_worker, args=(shared, stop), daemon=True); p.start()
    g = ObstacleGuard(); t0 = time.monotonic(); last_t = None; n = bad = 0; k = 0
    print('reader:', C.SONAR_READER or 'built-in HC-SR04 (pins %s/%s)' % (C.SONAR_TRIG_PIN, C.SONAR_ECHO_PIN))
    print('stop <= %.0f cm, release > %.0f cm\n' % (C.OBSTACLE_STOP_CM, C.OBSTACLE_RELEASE_CM))
    try:
        while time.monotonic() - t0 < T:
            with shared.get_lock():
                d, t, ok, fails = shared[0], shared[1], shared[2], shared[3]
            if ok < 0:
                print('sonar failed to start (see the message above)'); break
            now = time.monotonic()
            k += 1
            g.camera(k, None, True)                 # no camera in this test: it always reports 'nothing'
            if t > 0 and t != last_t:
                last_t = t; n += 1; bad += math.isnan(d)
                g.sonar_reading(d, t); g.update(now)
                f = g.sonar_dist(now)
                print('%6.2f s  raw %-9s filtered %-9s -> %s' % (
                    now - t0, 'bad' if math.isnan(d) else ('no echo' if math.isinf(d) else '%.1f cm' % d),
                    '-' if f is None else ('no echo' if math.isinf(f) else '%.1f cm' % f),
                    'STOP' if g.blocked else 'go'))
            time.sleep(.01)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set(); p.join(1.)
    if n:
        print('\n%d readings in %.1f s (%.1f Hz), %d bad (%.0f %%)' % (n, time.monotonic() - t0, n / (time.monotonic() - t0), bad, 100. * bad / n))


if __name__ == '__main__':
    main()
