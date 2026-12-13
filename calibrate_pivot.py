# -------------------------------------------------------------------------
# What this file does:
# Runs a measured wheel pivot or spin on the JetBot and reports the results
# used to calibrate command-based odometry and rotation in config.py.
# -------------------------------------------------------------------------
"""Pivot test: measures ODOM_GAIN_LEFT / ODOM_GAIN_RIGHT (real wheel speed / speed model) for config.py.

Close the runtime first (only one program may drive the motors). Put the robot on the floor with a piece of tape
or a pen mark showing the direction it points. Then, in a JupyterLab terminal:

    python3 calibrate_pivot.py right      # left wheel stopped, right wheel drives: robot turns LEFT
    python3 calibrate_pivot.py left       # right wheel stopped, left wheel drives: robot turns RIGHT
    python3 calibrate_pivot.py spin       # v14: rotate IN PLACE (one wheel forward, one back) at SPIN_MOTOR

The robot pivots until its odometry says it has turned 360 deg, then stops. Look at where it points now:
  * exactly back at the mark                 -> gain 1.00
  * short of the mark by X deg (turned less)  -> gain = (360 - X) / 360   e.g. 40 deg short -> 0.89
  * past the mark by X deg (turned more)      -> gain = (360 + X) / 360
Run each side twice and average. Put the results in config.py (ODOM_GAIN_RIGHT from 'right', ODOM_GAIN_LEFT from
'left'). Re-check after a battery change: the gains drift with battery voltage.
'spin' (the most important one for v14, which turns in place at marked junctions): the value is SPIN_YAW_GAIN, e.g.
the robot really turned 400 deg while odometry said 360 -> SPIN_YAW_GAIN = 400 / 360 = 1.11.
Measure 'spin' with ODOM_GAIN_LEFT/RIGHT already set to their final values (the script keeps them for 'spin').
"""
import sys
import time

import config as C
from hardware import Motors
from messages import Command


def main():
    side = (sys.argv[1] if len(sys.argv) > 1 else '').lower()
    if side not in ('left', 'right', 'spin'):
        print(__doc__); return
    # This calibration constructs a real JetBot and commands its wheels.
    from jetbot import Robot
    robot = Robot()
    m = Motors(robot)
    if side == 'spin':
        o = C.SPIN_MOTOR
        cmd = Command(-o, o, 'FOLLOW')
        kick = Command(-C.SPIN_KICK_MOTOR, C.SPIN_KICK_MOTOR, 'FOLLOW')     # same start kick as the runtime
        print('rotating in place (left back, right forward) at %.3f ... (Ctrl-C stops)' % o)
    else:
        # the gain being measured must not be applied while measuring it
        C.ODOM_GAIN_LEFT = C.ODOM_GAIN_RIGHT = 1.0
        o = C.TURN_OUTER_MOTOR
        cmd = Command(0., o, 'FOLLOW') if side == 'right' else Command(o, 0., 'FOLLOW')
        print('pivoting on the %s wheel at %.3f ... (Ctrl-C stops)' % ('left' if side == 'right' else 'right', o))
    t0 = time.monotonic(); y0 = None
    try:
        while True:
            k = side == 'spin' and time.monotonic() - t0 < getattr(C, 'SPIN_KICK_S', 0.)
            m.apply(kick if k else cmd, allowed=True)
            if y0 is None:
                y0 = m.yaw_deg
            turned = abs(m.yaw_deg - y0)
            if turned >= 360. or time.monotonic() - t0 > 20.:
                break
            time.sleep(C.CONTROL_PERIOD_S)
    finally:
        m.apply(Command(), allowed=False); m.stop()
    print('odometry turned %.1f deg in %.1f s. Now measure the REAL angle and compute the gain (see top of file).'
          % (abs(m.yaw_deg - y0), time.monotonic() - t0))


if __name__ == '__main__':
    main()
