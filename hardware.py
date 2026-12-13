# -------------------------------------------------------------------------
# What this file does:
# Applies authorized wheel commands to JetBot or records them in offline
# mode. Estimates pose and speed from the commands actually sent.
# -------------------------------------------------------------------------
"""Motors: the only place wheel commands reach the robot. One safety limit, plus dead-reckoning odometry
from the commands actually sent (speed fit per wheel, differential drive):

    motors = Motors(Robot())    # or Motors(None) offline: commands are recorded, nothing moves
    motors.apply(command, allowed=True)
    motors.odometer_cm          # forward distance driven so far: mean of the two wheel speeds x time
    motors.yaw_deg              # heading change so far, + = left (counter-clockwise):
                                #   (right wheel speed - left wheel speed) / WHEEL_BASE_CM x time
    motors.odometer_at(t)       # odometer_cm at time t (time.monotonic()), from a short history
    motors.yaw_at(t)            # yaw_deg at time t
"""
import collections
import math
import time

import numpy as np

import config as C


def command_to_speed(command):
    """Wheel command -> wheel speed in cm/s (measured fit)."""
    if abs(command) < C.MIN_COMMAND:
        return 0.0
    return float(np.sign(command) * np.polyval(C.SPEED_POLY_COEFFS, abs(command)))


# Build a lookup table for the inverse of the measured motor-speed fit.
_COMMANDS = np.linspace(C.MIN_COMMAND, C.MAX_COMMAND, 501)
_SPEEDS = np.array([command_to_speed(c) for c in _COMMANDS])


def speed_to_command(speed):
    """Wheel speed in cm/s -> wheel command."""
    if speed == 0:
        return 0.0
    return float(np.sign(speed) * np.interp(abs(speed), _SPEEDS, _COMMANDS))


class Motors(object):
    def __init__(self, robot=None):
        self.robot = robot
        self.last = (0.0, 0.0)       # command actually sent
        self.last_t = None
        self.odometer_cm = 0.0
        self.yaw_deg = 0.0
        self.x_cm = self.y_cm = 0.0  # planar dead-reckoned position (world frame of the first command; X along yaw 0)
        self._history = collections.deque(maxlen=400)   # (time, odometer_cm, yaw_deg, x_cm, y_cm), a few seconds

    def apply(self, command, allowed=True, now=None):
        """Send a Command (zero if not allowed). Returns the (left, right) actually sent."""
        now = time.monotonic() if now is None else now
        # Integrate the last issued wheel values over the period during which they were active.
        if self.last_t is not None:      # distance and turn driven with the previous command
            dt = now - self.last_t
            # v13: per-wheel calibration (ODOM_GAIN_*: real speed / speed model), measured with the pivot test
            v_left = command_to_speed(self.last[0]) * getattr(C, 'ODOM_GAIN_LEFT', 1.)
            v_right = command_to_speed(self.last[1]) * getattr(C, 'ODOM_GAIN_RIGHT', 1.)
            ds = 0.5 * (v_left + v_right) * dt
            dyaw = math.degrees((v_right - v_left) / C.WHEEL_BASE_CM * dt)
            mid = math.radians(self.yaw_deg + 0.5 * dyaw)            # midpoint heading of this step
            self.x_cm += ds * math.cos(mid); self.y_cm += ds * math.sin(mid)
            self.odometer_cm += ds
            self.yaw_deg += dyaw
        self.last_t = now
        self._history.append((now, self.odometer_cm, self.yaw_deg, self.x_cm, self.y_cm))
        # Clip only authorized requests. Closing the motion gate sends zero to both wheels.
        if allowed:
            left = float(np.clip(command.left, -C.MAX_COMMAND, C.MAX_COMMAND))
            right = float(np.clip(command.right, -C.MAX_COMMAND, C.MAX_COMMAND))
        else:
            left = right = 0.0
        if self.robot is not None:
            self.robot.set_motors(left, right)
        self.last = (left, right)
        return self.last

    def odometer_at(self, t):
        """odometer_cm at time t (the newest record not after t; the oldest one if t is older)."""
        return self._at(t, 1, self.odometer_cm)

    def yaw_at(self, t):
        """yaw_deg at time t (same rule as odometer_at)."""
        return self._at(t, 2, self.yaw_deg)

    def pose(self):
        """(x_cm, y_cm, yaw_deg) now."""
        return (self.x_cm, self.y_cm, self.yaw_deg)

    def pose_at(self, t):
        """(x_cm, y_cm, yaw_deg) at time t (same rule as odometer_at)."""
        return (self._at(t, 3, self.x_cm), self._at(t, 4, self.y_cm), self._at(t, 2, self.yaw_deg))

    def _at(self, t, k, current):
        best = self._history[0][k] if self._history else current
        for rec in self._history:
            if rec[0] > t:
                break
            best = rec[k]
        return best

    def stop(self):
        if self.robot is not None:
            self.robot.set_motors(0.0, 0.0)
        self.last = (0.0, 0.0)
