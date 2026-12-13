# -------------------------------------------------------------------------
# What this file does:
# Takes a committed turn request and motor odometry and returns wheel
# requests for the axle-entry, pause, and spin fallback in runtime.py.
# -------------------------------------------------------------------------
"""Original axle-entry, pause and spin maneuver, adapted to the tracking runtime.
Only invoked for a committed marked junction in the original exit zone.
"""
import math
import numpy as np
from hardware import speed_to_command
from messages import Command as MotorCommand

# Original robot/config.py (20261204_181512 archive); not tracking gains.
class C:
    MANOEUVRE_SPEED_CM_S = 12.0
    PAUSE_S = .3
    SPIN_COMMAND = .15
    TURN_STOP_EARLY_DEG = 0.
    TURN_TIMEOUT_S = 5.
    TURN_ANGLE_DEG = 90.
    U_TURN_ANGLE_DEG = 180.
    JUNCTION_ROW_TO_AXLE_CM = [(0.75, 14.5), (1., 9.)]
    TURN_EXTRA_CM = 2.
    HEADING_MAX_DEG = 25.

class Command(MotorCommand):
    def __init__(self,left=0.,right=0.,mode='STOP',done=False,timeout=False):
        super().__init__(left,right,mode)
        self.done,self.timeout=done,timeout

class LegacyController:
    def start_straight(self, distance_cm, odometer_cm):
        self.goal_cm = odometer_cm + distance_cm


    def straight(self, odometer_cm):
        if odometer_cm >= self.goal_cm:
            return Command(0.0, 0.0, "STRAIGHT", done=True)
        c = speed_to_command(C.MANOEUVRE_SPEED_CM_S)
        return Command(c, c, "STRAIGHT")


    def start_spin(self, direction, angle_deg, now, yaw_deg):
        """direction "LEFT" or "RIGHT"; angle_deg: how far to turn; yaw_deg = Motors.yaw_deg now."""
        self.spin_sign = 1.0 if direction == "LEFT" else -1.0       # + yaw = left
        self.spin_target, self.spin_yaw0, self.spin_start = angle_deg, yaw_deg, now


    def spin(self, path, now, yaw_deg):
        """Fast turn on the spot (SPIN_COMMAND, strong enough to beat wheel friction) until the wheel odometry
        says angle_deg - TURN_STOP_EARLY_DEG; then line following takes over. No camera search."""
        turned = self.spin_sign * (yaw_deg - self.spin_yaw0)
        if turned >= self.spin_target - C.TURN_STOP_EARLY_DEG:
            return Command(0.0, 0.0, "SPIN", done=True)
        if now - self.spin_start > C.TURN_TIMEOUT_S:
            return Command(0.0, 0.0, "SPIN", timeout=True)
        c = C.SPIN_COMMAND * self.spin_sign
        return Command(-c, c, "SPIN")


    def stop(self):
        self.last = (0.0, 0.0)
        return Command(0.0, 0.0, "STOP")


def axle_distance(row):
    """IPM: distance (cm) from the axle to a junction at bird's-eye row fraction `row`, plus TURN_EXTRA_CM.
    Replaces the perspective calibration JUNCTION_ROW_TO_AXLE_CM: in the bird's-eye view a row IS a distance."""
    import config as K
    row=min(1.,float(row))
    return K.BEV_X_MAX_CM-row*K.LF_PROC_H*K.BEV_RES_CM+C.TURN_EXTRA_CM


def axle_fallback_due(request, motors):
    """Original continuous-turn handoff: axle reached, under 45 deg turned."""
    if request is None or request[0] not in ('LEFT','RIGHT'):
        return False
    side,row,t0,yaw0,_=request
    goal=motors.odometer_at(t0)+axle_distance(row)
    turned=0. if yaw0 is None else (motors.yaw_deg-yaw0)*(1. if side=='LEFT' else -1.)
    return motors.odometer_cm>=goal and turned<45.


class LegacyTurn:
    """The old JUNCTION_ENTER -> TURN_PAUSE -> TURN_SPIN sequence.
    Runtime owns all motor writes and retains STOP/red/freshness precedence.
    """
    # Anchor the approach distance to odometry at capture, accounting for travel since the request.
    def __init__(self, request, motors, now):
        self.side, row, capture_t, self.rule_yaw, self.headings = request
        to_axle=axle_distance(row)
        self.ctl=LegacyController()
        self.ctl.start_straight(to_axle,motors.odometer_at(capture_t))
        self.phase='JUNCTION_ENTER'
        self.phase_t=now

    def step(self,motors,now):
        if self.phase=='JUNCTION_ENTER':
            c=self.ctl.straight(motors.odometer_cm)
            if not c.done:
                return c,False,False
            self.phase='TURN_PAUSE'; self.phase_t=now
        if self.phase=='TURN_PAUSE':
            if now-self.phase_t<C.PAUSE_S:
                return MotorCommand(mode='TURN_PAUSE'),False,False
            # Use the saved heading samples or rule yaw to compute the remaining spin.
            e=0.
            if self.headings:
                e=float(np.median([a+(motors.yaw_deg-motors.yaw_at(t)) for a,t in self.headings]))
                e=max(-C.HEADING_MAX_DEG,min(C.HEADING_MAX_DEG,e))
            if self.side=='U_TURN':
                direction,angle='LEFT',C.U_TURN_ANGLE_DEG-e
            else:
                direction=self.side
                if self.rule_yaw is not None:
                    turned=(motors.yaw_deg-self.rule_yaw)*(1. if direction=='LEFT' else -1.)
                    angle=max(0.,C.TURN_ANGLE_DEG-max(0.,turned))
                else:
                    angle=C.TURN_ANGLE_DEG-e if direction=='LEFT' else C.TURN_ANGLE_DEG+e
            self.ctl.start_spin(direction,angle,now,motors.yaw_deg)
            self.phase='TURN_SPIN'
        c=self.ctl.spin(None,now,motors.yaw_deg)
        return c,c.done,c.timeout
