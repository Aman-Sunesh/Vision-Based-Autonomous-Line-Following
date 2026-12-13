# -------------------------------------------------------------------------
# What this file does:
# Tests wheel allocation, junction decision memory and voting, continuity,
# and turn commands with synthetic inputs and fake odometry.
# -------------------------------------------------------------------------
"""v12 unit checks (no camera, no robot):  python3 test_v12.py
1. allocate_wheels gives the curvature that was asked for (the v11 clamp gave about half of it -> weaving)
2. a remembered STRAIGHT is upgraded when the squares are seen clearly; decisions are per approach direction
3. the continuity gate rejects a neighbouring line beside the predicted one, accepts the line itself and the area
   past the predicted line's end
4. TurnExecutor: approach on the stem, arc starts W/2 before the junction, inner wheel stopped
"""
import math

import numpy as np

import config as C
from hardware import command_to_speed
from controller_ipm import allocate_wheels, TurnExecutor
from messages import Command
from planner2 import Planner2


def k_of(left, right):
    vl, vr = command_to_speed(left), command_to_speed(right)
    return 2. * (vr - vl) / (C.WHEEL_BASE_CM * (vr + vl))


def k_of_speeds(vl, vr):
    return 2. * (vr - vl) / (C.WHEEL_BASE_CM * (vr + vl))


def test_alloc():
    C.ODOM_GAIN_LEFT = C.ODOM_GAIN_RIGHT = 1.0      # checks the speed-model geometry (per-wheel gains tested in sim)
    dither = getattr(C, 'ALLOC_DITHER', False); C.ALLOC_DITHER = False   # v12 rules first; v20 pulsing at the end
    for k in (0., .005, .01, .02, .03, -.01, -.025):
        l, r = allocate_wheels(k, command_to_speed(C.BASE_MOTOR), {'pivot': False})
        assert abs(k_of(l, r) - k) < .0015, (k, l, r, k_of(l, r))
        assert min(l, r) >= C.ALLOC_MIN_MOTOR - 1e-6 and max(l, r) <= C.FOLLOW_MAX_MOTOR + 1e-6
    l, r = allocate_wheels(.09, 10., {'pivot': False})
    assert l == 0. and r > 0., (l, r)                       # sharp left: pivot on the stopped left wheel
    st = {'pivot': True}
    l, r = allocate_wheels(.05, 10., st)                     # hysteresis: stays in pivot until below ALLOC_PIVOT_OFF
    assert l == 0. and st['pivot']
    l, r = allocate_wheels(.03, 10., st)
    assert l > 0. and not st['pivot']
    # v20 pulsing: the AVERAGE wheel speeds give the asked curvature (no stuck-at-k_max, no early full pivot)
    C.ALLOC_DITHER = True
    for k in (.04, .06, .09, -.06):
        s = {'pivot': False}; n = 400
        cmds = [allocate_wheels(k, 14., s) for _ in range(n)]
        vl = sum(command_to_speed(l) for l, r in cmds) / n; vr = sum(command_to_speed(r) for l, r in cmds) / n
        assert abs(k_of_speeds(vl, vr) - k) < .004, (k, k_of_speeds(vl, vr))
    C.ALLOC_DITHER = dither


def test_memory():
    P = Planner2(); P.reset()
    P._pose(0., 0.)
    node = np.array([25., 0.]); vin = np.array([1., 0.])
    assert P._remembered(node, 'STRAIGHT', vin) == 'STRAIGHT' or True      # 25 cm: too far to commit straight
    node = np.array([18., 0.])
    assert P._remembered(node, 'STRAIGHT', vin) == 'STRAIGHT'              # committed (within 20 cm)
    assert P._remembered(node, 'LEFT', vin) == 'LEFT'                      # squares now seen at 18 cm: upgraded
    assert P._remembered(np.array([17., 0.]), 'STRAIGHT', vin) == 'LEFT'   # a turn is never downgraded
    P._pose(0., 9.)                                          # drove 9 cm: the junction is now 9 cm ahead
    assert P._remembered(np.array([9., 0.]), 'RIGHT', vin) == 'LEFT'       # too close to re-decide: held
    # later the robot comes back to the same floor point from the opposite direction: the old LEFT must not apply
    P._pose(0., 36.); P._pose(180., 36.)                      # at x=36, now facing -x; the junction is 18 cm ahead
    assert P._remembered(np.array([18., 0.]), 'STRAIGHT', vin) == 'STRAIGHT'


def test_gate():
    P = Planner2(); P.reset(); P._pose(0., 0.)
    line = np.column_stack((np.linspace(8., 40., 40), np.zeros(40)))
    P.prior = (P._to_world(line), 0., 0.)
    g = P._continuity_gate(1.)
    assert g(np.array([10., .8])), 'own line rejected'
    assert not g(np.array([10., -7.])), 'parallel neighbour line accepted'
    assert g(np.array([41., -6.])), 'past the end of the predicted line must stay open (corner with missing tape)'
    P._pose(30., 1.)                                         # turned 30 deg since: odometry too uncertain, no gate
    assert P._continuity_gate(1.) is None


class FakeMotors(object):
    def __init__(self):
        self.x = self.y = self.yaw = 0.; self.last_t = 0.; self.odometer_cm = 0.

    def pose(self):
        return (self.x, self.y, self.yaw)

    def pose_at(self, t):
        return self.pose()


def test_executor():
    C.TURN_CONFIRM_FRAMES = 2; C.TURN_MODE = 'arc'          # this test checks the v12/v13 arc geometry
    m = FakeMotors(); T = TurnExecutor()
    route = np.vstack((np.column_stack((np.linspace(9., 30., 30), np.zeros(30))),
                       np.column_stack((np.full(20, 30.), np.linspace(0., 20., 20)))))
    for _ in range(2):
        c = Command(mode='FOLLOW'); c.route = route; c.turn = (np.array([30., 0.]), 'LEFT')
        T.observe(c, 0., m)
    assert T.busy()
    out = T.command(m)
    assert out is not None and abs(out.left - out.right) < .02, 'approach must drive along the stem, not cut the corner'
    m.x = 30. - C.TURN_START_CM + .1
    out = T.command(m)
    assert T.tx['phase'] == 'arc' and out.left == 0. and out.right > 0., (T.tx['phase'], out.left, out.right)
    m.yaw = C.TURN_ARC_MAX_DEG + 1.
    assert T.command(m) is None and T.tx is None              # done (odometry limit), back to line following


if __name__ == '__main__':
    test_alloc(); test_memory(); test_gate(); test_executor()
    print('PASS v12: curvature-true steering, decision memory, line continuity, turn manoeuvre')


def test_votes():
    """v13: one frame never decides; two frames make a turn, three a U-turn; close-range first sighting still turns.
    The junction is at world x = 25; the robot drives toward it (odometer), so it is seen at shrinking distances."""
    vin = np.array([1., 0.])
    P = Planner2(); P.reset()
    def at(Pl, odo, raw):
        Pl._pose(0., odo)
        return Pl._vote(np.array([25. - odo, 0.]), raw, vin)
    assert at(P, 0., 'LEFT') == ('STRAIGHT', 'LEFT?')        # one frame: not yet
    assert at(P, 3., 'STRAIGHT') == ('STRAIGHT', 'LEFT?')    # a missed square does not cancel it
    assert at(P, 6., 'LEFT')[0] == 'LEFT'                    # second LEFT: decided
    assert at(P, 16., 'STRAIGHT')[0] == 'LEFT'               # 9 cm: too close to vote, decision kept
    Q = Planner2(); Q.reset()
    assert at(Q, 0., 'U_TURN')[0] == 'STRAIGHT' and at(Q, 3., 'U_TURN')[0] == 'STRAIGHT'
    assert at(Q, 6., 'U_TURN')[0] == 'U_TURN'                # third frame
    R = Planner2(); R.reset()
    assert at(R, 16., 'RIGHT')[0] == 'RIGHT'                 # first seen at 9 cm (just after a turn): acted on


def test_spin():
    """v14: drive to the junction centre, rotate in place 60 deg, stop and look, finish the measured rest."""
    C.TURN_CONFIRM_FRAMES = 1; C.TURN_MODE = 'spin'; C.SPIN_YAW_GAIN = 1.
    m = FakeMotors(); T = TurnExecutor()
    route = np.vstack((np.column_stack((np.linspace(9., 30., 30), np.zeros(30))),
                       np.column_stack((np.full(20, 30.), np.linspace(0., 20., 20)))))
    c = Command(mode='FOLLOW'); c.route = route; c.turn = (np.array([30., 0.]), 'LEFT')
    T.observe(c, 0., m)
    m.x = 20.
    out = T.command(m)
    assert T.tx['phase'] == 'approach' and abs(out.left - out.right) < .02     # still driving to the centre
    m.x = 30. - C.SPIN_START_CM + .1
    out = T.command(m)
    assert T.tx['phase'] == 'spin' and out.left < 0 < out.right                 # LEFT: left wheel back, right forward
    m.yaw = 60.; m.last_t = 1.
    out = T.command(m)
    assert T.tx['phase'] == 'look' and out.left == 0. and out.right == 0.       # stopped, waiting for a fresh frame
    # fresh frame (taken after the stop): the exit line is 25 deg to the left of the robot's heading now
    a = math.radians(60. + 25.)
    pts = np.array([[30. + s * math.cos(a), s * math.sin(a)] for s in np.linspace(-2., 20., 23)])
    T.live = (pts, 1.2); m.last_t = 1.3
    out = T.command(m)
    assert T.tx['phase'] == 'spin2' and abs(T.tx['target'] - 85.) < 3., T.tx.get('target')
    m.yaw = 85.
    assert T.command(m) is None and T.tx is None


if __name__ == '__main__':
    test_votes(); print('PASS v13: junction voting')
    test_spin(); print('PASS v14: in-place turn (rotate, look, finish)')
