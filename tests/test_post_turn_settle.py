# -------------------------------------------------------------------------
# What this file does:
# Checks post-turn route retention and same-junction rearming using
# a fake pose source and synthetic commands.
# -------------------------------------------------------------------------
"""Hardware-free checks for the short post-turn planner settle gate."""
import numpy as np

from controller_ipm import FastFollower


class Motors(object):
    def __init__(self, pose):
        self._pose = tuple(pose)
        self.odometer_cm = 0.

    def pose(self):
        return self._pose

    def pose_at(self, _t):
        return self._pose


class Cmd(object):
    mode = 'FOLLOW'
    held = False

    def __init__(self, route, turn=None):
        self.route = np.asarray(route, float)
        self.turn = turn


def main():
    f = FastFollower()
    # Held smooth route: approach east, rounded left corner, then exit north.
    f.world = np.array([[0., 0.], [5., 0.], [10., 0.], [10., 5.], [10., 10.]])
    f.turn_w = np.array([10., 0.])
    f.turn_side = 'LEFT'

    assert not f._turn_completed((8., 0., 0.))       # still approaching
    assert f._turn_completed((10., 2.5, 90.))       # junction is behind; exit leg faces forward

    motors = Motors((10., 2.5, 90.))
    # Completion returns an event and leaves the existing route in place for the settle window.
    before = f.world.copy()
    fired = f.update(Cmd([[2., 0.], [6., 0.]], turn=(np.array([-2.5, 0.]), 'LEFT')), 1., motors)
    assert fired is True
    assert np.array_equal(f.world, before)
    assert f.turn_w is None

    # The same physical junction cannot immediately re-arm its just-completed turn.
    f.update(Cmd([[2., 0.], [6., 0.]], turn=(np.array([-2.5, 0.]), 'LEFT')), 1.1, motors)
    assert f.turn_w is None
    print('PASS marked-turn completion and same-junction rearm guard')


if __name__ == '__main__':
    main()
