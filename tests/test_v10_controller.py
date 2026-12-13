# -------------------------------------------------------------------------
# What this file does:
# Exercises pure-pursuit lookahead and steering on synthetic paths
# to check controller behavior without a JetBot.
# -------------------------------------------------------------------------
"""Pure controller regressions for the v10 dense-path fix.

This test does not require OpenCV, a camera, or the JetBot hardware.  Run it on
the Nano as part of the install smoke test before enabling motors.
"""
import numpy as np

from controller_ipm import adaptive_lookahead, densify


def main():
    straight = np.array([[8., 0.], [20., 0.], [40., 0.]])
    assert abs(adaptive_lookahead(straight, 16.) - 16.) < 1e-9

    # Three short alternating bends: the old fixed target looked past all of
    # them; v10 must tighten it, but never below the useful 7 cm floor range.
    zigzag = np.array([
        [8., 0.], [12., 0.], [16., 5.], [20., 0.],
        [24., 5.], [28., 0.], [36., 0.]
    ])
    look = adaptive_lookahead(zigzag, 16.)
    assert 7. <= look < 16., look
    assert len(densify(zigzag)) > len(zigzag)

    print('PASS v10 adaptive lookahead keeps ordinary lines and tightens dense zigzags')


if __name__ == '__main__':
    main()
