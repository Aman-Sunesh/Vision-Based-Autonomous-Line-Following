# -------------------------------------------------------------------------
# What this file does:
# Checks that route smoothing rounds bends and preserves straight
# and closely spaced sections, using synthetic paths.
# -------------------------------------------------------------------------
"""Hardware-independent checks for the v11 local smooth-path controller."""
import numpy as np

import config as C
from controller_ipm import corner_ahead, follow, smooth_route
from hardware import command_to_speed


def line_error(point, path):
    a, b = path[:-1], path[1:]
    v = b - a
    vv = np.sum(v * v, axis=1)
    t = np.clip(np.sum((point - a) * v, axis=1) / np.maximum(vv, 1e-9), 0., 1.)
    q = a + t[:, None] * v
    return float(np.min(np.hypot(*(q - point).T)))


def main():
    assert C.PATH_HOLD is False
    assert C.CORNER_MEMORY is True
    assert C.CORNER_PIVOT is False

    square = np.array([[8., 0.], [18., 0.], [18., 10.], [28., 10.]])
    rounded = smooth_route(square)
    assert np.allclose(rounded[0], square[0])
    assert np.allclose(rounded[-1], square[-1])
    assert len(rounded) > len(square)
    assert np.min(np.hypot(*(rounded - square[1]).T)) > 0.25  # the sharp vertex was locally rounded
    d = np.diff(rounded, axis=0)
    headings = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    assert np.max(np.abs(np.diff(headings))) < np.radians(25.)
    # The rounded path must still target its first square turn. Re-smoothing or
    # using only a distant pure-pursuit target can cut across the junction.
    corner = corner_ahead(rounded)
    _, aimed, _ = follow(rounded)
    assert corner is not None
    assert np.allclose(aimed, corner)

    # Keep the alternating left/right excursions distinct through a tight S.
    zigzag = np.array([
        [8., 0.], [12., 0.], [14., 2.5], [16., 0.],
        [18., -2.5], [20., 0.], [24., 0.]
    ])
    smooth_zigzag = smooth_route(zigzag)
    assert smooth_zigzag[:, 1].max() > 1.0
    assert smooth_zigzag[:, 1].min() < -1.0
    assert np.all(np.diff(smooth_zigzag[:, 0]) >= -1e-6)

    cmd, _, _ = follow(square)
    assert cmd.mode == 'FOLLOW'
    assert cmd.left >= 0. and cmd.right >= 0.
    assert not (cmd.left > 0. and cmd.right < 0.)
    assert not (cmd.left < 0. and cmd.right > 0.)

    # Ideal-vision differential-drive replay of a square followed by a tight S.
    # The route presented to the controller starts at the 7 cm camera horizon.
    course = np.array([
        [0., 0.], [18., 0.], [18., 18.], [32., 18.], [32., 24.],
        [36., 28.], [40., 24.], [44., 28.], [48., 24.], [58., 24.]
    ])
    course = smooth_route(course)
    pos = np.array([0., 0.]); yaw = 0.; errors = []
    dt = 0.025
    for _ in range(3000):
        delta = course - pos
        c, s = np.cos(yaw), np.sin(yaw)
        local = np.column_stack((c * delta[:, 0] + s * delta[:, 1],
                                 -s * delta[:, 0] + c * delta[:, 1]))
        visible = local[local[:, 0] > 7.]
        if len(visible) < 2:
            break
        cmd, _, _ = follow(visible)
        vl, vr = command_to_speed(cmd.left), command_to_speed(cmd.right)
        v = 0.5 * (vl + vr)
        yaw += (vr - vl) / C.WHEEL_BASE_CM * dt
        pos += v * dt * np.array([np.cos(yaw), np.sin(yaw)])
        errors.append(line_error(pos, course))
    assert len(errors) > 150
    assert np.percentile(errors, 90) < 4.0
    assert max(errors) < 4.0

    print('PASS square plus tight-S replay: local rounding and no in-place corner pivot')


if __name__ == '__main__':
    main()
