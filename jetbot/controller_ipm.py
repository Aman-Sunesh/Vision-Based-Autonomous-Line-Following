# -------------------------------------------------------------------------
# What this file does:
# Converts floor routes into wheel requests. The motor loop can re-steer
# from odometry between frames and execute a planned junction turn.
# -------------------------------------------------------------------------
"""Pure pursuit on the floor-frame route (cm). Curvature maps directly to wheel speeds via the wheel base."""
import math

import numpy as np

import config as C
from hardware import command_to_speed, speed_to_command
from messages import Command


def goal(route, look):
    """First route point at least `look` cm from the axle (interpolated); else the route end."""
    r = np.hypot(route[:, 0], route[:, 1])
    k = np.flatnonzero(r >= look)
    if not len(k):
        return route[-1]
    k = int(k[0])
    if k == 0:
        return route[0]
    a, b = route[k - 1], route[k]
    t = (look - r[k - 1]) / max(1e-9, r[k] - r[k - 1])
    return a + t * (b - a)


def heading_at_robot(route, along_cm=5.):
    """Direction (deg, + = left) of a route from its point nearest the axle, over along_cm."""
    if len(route) < 3:
        return None
    k = int(np.argmin(np.hypot(route[:, 0], route[:, 1])))
    p = route[k:]
    s = np.r_[0., np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    if s[-1] < along_cm * .75:
        return None
    d = p[min(int(np.searchsorted(s, along_cm)), len(p) - 1)] - p[0]
    return float(np.degrees(np.arctan2(d[1], d[0])))


def densify(route, step=0.5):
    """Insert samples on long route segments.

    The planner normally returns skeleton samples, but the camera blind-zone join can
    leave one long segment between two corners.  Corner tests must see the geometry in
    that segment instead of treating it as one unsampled chord.
    """
    route = np.asarray(route, float)
    if len(route) < 2:
        return route
    seg = np.hypot(*np.diff(route, axis=0).T)
    if not (seg > step * 1.5).any():
        return route
    out = [route[:1]]
    for p, q, l in zip(route[:-1], route[1:], seg):
        n = int(np.ceil(l / step))
        out.append(p + np.outer(np.arange(1, n + 1) / float(n), q - p) if n > 1 else q[None])
    return np.vstack(out)


def _simplify(route, tolerance):
    """Ramer-Douglas-Peucker simplification used only to ignore skeleton pixel jitter."""
    route = np.asarray(route, float)
    if len(route) < 3 or tolerance <= 0.:
        return route
    keep = np.zeros(len(route), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(route) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        p, q = route[a], route[b]
        v = q - p
        vv = float(np.dot(v, v))
        w = route[a + 1:b] - p
        if vv < 1e-9:
            d = np.hypot(w[:, 0], w[:, 1])
        else:
            t = np.clip(np.dot(w, v) / vv, 0., 1.)
            nearest = p + t[:, None] * v
            d = np.hypot(*(route[a + 1:b] - nearest).T)
        j = int(np.argmax(d))
        if d[j] > tolerance:
            k = a + 1 + j
            keep[k] = True
            stack.append((a, k)); stack.append((k, b))
    return route[keep]


# Local rounding keeps the approach and exit of each turn distinct on closely spaced junctions.
def smooth_route(route, radius=None, simplify=None):
    """Round each real corner locally without averaging away a close S/zigzag sequence.

    Straight sections and endpoints stay fixed. Each corner's cutback is capped at
    35% of both adjacent segment lengths, so neighboring bends remain distinct.
    The output stays in the same floor frame and units as the input route.
    """
    route = np.asarray(route, float)
    if len(route) < 3 or not np.isfinite(route).all():
        return route
    radius = getattr(C, 'SMOOTH_RADIUS_CM', 2.5) if radius is None else float(radius)
    simplify = getattr(C, 'SMOOTH_SIMPLIFY_CM', 0.35) if simplify is None else float(simplify)
    p = _simplify(route, simplify)
    if len(p) < 3 or radius <= 0.:
        return p
    out = [p[0]]
    for i in range(1, len(p) - 1):
        before = p[i] - p[i - 1]
        after = p[i + 1] - p[i]
        l0, l1 = float(np.hypot(*before)), float(np.hypot(*after))
        if l0 < 1e-6 or l1 < 1e-6:
            out.append(p[i]); continue
        u, v = before / l0, after / l1
        turn = float(np.degrees(np.arccos(np.clip(np.dot(u, v), -1., 1.))))
        if turn < 35. or turn > 155.:
            out.append(p[i]); continue
        trim = min(radius * np.tan(np.radians(turn) * 0.5), 0.35 * l0, 0.35 * l1)
        if trim < 0.25:
            out.append(p[i]); continue
        a, b = p[i] - u * trim, p[i] + v * trim
        if np.hypot(*(a - out[-1])) > 1e-6:
            out.append(a)
        # A quadratic Bezier has the incoming and outgoing tape directions as its
        # endpoint tangents. Sample densely enough for the controller's lookahead.
        n = max(2, int(np.ceil((2. * trim) / 0.8)))
        for t in np.linspace(1. / n, 1., n):
            z = 1. - t
            out.append(z * z * a + 2. * z * t * p[i] + t * t * b)
    out.append(p[-1])
    return np.asarray(out, float)


def adaptive_lookahead(route, base=None):
    """Shorten lookahead only for a genuinely dense alternating-bend sequence.

    A fixed 16 cm target is useful on ordinary curves and isolated square corners,
    but it cuts across the short S/zigzag connectors.  This keeps the old target for
    ordinary geometry and tightens it only when two real direction changes occur
    within that target distance.
    """
    base = C.PP_LOOKAHEAD_CM if base is None else float(base)
    r = densify(route)
    if len(r) < 9:
        return base
    s = np.r_[0., np.cumsum(np.hypot(*np.diff(r, axis=0).T))]
    bends = []
    win = 2.0
    for i in range(len(r)):
        a = int(np.searchsorted(s, max(0., s[i] - win)))
        b = int(np.searchsorted(s, s[i] + win))
        if a >= i or b <= i or b >= len(r):
            continue
        u, v = r[i] - r[a], r[b] - r[i]
        nu, nv = np.hypot(*u), np.hypot(*v)
        if nu < 1e-6 or nv < 1e-6:
            continue
        ang = abs(np.degrees(np.arctan2(u[0] * v[1] - u[1] * v[0], np.dot(u, v))))
        if ang >= 28.:
            if not bends or s[i] - bends[-1] > 2.0:
                bends.append(float(s[i]))
    if len(bends) < 2:
        return base
    # The first route samples are already about 8 cm ahead of the axle.  Do not
    # make the target shorter than the camera's useful resolution.
    spacing = bends[1] - bends[0]
    if spacing >= base * 1.15:
        return base
    return max(7.0, min(base, 0.72 * spacing))


def corner_ahead(route, deg=50., win_cm=2.5):
    """First sharp bend (> deg) on the route within the lookahead, while it is still ahead of the axle by more than
    CORNER_REACHED_CM -> its point, else None. Pure pursuit with a 16 cm lookahead cuts square corners and short
    connectors (section test 2026-12-07); aiming at the corner keeps the robot on the tape up to it."""
    route = densify(route)
    if len(route) < 5:
        return None
    seg = np.hypot(*np.diff(route, axis=0).T); s = np.r_[0., np.cumsum(seg)]
    for i in range(1, len(route) - 1):
        if s[i] > C.PP_LOOKAHEAD_CM:
            break
        a = int(np.searchsorted(s, s[i] - win_cm)); b = int(np.searchsorted(s, s[i] + win_cm))
        if a >= i or b <= i or b >= len(route):
            continue
        u, v = route[i] - route[a], route[b] - route[i]
        nu, nv = np.hypot(*u), np.hypot(*v)
        if nu < 1e-6 or nv < 1e-6:
            continue
        ang = np.degrees(np.arccos(np.clip(np.dot(u, v) / (nu * nv), -1., 1.)))
        if ang > deg:
            return route[i] if np.hypot(*route[i]) > C.CORNER_REACHED_CM else None
    return None


def curvature(g):
    """Pure pursuit arc through the axle and goal g=[X,Y]: kappa = 2Y / d^2 (1/cm, + = left)."""
    return 2. * g[1] / max(1e-6, g[0] ** 2 + g[1] ** 2)


_ALLOC = {'pivot': False}
DIAG = set()        # v21: names of the memories / gates that acted since the last log row (CSV 'why'); diagnosis only
_CAUTION = {'on': False, 'odo': -1e9}   # v17 caution mode (set by FastFollower.update from the vision frames)


def base_motor():
    return C.CAUTION_MOTOR if (getattr(C, 'CAUTION', False) and _CAUTION['on']) else C.BASE_MOTOR


def base_look():
    return C.CAUTION_LOOKAHEAD_CM if (getattr(C, 'CAUTION', False) and _CAUTION['on']) else C.FAST_LOOKAHEAD_CM      # hysteresis state of allocate_wheels (one per process)


# Allocate in physical wheel speeds before mapping back to dimensionless motor commands.
def allocate_wheels(k, v, state=None):
    """Wheel commands that really produce curvature k (1/cm, + = left) at about speed v (cm/s).

    Why: the old mapping computed v(1 -+ k*W/2) and then CLAMPED the inner wheel up to MIN_MOVING_MOTOR. At
    BASE_MOTOR 0.12 the inner wheel has only ~2.6 cm/s of room above that floor, so every correction larger than
    k ~ 0.016/cm was silently cut to ~0.016 (half the turn asked for), until the inner wheel dropped under half
    the floor and was switched OFF (k jumps to 1/(W/2) = 0.119). Weak, then violent steering = weaving.

    Here the RATIO of the wheel speeds is kept, because the ratio alone fixes the curvature:
        k = 2 (vr - vl) / (W (vr + vl))
    Both wheels are moved up or down together so the inner one never sits in the unreliable band just above the
    motor deadband (ALLOC_MIN_MOTOR), and the outer one never exceeds FOLLOW_MAX_MOTOR. Curvatures beyond what two
    forward wheels can make (k_max ~ 0.03/cm, radius ~30 cm) saturate at k_max, and only clearly sharper requests
    (ALLOC_PIVOT_ON) stop the inner wheel: a pivot on that wheel, radius W/2, which is repeatable because a stopped
    wheel does not depend on the speed calibration. Hysteresis (ALLOC_PIVOT_OFF) prevents chattering between
    the two modes.
    """
    state = _ALLOC if state is None else state
    h = C.WHEEL_BASE_CM / 2.
    vmin = command_to_speed(getattr(C, 'ALLOC_MIN_MOTOR', C.MIN_MOVING_MOTOR))
    vmax = command_to_speed(C.FOLLOW_MAX_MOTOR)
    a = abs(k) * h
    rho_max = vmax / vmin
    k_max = (rho_max - 1.) / (h * (rho_max + 1.))           # sharpest curvature with both wheels running forward
    on, off = getattr(C, 'ALLOC_PIVOT_ON', .065), getattr(C, 'ALLOC_PIVOT_OFF', .045)
    son, soff = getattr(C, 'ALLOC_SPIN_ON', 0.), getattr(C, 'ALLOC_SPIN_OFF', 0.)
    if getattr(C, 'SHARP_ONLY_NEAR_GREEN', False) and not _CAUTION.get('on', False):
        son = 0.        # v19: on plain line (no green square near) no rotation in place: one noisy frame made it spin
    # v18: sharper than the pivot can make (radius < W/2: box corners, zigzag) -> rotate in place. The pivot alone
    # swung the robot 3-4 cm outside a box corner, where its own line leaves the narrow near view (digital twin).
    state['spin'] = son > 0. and (abs(k) >= son or (state.get('spin', False) and abs(k) > soff))
    if not state['spin']:
        state['spin_n'] = 0; state['spin_sgn'] = 0
    else:
        # counted in control periods (one call per period), not wall time: the same in the robot and the simulators
        n = state.get('spin_n', 0); state['spin_n'] = n + 1
        if not state.get('spin_sgn'):
            state['spin_sgn'] = 1 if k > 0 else -1
        # keep the direction for the whole rotation: with the goal nearly beside the robot the sign of k flips from
        # one control period to the next, and left/right/left/... is no rotation at all (stuck, digital twin)
        sm = C.SPIN_KICK_MOTOR if n * C.CONTROL_PERIOD_S < C.SPIN_KICK_S else C.SPIN_MOTOR    # kick: breaks static friction
        state['pivot'] = True
        return (-sm, sm) if state['spin_sgn'] > 0 else (sm, -sm)
    if getattr(C, 'ALLOC_DITHER', False) and abs(k) > k_max:
        # v20: curvatures between k_max (both wheels forward, radius ~31 cm) and the pivot (radius W/2) cannot be
        # driven with steady commands: the inner wheel would have to run below the motor deadband. v12-v19 switched
        # between 'drive at k_max' and 'pivot' on thresholds with hysteresis: the inner wheel stopped and restarted
        # every 0.1-0.5 s at random moments, visible as stop / left / right jerks (real log 2026-12-10: one wheel
        # stopped 41 % of the time). Instead the inner wheel is pulsed at the control rate (sigma-delta): the outer
        # wheel runs steadily at FOLLOW_MAX, the inner one is on (ALLOC_MIN) or off in the proportion that gives the
        # asked curvature ON AVERAGE; the motors' own inertia (~0.08 s) smooths 25 ms pulses into one arc.
        a_ = min(abs(k), 1. / h) * h
        vi_need = vmax * (1. - a_) / (1. + a_)               # average inner speed for this curvature
        f = min(1., max(0., 1. - vi_need / vmin))             # fraction of periods with the inner wheel off
        acc = state.get('acc', 0.) + f
        off_now = acc >= 1.
        state['acc'] = acc - 1. if off_now else acc
        state['pivot'] = off_now
        gl, gr = getattr(C, 'ODOM_GAIN_LEFT', 1.), getattr(C, 'ODOM_GAIN_RIGHT', 1.)
        cmin = getattr(C, 'ALLOC_MIN_MOTOR', C.MIN_MOVING_MOTOR)
        go = C.FOLLOW_MAX_MOTOR
        inner = 0. if off_now else cmin
        if k > 0:                                            # left is the inner wheel
            return inner, min(C.FOLLOW_MAX_MOTOR, speed_to_command(vmax / gr) if gr < 1. else go)
        return min(C.FOLLOW_MAX_MOTOR, speed_to_command(vmax / gl) if gl < 1. else go), inner
    state['acc'] = 0.
    state['pivot'] = abs(k) >= on or (state['pivot'] and abs(k) > off)
    if state['pivot']:
        outer = speed_to_command(min(vmax, max(vmin, 2. * v)))
        return (0., outer) if k > 0 else (outer, 0.)
    a = min(a, k_max * h)
    lo, hi = 1. - a, 1. + a                                  # inner / outer speed per unit of mean speed
    m = min(max(v, vmin / lo), vmax / hi)                    # mean speed as close to v as the wheel limits allow
    vi, vo = m * lo, m * hi
    vl, vr = (vi, vo) if k >= 0 else (vo, vi)                # left is the inner wheel when k > 0
    # v13: a wheel calibrated weaker (ODOM_GAIN < 1) gets a correspondingly higher command, so the REAL speeds
    # have the planned ratio (straight really is straight). Floors/caps apply to the command actually sent.
    gl, gr = getattr(C, 'ODOM_GAIN_LEFT', 1.), getattr(C, 'ODOM_GAIN_RIGHT', 1.)
    cmin = getattr(C, 'ALLOC_MIN_MOTOR', C.MIN_MOVING_MOTOR)
    cl = min(max(speed_to_command(vl / gl), cmin), C.FOLLOW_MAX_MOTOR)
    cr = min(max(speed_to_command(vr / gr), cmin), C.FOLLOW_MAX_MOTOR)
    return cl, cr


def follow(route, aim=None, held=False, look=None):
    """Returns (Command, goal [X,Y] cm or None, curvature). `aim` (cm) = explicit guidance point from the
    robot_tracking modules (junction exit, corner, dash extremum); otherwise the lookahead point on the route."""
    if len(route) < 2 or not np.isfinite(route).all():
        return Command(), None, 0.
    # Routes are rounded once in RTPipeline.step before they are shared with the
    # vision follower, motor-loop follower, and preview. Do not smooth again here:
    # repeated rounding progressively cuts tight square/S turns.
    # Fixed lookahead. (A curvature-shortened lookahead was tried: at a near corner it pulls the goal
    # back onto the straight stem and the robot drives past the turn.) Sharp arcs are handled by slowing.
    look = adaptive_lookahead(route, C.PP_LOOKAHEAD_CM) if look is None else look
    g = goal(route, look) if aim is None or np.hypot(aim[0], aim[1]) < 3. else np.asarray(aim, float)
    c = corner_ahead(route)
    if aim is None and c is not None:
        g = c                                       # crisp corners: follow the tape to the corner, then turn (H-1)
    if held and aim is None and c is None and getattr(C, 'CORNER_PIVOT', False):
        h = heading_at_robot(route)
        if h is not None and abs(h) > C.PIVOT_DEG:
            # on a HELD route (stable, from a good frame) a corner reached is turned in place (PATH_HOLD only; the same
            # rule on per-frame routes failed: their direction near the blind zone is noise)
            p = C.PIVOT_COMMAND * (1. if h > 0 else -1.)
            return Command(-p, p, 'FOLLOW'), g, 0.
    k = curvature(g)
    v = command_to_speed(base_motor()) / (1. + C.PP_SLOW_GAIN * abs(k))
    if getattr(C, 'WHEEL_ALLOC', 'clamp') == 'ratio':
        left, right = allocate_wheels(k, v)
        return Command(left, right, 'FOLLOW'), g, k
    half = C.WHEEL_BASE_CM / 2.
    vl, vr = v * (1. - k * half), v * (1. + k * half)
    vmax = command_to_speed(C.FOLLOW_MAX_MOTOR)
    s = min(1., vmax / max(vl, vr, 1e-9)); vl *= s; vr *= s
    vmin = command_to_speed(C.MIN_MOVING_MOTOR)
    if getattr(C, 'MOTOR_KEEP_DIFF', False):
        # The inner wheel cannot run between 0 and vmin. Clamping it at vmin loses small corrections and then a wheel
        # stop fires for larger ones (bang-bang weaving, floor 2026-12-07). Keep the wheel-speed DIFFERENCE (= the
        # turn) and lift both wheels, as long as the outer one stays within vmax.
        d = abs(vr - vl)
        if min(vl, vr) < vmin and d <= vmax - vmin:
            lo = vmin; hi = vmin + d
            vl, vr = (lo, hi) if vl < vr else (hi, lo)

    def motor(speed):
        # Measured motor deadband: a wheel below half rolling speed is held (pivot on it).
        if speed < .5 * vmin:
            return 0.
        return float(np.clip(speed_to_command(max(speed, vmin)), C.MIN_MOVING_MOTOR, C.FOLLOW_MAX_MOTOR))
    return Command(motor(vl), motor(vr), 'FOLLOW'), g, k


def shift_route(route, pose_then, pose_now):
    """A route in the robot frame of pose_then (x, y, yaw_deg; dead-reckoned) -> the robot frame of pose_now."""
    route = np.asarray(route, float)
    a0, a1 = math.radians(pose_then[2]), math.radians(pose_now[2])
    c0, s0 = math.cos(a0), math.sin(a0)
    wx = pose_then[0] + c0 * route[:, 0] - s0 * route[:, 1]
    wy = pose_then[1] + s0 * route[:, 0] + c0 * route[:, 1]
    dx, dy = wx - pose_now[0], wy - pose_now[1]
    c1, s1 = math.cos(a1), math.sin(a1)
    return np.column_stack((c1 * dx + s1 * dy, -s1 * dx + c1 * dy))


# Store routes in the odometry frame so later motor ticks can recover them in the current robot frame.
def to_world(route, pose):
    a = math.radians(pose[2]); c, s_ = math.cos(a), math.sin(a)
    return np.column_stack((pose[0] + c * route[:, 0] - s_ * route[:, 1], pose[1] + s_ * route[:, 0] + c * route[:, 1]))


def to_robot(world, pose):
    a = math.radians(pose[2]); c, s_ = math.cos(a), math.sin(a)
    dx, dy = world[:, 0] - pose[0], world[:, 1] - pose[1]
    return np.column_stack((c * dx + s_ * dy, -s_ * dx + c * dy))


def _straight(p, tol):
    """Polyline p (>= 2 points) stays within tol cm of the chord between its ends."""
    d = p[-1] - p[0]; n = float(np.hypot(*d))
    if n < 1e-6:
        return False
    return float(np.max(np.abs(d[0] * (p[:, 1] - p[0, 1]) - d[1] * (p[:, 0] - p[0, 0])) / n)) <= tol


def first_corner(route):
    """First real corner on a robot-frame route: the direction 'before' (CORNER_IN_CM) and 'after' (CORNER_OUT_CM) a
    point differ by >= CORNER_MIN_DEG, both legs straight within CORNER_STRAIGHT_CM. Square corners and junction turns
    (rounded over ~ +-3.5 cm by the planner) qualify; staggered dashes and wiggles (a second bend right after) do not.
    -> (index, point) at the sharpest point of that corner, else None."""
    if len(route) < 5:
        return None
    s = np.r_[0., np.cumsum(np.hypot(*np.diff(route, axis=0).T))]
    best = None
    for i in range(1, len(route) - 1):
        if route[i, 0] < -1.:
            continue
        if s[i] > C.PP_LOOKAHEAD_CM + 10. or (best is not None and s[i] > s[best[0]] + 3.):
            break
        a = int(np.searchsorted(s, s[i] - C.CORNER_IN_CM)); b = int(np.searchsorted(s, s[i] + C.CORNER_OUT_CM))
        if b >= len(route) or s[i] - s[a] < 2.5 or i - a < 1:
            continue
        u, v = route[i] - route[a], route[b] - route[i]
        nu, nv = np.hypot(*u), np.hypot(*v)
        if nu < 1e-6 or nv < 1e-6:
            continue
        ang = np.degrees(np.arccos(np.clip(np.dot(u, v) / (nu * nv), -1., 1.)))
        if ang >= C.CORNER_MIN_DEG and _straight(route[a:i + 1], C.CORNER_STRAIGHT_CM) and _straight(route[i:b + 1], C.CORNER_STRAIGHT_CM):
            if best is None or ang > best[1]:
                best = (i, ang)
    return None if best is None else (best[0], route[best[0]])


def sharp_bend(route, max_cm=None):
    """v18: first sharp UNMARKED bend of the robot's own line (box corner, zigzag, square wave) on a robot-frame route.
    Direction over 2..6 cm before vs 2..CORNER_SPIN_OUT_CM after a point; the first stretch turning >= CORNER_SPIN_MIN_DEG, at its
    sharpest point. -> (point, signed bend deg, + = left), or None. Only the FIRST bend counts: what the planner draws
    after it is unreliable (the tape beyond a corner is cut by the side of the view, e.g. a T 10 cm past a box corner
    looks like the line bending into the connector)."""
    r = np.asarray(route, float)
    if len(r) < 2 or abs(float(r[0, 1])) > C.CORNER_LAT_CM + 2. or r[0, 0] > C.BEV_X_MIN_CM + 6.:
        return None                                       # route does not start on the robot's own line
    if r[0, 0] > 1.:
        r = np.vstack(([[0., 0.]], r))                    # the robot stands on its line: the approach starts at the axle
    r = densify(r)
    if len(r) < 5:
        return None
    s = np.r_[0., np.cumsum(np.hypot(*np.diff(r, axis=0).T))]
    lim = max_cm if max_cm is not None else C.CORNER_SPIN_SEE_CM
    best = None
    for i in range(1, len(r) - 1):
        if s[i] > lim or (best is not None and s[i] > s[best[0]] + 3.):
            break
        # the approach leg: 2..6 cm before (the route starts at the view edge ~8 cm ahead, so it may be shorter: >= 2 cm)
        a0, a1 = np.searchsorted(s, [s[i] - 6., s[i] - 2.]); b0, b1 = np.searchsorted(s, [s[i] + 2., s[i] + C.CORNER_SPIN_OUT_CM])
        if s[i] < 4. or b1 >= len(r) or a1 <= a0 or b1 <= b0:
            continue
        u, v = r[a1] - r[a0], r[b1] - r[b0]
        ang = math.degrees(math.atan2(u[0] * v[1] - u[1] * v[0], float(np.dot(u, v))))
        if C.CORNER_SPIN_MIN_DEG <= abs(ang) <= C.CORNER_SPIN_MAX_BEND_DEG and (best is None or abs(ang) > abs(best[1])):
            best = (i, ang)
    if best is None:
        return None
    # a JOG (another sharp bend soon after: the step, the square wave) is left to pure pursuit, which drives it as
    # one smooth S. Rotating at the first bend leaves the second inside the blind zone (twin: the robot took the
    # nearest line straight ahead instead). Only corners whose exit runs on for CORNER_SPIN_MIN_LEG_CM are spun.
    i = best[0]
    # net turn: the line 4..8 cm after the bend must still run the new way. Staggered dashes / a lateral jog bend
    # twice within ~2 cm (out and back) and keep the old direction (sim_fast dashed_staggered: rotated 180 deg)
    a0, a1 = np.searchsorted(s, [s[i] - 6., s[i] - 2.]); c0, c1 = np.searchsorted(s, [s[i] + 4., s[i] + 8.])
    if c1 >= len(r) or c1 <= c0:
        return None                                       # no real exit leg in view (dash end, hook): not a corner
    u, v = r[a1] - r[a0], r[c1] - r[c0]
    if np.hypot(*v) < 1. or abs(math.degrees(math.atan2(u[0] * v[1] - u[1] * v[0], float(np.dot(u, v))))) < \
            C.CORNER_SPIN_MIN_DEG - 10.:
        return None
    for j in range(i + 1, len(r) - 1):
        if s[j] > s[i] + C.CORNER_SPIN_MIN_LEG_CM:
            break
        a0, a1 = np.searchsorted(s, [s[j] - 4., s[j] - 1.5]); b0, b1 = np.searchsorted(s, [s[j] + 1.5, s[j] + 4.])
        if s[j] - s[i] < 3. or b1 >= len(r) or a1 <= a0 or b1 <= b0:
            continue
        u, v = r[a1] - r[a0], r[b1] - r[b0]
        if np.hypot(*u) > 1. and np.hypot(*v) > 1. and \
                abs(math.degrees(math.atan2(u[0] * v[1] - u[1] * v[0], float(np.dot(u, v))))) > 45.:
            return None
    return r[i], best[1]


def first_near(route, p, tol=1.5):
    """Index of the FIRST route point within tol of the route's closest approach to p. A route can pass a junction
    twice (v18: with the floor memory the planner sees a whole box and routes around it back to the junction):
    np.argmin then picked the return visit and measured the stem along the box side (spun 12 cm early)."""
    d = np.hypot(*(np.asarray(route, float) - p).T)
    return int(np.flatnonzero(d <= float(d.min()) + tol)[0])


def poly_dist(pts, poly):
    """Distance (cm) of each point to a polyline."""
    pts = np.asarray(pts, float).reshape(-1, 2); poly = np.asarray(poly, float)
    if len(poly) < 2:
        return np.hypot(*(pts - poly[:1]).T) if len(poly) else np.full(len(pts), np.inf)
    a, b = poly[:-1], poly[1:]; v = b - a; vv = np.maximum((v ** 2).sum(1), 1e-9)
    out = []
    for q in pts:
        t = np.clip(((q - a) * v).sum(1) / vv, 0., 1.)
        out.append(float(np.min(np.hypot(*(a + t[:, None] * v - q).T))))
    return np.array(out)


class TurnExecutor(object):
    """Executes a marked LEFT/RIGHT junction turn as a planned manoeuvre instead of pure pursuit on a polyline.

    Why (v11 failures, reproduced in sim_rt / sim_fast / sim_real):
      * pure pursuit aims 16 cm ahead, so it starts bending toward the exit arm while the junction is still
        ~10-16 cm away: the robot cuts the corner (turns too early) and can land on a neighbouring line;
      * the last ~11 cm before the junction are blind (view starts 8 cm ahead, junction cut radius 3.5 cm). The
        planner then sees only the crossing tape, without the squares, and hands over a STRAIGHT route. The
        remembered turn route was released when its corner passed the axle, so the half-started turn was
        abandoned and the robot drove straight on (the "sees the square but ignores it" symptom).

    Manoeuvre (all in the odometry world frame, so it survives the blind zone):
      APPROACH  junction confirmed on TURN_CONFIRM_FRAMES frames -> drive along the STEM line through the junction
                (route cut at the junction and continued straight), so nothing pulls the robot off early.
                The junction position is refined from every new sighting until it is TURN_FREEZE_CM ahead.
      ARC       when the axle is TURN_START_CM (= WHEEL_BASE/2 + lead) before the junction centre along the stem:
                inner wheel stopped, outer wheel TURN_OUTER_MOTOR. The axle then follows a circle of radius
                exactly WHEEL_BASE/2 that is tangent to the stem and ends on the exit line. The geometry depends only
                on the wheel base, not on the speed calibration (which only changes how long it takes).
      HANDOVER  after TURN_HANDOVER_MIN_DEG of turn, as soon as a NEW camera route starts under the robot and
                points within TURN_ALIGN_DEG of the heading -> back to normal line following.
                Safety: TURN_ARC_MAX_DEG of odometry yaw ends the arc even without a line.
    """

    def __init__(self):
        self.tx = None
        self.done = []                     # world positions of junctions already turned (never turned again)
        self.live = None                   # (route world, capture time) of the newest camera route
        self.handover = None               # planned exit route (world) handed to the follower when the arc ends

    def busy(self):
        return self.tx is not None and self.tx['n'] >= self.tx.get('need', C.TURN_CONFIRM_FRAMES)

    @staticmethod
    def _stem(route_r, node_r):
        """Unit direction of the line arriving at node_r (robot frame), from the route ~5 cm before it."""
        r = np.asarray(route_r, float)
        if len(r) >= 2:
            i = first_near(r, node_r)
            s = np.r_[0., np.cumsum(np.hypot(*np.diff(r[:i + 1], axis=0).T))] if i > 0 else np.zeros(1)
            if s[-1] >= 3.:
                # v13: measure 4..10 cm BEFORE the junction. The route is smoothed: its rounded corner starts up to
                # ~3 cm before the junction, so the last 5 cm (v12) tilted the stem 10-18 deg toward the turn.
                # v15: 3..9 cm before (a corner further back, e.g. a box corner, must not bend it), and ANY direction:
                # v13/v14 rejected a stem more than 60 deg off the robot's heading and fell back to the heading, so
                # with a corner before the junction the robot took that corner for the junction and rotated there
                if s[-1] >= 6.:
                    j0 = int(np.searchsorted(s, s[-1] - 9.)); j1 = int(np.searchsorted(s, s[-1] - 3.))
                else:
                    j0, j1 = 0, max(1, int(np.searchsorted(s, s[-1] - 2.)))
                d = r[min(j1, i)] - r[min(j0, max(0, j1 - 1))]
                n = float(np.hypot(*d))
                if n > 1.5:
                    return d / n
        return np.array([1., 0.])                           # stem not visible: the robot's own heading

    # Register a junction at its exposure pose so the initial approach survives later frame changes.
    def observe(self, cmd, t, motors):
        """New vision result (route + decided turn, robot frame at capture time t)."""
        pt = motors.pose_at(t)
        r = getattr(cmd, 'route', None) if cmd.mode == 'FOLLOW' else None
        if r is not None and len(r) >= 2:
            self.live = (to_world(np.asarray(r, float), pt), t)
        if self.tx is not None and self.tx['phase'] in ('arc', 'spin', 'spin2'):
            return
        # v13: a frame taken while the robot was turning fast places the junction badly (latency x yaw rate):
        # do not START or refine a turn from it (the live route above is still used for following)
        p0 = motors.pose_at(t - C.TURN_SPIN_CHECK_S)
        rate = abs((pt[2] - p0[2] + 180.) % 360. - 180.)
        cs = getattr(C, 'CORNER_SPIN', False) and (_CAUTION.get('on', False) or not getattr(C, 'SHARP_ONLY_NEAR_GREEN', False))
        marked = getattr(cmd, 'turn', None) is not None and getattr(cmd, 'turn')[1] in ('LEFT', 'RIGHT')
        if rate > max(C.TURN_SPIN_MAX_DEG, C.CORNER_SPIN_MAX_DEG if cs else 0.):
            DIAG.add('rotating-ignored-turn' if marked else 'rotating-ignored')     # v21 diagnosis only
            return
        turn = getattr(cmd, 'turn', None)
        if rate > C.TURN_SPIN_MAX_DEG:
            if marked:
                DIAG.add('rotating-ignored-turn')                                   # v21 diagnosis only
            turn = None                                     # too blurred in time for a junction; a corner may still do
        bend = None
        if (turn is None or turn[1] not in ('LEFT', 'RIGHT')) and cs and r is not None and len(r) >= 2 \
                and getattr(cmd, 'turn', None) is None:
            c = sharp_bend(r)
            if c is not None:                               # v18: an unmarked sharp corner = a turn with no choice
                bend = c[1]; turn = (c[0], 'LEFT' if bend > 0 else 'RIGHT')
        if turn is None or turn[1] not in ('LEFT', 'RIGHT'):
            if self.tx is not None and self.tx['n'] < self.tx.get('need', C.TURN_CONFIRM_FRAMES):
                self.tx = None                              # a single unconfirmed sighting: forget it
            return
        node_r = np.asarray(turn[0], float)
        node_w = to_world(node_r[None], pt)[0]
        if any(np.hypot(*(node_w - d)) < C.TURN_SAME_NODE_CM for d in self.done):
            DIAG.add('done-skip-corner' if bend is not None else 'done-skip-turn')   # v21 diagnosis only
            return                                          # this junction has been turned already
        a = math.radians(pt[2])
        sr = self._stem(r if r is not None else [], node_r)
        stem_w = np.array([math.cos(a) * sr[0] - math.sin(a) * sr[1], math.sin(a) * sr[0] + math.cos(a) * sr[1]])
        tx = self.tx
        if tx is not None and tx['side'] == turn[1] and np.hypot(*(tx['node'] - node_w)) < C.TURN_SAME_NODE_CM:
            if bend is None and tx.get('bend') is not None:
                tx['bend'] = None; tx['need'] = C.TURN_CONFIRM_FRAMES     # the planner decided a MARKED turn here: 90 deg
            if not tx['frozen']:
                if bend is not None and tx.get('bend') is not None:
                    tx['bend'] = .5 * (tx['bend'] + bend)
                if r is not None and len(r) >= 2:
                    tx['plan'] = self.live[0]               # route through this junction and beyond (exit + what follows)
                w = max(.5, 1. / (tx['n'] + 1.))           # nearer sightings are more accurate: weight them more
                tx['node'] = (1. - w) * tx['node'] + w * node_w
                st = (1. - w) * tx['stem'] + w * stem_w
                tx['stem'] = st / max(1e-9, float(np.hypot(*st)))
            tx['n'] += 1
        elif tx is None or tx['n'] < tx.get('need', C.TURN_CONFIRM_FRAMES):
            self.tx = dict(side=turn[1], node=node_w, stem=stem_w, n=1, phase='approach', frozen=False,
                           plan=self.live[0] if (r is not None and len(r) >= 2) else None,
                           bend=bend, need=C.CORNER_SPIN_CONFIRM if bend is not None else C.TURN_CONFIRM_FRAMES)
        # else: a confirmed turn is pending and this is another junction (further on): handled after this one

    def command(self, motors):
        """Command while a confirmed turn is being executed, else None (normal following)."""
        if not self.busy():
            return None
        tx = self.tx; pose = motors.pose()
        pos = np.array(pose[:2], float)
        d = float(np.dot(tx['node'] - pos, tx['stem']))     # distance still to go along the stem to the junction
        if tx['phase'] == 'approach':
            # v13: the arc geometry assumes the robot is ON the stem, pointing along it. When junctions follow each
            # other closely (box connectors) the next turn is handed over while the robot is still finishing the
            # previous one: wait until lined up, or start at the latest TURN_LATE_CM before the junction.
            a = math.radians(pose[2])
            err = abs(math.degrees(math.atan2(math.cos(a) * tx['stem'][1] - math.sin(a) * tx['stem'][0],
                                              math.cos(a) * tx['stem'][0] + math.sin(a) * tx['stem'][1])))
            off = abs(float(tx['stem'][0] * (pos[1] - tx['node'][1]) - tx['stem'][1] * (pos[0] - tx['node'][0])))
            lined_up = err <= C.TURN_START_MAX_ERR_DEG and off <= C.TURN_START_MAX_OFF_CM
            # v15: 'd' is measured along the junction's approach line, which only means something once the robot is
            # ON that line. With a corner before the junction (box area) the robot is not yet: v14 froze, cut across
            # the corner toward the line and rotated ~10 cm early. Now: follow the drawn route until lined up.
            if lined_up and d <= C.TURN_FREEZE_CM:
                tx['frozen'] = True
            spin = getattr(C, 'TURN_MODE', 'arc') == 'spin'
            if spin and d <= C.SPIN_START_CM:
                # v14: drive to the junction CENTRE, then rotate in place: needs no room before or after the junction,
                # so junctions 10-15 cm apart (crossing -> box, box corners) do not overlap their manoeuvres.
                # v15: rotate from the CURRENT heading to the exit line's direction (approach line -+ 90 deg), not a
                # fixed 90: after a corner just before the junction the robot often arrives 10-30 deg skewed.
                tx['phase'] = 'spin'; tx['yaw0'] = pose[2]; tx['t0'] = motors.last_t or 0.
                sg = 1. if tx['side'] == 'LEFT' else -1.
                stem_deg = math.degrees(math.atan2(tx['stem'][1], tx['stem'][0]))
                turn_deg = abs(tx['bend']) if tx.get('bend') is not None else 90.
                need = sg * (((stem_deg + sg * turn_deg) - pose[2] + 180.) % 360. - 180.)
                tx['spin_deg'] = float(min(135., max(45., need)))
                return self.command(motors)
            elif not spin and d <= C.TURN_START_CM and (lined_up or d <= C.TURN_LATE_CM):
                tx['phase'] = 'arc'; tx['yaw0'] = pose[2]; tx['t0'] = motors.last_t or 0.
            elif d < -C.TURN_SAME_NODE_CM:
                self.tx = None                              # passed it (should not happen): give up the turn
                return None
            else:
                rr = None
                if not tx['frozen'] and self.live is not None:
                    rr = self._live_stem(pose)               # junction still well in view: the live line, cut there
                if rr is None and not lined_up and tx.get('plan') is not None:
                    rr = self._stem_of(tx['plan'], pose)     # not on the approach line yet: the planned route to it
                if rr is None:
                    s = np.linspace(-(max(d, 0.) + 6.), 30., 73)    # the stem line, continued straight past the node
                    rr = to_robot(tx['node'] + np.outer(s, tx['stem']), pose)
                ahead = rr[rr[:, 0] > 0.]
                if len(ahead) < 2:
                    return None
                out, _, _ = follow(ahead, look=C.FAST_LOOKAHEAD_CM)
                out.mode = 'FOLLOW'
                return out
        sgn = 1. if tx['side'] == 'LEFT' else -1.
        turned = sgn * (pose[2] - tx['yaw0'])
        if tx['phase'] in ('spin', 'look', 'spin2'):
            # SPIN_YAW_GAIN = real rotation / odometry rotation for an in-place turn (calibrate_pivot.py spin)
            return self._spin(tx, pose, turned * getattr(C, 'SPIN_YAW_GAIN', 1.), sgn, motors)
        aligned = turned >= C.TURN_HANDOVER_MIN_DEG and self._aligned(pose, tx['t0'])
        if aligned or turned >= C.TURN_ARC_MAX_DEG:
            self.done = (self.done + [tx['node']])[-8:]
            self.handover = None if aligned else self._exit_plan(tx)
            self.tx = None
            return None
        o = C.TURN_OUTER_MOTOR
        return Command(0., o, 'FOLLOW') if sgn > 0 else Command(o, 0., 'FOLLOW')

    # ---------------------------------------------------------------- v14 in-place turn: rotate, look, finish
    # A settled camera view can refine the remainder of an in-place turn before handover.
    def _spin(self, tx, pose, turned, sgn, motors):
        """spin  : rotate in place to SPIN_STAGE1_DEG (odometry; error of the wheel model x 60 deg only)
           look  : wheels stopped until a camera frame taken AFTER the stop arrives (robot still: no latency error),
                   then measure the exit line's angle in it -> the rest of the rotation
           spin2 : rotate that rest (odometry over a small angle), done -> line following (+ exit plan if blind)"""
        now = motors.last_t or 0.
        # every rotation starts from standstill: a short kick breaks static friction so the REVERSING wheel does not
        # stall (a stalled wheel turns the in-place rotation into a pivot about it: the robot drives off sideways)
        if tx.get('rot_from') != tx['phase']:
            tx['rot_from'] = tx['phase']; tx['rot_t'] = now
        s = C.SPIN_KICK_MOTOR if now - tx['rot_t'] < C.SPIN_KICK_S else C.SPIN_MOTOR
        rot = Command(-s, s, 'FOLLOW') if sgn > 0 else Command(s, -s, 'FOLLOW')
        if tx['phase'] == 'spin':
            if turned < min(C.SPIN_STAGE1_DEG, tx.get('spin_deg', C.SPIN_DEG) - 25.) - C.SPIN_EARLY_DEG:
                return rot
            tx['phase'] = 'look'; tx['t_stop'] = now
        if tx['phase'] == 'look':
            fresh = self.live is not None and self.live[1] >= tx['t_stop'] + C.SPIN_SETTLE_S
            if not fresh and now - tx['t_stop'] < C.SPIN_LOOK_MAX_S:
                return Command(0., 0., 'FOLLOW')
            rest = tx.get('spin_deg', C.SPIN_DEG) - turned  # default: odometry
            tx['look'] = 'odometry'
            if fresh:
                r = to_robot(self.live[0], pose)
                r = r[r[:, 0] > -C.ROUTE_BEHIND_CM]
                h = heading_at_robot(r, along_cm=6.) if len(r) >= 3 else None
                if h is not None and abs(float(r[0, 1])) < 5. and -25. <= sgn * h <= 60.:
                    rest = sgn * h                          # the exit line seen from the stopped robot
                    tx['look'] = 'camera'
            tx['phase'] = 'spin2'; tx['target'] = turned + rest
        if tx['phase'] == 'spin2':
            if tx['target'] - turned > C.SPIN_EARLY_DEG * 0.5:
                return rot
            self.done = (self.done + [tx['node']])[-8:]
            self.handover = self._exit_plan(tx) if (tx.get('bend') is None or C.CORNER_SPIN_EXIT_PLAN) else None
            self.tx = None
            return None
        return None

    @staticmethod
    def _exit_plan(tx):
        """The part of the pre-turn route after the junction (world), when it really leaves along the turn side:
        the exit arm and what follows it (e.g. a box corner a few cm on, now hidden in the camera's blind zone)."""
        w = tx.get('plan')
        if w is None or len(w) < 3:
            return None
        i = first_near(w, tx['node'])
        if np.hypot(*(w[i] - tx['node'])) > 3.5 or i >= len(w) - 2:
            return None
        ex = w[i:]
        d = ex[min(len(ex) - 1, 6)] - ex[0]
        side = tx['stem'][0] * d[1] - tx['stem'][1] * d[0]     # > 0: the exit leaves to the left of the stem
        if (side > 0) != (tx['side'] == 'LEFT'):
            return None
        # only when the exit bends again soon (box corner just after the junction, hidden in the blind zone at the
        # end of the arc). A long straight exit is seen by the camera itself, and the pre-turn plan, placed by
        # odometry yaw that may be 10-20 deg off after a 90 deg arc, would only pull the robot off it.
        s = np.r_[0., np.cumsum(np.hypot(*np.diff(ex, axis=0).T))]
        u = d / max(1e-9, float(np.hypot(*d)))
        for k in range(1, len(ex)):
            if s[k] < 2.:
                continue
            v = ex[k] - ex[k - 1]; n = float(np.hypot(*v))
            if n > 1e-6 and float(np.dot(u, v / n)) < math.cos(math.radians(35.)):
                return ex if s[k] <= C.EXIT_PLAN_MAX_CM else None
        return None

    def _live_stem(self, pose):
        """Newest camera route up to the junction, continued straight on from there (robot frame), or None."""
        return self._stem_of(self.live[0], pose)

    def _stem_of(self, w, pose):
        """A world route up to the junction, continued straight on along the stem (robot frame), or None."""
        i = first_near(w, self.tx['node'])
        if np.hypot(*(w[i] - self.tx['node'])) > 3. or i < 2:
            return None
        ext = w[i] + np.outer(np.linspace(1., 30., 30), self.tx['stem'])
        return to_robot(np.vstack((w[:i + 1], ext)), pose)

    def _aligned(self, pose, t0):
        """A camera route captured after the arc began starts under the robot and runs straight ahead."""
        if self.live is None or self.live[1] < t0:
            return False
        r = to_robot(self.live[0], pose)
        r = r[r[:, 0] > -C.ROUTE_BEHIND_CM]
        if len(r) < 3 or abs(float(r[0, 1])) > C.TURN_ALIGN_LAT_CM + 0.3 * max(0., float(r[0, 0])):
            return False
        # the line must run straight ahead for a while: a planner route that starts with a synthetic stub
        # (junction / crossing tape just below the view) and bends after a few cm is NOT the exit line
        h1, h2 = heading_at_robot(r, along_cm=4.), heading_at_robot(r, along_cm=9.)
        return h1 is not None and h2 is not None and abs(h1) <= C.TURN_ALIGN_DEG and abs(h2) <= C.TURN_ALIGN_DEG


class FastFollower(object):
    """Steering between camera frames (FAST_CONTROL). The vision process plans a floor route every frame (~6 Hz,
    ~0.18 s old when it arrives). The motor loop re-steers every CONTROL_PERIOD_S on that route moved into the robot's
    CURRENT frame by odometry since the frame's capture time: delay compensated, corrections at 40 Hz, not 6 Hz.

    CORNER_MEMORY keeps only the short route segment needed across the camera blind zone. CORNER_PIVOT is a separate,
    optional mode that spins the robot in place at corners; the v11 smooth tracker leaves that mode disabled."""

    def __init__(self):
        self.world = None; self.held = False; self.pivot = 0; self.odo_seen = 0.; self.done = []; self.turn_w = None
        self.turner = TurnExecutor() if getattr(C, 'TURN_EXECUTOR', False) else None
        self.epoch = None
        self.guard = None          # (exit route world, odometer): after a turn, new routes must start on it for a while

    # Shift the turn timing by the obstacle pause so stopped time does not count as maneuver time.
    def resume_after_pause(self, dt, motors):
        """v19: the robot stood still dt seconds for an obstacle. Keep the route, the turn in progress and its votes
        (the robot did not move), but move the turn's clocks on: the 'look' wait counts from the resume, and a rotation
        that was interrupted starts again with its kick (the wheels are at rest)."""
        now = motors.last_t or 0.
        _ALLOC['spin_n'] = 0
        tx = self.turner.tx if self.turner is not None else None
        if tx is not None:
            if 't_stop' in tx:
                tx['t_stop'] += dt
            if 'rot_t' in tx:
                tx['rot_t'] = now

    # Accept new vision routes subject to the active turn and post-turn exit checks.
    def update(self, cmd, t, motors):
        """New vision result: its route (FOLLOW only) in world coordinates from the pose at the frame's capture time,
        with the remembered stretch between the axle and the view start joined in front of it."""
        r = getattr(cmd, 'route', None)
        memory = getattr(C, 'CORNER_MEMORY', getattr(C, 'CORNER_PIVOT', False))
        pivot = getattr(C, 'CORNER_PIVOT', False)
        if getattr(cmd, 'caution', False):
            _CAUTION['odo'] = motors.odometer_cm
        _CAUTION['on'] = 0. <= motors.odometer_cm - _CAUTION['odo'] <= getattr(C, 'CAUTION_HOLD_CM', 0.)
        # (>= 0: a stale mark from a previous run / a larger odometer reading must not hold caution on forever)
        if self.turner is not None:
            ep = getattr(cmd, 'epoch', None)
            if ep != self.epoch or cmd.mode == 'JUNCTION_FALLBACK':
                # START/STOP (robot may have been picked up and moved) or a U-turn: forget every pending turn
                self.turner = TurnExecutor(); self.epoch = ep
            self.turner.observe(cmd, t, motors)
        if cmd.mode == 'STOP' and memory:
            if self.world is not None:
                DIAG.add('route-memory')                 # v21 diagnosis only: nothing in view, the old route is kept
            return                                       # nothing in view (corner under the camera): keep the memory
        if cmd.mode != 'FOLLOW' or r is None or len(r) < 2:
            self.world = None; self.pivot = 0; self.turn_w = None
            return
        if self.guard is not None:
            if motors.odometer_cm - self.guard[1] > C.POST_TURN_GUARD_CM:
                self.guard = None
            elif self.turner is not None and self.turner.busy():
                pass
            else:
                ok = r is not None and len(r) >= 2 and cmd.mode == 'FOLLOW'
                if ok:
                    rw = to_world(np.asarray(r, float), motors.pose_at(t))
                    s_ = np.r_[0., np.cumsum(np.hypot(*np.diff(rw, axis=0).T))]
                    head = rw[s_ <= 8.]                   # the first 8 cm of the new route must lie ON the exit plan
                    f0 = to_robot(rw[:1], motors.pose())[0]
                    ok = s_[-1] >= 4. and len(head) >= 2 and f0[0] < C.BEV_X_MIN_CM + 5. and abs(f0[1]) < 4. and \
                        float(np.mean(poly_dist(head, self.guard[0]) <= C.POST_TURN_GATE_CM)) >= .8
                    # (it must also START under the robot: a piece of the plan further on is not where the robot is)
                if not ok:
                    DIAG.add('guard-reject')             # v21 diagnosis only: new route thrown away after a turn
                    return                               # not the exit line we turned onto: keep following the exit plan
                self.guard = None
        if getattr(C, 'BLIND_CORNER_GUARD', False) and self.world is not None and len(self.world) >= 2 \
                and not (self.turner is not None and self.turner.busy()) \
                and self._blind_corner(motors.pose()) and not self._agrees(r, t, motors):
            # v16: the kept route bends sharply in the camera's blind zone just ahead (box corner, junction). The
            # camera cannot see that bend any more: a frame now sees only the tape running ACROSS the view and the
            # planner misreads it (NO_RULE, diagonal route to the next box, digital twin 2026-12-09). Keep the route
            # that saw the bend until the robot has passed it, unless the new frame agrees with it.
            self.odo_seen = motors.odometer_cm
            return
        if memory and self.turner is None and self._committed(motors.pose()):
            self.odo_seen = motors.odometer_cm
            DIAG.add('committed-kept')                   # v21 diagnosis only
            return                                       # the corner is in the camera's blind zone: keep the route that saw it
        self.odo_seen = motors.odometer_cm
        pt = motors.pose_at(t)
        new = to_world(np.asarray(r, float), pt)
        turn = getattr(cmd, 'turn', None) if self.turner is None else None
        if turn is not None:                             # a marked LEFT/RIGHT decided at this floor point
            self.turn_w = to_world(np.asarray(turn[0], float)[None], pt)[0]
        else:
            # Do not let a prior junction authorize a later nearby corner. A still-active decision is protected by
            # _committed above; once the live planner supplies a new route without that turn, forget the old location.
            self.turn_w = None
        self.held = bool(getattr(cmd, 'held', False))
        if memory and self.world is not None and len(self.world) >= 2:
            d = np.hypot(*(self.world - new[0]).T); k = int(np.argmin(d))
            # the old route reaches the new one's first point: keep the old stretch BEFORE it (the part now out of view)
            if d[k] <= C.ROUTE_JOIN_CM and k > 0:
                old = self.world[:k]
                old = old[to_robot(old, motors.pose())[:, 0] > -C.ROUTE_BEHIND_CM]    # only what is still near the axle
                new = np.vstack((old, new)) if len(old) else new
        self.world = new

    def _blind_corner(self, pose):
        """A sharp bend (> BLIND_GUARD_DEG) on the kept route between the axle and BLIND_GUARD_CM ahead."""
        rr = to_robot(self.world, pose)
        rr = densify(rr[rr[:, 0] > -2.])
        if len(rr) < 5:
            return False
        s = np.r_[0., np.cumsum(np.hypot(*np.diff(rr, axis=0).T))]
        for i in range(1, len(rr) - 1):
            if rr[i, 0] > C.BLIND_GUARD_CM:
                break
            a = int(np.searchsorted(s, s[i] - 2.)); b = int(np.searchsorted(s, s[i] + 2.))
            if a >= i or b <= i or b >= len(rr):
                continue
            u, v = rr[i] - rr[a], rr[b] - rr[i]
            nu, nv = np.hypot(*u), np.hypot(*v)
            if nu < 1e-6 or nv < 1e-6:
                continue
            if rr[i, 0] > 0. and np.degrees(np.arccos(np.clip(np.dot(u, v) / (nu * nv), -1., 1.))) > C.BLIND_GUARD_DEG:
                return True
        return False

    def _agrees(self, r, t, motors):
        """The new route's first 8 cm (from where the robot is) lie on the kept route."""
        if r is None or len(r) < 2:
            return False
        rw = to_world(np.asarray(r, float), motors.pose_at(t))
        rr = to_robot(rw, motors.pose())
        rw = rw[rr[:, 0] > -2.]
        if len(rw) < 2:
            return False
        s_ = np.r_[0., np.cumsum(np.hypot(*np.diff(rw, axis=0).T))]
        head = rw[s_ <= 8.]
        return len(head) >= 2 and float(np.mean(poly_dist(head, self.world) <= C.BLIND_AGREE_CM)) >= .8

    def _committed(self, pose):
        """A sharp corner on the kept route lies between the axle and where the camera can still resolve a junction
        (BEV_X_MIN + the planner's node cut radius): a new frame cannot see that junction any more (its stem and the
        node fall below the view), so it must not replace the route that did see it. Holds until the turn there is done."""
        if self.pivot:
            return True
        if self.world is None or len(self.world) < 2:
            return False
        r = to_robot(self.world, pose); r = densify(r[r[:, 0] > -C.ROUTE_BEHIND_CM])
        c = first_corner(r) if len(r) >= 2 else None
        if c is None:
            return False
        x, y = c[1]
        if not (-1. < x < C.BEV_X_MIN_CM + C.BLIND_NODE_CM) or abs(y) > C.CORNER_LAT_CM:
            return False
        w = to_world(np.asarray(c[1], float)[None], pose)[0]
        # only a junction turn the planner DECIDED (squares seen) is defended; a bare corner stays open to later frames
        if self.turn_w is None or np.hypot(*(w - self.turn_w)) > C.CORNER_REACHED_CM + C.BLIND_NODE_CM:
            return False
        return not any(np.hypot(*(w - d)) < C.CORNER_REACHED_CM for d in self.done)

    # The confirmed turn executor gets first use of the route before ordinary line following.
    def command(self, cmd, motors):
        """FOLLOW command from the kept route at the current pose; any other mode passes through unchanged."""
        memory = getattr(C, 'CORNER_MEMORY', getattr(C, 'CORNER_PIVOT', False))
        pivot = getattr(C, 'CORNER_PIVOT', False)
        if self.turner is not None and cmd.mode in ('FOLLOW', 'STOP'):
            out = self.turner.command(motors)
            if out is None and self.turner.handover is not None:
                # arc ended on odometry (no aligned line in view yet): follow the exit the camera saw before the turn
                self.world = self.turner.handover; self.turner.handover = None
                self.guard = (self.world, motors.odometer_cm)
            if out is not None:                          # a confirmed marked turn owns the wheels until it is done
                for k in ('epoch', 'armed'):
                    if hasattr(cmd, k):
                        setattr(out, k, getattr(cmd, k))
                tx = self.turner.tx
                out.junction = 'TURN %s %s' % (tx['side'], tx['phase']) if tx else 'TURN done'
                self.odo_seen = motors.odometer_cm       # the blind-zone memory restarts after the manoeuvre
                return out
        blind = cmd.mode == 'STOP' and memory
        if self.world is None or not (cmd.mode == 'FOLLOW' or blind):
            self.pivot = 0
            return cmd
        if blind and motors.odometer_cm - self.odo_seen > C.ROUTE_MEMORY_CM and not self.pivot:
            self.world = None
            DIAG.add('route-memory-used-up')             # v21 diagnosis only
            return cmd                                   # remembered route used up: back to the old behaviour (coast)
        r = to_robot(self.world, motors.pose())
        keep = r[:, 0] > -C.ROUTE_BEHIND_CM
        r = densify(r[keep])
        if len(r) < 2:
            return cmd
        out = None
        if pivot:
            out = self._corner(r, motors.pose())
        if out is None and pivot:
            c = first_corner(r)
            if c is not None:                            # a corner ahead: follow ONLY the approach leg up to it (no early arc)
                r = r[:c[0] + 1]
        if out is None:
            ahead = r[r[:, 0] > 0.]
            if len(ahead) < 2:
                return cmd
            out, _, _ = follow(ahead, held=self.held, look=adaptive_lookahead(ahead, base_look()))
        for k in ('epoch', 'armed', 'junction'):
            if hasattr(cmd, k):
                setattr(out, k, getattr(cmd, k))
        return out

    def _corner(self, r, pose):
        """Drive to a sharp corner, then turn in place over it. None -> ordinary following."""
        if self.pivot:                                   # turning in place until the exit point is straight ahead
            g = to_robot(self.exit_world[None], pose)[0]
            h = math.degrees(math.atan2(g[1], g[0]))
            turned = abs(pose[2] - self.pivot_yaw0)
            if abs(h) <= C.PIVOT_DONE_DEG or (h > 0) != (self.pivot > 0) or turned > C.PIVOT_MAX_DEG:
                self.pivot = 0
                self.done = (self.done + [np.array(pose[:2], float)])[-4:]     # this corner is turned: no longer committed
                return None
            p = C.PIVOT_COMMAND * self.pivot
            return Command(-p, p, 'FOLLOW')
        c = first_corner(r)
        if c is None:
            return None
        i, pt = c
        if pt[0] > C.CORNER_REACHED_CM or abs(pt[1]) > C.CORNER_LAT_CM:
            return None                                  # still far (follow() aims at it) or not on our line
        if pt[0] > C.PIVOT_AT_CM:                         # close: straight onto it, no arc
            v = C.MIN_MOVING_MOTOR
            k = 2. * pt[1] / max(1., pt[0] ** 2 + pt[1] ** 2)       # small heading trim toward the corner point
            dv = max(-.01, min(.01, k * C.WHEEL_BASE_CM / 2. * v))
            return Command(v - dv, v + dv, 'FOLLOW')
        # axle over the corner: turn toward the exit leg (a point PIVOT_EXIT_LOOK_CM along it, fixed on the floor)
        ex = r[i:]
        if len(ex) < 2:
            return None
        g = goal(ex - pt, C.PIVOT_EXIT_LOOK_CM) + pt
        h = math.degrees(math.atan2(g[1], g[0]))
        if abs(h) <= C.PIVOT_DONE_DEG:
            return None
        self.pivot = 1 if h > 0 else -1
        self.exit_world = to_world(g[None], pose)[0]; self.pivot_yaw0 = pose[2]
        p = C.PIVOT_COMMAND * self.pivot
        return Command(-p, p, 'FOLLOW')
