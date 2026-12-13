# -------------------------------------------------------------------------
# What this file does:
# Walks the tape graph using the green-square rules. Returns a floor
# route and turn decisions, with evidence tracked by junction and approach.
# -------------------------------------------------------------------------
"""Decision core v2: the official rules and nothing else (reports/SPEC_track_rules.md, 21ES_ClassProject_v3.pdf 1.3, 1.5).

Per frame, on the bird's-eye tape graph (planner.build_graph):
  1. Start on the line under/ahead of the robot.
  2. Follow it. Bends and corners without a junction are just the line: follow them.
  3. At a junction (3 or 4 branches), the action comes ONLY from green squares that belong to it:
       a square belongs to the junction if it sits BESIDE the incoming line and BEFORE the crossing line
       (official: 25 mm markers placed just before the intersection; squares past it are for other directions).
       one side -> LEFT / RIGHT; one on each side, level with each other -> U_TURN; none -> STRAIGHT.
     STRAIGHT takes the branch straight ahead. Strips, stubs and connectors off the path are never taken unmarked.
     No straight branch and no marker (official "impossible") -> the route ends at the junction.
  4. Where the line ends inside the view, it continues ONLY on tape straight ahead on the same line
     (official gaps: straight sections only, <= 20 cm). Never sideways, never to a parallel or perpendicular line.
Ground frame: X forward, Y left, cm, origin = wheel axle midpoint.
"""
import math

import numpy as np

import config as C
import planner as P
from planner import Planner, build_graph, cluster, direction_at, length, oriented, signed_deg, unit

# Every threshold derives from the official field dimensions (21ES_ClassProject_v3.pdf) plus ONE perception margin.
# Nothing here depends on a particular layout.
SQ = C.RULE_MARKER_CM            # 2.5 cm green square (1.5.2)
TAPE = C.RULE_TAPE_MAX_CM        # line 1-2 cm wide (1.3.1)
TOL = 1. + C.RULE_TOLERANCE      # +-5% on all measurements (1.7.5)
ERR = C.PERCEPTION_ERR_CM        # floor-position error of a detected square / junction centre
# a square touching the line sits TAPE/2 + SQ/2 from the line's centre; it is "beside" the line within the error margin
# the lateral offset is the difference of TWO measured positions (square and line), so its margin is 2 x ERR (as MK_BEFORE)
MK_LAT_MIN_CM = max(0.5, TAPE / 2. + SQ / 2. - 2. * ERR)
MK_LAT_MAX_CM = (TAPE / 2. + SQ / 2.) * TOL + ERR
# "just before the intersection" (1.5.6): its centre is TAPE/2 + SQ/2 before the crossing line's centre
MK_BEFORE_CM = (TAPE / 2. + SQ / 2.) * TOL + 2. * ERR
MK_PAST_CM = 0.                  # past the crossing line's centre -> the square belongs to another approach direction
UTURN_LEVEL_CM = SQ / 2. + ERR   # a U-turn pair is level, one on each side of the line (1.5.4)
STRAIGHT_DEG = 35.               # intersections are perpendicular (1.5.5): straight vs side branches split well clear of 45/90
STRAIGHT_RECOVER_DEG = 40.       # small IPM/skeleton error margin; never reaches a normal 90-degree side branch
SIDE_DEG = 45.
CROSS_MIN_DEG = 60.              # perpendicular crossing line, with turn/skew tolerance
GAP_MAX_CM = C.RULE_GAP_MAX_CM * TOL + ERR   # gaps <= 20 cm, on straight sections only (1.3.2)
GAP_LAT_CM = TAPE / 2. + ERR     # the tape after a gap continues the SAME line: on its extension ...
GAP_DIR_DEG = 20.                # ... and running the same way
SPUR_CM = 2. * TAPE              # a dead-end piece shorter than twice the tape width is mask noise, not a branch

class Planner2(Planner):
    """Same interface as planner.Planner (label, uturn, first_turn, nodes, step, reset)."""

    # Classify each square relative to the incoming tape, which can be angled across the camera view.
    def markers_at(self, node, vin, markers, free):
        """Squares belonging to this junction: beside the incoming line, before the crossing. -> (left, right) lists of (index, along)."""
        left, right = [], []
        for mi in free:
            d = markers[mi] - node
            along = float(np.dot(d, vin))                    # < 0: before the junction centre
            lat = float(vin[0] * d[1] - vin[1] * d[0])      # > 0: left of the incoming line
            if not (-MK_BEFORE_CM <= along <= MK_PAST_CM) or not (MK_LAT_MIN_CM <= abs(lat) <= MK_LAT_MAX_CM):
                continue
            (left if lat > 0 else right).append((mi, along))
        return left, right

    def decide2(self, node, vin, markers, free):
        left, right = self.markers_at(node, vin, markers, free)
        used = [mi for mi, _ in left + right]
        if left and right and min(abs(a - b) for _, a in left for _, b in right) <= UTURN_LEVEL_CM:
            return 'U_TURN', used
        if left and right:                                   # not level: the nearer one (closest to the crossing) marks it
            l, r = max(a for _, a in left), max(a for _, a in right)
            return ('LEFT' if l > r else 'RIGHT'), used
        return ('LEFT' if left else 'RIGHT' if right else 'STRAIGHT'), used

    @staticmethod
    def branches(n, node, vin, segs, used):
        """(segment, entry end, angle deg from arrival) of every branch leaving junction n (skeleton loops skipped)."""
        out = []
        for k, s in enumerate(segs):
            if k in used:
                continue
            for e in (0, 1):
                if s['ends'][e] == n and s['ends'][1 - e] != n:
                    p = oriented(s, e)
                    if s['ends'][1 - e] is None and s['inside'][1 - e] and length(p) < SPUR_CM:
                        continue                              # spur: ends inside the view, too short to be a path
                    out.append((k, e, signed_deg(vin, unit(p[min(len(p) - 1, P.N46)] - node)), 0))
        return out

    @staticmethod
    # Allow a straight gap only when the next tape piece is close to the same heading and lateral line.
    def gap_ahead(path, vin, segs, used):
        """Tape across a gap: starts within GAP_MAX_CM ahead, on the line's extension, running the same way."""
        best, bd = None, GAP_MAX_CM
        for k, s in enumerate(segs):
            if k in used:
                continue
            for e in (0, 1):
                p = oriented(s, e)
                rel = p[0] - path[-1]
                ahead = float(np.dot(rel, vin))
                lat = abs(float(vin[0] * rel[1] - vin[1] * rel[0]))
                # direction is only measurable on a piece of real length; short dashes are judged by position alone
                same_way = length(p) < C.RULE_STRAIGHT_BEFORE_GAP_CM or abs(signed_deg(vin, direction_at(p, False))) <= GAP_DIR_DEG
                if 0.5 < ahead < bd and lat <= GAP_LAT_CM and same_way:
                    best, bd = (k, e), ahead
        return best

    def walk(self, nodes, segs, first, markers):
        i, j = first[:2]
        self.no_rule = False
        labels, consumed = [], set()
        path = np.empty((0, 2))
        used = set() if i == 'node' else {i} if i != 'mid' else {j}
        if i == 'mid':
            p = segs[j]['pts']; idx = first[2]
            d = unit(p[min(len(p) - 1, idx + P.N15)] - p[max(0, idx - P.N15)])
            # intersections are perpendicular (1.5.5): only tape near 90 deg to the heading is a crossing line;
            # anything closer to the heading is the robot's own line (e.g. robot pushed/turned off its line)
            # v18: while the robot rotates in place (box corner) its OWN line sweeps through the view at 60-80 deg:
            # reading it as a crossing line made a T out of it and sent the robot down the box connector
            own = math.cos(math.radians(CROSS_MIN_DEG if not getattr(self, 'rotating', False) else C.ROTATING_CROSS_DEG))
            if abs(d[0]) >= own:
                e = 0 if d[0] > 0 else 1
                pending = ('seg', j, e, idx if e == 0 else len(p) - 1 - idx)
            else:                                            # runs across: a crossing line, the stem is below the view
                node = p[idx]; vin0 = self.arrival(); path = np.array([node - 6. * vin0])
                pending = ('mid', j, idx, node, vin0)
        else:
            pending = ('node', j) if i == 'node' else ('seg', i, j, 0)
        for _ in range(12):
            if pending[0] == 'mid':
                _, k, idx, node, vin = pending
                p = segs[k]['pts']; n_ = len(p)
                exits = [(k, e, signed_deg(vin, unit(oriented(segs[k], e)[min(n_ - 1, off + P.N46)] - node)), off)
                         for e, off in ((0, idx), (1, n_ - 1 - idx)) if n_ - off > 5]
            elif pending[0] == 'node_from':                  # junction reached across a cut stem (direction known)
                k0, vin = pending[1], pending[2]; node = nodes[k0]
                exits = self.branches(k0, node, vin, segs, used)
            elif pending[0] == 'node':
                k0 = pending[1]; node = nodes[k0]; vin = self.arrival()
                path = np.array([node - 6. * vin])
                exits = self.branches(k0, node, vin, segs, used)
                if not exits:                                # no branch: the stem to the junction just ahead was cut by the node radii
                    ahead = [q for q in range(len(nodes)) if q != k0 and 0. < float(np.dot(nodes[q] - node, vin))
                             and np.hypot(*(nodes[q] - node)) <= 2. * P.NODE_R_CM + P.ATTACH_CM]
                    if ahead:
                        q = min(ahead, key=lambda q: np.hypot(*(nodes[q] - node)))
                        vin = unit(nodes[q] - node); path = np.vstack((path, node)); pending = ('node_from', q, vin)
                        continue
                if len(exits) <= 1:                          # one real branch: not a junction, just the line
                    if not exits:
                        break
                    k2, e2, _, off2 = exits[0]; used.add(k2); pending = ('seg', k2, e2, off2)
                    continue
            else:
                _, k, e, off = pending
                p = oriented(segs[k], e)[off:]
                path = np.vstack((path, p)); vin = direction_at(path, True)
                en, inside = segs[k]['ends'][1 - e], segs[k]['inside'][1 - e]
                if en is None:
                    if not inside:
                        break                                # leaves the view: the line continues
                    g = self.gap_ahead(path, vin, segs, used)
                    if g is None:
                        break                                # line ends here; nothing on its extension
                    used.add(g[0]); pending = ('seg', g[0], g[1], 0)
                    continue
                node = nodes[en]; exits = self.branches(en, node, vin, segs, used)
                if len(exits) <= 1:                          # a bend the skeleton split: just the line
                    path = np.vstack((path, node))
                    if not exits:
                        break
                    k2, e2, _, off2 = exits[0]; used.add(k2); pending = ('seg', k2, e2, off2)
                    continue
            free = [mi for mi in range(len(markers)) if mi not in consumed]
            action, mine = self.decide2(node, vin, markers, free)
            consumed.update(mine)
            shown = action
            if getattr(C, 'DECISION_VOTING', False):
                action, shown = self._vote(node, action, vin)
            elif C.TURN_HOLD in ('remember', 'both'):
                action = shown = self._remembered(node, action, vin)
            # only junctions decided STRAIGHT (or still waiting for votes, 'LEFT?') lie before this one on the route
            clear = all(l not in ('LEFT', 'RIGHT', 'U_TURN', 'NO_RULE') for l in labels)
            labels.append(shown)
            path = np.vstack((path, node))
            if action in ('LEFT', 'RIGHT'):
                self._turn_nodes.append(np.array(node, float))
                # v13: hand the FIRST marked turn on the route to the motor side even when unmarked (straight) junctions
                # come before it (box sides: a stub T a few cm before the marked T). v11/v12 waited until the robot had
                # passed every junction before it, so the turn reached the motors late (see V13_CHANGELOG).
                first_ok = clear if getattr(C, 'TURN_AFTER_STRAIGHTS', False) else len(labels) == 1
                if self.first_turn is None and first_ok:
                    self.first_turn = (np.array(node, float), action)
            # Return the U-turn location to the runtime. Other decisions must choose a usable exit.
            if action == 'U_TURN':
                self.uturn = node
                break
            if action == 'STRAIGHT':
                fwd = [x for x in exits if abs(x[2]) <= STRAIGHT_DEG]
                pick = min(fwd, key=lambda x: abs(x[2])) if fwd else None
                if pick is None:
                    g = self.gap_ahead(path, vin, segs, used | {x[0] for x in exits})
                    if g is not None:                        # straight ahead across a gap
                        used.add(g[0]); pending = ('seg', g[0], g[1], 0); continue
                    # A real forward branch can be measured a few degrees outside
                    # the nominal 35-degree split after IPM warping and skeleton
                    # thinning.  Recover only that narrow case; never choose a
                    # side branch as "straight".
                    soft = [x for x in exits if abs(x[2]) <= STRAIGHT_RECOVER_DEG]
                    if soft:
                        pick = min(soft, key=lambda x: abs(x[2]))
                        labels[-1] = 'STRAIGHT'
                        k, e, _, off = pick
                        used.add(k); pending = ('seg', k, e, off); continue
                    labels[-1] = 'NO_RULE'                   # T reached from its stem with no marker (official: impossible)
                    self.no_rule = True
                    break
            else:
                target = 90. if action == 'LEFT' else -90.
                side = [x for x in exits if abs(x[2]) >= SIDE_DEG and (x[2] > 0) == (action == 'LEFT')]
                pick = min(side, key=lambda x: abs(x[2] - target)) if side else None
                if pick is None:                             # side branch not visible yet: draw it, join what it meets
                    a = math.radians(target); c, s_ = math.cos(a), math.sin(a)
                    ex = np.array([c * vin[0] - s_ * vin[1], s_ * vin[0] + c * vin[1]])
                    tail = node + np.outer(np.linspace(1., P.EXIT_CM, 20), ex)
                    join = self.join(tail, segs, used)
                    if join is None:
                        path = np.vstack((path, tail)); break
                    t, k, idx = join
                    path = np.vstack((path, tail[:t])); used.add(k)
                    n_ = len(segs[k]['pts'])
                    if min(idx, n_ - 1 - idx) * P.PT_CM < P.ATTACH_CM:
                        pending = ('seg', k, 0 if idx < n_ / 2 else 1, 0)
                    else:
                        pending = ('mid', k, idx, segs[k]['pts'][idx], ex)
                    continue
            k, e, _, off = pick
            used.add(k); pending = ('seg', k, e, off)
        return path, labels

    # Vote by physical junction and arrival direction so a later visit can have a different rule.
    def _vote(self, node, raw, vin):
        """v13: the decision of a junction is VOTED over the frames that see its square zone fully.

        A single frame decided and was remembered in v11/v12: one green reflection or a square belonging to the
        next junction made a LEFT/RIGHT (the robot turned with no square) or a U_TURN (fired at once). Now:
          * each frame whose junction is DECISION_OVERRIDE_CM..DECISION_VOTE_MAX_CM ahead (squares fully in view)
            adds one vote for what it saw: STRAIGHT / LEFT / RIGHT / U_TURN, per junction AND arrival heading;
          * a turn is decided once it has TURN_VOTES votes (U_TURN: UTURN_VOTES and at least as many as any turn).
            STRAIGHT votes do not cancel it: far frames often miss small squares, a turn seen twice is real;
          * closer than DECISION_OVERRIDE_CM the squares leave the view: no more votes, the result is kept;
          * a junction first seen already close (just after another turn) has no votes: its raw LEFT/RIGHT is used.
        -> (action used for the path, label shown) e.g. ('STRAIGHT', 'LEFT?') while a LEFT waits for its 2nd vote.
        """
        w = self._world(node)
        h = self.yaw + math.degrees(math.atan2(vin[1], vin[0]))
        e = None
        for v in self.votes:
            if np.hypot(*(v['w'] - w)) < 6. and abs((h - v['h'] + 180.) % 360. - 180.) <= C.DECISION_HEADING_DEG:
                e = v; break
        if e is None:
            e = dict(w=w, h=h, n={}, zone=0); self.votes.append(e)
        if getattr(C, 'DECISION_VOTE_MIN_CM', C.DECISION_OVERRIDE_CM) <= node[0] <= C.DECISION_VOTE_MAX_CM:
            e['n'][raw] = e['n'].get(raw, 0) + 1; e['zone'] += 1
            e['w'] = 0.7 * e['w'] + 0.3 * w
        n = e['n']
        u, l, r = n.get('U_TURN', 0), n.get('LEFT', 0), n.get('RIGHT', 0)
        if u >= C.UTURN_VOTES and u >= max(l, r):
            return 'U_TURN', 'U_TURN'
        if max(l, r) >= C.TURN_VOTES:
            a = 'LEFT' if l >= r else 'RIGHT'
            return a, a
        vmin = getattr(C, 'DECISION_VOTE_MIN_CM', C.DECISION_OVERRIDE_CM)
        if e['zone'] == 0 and node[0] < vmin and raw in ('LEFT', 'RIGHT'):
            return raw, raw                                  # first seen already close: nothing better to go on
        if node[0] < vmin and 0 < e['zone'] <= getattr(C, 'LATE_VOTE_FRAMES', 0) and max(l, r) == 1 and u == 0:
            a = 'LEFT' if l else 'RIGHT'                     # v15: seen late (box area), one clear sighting: act on it
            return a, a
        pend = max(('U_TURN', u), ('LEFT', l), ('RIGHT', r), key=lambda x: x[1])
        return 'STRAIGHT', (pend[0] + '?') if pend[1] else 'STRAIGHT'

    # Keep the non-voting decision path available when the voting option is disabled.
    def _remembered(self, node, action, vin=None):
        """Remember one decision for one physical junction AND one approach direction.

        v11 matched a remembered decision by floor position alone and let a STRAIGHT stored once (first frame within
        20 cm) block every later sighting of the squares. Two failure modes on the real field:
          * one frame where the square fell just outside the marker window (detector miss, junction centre estimated
            1-2 cm off, glare) locked the junction to STRAIGHT: the robot showed the green square and drove past it;
          * box tiles bring the robot back near the same floor point from another direction (around a box, after a
            U-turn): the old decision for the other direction was replayed there.
        v12: a decision is keyed by position + arrival heading (DECISION_HEADING_DEG), and a stored STRAIGHT is
        upgraded to a turn while the junction is still far enough for its squares to be fully in view
        (DECISION_OVERRIDE_CM). Turns are never downgraded (squares leave the view before the junction is reached).
        """
        w = self._world(node)
        h = None
        if vin is not None and getattr(C, 'DECISION_HEADING_DEG', None):
            h = self.yaw + math.degrees(math.atan2(vin[1], vin[0]))
        for i, (p, a, *rest) in enumerate(self.turns):
            if np.hypot(*(p - w)) >= 6.:
                continue
            ph = rest[0] if rest else None
            if h is not None and ph is not None and abs((h - ph + 180.) % 360. - 180.) > C.DECISION_HEADING_DEG:
                continue                                     # same place, other approach direction: not this decision
            if a == 'STRAIGHT' and action in ('LEFT', 'RIGHT', 'U_TURN') and node[0] >= getattr(C, 'DECISION_OVERRIDE_CM', 1e9):
                self.turns[i] = (p, action, ph)              # the squares are now seen clearly: upgrade
                return action
            return a
        near_enough = node[0] <= C.BEV_X_MIN_CM + 12.
        if action in ('LEFT', 'RIGHT', 'U_TURN') or near_enough:
            self.turns.append((w, action, h))
        return action
