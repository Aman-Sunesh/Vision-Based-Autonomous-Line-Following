# -------------------------------------------------------------------------
# What this file does:
# Turns each camera mask and set of detections into a floor route and wheel
# request. Uses the motor loop’s shared pose and arm state for short memory.
# -------------------------------------------------------------------------
import math
"""Per-frame vision step: camera mask -> bird's-eye mask -> planner.py path -> pure pursuit.
U-turns are handed to legacy_turn's stop-and-spin; LEFT/RIGHT are only ever driven along the planned path."""
import cv2
import numpy as np

import config as C
import holefill
from messages import Command
from controller_ipm import follow, smooth_route
from planner import Planner, U_FIRE_CM
from planner2 import Planner2
from markers import junction_boxes_floor, green_floor, green_color_bev


class RTPipeline(object):
    def __init__(self, ipm):
        self.ipm = ipm
        self.planner = Planner2() if getattr(C, 'PLANNER', 'v1') == 'v2' else Planner()
        self.epoch = None
        self.markers = []; self.label = ''
        self._streak = None          # commit v2: (side, junction world xy, consecutive frames)

    def _caution(self, route):
        """v17 caution: a green square ahead, a junction on the route, or a sharp bend close ahead."""
        if not getattr(C, 'CAUTION', False):
            return False
        if any(0. <= m[0] <= C.CAUTION_GREEN_CM for m in self.markers):
            return True
        if self.label and self.label not in ('',):
            return True
        r = np.asarray(route, float)
        if len(r) >= 3:
            s = np.r_[0., np.cumsum(np.hypot(*np.diff(r, axis=0).T))]
            for i in range(1, len(r) - 1):
                if s[i] > C.CAUTION_BEND_CM:
                    break
                a = int(np.searchsorted(s, s[i] - 2.5)); b = int(np.searchsorted(s, s[i] + 2.5))
                if a >= i or b <= i or b >= len(r):
                    continue
                u, v = r[i] - r[a], r[b] - r[i]
                nu, nv = np.hypot(*u), np.hypot(*v)
                if nu > 1e-6 and nv > 1e-6 and np.dot(u, v) / (nu * nv) < np.cos(np.radians(C.CAUTION_BEND_DEG)):
                    return True
        return False

    # Register old floor pixels in the current robot frame and consult them only in blind regions.
    def _memory(self, bev, yaw, odo, epoch):
        """v18 short floor memory. The bird's-eye view has curved blind edges (bottom corners): a junction 10 cm past a
        box corner sits there while the robot drives toward the corner, so each frame alone shows the corner fused
        with the connector and the planner routed across the box (digital twin, 2026-12-09). The tape seen on the
        last frames is moved into the current robot frame by odometry (distance + yaw since then) and fills ONLY the
        pixels the camera cannot see now; what the camera sees always wins. Each remembered pixel has an age and is
        dropped after BEV_MEMORY_FRAMES frames, and everything is forgotten on START/STOP or a U-turn."""
        vis = holefill._vis((C.LF_PROC_H, C.LF_PROC_W), self.ipm)
        m = getattr(self, '_mem', None)
        out = bev
        if m is not None and m['epoch'] == epoch:
            dyaw = math.radians((yaw - m['yaw'] + 180.) % 360. - 180.); dd = odo - m['odo']
            # only while driving: an in-place rotation is where odometry yaw is worst (motor lag: ~10 deg per spin)
            if abs(dd) < 15. and abs(dyaw) <= math.radians(C.BEV_MEMORY_MAX_TURN_DEG):
                tx, ty = dd * math.cos(dyaw / 2.), dd * math.sin(dyaw / 2.)    # robot motion in the old frame (arc)
                c, s_ = math.cos(dyaw), math.sin(dyaw)
                r = C.BEV_RES_CM; X0, Y0 = C.BEV_X_MAX_CM, C.BEV_Y_HALF_CM
                # pixel (u=col, v=row) -> ground (x = X0 - v r, y = Y0 - u r); new = R(-dyaw)(old - t)
                # build the inverse map: for each NEW pixel, where it was in the OLD image
                # old = R(dyaw) new + t
                A = np.array([[c, -s_], [s_, c]])
                # new ground g = [X0 - v r, Y0 - u r] = G (u, v, 1); old ground = A g + t; old pixel = P old ground
                G = np.array([[0., -r, X0], [-r, 0., Y0]])
                P = np.array([[0., -1. / r, Y0 / r], [-1. / r, 0., X0 / r]])
                Mg = np.vstack((np.hstack((A, np.array([[tx], [ty]]))), [0., 0., 1.]))
                M = P @ Mg @ np.vstack((G, [0., 0., 1.]))
                h, w = bev.shape
                warp = lambda a_: cv2.warpAffine(a_, M, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                                 borderValue=255)
                age, seen = warp(m['age']), warp(m['seen'])
                old = (age < C.BEV_MEMORY_FRAMES) & ~vis
                known = (seen < C.BEV_MEMORY_FRAMES) & ~vis      # floor seen recently (tape or not)
                out = bev | old
                age = np.where(vis, 255, np.minimum(age.astype(np.int16) + 1, 255)).astype(np.uint8)
                age[bev] = 0
                seen = np.where(vis, 0, np.minimum(seen.astype(np.int16) + 1, 255)).astype(np.uint8)
                self._mem = dict(age=np.where(old | bev, age, 255).astype(np.uint8), seen=seen, yaw=yaw, odo=odo,
                                 epoch=epoch)
                self.unknown = ~vis & ~known
                return out
        age = np.full(bev.shape, 255, np.uint8); age[bev] = 0
        self._mem = dict(age=age, seen=np.where(vis, 0, 255).astype(np.uint8), yaw=yaw, odo=odo, epoch=epoch)
        self.unknown = ~vis
        return out

    def _cut_unknown_bend(self, route, unknown):
        """v18: end the route at its first sharp bend (> UNKNOWN_BEND_DEG) that lies within UNKNOWN_BEND_CM of floor the
        camera cannot see now and has not seen recently. There the tape may go on straight out of sight: a T whose far
        arm is hidden looks exactly like a bend into its other arm (first box: bottom line -> connector), so the route
        would turn where the real line goes straight. Ending it there lets the robot drive on and look again."""
        r = np.asarray(route, float)
        if len(r) < 4 or unknown is None:
            return route
        key = ('unk_k', unknown.shape)
        rad = max(1, int(round(C.UNKNOWN_BEND_CM / C.BEV_RES_CM)))
        near = cv2.dilate(unknown.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1,) * 2)) > 0
        px = np.round(self.ipm.ground_to_bev(r)).astype(int)
        h, w = near.shape
        ok = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
        nr = np.ones(len(r), bool); nr[ok] = near[px[ok, 1], px[ok, 0]]
        s = np.r_[0., np.cumsum(np.hypot(*np.diff(r, axis=0).T))]
        for i in range(1, len(r) - 1):
            if s[i] < 3. or not nr[i]:
                continue
            a0, a1 = np.searchsorted(s, [s[i] - 4., s[i]]); b0, b1 = np.searchsorted(s, [s[i], s[i] + 4.])
            if b1 >= len(r) or a1 <= a0 or b1 <= b0:
                continue
            u, v = r[a1] - r[a0], r[b1] - r[b0]
            nu, nv = np.hypot(*u), np.hypot(*v)
            if nu < 1. or nv < 1.:
                continue
            if np.degrees(np.arccos(np.clip(np.dot(u, v) / (nu * nv), -1., 1.))) > C.UNKNOWN_BEND_DEG:
                return r[:i + 1]
        return route

    def step(self, frame, cam_mask, model_greens, model_junctions, motion, t):
        """motion = (armed, yaw, epoch, completion, odometer). Returns (cmd, route_cm, aim_cm, bev, route_px)."""
        armed, yaw, epoch, completion, odo = motion
        # An arm transition or completed fallback invalidates the planner’s previous junction decisions.
        if (epoch, completion) != self.epoch:
            self.planner.reset(); self.epoch = (epoch, completion); self._streak = None
        ipm = self.ipm
        small = cv2.resize(cam_mask.astype(np.uint8) * 255, (C.LF_PROC_W, C.LF_PROC_H), interpolation=cv2.INTER_AREA) >= 128
        bev = ipm.warp(small)
        fsmall = cv2.resize(frame, (C.LF_PROC_W, C.LF_PROC_H), interpolation=cv2.INTER_AREA) if frame is not None else None
        cbev = green_color_bev(frame, ipm, fsmall) if frame is not None else None   # shared: hole fill + backup
        if C.HOLE_FILL:
            bev = holefill.fill(bev, frame, ipm, fsmall, cbev)
        if getattr(C, 'BEV_MEMORY', False):
            bev = self._memory(bev, yaw, odo, epoch)
        if not C.GREEN_COLOR_BACKUP:
            cbev = None
        self.markers = green_floor(None, model_greens, ipm, cbev)
        import planner as _pl
        unknown = getattr(self, 'unknown', None) if getattr(C, 'BEV_MEMORY', False) else None
        _pl.UNKNOWN = unknown if unknown is not None else ~holefill._vis((C.LF_PROC_H, C.LF_PROC_W), ipm)
        route = self.planner.step(bev, ipm, self.markers, junction_boxes_floor(model_junctions, ipm), yaw, odo)
        diag = list(getattr(self.planner, 'diag', []))
        if getattr(C, 'UNKNOWN_BEND_CM', 0.) > 0.:
            n0 = len(route)
            route = self._cut_unknown_bend(route, _pl.UNKNOWN)
            if len(route) < n0:
                diag.append('bend-cut' if len(route) >= 2 else 'bend-cut-all')
        # Keep the route used for steering and the route drawn in the preview consistent.
        if C.SMOOTH_PATH:
            route = smooth_route(route)   # same path for the steering command, fast follower, and preview overlay
        self.label = self.planner.label
        cmd, aim, _ = follow(route, held='(held)' in self.planner.label)
        cmd.diag = diag                                       # v21 diagnosis only
        u = self.planner.uturn
        # Send a timed, odometry-referenced U-turn request for the motor loop to arbitrate.
        if u is not None and u[0] <= U_FIRE_CM:
            cmd = Command(mode='JUNCTION_FALLBACK')
            row = (C.BEV_X_MAX_CM - u[0]) / (C.LF_PROC_H * C.BEV_RES_CM)
            cmd.fallback = ('U_TURN', row, t, yaw, None)
        ft = self.planner.first_turn
        # commit v2: the same side at a consistent junction (floor position within 6 cm) on COMMIT_FRAMES frames in a row
        if ft is not None:
            w = self.planner._world(ft[0])
            if self._streak and self._streak[0] == ft[1] and np.hypot(*(w - self._streak[1])) < 6.:
                self._streak = (ft[1], w, self._streak[2] + 1)
            else:
                self._streak = (ft[1], w, 1)
        else:
            self._streak = None
        if C.TURN_HOLD in ('commit', 'both') and cmd.mode != 'JUNCTION_FALLBACK' and ft is not None \
                and self._streak[2] >= C.COMMIT_FRAMES and C.BEV_X_MIN_CM - 2. <= ft[0][0] <= C.COMMIT_TURN_CM:
            cmd = Command(mode='JUNCTION_FALLBACK')        # commit: drive to the junction, turn crisply (squares in view)
            row = (C.BEV_X_MAX_CM - ft[0][0]) / (C.LF_PROC_H * C.BEV_RES_CM)
            cmd.fallback = (ft[1], row, t, yaw, None)
        cmd.epoch = epoch; cmd.armed = bool(armed); cmd.junction = self.label
        cmd.caution = self._caution(route)
        if cmd.mode == 'FOLLOW':
            cmd.route = route; cmd.held = '(held)' in self.planner.label    # for the motor loop (FAST_CONTROL)
            cmd.turn = ft if ft is not None and ft[1] in ('LEFT', 'RIGHT') else None   # decided turn (node cm, side)
        route_px = ipm.ground_to_bev(route) if len(route) else np.empty((0, 2))
        return cmd, route, aim, bev, route_px
