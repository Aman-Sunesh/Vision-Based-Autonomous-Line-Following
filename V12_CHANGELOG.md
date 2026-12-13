# robot_tracking_ipm_v12 — weaving, early turns, ignored squares, line jumps

Based on `robot_tracking_ipm_v11_smooth_route` + `turn_execution_fix` (the tree in the 2026-12-08 debug zip).
Every change has a config switch back to v11 behaviour (see the end).

## How the problems were found

`sim_fast.py` and `sim_rt.py` drive the simulated wheels with the **same** speed model the controller uses for
odometry, so the simulated robot always does exactly what the controller believes. Real JetBot wheels do not.
`sim_real.py` (new) adds what the real robot has: motor deadband a bit higher than calibrated, left/right wheel
mismatch, battery scale, motor lag, camera latency the timestamp does not include, and perception jitter.
With that plant all three reported symptoms appear in simulation, and they can be measured before and after.

Note: even the team's own `sim_fast.py` showed v11 **failing plain left_turn and right_turn** (decides LEFT,
drives straight). That is the "sees the green square but ignores it" symptom.

## 1. Weaving on straight lines — `controller_ipm.allocate_wheels`, `WHEEL_ALLOC = 'ratio'`

**Cause.** `follow()` computed wheel speeds v(1 ∓ k·W/2) and then clamped the inner wheel up to
`MIN_MOVING_MOTOR` (0.105 ≈ 11.5 cm/s). At `BASE_MOTOR` 0.12 (14.1 cm/s), the inner wheel has only about 2.6 cm/s of room.
Effective curvature vs. requested curvature:

| requested k (1/cm) | v11 real k | v12 real k |
|---|---|---|
| 0.010 | 0.010 | 0.010 |
| 0.020 | 0.0145 | 0.020 |
| 0.031 (`test_ipm` offset_left) | 0.0156 (half) | 0.031 |
| 0.05 | 0.016 | 0.032 (saturated, both wheels forward) |
| 0.07 | **0.119** (inner wheel switched off) | 0.119 (pivot, with hysteresis) |

The controller first gets too little steering, then a violent pivot. This is a relay-like nonlinearity, and it produces a
limit cycle: the heading swings ±15–20° while the robot stays roughly on the line.

**Fix.** Keep the wheel-speed **ratio**, because the ratio alone sets the curvature, k = 2(vr−vl)/(W(vr+vl)).
Both wheels are moved up or down together, so the inner wheel stays at or above `ALLOC_MIN_MOTOR` (clear of the deadband)
and the outer wheel stays at or below `FOLLOW_MAX_MOTOR`.
v11's rejected `MOTOR_KEEP_DIFF` kept the wheel-speed *difference*. That keeps the yaw *rate*, but at the higher speed
it lowers the curvature. That is why it failed the tight connector sections.
Curvatures beyond both-wheels-forward saturate there. Only clearly sharper requests stop the inner wheel
(`ALLOC_PIVOT_ON`/`OFF` hysteresis).

Result (`sim_real`, realistic plant, 3 seeds): heading std **8.9° → 1.6°**, steering activity **11 → 2.3**,
lateral std 0.39 → 0.25 cm.
Trade-off: during a correction the outer wheel speeds up. The robot is briefly faster (up to ~17 cm/s at k = 0.03)
instead of steering less.

Also: `CAMERA_LATENCY_S` (0.06 s). Each route is placed at the frame's *exposure* time, not its arrival time.

## 2 + 3a. Turns too early, and green squares "ignored" — `controller_ipm.TurnExecutor`, `TURN_EXECUTOR = True`

**Causes.**
* Pure pursuit aims 16 cm ahead. It starts bending toward the exit arm while the junction is still 10–16 cm away,
  so the robot cuts the corner, and on the box tiles it can land on a neighbouring line.
* The last ~11 cm before a junction are blind: the view starts 8 cm ahead, and the junction cut radius is 3.5 cm. Close to the
  junction, the planner sees only the crossing tape, without the squares, and returns a straight route.
  v11 released the remembered turn route when its corner passed the axle, so a half-started turn was
  abandoned and the robot drove straight on (`sim_fast left_turn`: FAIL in v11).

**Fix: a planned manoeuvre in the odometry world frame.**
1. *APPROACH:* the turn is confirmed on 2 frames. The robot then follows the **stem** line through the junction (the route is cut
   at the junction and continued straight), so nothing pulls it off early. The junction position is refined
   from every sighting until it is `TURN_FREEZE_CM` ahead.
2. *ARC:* starts when the axle is `WHEEL_BASE/2 + TURN_LEAD_CM` before the junction centre. The inner wheel stops and the outer
   wheel runs at `TURN_OUTER_MOTOR`. The axle then follows a circle of radius exactly W/2, tangent to the stem, that ends
   on the exit line. **The geometry depends only on the wheel base**, not on the speed calibration, which only sets how long the turn takes.
3. *HANDOVER:* after ≥ 70° (odometry), as soon as a new camera route starts under the robot and runs straight
   ahead (checked over 4 cm and 9 cm), control goes back to normal following. `TURN_ARC_MAX_DEG` is the safety limit. If the exit
   bends again within `EXIT_PLAN_MAX_CM` (a box corner hidden in the blind zone), the robot follows the route it saw
   before the turn, and new routes are accepted only if they start under the robot and lie on that plan.
4. A START/STOP (gate epoch change) clears any pending turn, in case the robot was picked up and moved.

## 3b. Square seen but ignored (decision memory) — `planner2._remembered`

v11 stored a STRAIGHT on the first frame with the junction within 20 cm, keyed only by floor position. One frame in which the
square fell just outside the marker window (detector miss, glare, junction centre estimated 1–2 cm off)
locked the junction to STRAIGHT. v12 keys decisions by position **and** arrival heading (`DECISION_HEADING_DEG`), and
upgrades a stored STRAIGHT to a turn while the squares can still be fully seen (`DECISION_OVERRIDE_CM`). A turn is never downgraded.
The heading key also stops a decision from one direction from being replayed when the robot comes back around a box.
Scenario `left_turn_missed_once`: v11 drives straight past, v12 turns.

## 3c. Jumping to unconnected lines — `planner.Planner._continuity_gate`

`start()` took the nearest tape within 15 cm of the view's bottom centre. A momentary mask loss (glossy tiles,
shadows) or a neighbouring line made the robot jump to tape that is not connected to its line.
v12 requires the new frame's start to lie within `CONTINUITY_GATE_CM` of the route planned in the previous frames
(moved by odometry), for `CONTINUITY_MAX_CM` of travel. The gate is skipped after > `CONTINUITY_MAX_YAW_DEG` of turning
(odometry yaw is unreliable there), and past the predicted line's end (gaps and corners keep their own rules).
Scenario `dropout_next_to_parallel_line`: v11 jumps under the realistic plant, v12 does not.

Also: `markers.box_ground_centre` puts green-square model boxes on their floor centre (mean of the floor points under the
box's top and bottom edges). The image-box centre is biased toward the robot by perspective. Junction boxes keep the old
centre, because `replay_rt straight_3` regresses otherwise.

## Results

| check | v11 | v12 |
|---|---|---|
| `sim_fast.py` (team's real-timing sim) | 7/10 (left, right, connector FAIL) | **10/10** |
| `sim_real.py` (16 scenarios × ideal/realistic plant) | — | **40/40** |
| robustness sweep: 12 scenarios × 5 plants (ideal, R weak, L weak, high battery, slow + laggy), seeds 7 and 3 | 28/60, 29/60 | **59/60, 59/60** |
| `test_v10_*`, `test_v11_smooth_path`, `test_v12` | pass | pass |
| `replay_rt.py` (real frames) | 7/8 | 7/8 (same pre-existing `multi` case) |

Remaining fail: `left_left_right_connector` (3 junctions within 20 cm) when the wheels are 15% slower than calibrated
and laggy. The arc's odometry yaw is then ~25% too large. **Recalibrate `SPEED_POLY_COEFFS` with your current battery.**

Pre-existing, not touched: `test_ipm.py` (corner_right / dashed expectations); `test_post_turn_settle.py` and
`test_green_warp_reuse.py` belong to the `turn_settle_perf` patch, which is not applied in this tree; `sim_rt.py` runs the
vision-rate controller without `FAST_CONTROL`, so it does not exercise the motor-side turn manoeuvre.

## On the robot: check these 4 things (motors off where possible)

1. **Inner-wheel floor:** command each wheel alone at `ALLOC_MIN_MOTOR` (0.112). It must roll every time, from standstill too.
   If not, raise it in steps of 0.003.
2. **Yaw calibration:** run `(0, TURN_OUTER_MOTOR)` until `motors.yaw_deg` says 90 and measure the real angle. If it is off by
   more than ~10°, re-fit `SPEED_POLY_COEFFS`. The arc's end and the planner's continuity gate both rely on it.
3. **Turn landing:** after a marked turn, the robot should sit on the exit line. If it lands consistently past the line, increase
   `TURN_LEAD_CM`. If it lands short, decrease it. Use steps of 0.5 cm.
4. **Camera latency:** `CAMERA_LATENCY_S`, typically 0.05–0.10 s on nvarguscamerasrc.

The CSV `junction` column and the status line now show `TURN LEFT approach` / `TURN LEFT arc` while the manoeuvre owns the wheels.

## Roll back one feature at a time (config.py)

```
WHEEL_ALLOC = 'clamp'            # v11 wheel mapping
CAMERA_LATENCY_S = 0.0
TURN_EXECUTOR = False            # v11 turn following
DECISION_HEADING_DEG = None; DECISION_OVERRIDE_CM = 1e9    # v11 decision memory
LINE_CONTINUITY = False          # v11 start-segment choice
```
