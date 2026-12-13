# robot_tracking_ipm_v13 — late turns, turns without a square, false U-turns, frame time

Based on v12 and the 2026-12-08 evening test (CSV, screen recording, photos of the field with the intended path).
Every change can be switched back in `config.py` (end of this file).

## What the field needs (RCJ Rescue Line 2018)
At every junction, the robot turns only toward a green square that lies **before** the crossing, beside its own line.
No square means straight on; one square on each side means a U-turn. Squares **past** the crossing belong to the
other direction and are ignored. The box tiles are hard because they put junctions 8–12 cm apart: the stub junctions
on the box sides (go straight), the marked junctions where the route enters or leaves a box, and the short
connectors between boxes that carry a square on each side, one for each direction.

## 1. Turns started late ("the old frame keeps it stuck") — `planner2.walk`, `TURN_AFTER_STRAIGHTS`
The planner handed a turn to the motor side only when the marked junction was the **first** junction on the route.
On a box side there is almost always an unmarked stub junction before the marked one, so the turn was withheld until
the robot had passed the stub, only ~16 cm before the marked junction. With 250–500 ms of camera age near junctions,
the approach was then 1–2 control ticks long and the arc started late. Your CSV shows exactly this: many turns had
only 1–2 rows of `TURN … approach`.
**v13:** the first marked turn is handed over as soon as every junction before it is decided STRAIGHT.
In simulation, after a stub the motors now learn the turn **27 cm** before the junction (v12: 16 cm).

## 2. Turning without a square / false U-turn — `planner2._vote`, `DECISION_VOTING`
v12 stored a junction's decision from a **single frame**. One green blob (reflection, a square belonging to the next
junction, detector noise) made a LEFT/RIGHT, and the robot turned where there was no square. A single-frame U_TURN
fired the stop-and-spin at once. That was your full turn: the CSV has exactly one `U_TURN`, 14 rows.
**v13:** every frame in which the junction is 12–35 cm ahead (its squares fully in view) adds one vote per junction
and per arrival direction. A turn needs `TURN_VOTES` = 2 matching frames, a U-turn `UTURN_VOTES` = 3. Missed squares
in far frames do not cancel a turn. Closer than 12 cm, the result is frozen. A junction first seen already close
(right after another turn, as on the connectors) still uses what it sees.
The preview, the status line and the CSV show a pending decision as `LEFT?` / `U_TURN?`.
Scenarios `ghost_square_unmarked_T` and `ghost_uturn_crossing`: v12 turns or U-turns, v13 goes straight.

## 3. Turn geometry at closely spaced junctions — `controller_ipm.TurnExecutor`
* The approach-line direction is now measured 4–10 cm **before** the junction. v12 measured the last 5 cm of the
  smoothed route, whose rounded corner tilted it 10–18° toward the turn side.
* The arc starts only when the robot is lined up with the approach line (≤ `TURN_START_MAX_ERR_DEG`,
  ≤ `TURN_START_MAX_OFF_CM`), and at the latest `TURN_LATE_CM` before the junction. Before this, a turn handed over
  while the robot was still finishing the previous one started from a skewed pose.
* Junction sightings from frames taken while the robot rotated faster than ~40°/s are not used to start or refine a
  turn. Latency × rotation rate puts them several cm off.

## 4. Per-wheel calibration — `ODOM_GAIN_LEFT/RIGHT`, `calibrate_pivot.py`
The robot's heading comes only from the wheel commands (no encoders, no IMU). If one wheel is weaker than the speed
curve says, every 90° turn ends 10–20° off, and with junctions 8 cm apart there is no room to recover.
The gains correct both the odometry and the commands, so a weaker wheel gets a slightly higher command and straight
is really straight.
**Pivot test** (2 minutes, runtime closed): `python3 calibrate_pivot.py right`, then `... left`. The robot pivots
until the odometry says 360°; measure how far short or past the start direction it is. The instructions are at the top
of the script. In simulation, with a 16% weaker right wheel: connector case 2/3 → 3/3, straight-line heading
swing 12.4° → 6.9°.

## 5. Frame time — `planner.tape_only`, `holefill`, `markers`, `rt_ipm`
The planner step is 25% faster (numpy 1.19 / OpenCV 4.5, as on the Jetson), with output byte-identical on all
recorded cases:
* `np.maximum.at` over the whole bird's-eye image (~25% of the planner) is replaced by a per-blob max;
* the camera frame is resized, HSV-converted and green-warped once instead of twice (hole fill + colour backup);
* the camera field-of-view mask is computed once, not every frame.
The YOLO model time is unchanged, and the model is still the biggest part of the 250–500 ms camera age.

## Results (simulation)
| check | v12 | v13 |
|---|---|---|
| `sim_fast.py` | 10/10 | 10/10 |
| `sim_real.py` (23 scenarios × ideal/realistic robot) | — | **46/46** |
| sweep: 15 scenarios × 5 robot variants, seed 7 / seed 3 | 64/75, 65/75 | **75/75, 73/75** (uncalibrated) |
| unit tests (`test_v10_*`, `test_v11_*`, `test_v12.py` incl. voting) | pass | pass |
| `replay_rt.py` real frames | 7/8 | 7/8 (same pre-existing `multi` case) |

## Order of work on the robot
1. Copy the v12 `config.py` values you tuned into the v13 `config.py`. Do not replace the whole file: v13 added new entries.
2. Run the pivot test for both wheels and set `ODOM_GAIN_LEFT/RIGHT`.
3. Run the field. Watch the status line: `LEFT?` is a decision still collecting votes, `TURN LEFT approach/arc` is the
   manoeuvre.
4. If a real square is sometimes ignored, lower `TURN_VOTES` to 1 (v12 behaviour for turns; U-turns keep 3 votes).
   If the robot still turns at a junction without a square, raise it to 3.

## Roll back one feature at a time (config.py)
```
TURN_AFTER_STRAIGHTS = False     # v12 late hand-over
DECISION_VOTING = False          # v12 single-frame decisions
TURN_CONFIRM_FRAMES = 2          # (use with DECISION_VOTING = False)
TURN_START_MAX_ERR_DEG = 180.; TURN_START_MAX_OFF_CM = 1e9      # arc start without line-up check
TURN_SPIN_MAX_DEG = 1e9          # use sightings taken while rotating
ODOM_GAIN_LEFT = ODOM_GAIN_RIGHT = 1.0
```
