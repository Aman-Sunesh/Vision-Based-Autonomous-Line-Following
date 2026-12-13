# robot_tracking_ipm_v14 — turn IN PLACE at marked junctions (field junctions are too close for arcs)

## What the v13 log showed (`tracking_20261208_202121.csv`)
Every RIGHT turn at the crossing next to the red tile was followed **immediately** by a LEFT arc, with no approach rows:
RIGHT −73° → LEFT +84° (rows 984–1007), RIGHT −66° → LEFT +80° (1318–1339), RIGHT −59° → LEFT +91° (1824–1846).
Both decisions were correct: RIGHT at the crossing, then LEFT at the top junction of the box. But those junctions
are only ~13 cm apart.

The v12/v13 arc pivots on one stopped wheel (radius = half the wheel base = 8.4 cm). It needs ~8.4 cm of straight
line before the junction and uses ~8.4 cm after it, so two marked junctions need ≥ 17 cm between them. On your field
the second arc therefore started in the wrong place, and the robot missed the box line. The same happens when a
box corner sits ~11 cm after a marked junction: the arc ends with the corner inside the camera's blind zone
(view starts 8 cm ahead), and the robot drives past it. In the recording you can see the drawn path, but the arc
had control of the wheels. That is the "ignores the path and turns wrong" you saw.

## v14 manoeuvre: `TURN_MODE = 'spin'` (controller_ipm.TurnExecutor._spin)
1. **Approach**: drive along the incoming line to the **junction centre** (no corner cutting, as before).
2. **Spin**: rotate in place (one wheel forward, one back, `SPIN_MOTOR`) to `SPIN_STAGE1_DEG` = 60°.
3. **Look**: stop the wheels until a camera frame taken *after* the stop arrives. The robot is standing still, so the
   250–300 ms camera age adds no error. Measure the exit line's angle in that frame.
4. **Finish**: rotate the measured remainder. If the camera can't see the exit (box corner in the blind zone), finish
   on odometry. Then normal line following continues, with the pre-turn route remembered through the blind corner.

A turn in place needs **no room before or after the junction**, so junctions 10–15 cm apart and box corners right
after a junction no longer collide. The cost is ~0.3–0.6 s stopped per marked turn.

Simulation on your field's geometry (crossing → 13 cm → box junction; box junction with the corner 11 cm on;
6 standard turn scenarios), 3 robot variants × 2 seeds:

| | arc (v13) | in-place (v14) | in-place, calibrated |
|---|---|---|---|
| your two box geometries | 6/12 | 8/12 (fails only with 25%-too-fast wheels) | **12/12** |
| all 8 scenarios | 42/48 | 44/48 | **48/48** (fast-wheel robot: 16/16) |

Also: `sim_fast.py` 10/10, `sim_real.py` 46/46, 15-scenario × 5-robot sweep 75/75 and 74/75 (uncalibrated),
all unit tests pass (`test_v12.py` now also tests the in-place turn).

## Calibration (do it, it matters for in-place turns)
In-place turns rely on the wheel-based angle when the camera cannot see the exit. Order:
```
python3 calibrate_pivot.py right     # -> ODOM_GAIN_RIGHT
python3 calibrate_pivot.py left      # -> ODOM_GAIN_LEFT   (put both in config.py first)
python3 calibrate_pivot.py spin      # -> SPIN_YAW_GAIN    (real deg / 360; ~1.00 if the two above are right)
```
Instructions are at the top of the script. Close the runtime before running it.

## Values you can tune
| value | default | effect |
|---|---|---|
| `SPIN_START_CM` | 0.8 | rotate this far before the junction centre. If the robot ends up past the exit line after a turn, increase it; if short of it, decrease it. |
| `SPIN_MOTOR` | 0.12 | rotation speed. Lower = less overshoot, but keep ≥ 0.112 (motor deadband). |
| `SPIN_STAGE1_DEG` | 60 | where it stops to look. |
| `SPIN_EARLY_DEG` | 6 | coast-down allowance (the robot keeps rotating a little after the wheels stop). |
| `TURN_MODE` | 'spin' | `'arc'` = v13 behaviour. |

The status line and the CSV `junction` column show `TURN LEFT approach / spin / look / spin2`.
