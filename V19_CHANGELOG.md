# v19: obstacle stop + calmer plain-line driving

## 1. Obstacle stop (new: obstacle.py)
**What it does:** STOP when an obstacle is within 10 cm of the sonar, WAIT until it is removed, then go on following
the line from where it stopped. The turn in progress, its green-square votes and the route are kept.

**Camera (priority):** best_combined4 class 2 = `obstacle`, read from the same inference as the line, so there is no
extra model and no extra time on the Nano.
- Distance = where the box's bottom edge touches the floor (IPM), minus `OBSTACLE_SENSOR_X_CM`, minus the distance
  driven since the frame was taken (frames are 0.25-0.4 s old: about 4-5 cm at 14 cm/s).
- Only boxes in front of the robot count (`OBSTACLE_CORRIDOR_CM` = 11 cm each side), not objects beside the track.
- A box reaching the image bottom counts as very close.
- It must be seen on 2 frames in a row (`OBSTACLE_CAMERA_CONFIRM`): one false box does not stop the robot.

**Sonar (backup):**
- Read in its own process, so a slow echo never delays the motors.
- Uses the median of the last 3 valid readings: one bad echo neither stops nor releases the robot.
- Plug in your tested code: `my_sonar.py` + `SONAR_READER = 'my_sonar:get_distance'`.
- Or use the built-in HC-SR04 reader with `SONAR_TRIG_PIN` / `SONAR_ECHO_PIN`.
- If the sonar fails to start, the runtime says `SONAR OFF (camera only)` in the status and keeps running on the camera.

**Rule:**
- STOP: camera close (2 frames) **OR** sonar close.
- GO again: the camera sees nothing within 14 cm for 3 frames, **AND** the sonar reads beyond 14 cm, continuously for
  1.0 s (`OBSTACLE_CLEAR_S`). 14 > 10 is hysteresis: an object right at the limit does not make the robot creep.
- If the sonar is silent, the camera must also see the line running on >= 12 cm ahead. An object right in front of
  the lens can fill the view and stop being detected, so "no box" alone is not enough to go again.

**Shown in:** the preview (obstacle boxes, red when close), the status line (`obstacle: STOPPED (camera 7 cm) | camera … | sonar …`),
and 3 new CSV columns: `obstacle_camera_cm`, `obstacle_sonar_cm`, `obstacle_state`.

**Tests:**
- `test_obstacle.py`: 9 scenarios, including a false single box, a sonar glitch, a faulty sonar while the camera
  sees the object, an object filling the view with a dead sonar, and an object at the limit.
- Runtime integration (fake obstacle frames 40-79): stopped on frame 41, released 1.0 s after the last clear frame.
- Real model on 8 real track frames: no false obstacles.

## 2. Plain line drives like v17 (`SHARP_ONLY_NEAR_GREEN = True`)
The real v18 run twitched left/right on plain line. A new 'noisy' robot model in the simulator reproduces it: a mask
with holes, false specks and ragged edges, +0.1 s camera delay, and wheel gains 3 % off.

Rotation in place (`ALLOC_SPIN`) and `CORNER_SPIN` now only work in careful mode (a green square within 40 cm).
Results on the noisy model, full course, 4 seeds:

| version | checkpoints | in-place rotations outside turns | where it fails |
|---|---|---|---|
| v17 | 21/184 | 1 | the sharp corner east in 4/4 runs (your "early turn") |
| v18 | 57/184 | 67 | many on plain line |
| v19 | 83/184 | 43 | all near green (box corners); 0 on plain line |

## 3. Tried and rejected (measured)
- **Slower near green** (`CAUTION_MOTOR` 0.112): the weaker wheel stalls at the step (motor deadband ~0.108).
  Speed stays 0.12 = the same as every version since v11.
- **Corner spin confirmed on 2 frames:** 73 vs 83, more rotations.
- **Shorter look stop** (0.5 s) together with the above: worse. Kept at 0.8 s.

## Still open
- The box section on the noisy model: 1 of 4 runs gets through it.
- The dashed-pieces out-and-back (U-turn at the double squares).
