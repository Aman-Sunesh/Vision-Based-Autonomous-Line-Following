# v22: fix stops for FAR obstacles (camera distance bug); everything else = v21

**Symptom (real run):** the robot stopped for an obstacle that was far away (screen recording: "camera -10 cm", "-2 cm").

**Cause:** the camera distance is the floor point under the bottom edge of the obstacle box. With this wide-angle,
downward-tilted camera, that projection is only valid below the horizon. For boxes whose bottom edge is high in the
image (far objects, things beyond the field) it comes out negative:

| bottom row | computed |
|---|---|
| 100 | -155 cm (sides) |
| 40 | -173 cm |
| 0 | -36 cm |

The nearest point was taken, so "negative" = "closer than 10 cm" = STOP. Not related to the sonar (the sonar can only
add stops).

**Fix:** only floor distances between 0 and `OBSTACLE_MAX_RANGE_CM` (60 cm) are trusted. A box with no trusted point
is ignored. An obstacle 10 cm from the sonar sits around image row 300 (15.5 cm in floor coordinates): unaffected.

**Test:** `test_far_box_with_real_calibration`, using this robot's real camera calibration. It fails on v21
(-35.7 cm) and passes on v22. All 10 obstacle tests pass; v12-v14 tests pass; offline runtime run without errors.
Line following is untouched (obstacle.py + one config value).
