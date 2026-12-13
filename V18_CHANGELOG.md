# v18: follow the drawn path through the box section

Everything was tested in the digital twin of your field (sim_track.py) plus the regression suites before release.

## Root causes found (twin, frame by frame)
1. **The camera's blind edges were treated as line ends** (planner bug, `planner._fov_edge`, `FOV_EDGE_CM`).
   The bird's-eye view has curved blind edges at the bottom corners. A line cut there looked like a line that ENDS,
   so the dashed-line gap rule jumped to the nearest tape: TR box bottom line -> connector -> next box.
   (This is also the "jumps to lines that are not connected" symptom.)
2. **T junction hidden at the side of the view looked like a bend.** Fixed with a short floor memory
   (`BEV_MEMORY`: tape from the last 6 frames moved by odometry fills ONLY what the camera cannot see now; cleared when
   the robot rotates > 8 deg between frames) and `UNKNOWN_BEND_CM`: a route bend next to floor nobody has seen ends
   the route there (the line may go on straight out of sight).
3. **Stem bug** (`first_near`): when a route passed a junction twice (around a box and back), the approach direction
   was measured on the return visit -> the robot spun 12 cm early.
4. **The robot could not turn tighter than radius W/2 = 8.4 cm** (inner wheel stopped). Box corners are sharper: it
   swung 3-4 cm outside the box, where its own line leaves the narrow near view (+-3 cm at 8 cm ahead).
   `ALLOC_SPIN_ON/OFF`: very sharp steering rotates in place (SPIN_MOTOR + kick, direction held for the whole rotation).
5. **Own line read as a crossing line while rotating** (`ROTATING_DEG`, `ROTATING_CROSS_DEG`).
6. **Corner spin** (`CORNER_SPIN`): an isolated sharp unmarked corner (box corner, zigzag) is driven like a marked turn:
   approach, rotate at the corner, stop, look. Not for jogs (step, square wave), staggered dashes or route hooks
   (`CORNER_SPIN_MIN_LEG_CM`, net-turn test, `CORNER_SPIN_MAX_BEND_DEG`). A marked turn always overrides a corner.
7. **Careful mode near green** (your idea; `CAUTION`, bends disabled): within 40 cm of a green square the aim point is
   7 cm instead of 10 (tight tracking in the box area, smooth curves elsewhere). Also fixed a bug that could keep
   careful mode on forever after the odometer went backwards.

## Results (same tests, v17 -> v18)
* Twin, 24 runs (3 robot models x 4 seeds x 2 starts): 224 -> 397 / 1008 checkpoints.
* Realistic robot from the real start: v17 never got past the first box (0/8 runs);
  v18 completes the box section in 4/8 runs (42-44 of 46 checkpoints).
* Start section (step / sharp corner), 12 seeds: v17 7/12, v18 9/12.
* Regression suites: sweep 94/96 (= v17), sim_fast 19/20 (= v17), test_v12 PASS.
* Vision step +2.6 ms per frame here (~+15-20 ms on the Nano, ~10 %).

## Still open
* Box section is not yet reliable every run (2/8 lost at the zigzag in the twin).
* The out-and-back trip along the dashed pieces to the double squares (U-turn) is not followed yet.
* The memory depends on wheel calibration: re-check ODOM_GAIN_LEFT/RIGHT (a 4 % mismatch makes odometry drift 4 deg/s).

## Switching features off (config.py) if something misbehaves on the real robot
CORNER_SPIN=False, ALLOC_SPIN_ON=0., BEV_MEMORY=False, UNKNOWN_BEND_CM=0., FOV_EDGE_CM=0., CAUTION=False
