# v20: obstacle fixes only (driving unchanged from v19)

From the real v19 run of 2026-12-10 (screen recording + log `tracking_20261209_204742.csv`).

## Obstacle camera
* **Red finish tile ignored.** The model called it "obstacle" (0.62-0.75). Near the end the robot would have stopped
  before the finish and waited forever. A box that is >= 30 % strong red AND lies flat (1.3x wider than tall) is
  ignored. A red object standing up (spray can) still counts. Tests on real frames: 50/50 flat red patches ignored;
  50/50 kept for each of red can, wood, grey cup and black bag.
* **Lens-edge bug fixed.** When the corners of a box fell where the wide-angle lens model has no floor position,
  v19 skipped the whole box, so a real obstacle at the side of the view was ignored. Now the valid points of the
  box's bottom edge are used.
* **`OBSTACLE_CONF` 0.50 -> 0.60.** This removes the 0.53 / 0.57 false boxes on the line.
* **Preview:** ignored boxes are drawn grey, with the reason.
* **Tried and dropped:** an "object vs floor colour" test. Through this camera the floor looks brown-pink, and grey or
  wooden objects differ by only 18-34 Lab units, so it rejected 58-98 % of test objects.

## Driving (no change in behaviour)
* `ALLOC_DITHER` (pulsing the inner wheel at 40 Hz in tight curves) is added but **off**. In the simulator it was
  worse (135 vs 152 checkpoints, rougher motion).
* **Option for an A/B test on the robot:** `ALLOC_SPIN_ON = 0.`, i.e. no in-place rotation while line following.
  In the real log that mode spun right 116 deg then left at the zigzag junction instead of letting the turn manoeuvre
  do the LEFT. In the simulator it is the smoothest variant (2 vs 74 rotations, jerk 19.6 vs 22.2) but scored fewer
  checkpoints (111 vs 152). The simulator cannot settle this; the robot can.

## Finding for v21: good frames thrown away
In plain following, 16.6 % of frames had **no route although the segmentation was good** (line confidence >= 0.5,
median 0.92). That is the robot looking "unsure", and v13 had the same (17 %). The simulator shows only 6-9 % with any
filter switched off, so the cause is in the real images. Next: record a run (raw frames) and replay it offline.
