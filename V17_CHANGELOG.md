# robot_tracking_ipm_v17 — tuned on the digital twin of YOUR field (sim_track.py)

Method: every candidate change was run on the twin (your field photo + your drawn path, 46 checkpoints, 12 runs:
box/full start x ideal/real/stall robot x 2 seeds) and kept only if the score went up AND the old test suites held.

| change | twin score (checkpoints of 504) |
|---|---|
| v13 (your "best so far") | 49 |
| v15 | 54 |
| caution mode (slow + closer aim near squares/bends) | 49-64: rejected, kept OFF (`CAUTION = False`) |
| aim 14 cm | 56 |
| aim 12 cm | 90 |
| **aim 10 cm (`FAST_LOOKAHEAD_CM = PP_LOOKAHEAD_CM = 10`)** | **121** (fair scoring) |
| aim 9 cm | 85 (too close: oscillates) |
| aim 10 cm + slower in curves | 103 |
| aim 12 cm + slower base speed | 80 |

Why: the robot aimed 16 cm ahead, but your track has jogs 5-7 cm apart (the step on the left line), a tight
loop, and boxes 22 cm wide only 10 cm apart. A 16 cm aim cuts all of them. 10 cm is the closest that is still
stable (the camera sees from 8 cm).

With 10 cm, every full run passes the start section, the step, the sharp corner, the S-curve, the loop, the dashed
line, the crossing (RIGHT), the first box's top (LEFT) and its right side. Remaining fault (all runs): at the first
box's bottom-right corner the robot cuts across the inside of the box to the left-side junction.

Regression: sim_fast 10/10, 16x6 sweep 94/96 (was 96/96), unit tests pass.
