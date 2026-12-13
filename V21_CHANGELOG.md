# v21: diagnosis column only (driving identical to v20)

New CSV column **`why`**: which "memory" or gate acted for each logged frame. Vision tags belong to that frame;
motor-side tags accumulate since the previous row. Nothing reads these tags for driving.

| tag | meaning |
|---|---|
| no-graph | the mask gave no usable line piece |
| no-start | line pieces in view, none where the robot is |
| gate-reject / gate-changed | the continuity gate threw away / replaced the line in view |
| walk-empty | a start was found, the walk produced no route |
| bend-cut / bend-cut-all | route shortened / removed at a bend next to unseen floor (v18 rule) |
| rotating-ignored(-turn) | frame ignored for turns because the robot was rotating (-turn: it contained a marked LEFT/RIGHT) |
| done-skip-turn / -corner | turn skipped: within 6 cm of a junction or corner already turned |
| route-memory / -used-up | nothing usable in view: drove the remembered route / that ran out (20 cm) |
| guard-reject | after a turn, a new route was thrown away (not on the exit plan) |
| committed-kept | the route that saw a blind-zone corner was kept |

**Read it with:** `python3 why_summary.py` (newest log) or `python3 why_summary.py logs/tracking_....csv`.

**Proof that driving is unchanged:** 4 full runs on the track simulator (realistic, noisy x2, stall) plus all
16 regression scenarios. The complete trajectories are bit-identical to v20 (SHA-1 671bc771...).
Cost: one extra start search per frame (well under 1 ms).

Also included: `time_path_parts.py` (where the vision path step spends its time; run it on the Jetson).
