# robot_tracking_ipm_v15 — fixes from the 2026-12-09 v14 run

| symptom on the track | cause (found in code + simulation) | fix |
|---|---|---|
| first turn: right wheel "stuck", robot went another way | In-place rotation drove the wheels at **0.12**. Rotating in place makes one wheel run **backwards** while both scrub sideways: the most torque the motors ever need. At 0.12 the reversing wheel stalls, the rotation becomes a pivot about that wheel and the robot drives off sideways while its odometry thinks it rotates in place. The spin calibration losing 20 % (290 of 364 deg) was the same partial stall. Your team's working U-turn spin uses **0.15**. | `SPIN_MOTOR = 0.15` + a 0.08 s start kick at 0.20 (`SPIN_KICK_*`) on every rotation start. Simulated stalling reverse wheel: v14 9/16 scenarios pass, v15 16/16. |
| squares ignored in the dense box part | v13 voting needed 2 frames with the junction 12-35 cm ahead. In the box area junctions often appear only ~14 cm ahead: one voting frame -> stuck at `LEFT?` -> drove past a real square. | Votes count down to 10.5 cm (squares still in view); a junction that got at most 2 voting frames is decided by one clear sighting; well-seen junctions still need 2 (one-frame ghosts stay ignored). |
| line completely lost | The continuity check refused lines not continuing the previous route for up to 25 cm; with a wrong odometry heading (stalled wheel) it refused the REAL line. | `CONTINUITY_MAX_CM = 12` (bounded). |
| rotation in the wrong place after a corner | The approach direction was measured 4-10 cm before the junction and any direction > 60 deg off the robot heading fell back to "straight ahead": with a corner before a junction the robot took the corner for the junction. | Approach direction measured 3-9 cm before the junction, any direction accepted; the robot follows the drawn route until lined up; rotation is from the CURRENT heading to the exit direction (not a fixed 90). |

Simulation: 16 scenarios x 6 robots (incl. stalling reverse wheel): **96/96** (v14: 86/96). Your field's two box
geometries (crossing -> 13 cm -> box; box junction + corner 11 cm): 12/12 incl. stalling wheel. sim_fast 10/10,
sim_real 47/48 (one seed of the synthetic 3-junctions-in-20-cm connector), unit tests pass.

## On the robot
* `ODOM_GAIN_LEFT = 0.96`, `ODOM_GAIN_RIGHT = 1.04` are already set (your measurements).
* **Re-measure the spin**: `python3 calibrate_pivot.py spin` -> `SPIN_YAW_GAIN`. The old 0.80 was measured with the
  stalling 0.12 power and is wrong now. Expect something near 0.9-1.0.
