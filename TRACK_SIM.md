# Track simulator (digital twin of your field) — sim_track.py

Runs the REAL code (vision planner, controller, turn logic) on a top-down map made from your field photo
(track/field.jpg, corners in track/track.json), with a robot model that has your measured wheel gains, motor lag,
deadband, camera latency (and optionally a stalling reverse wheel).

    python3 sim_track.py                      # box section, from the top dashed line, realistic robot
    python3 sim_track.py --start full         # from the pink start mark
    python3 sim_track.py --matrix             # 12 runs (box/full x ideal/real/stall x 2 seeds) -> one score
Each run writes track/run_<start>_<robot>_<seed>.png: driven path over your field, junction decisions, checkpoints
(green = reached, red = missed) along the path you drew. Change a value in config.py, run --matrix, compare the score.

First results (checkpoints reached of 240):
  v13 31 | v14 29 | v15 35 | v15 + lookahead 12 cm 58 | v15 + lookahead 12 + slower 66
Known limits: corners at the photo edge are extrapolated (+-2 cm), tape width from the photo; the start section may
be harder in the twin than on the floor - compare with the real robot before trusting it there.
