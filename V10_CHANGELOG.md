# robot_tracking_ipm_v10

## v11 follow-up (2026-12-08)

- Disabled long `PATH_HOLD` replay. When the live mask cannot make a route, the
  planner hands control to the bounded fast-follower blind-zone memory.
- Split short route memory from corner pivoting: memory remains enabled while
  in-place corner spins are disabled.
- Added local quadratic corner rounding after sub-centimeter skeleton-jitter
  simplification. Per-corner cutbacks are bounded by neighboring segment lengths
  so close S bends are not averaged away.
- Clear the committed corner location when a newly accepted live route no longer
  reports that marked turn.

This build is based on `robot_tracking_ipm_v5_without_remote.zip` and contains
targeted fixes for the 53–72 s recording failure.

## Changes

1. **Dense S/zigzag tracking** — the controller now densifies long route
   segments and shortens lookahead only when multiple real bends are packed
   inside the normal 16 cm target. Ordinary straight lines and isolated turns
   keep the previous lookahead.
2. **Stale route protection** — a live route is preferred over an old
   `PATH_HOLD` route. A route is never held after the planner reports
   `NO_RULE`; the held route is also capped at 30 cm instead of 60 cm.
3. **Unmarked straight recovery** — a forward branch measured within a narrow
   40-degree tolerance is accepted as straight after IPM/skeleton error. A
   normal side branch is still rejected.
4. **No fallback redesign** — U-turn fallback, red-stop behavior, motor
   calibration, and ordinary line tracking are unchanged.

The included smoke tests are intentionally small and hardware-independent:

```sh
python3 test_v10_static.py
python3 test_v10_controller.py
python3 -m py_compile *.py
```

Run the existing OpenCV simulation tests on the Jetson after transferring the
zip, with motors disabled first:

```sh
python3 test_ipm.py
python3 sim_rt.py
python3 sim_fast.py
```

The v10 package does not include remote runtime sessions, lock files, Python
cache directories, or old logs.
