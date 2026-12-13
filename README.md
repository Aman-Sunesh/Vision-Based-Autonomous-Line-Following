# Vision-Guided Line Following and Autonomous Junction Navigation

This is the v22 JetBot build of the line-following project. It follows black tape on a floor course, reads green-square markers to choose junction exits, and stops at a red finish marking or when an obstacle blocks the path.

## How it works

1. `main.ipynb` launches `runtime.py` in the notebook directory. The vision worker takes the newest camera frame and runs `best_combined4` once to get a tape mask and boxes for green markers, obstacles, and junctions.
2. `ipm.py` uses inverse perspective mapping to turn camera pixels into a bird’s-eye view. Ground coordinates are in centimeters from the wheel-axle midpoint, with X forward and Y left. The vision pipeline repairs small mask gaps near detected tape and can extend the mask into blind areas using recent frames and odometry.
3. The default `Planner2` builds on the tape graph in `planner.py`. It associates green squares with the incoming line before each crossing. A single square selects its side, a level pair on opposite sides requests a U-turn, and an unmarked junction requires a usable forward continuation. Decisions can accumulate over multiple frames at the same junction and approach direction.
4. The motor loop re-steers between camera frames using pure pursuit and command-based odometry. It executes confirmed marked turns and hands U-turns to the axle-entry, pause, and spin fallback. The motion gate and frame-freshness checks run in the motor loop, independently of vision. Red stops latch until reset. The obstacle guard can block any wheel command, including a fallback turn. In v22, the camera discards obstacle projections outside the valid forward-distance range before they can trigger a stop.

## JetBot setup

Use the JetBot's Linux and JetPack environment with the `jetbot` package, GStreamer-enabled OpenCV with the NVIDIA camera pipeline, NumPy, and a Jupyter kernel with IPython and ipywidgets. `requirements_snapshot.txt` records packages from the original setup. The model backend and camera also depend on libraries supplied by the JetBot environment.

### External model

The model directory defaults to `../robot/models` relative to the project root. To use another directory, set `LINE_MODEL_DIR` in the environment that starts the Jupyter kernel or the CLI.

| Backend | Required model file | Runtime dependencies |
| --- | --- | --- |
| TensorRT (notebook default) | `best_combined4.engine` | TensorRT Python bindings with the binding API used by `perception.py`, CUDA runtime, and an engine compatible with the JetBot GPU and TensorRT version. |
| ONNX (`--backend onnx` on the CLI) | `best_combined4.onnx` | ONNX Runtime. The loader selects CUDA and CPU execution providers from the providers available locally. |

Supply the existing project model for your chosen backend. The notebook uses TensorRT because it leaves `--backend` at the runtime default. To exercise the ONNX backend on a local video or image folder on Linux, run `python3 runtime.py --backend onnx --source /path/to/local/video.mp4` from the project root. The runtime prohibits `--motors` with `--source`.

### Calibration

- `ipm_calib.json` contains the original 640 × 480 camera-to-floor point pairs. Treat the measured points, lens intrinsics and distortion, and lateral offset in `config.py` as calibration for the original camera and mount. On another robot or after moving the camera, measure four floor points in the axle frame and use `calibrate_ipm.py --image frame.jpg --click` with a local frame. Check the output in `ipm_check.jpg`. Keep the resulting JSON beside `runtime.py`. The nominal mapping used without the JSON is an uncalibrated approximation.
- `config.py` holds the wheelbase, speed fit, per-wheel odometry gains, camera latency, and spin gain. `calibrate_pivot.py` measures wheel and spin response on a JetBot. It commands the motors directly, so close the runtime before using it on a cleared test surface.
- The obstacle worker supports a configured `SONAR_READER` (`module:function`, distance in centimeters) or the built-in `Jetson.GPIO` reader with BOARD pin numbering. The effective defaults in v22 have both sonar pins set to zero and the reader unset, so the camera guard runs on its own. `my_sonar.py` contains a reader stub. Check the sensor position relative to the axle against `OBSTACLE_SENSOR_X_CM` for the robot being used.

### Launch in JupyterLab

1. Open `main.ipynb` with the kernel working directory set to the project root. The notebook checks for `runtime.py` in that directory.
2. Run the controls cell to start the runtime and preview. The supplied controls cell sets `ENABLE_HARDWARE = True`. Hardware mode starts with motion gated. For a preview-only session, set `ENABLE_HARDWARE = False` in the controls cell for that session before running it.
3. Once the live preview and status are ready, press **START** to allow motion in hardware mode. **STOP** disarms it. After a red stop, move off the marker, press **RESET**, then **START**. Use **Close runtime** before closing or restarting the kernel.

## File layout and offline checks

| Files | Role |
| --- | --- |
| `main.ipynb`, `runtime.py`, `messages.py`, `config.py` | Notebook controls, process orchestration, wheel requests, and shared settings. |
| `camera.py`, `perception.py`, `ipm.py`, `ipm_calib.json` | Frame acquisition, inference, floor mapping, and camera calibration. |
| `rt_ipm.py`, `holefill.py`, `markers.py`, `planner.py`, `planner2.py`, `thinning.py` | Per-frame routing, tape-mask repair, marker projection, and tape-graph decisions. |
| `controller_ipm.py`, `legacy_turn.py`, `hardware.py`, `red_detection.py`, `obstacle.py`, `my_sonar.py` | Steering and turns, wheel commands and odometry, stop detection, and optional sonar. |
| `calibrate_*.py`, `capture_case.py`, `why_summary.py` | Calibration, local fixture capture, and log diagnostics. |
| `test_*.py`, `sim_*.py`, `replay_rt.py`, `regress_*.py`, `cases/`, `track/` | Synthetic checks, simulations, and replay tools with their available derived fixtures and track geometry. |

From the project root, `python3 test_obstacle.py`, `python3 test_ipm.py`, and `python3 test_v12.py` run offline with NumPy and OpenCV. `test_green_warp_reuse.py` can generate its own synthetic frame. `test_sonar.py` is a live hardware check. `line_following_ipm.py` is the simpler route tracer used by the geometric IPM test.

For local replay, put your matching camera frame at `cases/<name>/frame.jpg` alongside the case mask and detections. The photo-based simulator and timing script use an overhead image at `track/field.jpg` that matches `track/track.json`. See `TRACK_SIM.md` for simulator options. The recording-based regressions use local `robot_logs/` inputs or the recording directory passed to `eval_contexts.py`. Keep recordings, calibration photos, and generated overlays local.
