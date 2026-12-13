# Offline checks and local fixtures

Run these commands from the repository root with Python, NumPy, and OpenCV. The tests import the runtime modules through `PYTHONPATH`. They use synthetic data and do not need model weights, a camera, or JetBot hardware.

```bash
export PYTHONPATH="$PWD/jetbot"
python3 tests/test_obstacle.py
python3 tests/test_v12.py
python3 tests/test_green_warp_reuse.py
python3 tests/test_v10_controller.py
python3 tests/test_v11_smooth_path.py
```

The geometric IPM check (`tests/test_ipm.py`), the post-turn settle check (`tests/test_post_turn_settle.py`), and the source inspection check (`jetbot/test_v10_static.py`) also run offline. They report failures on the pre-layout baseline under the same Python and OpenCV environment. The source inspection check lives beside the modules it reads.

Run `python3 tests/sim_rt.py` for synthetic junction scenarios. `sim_fast.py` and `sim_real.py` in the same directory add motor-loop timing and simulated wheel dynamics.

## Checks with local images or recordings

| Check | Local input | Command |
| --- | --- | --- |
| Case replay | Matching `jetbot/cases/<case>/frame.jpg` beside the supplied masks and detections. | `python3 tools/replay_rt.py` |
| Photo-based track simulation | `tests/track/field.jpg` matching the corners and geometry in `tests/track/track.json`. | `python3 tests/sim_track.py --start box` |
| Labelled recording evaluation | A local recording directory with `junction_contexts.json` and corresponding frames, masks, and detections. | `python3 tools/eval_contexts.py /path/to/recording` |
| Runtime log summary | A CSV from `jetbot/logs/` containing the diagnostic column. | `python3 jetbot/why_summary.py` |

`tools/capture_case.py` collects a local replay case with the JetBot camera and TensorRT model. It writes to `jetbot/cases/`. Camera frames, track photos, recordings, and rendered previews are local inputs or outputs.
