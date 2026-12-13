# Real-Time Vision-Based Autonomous Line Following and Junction Navigation

A JetBot that follows black tape, reads green squares to choose junction exits, and stops at a red finish marker or a blocked path. The vision stack projects the camera mask onto the floor and plans a route in centimeters. The motor loop tracks that route and checks the motion gate, frame freshness, and obstacles.

## Quick start

1. On the JetBot, clone this repository and put your compatible `best_combined4.engine` in `robot/models/` inside the checkout. Set `LINE_MODEL_DIR` to an absolute directory if you keep the model elsewhere.
2. From the checkout, start JupyterLab in `jetbot/` so the notebook's working directory contains `runtime.py` and `ipm_calib.json`.

   ```bash
   cd jetbot
   jupyter lab main.ipynb
   ```

3. Run the controls cell. For preview-only use, set `ENABLE_HARDWARE = False` in that cell before running it. With hardware enabled, confirm the live preview and clear the course before pressing **START**. Use **STOP** to disarm and **Close runtime** before closing the kernel.

## Hardware and external model

Use a JetBot with JetPack Linux, the `jetbot` Python package, and a camera supported by NVIDIA GStreamer. The notebook uses NumPy, GStreamer-enabled OpenCV, IPython, and ipywidgets. Optional sonar setup and camera and wheel calibration are covered in the [JetBot setup guide](docs/jetbot-setup.md).

**Model weights are external.** `config.py` resolves `../robot/models` from `jetbot/`, so the default is `<checkout>/robot/models`. For a different location, export `LINE_MODEL_DIR=/absolute/path/to/models` before starting JupyterLab or the command line.

| Backend | Required file | Dependencies |
| --- | --- | --- |
| TensorRT, used by the notebook | `best_combined4.engine` | CUDA runtime and the TensorRT Python binding API used by the project. Use an engine compatible with your JetBot GPU and TensorRT version. |
| ONNX, selected with `--backend onnx` | `best_combined4.onnx` | ONNX Runtime with an available CUDA or CPU execution provider. |

## Layout

| Path | Contents |
| --- | --- |
| [jetbot/](jetbot/) | Notebook, runtime, calibration, and planner case fixtures. |
| [tests/](tests/) | Offline checks, simulations, and track geometry. |
| [tools/](tools/) | Calibration, fixture capture, replay, and sensor tools. |
| [docs/](docs/) | Setup and verification instructions. |

The synthetic checks run from a clean clone with Python, NumPy, and OpenCV. Saved-frame replay and photo-based simulation need local images. Camera capture, wheel calibration, and sonar checks require hardware. See the [offline checks guide](docs/offline-checks.md) for commands.
