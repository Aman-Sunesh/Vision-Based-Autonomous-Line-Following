# JetBot setup and calibration

Use the JetPack environment with the `jetbot` package and OpenCV built with NVIDIA GStreamer camera support. Install NumPy and a Jupyter kernel with IPython and ipywidgets in the environment that starts the notebook. See the [README](../README.md) for the external model and working directory.

## Controls

The notebook launches `runtime.py` from `jetbot/` and starts with the motion gate closed. **STOP** disarms the robot. After a red stop, move off the marker, press **RESET**, and then press **START**. Close any previous runtime before opening the notebook. The current runtime writes status and previews under `jetbot/tracking_*/` and writes CSV logs under `jetbot/logs/`.

## Camera and wheel calibration

`jetbot/ipm_calib.json` maps 640 × 480 image pixels to floor coordinates measured from the wheel-axle midpoint. X points forward and Y points left. The included point pairs, lens parameters, and lateral offset are specific to the original mount. Re-measure if the camera, mount, or robot differs. The nominal projection used when the JSON is absent is an uncalibrated approximation.

From the repository root, use a local camera frame with four measured floor points in view. The click interface requires GUI-capable OpenCV.

```bash
PYTHONPATH="$PWD/jetbot" python3 tools/calibrate_ipm.py --image /path/to/frame.jpg --click
```

The tool writes `jetbot/ipm_calib.json` by default and creates `ipm_check.jpg` in the working directory. Inspect the result to verify the floor rectangle and tape geometry. Use `--out` to preview a separate calibration before replacing the working JSON.

`tools/calibrate_pivot.py` measures wheel and spin response for the odometry settings in `jetbot/config.py`. It sends wheel commands to the robot. Close the runtime and use a cleared test surface before running it. The tool accepts `left`, `right`, or `spin`.

## Optional sonar

The obstacle guard uses camera detections and can also use sonar. The supplied configuration leaves the sonar reader and pins unset. Set `SONAR_READER` to a tested `module:function` reader that returns centimeters, or configure the built-in `Jetson.GPIO` reader with BOARD pin numbering. Verify the sensor location against `OBSTACLE_SENSOR_X_CM`. Run `PYTHONPATH="$PWD/jetbot" python3 tools/test_sonar.py` on the JetBot to check readings.

## Model inference on a local video

With ONNX Runtime and the external ONNX model installed, run the following from the repository root on Linux. The `--source` option allows a video or an image directory and disables motor operation.

```bash
python3 jetbot/runtime.py --backend onnx --source /path/to/local/video.mp4
```
