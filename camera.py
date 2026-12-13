# -------------------------------------------------------------------------
# What this file does:
# Reads BGR frames from the JetBot camera, a video, or an image folder. A
# background thread gives the vision worker the newest frame, time, and count.
# -------------------------------------------------------------------------
"""Camera capture in its own thread (lives inside the perception process).

On the JetBot: the same GStreamer pipeline as jetbot's OpenCvGstCamera (read from the installed jetbot
package), with appsink set to keep only the newest frame (lowest latency). Offline: a video file or a
folder of images, played at `fps` (for testing the runtime without the robot).

    cam = Camera(source=None)               # None = robot camera
    frame, t, n = cam.newest(after=n, timeout=0.5)   # BGR CAM_HxCAM_W, arrival time.monotonic(), frame count
    cam.close()
"""
import os
import threading
import time

import cv2

import config as C

_FALLBACK_GST = ("nvarguscamerasrc sensor-mode=3 ! video/x-raw(memory:NVMM), width=%d, height=%d, "
                 "format=(string)NV12, framerate=(fraction)%d/1 ! nvvidconv ! video/x-raw, width=(int)%d, "
                 "height=(int)%d, format=(string)BGRx ! videoconvert ! appsink")


# Match the camera mode used by the JetBot package when its settings are available.
def gst_pipeline():
    """jetbot's own pipeline string (so capture mode and colour match the training frames)."""
    try:
        from jetbot.camera.opencv_gst_camera import OpenCvGstCamera
        traits = OpenCvGstCamera.class_traits()

        class _Settings(object):
            pass
        s = _Settings()
        for k in ("capture_width", "capture_height", "fps", "width", "height"):
            setattr(s, k, traits[k].default_value)
        s.width, s.height = C.CAM_W, C.CAM_H
        pipe = OpenCvGstCamera._gst_str(s)
    except Exception:                                    # jetbot not installed / different version
        pipe = _FALLBACK_GST % (816, 616, 30, C.CAM_W, C.CAM_H)
    if pipe.rstrip().endswith("appsink"):
        pipe = pipe.rstrip() + " drop=true max-buffers=1 sync=false"   # never queue old frames
    return pipe


class Camera(object):
    def __init__(self, source=None, fps=None):
        self.source, self.fps = source, fps
        self._cond = threading.Condition()
        self._frame, self._t, self._n = None, 0.0, 0
        self.error = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    def _frames(self):
        if self.source is None:
            cap = cv2.VideoCapture(gst_pipeline(), cv2.CAP_GSTREAMER)
            if not cap.isOpened():
                raise RuntimeError("robot camera did not open (is another process / old kernel using it?)")
            while not self._stop.is_set():
                ok, img = cap.read()
                if not ok:
                    raise RuntimeError("robot camera stopped delivering frames")
                yield img
            cap.release()
        elif os.path.isdir(self.source):                # folder of images, in name order, looped
            names = sorted(n for n in os.listdir(self.source) if n.lower().endswith((".jpg", ".jpeg", ".png")))
            while not self._stop.is_set():
                for n in names:
                    img = cv2.imread(os.path.join(self.source, n))
                    if img is not None:
                        yield img
        else:                                           # video file, looped
            while not self._stop.is_set():
                cap = cv2.VideoCapture(self.source)
                ok, img = cap.read()
                if not ok:
                    raise RuntimeError("cannot read video %s" % self.source)
                while ok and not self._stop.is_set():
                    yield img
                    ok, img = cap.read()
                cap.release()

    def _run(self):
        period = 1.0 / self.fps if (self.source is not None and self.fps) else 0.0
        try:
            for img in self._frames():
                if img.shape[1] != C.CAM_W or img.shape[0] != C.CAM_H:
                    img = cv2.resize(img, (C.CAM_W, C.CAM_H), interpolation=cv2.INTER_AREA)
                # Keep a single frame under the lock so readers can skip frames and avoid queue delay.
                with self._cond:
                    self._frame, self._t, self._n = img, time.monotonic(), self._n + 1
                    self._cond.notify_all()
                if period:
                    self._stop.wait(period)
                if self._stop.is_set():
                    break
        except Exception as e:                          # reported by newest(); perception logs it
            self.error = str(e)
            with self._cond:
                self._cond.notify_all()

    def newest(self, after=0, timeout=None):
        """(frame, arrival time, count) of the newest frame newer than count `after`; None on timeout."""
        with self._cond:
            if self._n == after and self.error is None:
                self._cond.wait(timeout)
            if self.error is not None:
                raise RuntimeError(self.error)
            if self._n == after:
                return None
            return self._frame, self._t, self._n

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2.0)
