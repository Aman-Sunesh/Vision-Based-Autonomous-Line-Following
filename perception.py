# -------------------------------------------------------------------------
# What this file does:
# Runs one model inference per BGR frame using TensorRT or ONNX Runtime.
# Returns a line mask and confidence and stores marker and obstacle boxes.
# -------------------------------------------------------------------------
"""Existing TensorRT/ONNX inference and line-only multiclass decoding."""
import os
import time
import cv2
import numpy as np
import config as C

def letterbox(img, in_h, in_w):
    """Resize keeping the aspect ratio, pad with grey to in_h x in_w (same as ultralytics).
    Returns (NCHW float32 RGB blob, scale, left, top, new_w, new_h)."""
    h, w = img.shape[:2]
    r = min(in_h / float(h), in_w / float(w))
    nw, nh = int(round(w * r)), int(round(h * r))
    top, left = int(round((in_h - nh) / 2.0 - 0.1)), int(round((in_w - nw) / 2.0 - 0.1))
    out = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else img
    out = cv2.copyMakeBorder(out, top, in_h - nh - top, left, in_w - nw - left, cv2.BORDER_CONSTANT,
                             value=(114, 114, 114))
    blob = cv2.dnn.blobFromImage(out, scalefactor=1 / 255.0, swapRB=True)          # BGR->RGB, NCHW float32
    return blob, r, left, top, nw, nh


class OnnxRunner(object):
    """blob -> [outputs] with onnxruntime (.onnx)."""

    def __init__(self, path):
        import onnxruntime as ort
        providers = [p for p in C.ONNX_PROVIDERS if p in ort.get_available_providers()]
        self.sess = ort.InferenceSession(path, providers=providers)
        inp = self.sess.get_inputs()[0]
        self.inp = inp.name
        self.input_hw = (int(inp.shape[2]), int(inp.shape[3]))

    def __call__(self, blob):
        return self.sess.run(None, {self.inp: blob})


class TrtRunner(object):
    """blob -> [outputs] with a TensorRT engine built on the robot (trtexec --saveEngine=...).
    GPU memory is handled with the CUDA runtime through ctypes (no pycuda / torch needed).
    Outputs come back in the same order as the ONNX model (output0, output1)."""

    def __init__(self, path):
        import ctypes
        import tensorrt as trt
        self.cudart = None
        for name in ("libcudart.so", "libcudart.so.10.2", "/usr/local/cuda/lib64/libcudart.so"):
            try:
                self.cudart = ctypes.CDLL(name)
                break
            except OSError:
                pass
        if self.cudart is None:
            raise RuntimeError("CUDA runtime library (libcudart) not found")
        self.cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.cudart.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        with open(path, "rb") as f, trt.Runtime(trt.Logger(trt.Logger.WARNING)) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError("could not load TensorRT engine %s" % path)
        self.context = self.engine.create_execution_context()
        self.host, self.dev, outputs = [], [], []
        # Bindings get reusable host and GPU buffers sized from the static engine shape.
        for i in range(self.engine.num_bindings):
            arr = np.empty(tuple(self.engine.get_binding_shape(i)), trt.nptype(self.engine.get_binding_dtype(i)))
            ptr = ctypes.c_void_p()
            self._check(self.cudart.cudaMalloc(ctypes.byref(ptr), arr.nbytes), "cudaMalloc")
            self.host.append(arr)
            self.dev.append(ptr)
            if self.engine.binding_is_input(i):
                self.inp = i
            else:
                outputs.append((self.engine.get_binding_name(i), i))
        self.outputs = [i for _, i in sorted(outputs)]
        self.bindings = [int(p.value) for p in self.dev]
        shape = self.host[self.inp].shape
        self.input_hw = (int(shape[2]), int(shape[3]))

    @staticmethod
    def _check(err, what):
        if err != 0:
            raise RuntimeError("%s failed (CUDA error %d)" % (what, err))

    def __call__(self, blob):
        h = self.host[self.inp]
        np.copyto(h, blob.reshape(h.shape))
        self._check(self.cudart.cudaMemcpy(self.dev[self.inp], h.ctypes.data, h.nbytes, 1), "cudaMemcpy to GPU")
        if not self.context.execute_v2(self.bindings):
            raise RuntimeError("TensorRT inference failed")
        out = []
        for i in self.outputs:
            self._check(self.cudart.cudaMemcpy(self.host[i].ctypes.data, self.dev[i], self.host[i].nbytes, 2),
                        "cudaMemcpy from GPU")
            out.append(self.host[i].copy())
        return out


def _decode(pred, conf_thr, r, left, top, w, h):
    """pred: (N, 4 + 1 + k) rows of [cx, cy, bw, bh, score, extra...] for a single-class model.
    Returns kept rows' boxes in original image pixels, scores, extras (after NMS)."""
    keep = pred[:, 4] > conf_thr
    pred = pred[keep]
    if not len(pred):
        return np.zeros((0, 4)), np.zeros(0), pred[:, 5:]
    cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)       # letterbox pixels
    idx = cv2.dnn.NMSBoxes([[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes],
                           pred[:, 4].astype(float).tolist(), conf_thr, C.NMS_IOU)
    idx = np.array(idx).reshape(-1)[:300]
    boxes, scores, extra = boxes[idx], pred[idx, 4], pred[idx, 5:]
    # Remove the letterbox offset and scale so the geometry modules receive original image pixels.
    boxes = (boxes - [left, top, left, top]) / r                                     # -> original pixels
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    return boxes, scores, extra


def _class_rows(pred, nc, k, conf_thr):
    """Combined-model rows [cx, cy, bw, bh, score_0..score_nc-1, coeffs] -> the rows whose best class
    is k, as [cx, cy, bw, bh, score, coeffs] for _decode (per-class NMS, like ultralytics)."""
    pred = pred[pred[:, 4 + k] > conf_thr]
    scores = pred[:, 4:4 + nc]
    rows = scores.argmax(1) == k
    return np.concatenate([pred[rows, :4], scores[rows, k:k + 1], pred[rows, 4 + nc:]], 1)


class _YoloCombined(object):
    """Line mask + green boxes from one inference, with our own YOLO post-processing;
    run = OnnxRunner or TrtRunner. self.ms: last pre / infer / post times."""

    def __init__(self, run):
        self.run = run
        self.ms = {}
        self.green_boxes = []
        self.junction_boxes = []
        self.obstacle_boxes = []

    def __call__(self, img):
        h, w = img.shape[:2]
        t0 = time.perf_counter()
        blob, r, left, top, nw, nh = letterbox(img, *self.run.input_hw)
        t1 = time.perf_counter()
        out0, protos = self.run(blob)
        t2 = time.perf_counter()
        pred = out0[0].T
        nc = pred.shape[1] - 4 - protos.shape[1]
        # Only line detections produce a mask. The other classes share the inference pass and supply boxes.
        boxes, scores, coeffs = _decode(_class_rows(pred, nc, C.LINE_CLASS, C.LINE_CONF), C.LINE_CONF, r, left, top, w, h)
        mask = self._line_mask(boxes, coeffs, protos, left, top, nw, nh, w, h) if len(boxes) else np.zeros((h,w), bool)
        # Same inference; only decode marker/junction boxes, not extra masks.
        self.green_boxes, self.junction_boxes, self.obstacle_boxes = [], [], []
        # v19: + the obstacle class (best_combined4: 0 line, 1 green_marker, 2 obstacle, 3 junction)
        for k, threshold, dest in ((1,.60,self.green_boxes),(3,.40,self.junction_boxes),
                                   (C.OBSTACLE_CLASS,C.OBSTACLE_CONF,self.obstacle_boxes)):
            if nc > k:
                bb, ss, _ = _decode(_class_rows(pred,nc,k,threshold),threshold,r,left,top,w,h)
                dest.extend(tuple(float(v) for v in b)+(float(score),) for b,score in zip(bb,ss))
        self.ms = dict(pre=(t1-t0)*1000, infer=(t2-t1)*1000, post=(time.perf_counter()-t2)*1000)
        return mask, float(scores.max()) if len(scores) else 0.0

    @staticmethod
    def _line_mask(boxes, coeffs, protos, left, top, nw, nh, w, h):
        """Union of the line instances, decoded like ultralytics (same masks to within a pixel): each
        instance's mask logits resized to the frame, thresholded, cropped to its box. Only the box window
        is computed (warpAffine with the exact pixel mapping cv2.resize uses), not the whole frame per
        instance: post-processing spiked to 300 ms on the Nano in scenes with many line pieces."""
        c, ph, pw = protos.shape[1:]
        s = 0.25                                                      # mask resolution = model input / 4
        y0, x0 = int(top * s), int(left * s)
        y1, x1 = int(round((top + nh) * s)), int(round((left + nw) * s))
        logits = (coeffs @ protos[0].reshape(c, -1)).reshape(-1, ph, pw)[:, y0:y1, x0:x1]
        gh, gw = logits.shape[1:]
        sx, sy = gw / float(w), gh / float(h)                         # mask pixels per frame pixel
        thr = np.log(C.MASK_THRESHOLD / (1.0 - C.MASK_THRESHOLD))    # sigmoid > 0.5  <=>  logit > 0
        mask = np.zeros((h, w), bool)
        for lg, (bx0, by0, bx1, by1) in zip(logits, boxes):
            c0, r0 = int(np.ceil(bx0)), int(np.ceil(by0))            # frame pixels inside the box
            c1, r1 = min(w, int(np.ceil(bx1))), min(h, int(np.ceil(by1)))
            if c1 <= c0 or r1 <= r0:
                continue
            m = np.float32([[sx, 0, (c0 + 0.5) * sx - 0.5], [0, sy, (r0 + 0.5) * sy - 0.5]])   # frame -> mask
            win = cv2.warpAffine(np.ascontiguousarray(lg, dtype=np.float32), m, (c1 - c0, r1 - r0),
                                 flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
            mask[r0:r1, c0:c1] |= win > thr
        return mask


def load_model(backend):
    ext = '.engine' if backend == 'tensorrt' else '.onnx'
    path = os.path.join(C.MODEL_DIR, C.MODEL + ext)
    return _YoloCombined(TrtRunner(path) if backend == 'tensorrt' else OnnxRunner(path))
