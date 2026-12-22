"""OpenCV and GPU ONNX Runtime for one sampling run. No imports in the parent."""
import socket
import sys
from pathlib import Path

import numpy as np

from .native_budget import check_allocation, require_worker
from .protocol import receive, send


def main(channel):
    require_worker()
    from . import cv2, onnxruntime as ort
    from .insightface import FaceAnalysis
    send(channel, {"cv2": cv2.__version__, "ort": ort.__version__,
                   "providers": ort.get_available_providers(), "cuda": ort.cuda_version})
    detector = None
    while True:
        request, image = receive(channel, check_allocation)
        op = request["op"]
        if op == "stop":
            return
        if op == "open":
            dev = request["device"]
            detector = FaceAnalysis(
                name="buffalo_l", root=request["root"],
                allowed_modules=["detection","landmark_2d_106"],
                providers=["CUDAExecutionProvider"], provider_options=[{"device_id":dev}])
            for task in ("detection", "landmark_2d_106"):
                session = detector.models[task].session
                options = session.get_provider_options().get("CUDAExecutionProvider")
                if not options or int(options.get("device_id",0)) != dev:
                    raise RuntimeError(f"{task} did not bind to CUDA device {dev}")
                session.disable_fallback()
                del session
            detector.prepare(ctx_id=dev, det_size=(512,512))
            send(channel, {"device":dev})
        elif op == "release":
            detector = None
            send(channel, {})
        elif op == "faces":
            found = detector.get(image)
            check_allocation(len(found)*4096,"cpu","LatentSync landmark transport")
            points = np.asarray([[*f.bbox, f.det_score, *f.landmark_2d_106.reshape(-1)]
                                 for f in found], dtype=np.float32).reshape(-1,217)
            send(channel, {}, points)
        elif op in ("mask","resize"):
            check_allocation(512*512*32, "cpu","LatentSync fixed mask or crop")
            if op == "mask":
                raw = cv2.imread(str(Path(__file__).resolve().parents[1]/"latentsync/utils/mask.png"))
                if raw is None:
                    raise ValueError("Missing LatentSync mask")
                image = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            send(channel, {}, cv2.resize(image,(512,512),interpolation=cv2.INTER_LANCZOS4))
        elif op == "erode":
            size = request["size"]
            check_allocation(image.nbytes*3 + size**2, "cpu", "LatentSync erosion")
            send(channel, {}, cv2.erode(image, np.ones((size,size), np.uint8)))
        else:
            raise ValueError("Unknown native operation")


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as channel:
        try:
            main(channel)
        except (EOFError,BrokenPipeError):
            pass
        except Exception as exc:
            send(channel, {"error": type(exc).__name__ + " " + str(exc)[:750]})
