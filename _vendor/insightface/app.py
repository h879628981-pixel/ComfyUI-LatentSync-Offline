# -*- coding: utf-8 -*-
# @Organization  : insightface.ai
# @Author        : Jia Guo
# @Time          : 2021-05-04
# @Function      :


# Modified for LatentSync local two-model inference. See LICENSE.
from pathlib import Path

from .. import onnxruntime
from ..native_budget import check_allocation
from .common import Face
from .graph import static_scrfd
from .landmark import Landmark
from .providers import preload_cuda_libraries
from .scrfd import SCRFD

_SIDE = 512
_FILES = {"landmark_2d_106": "2d106det.onnx", "detection": "det_10g.onnx"}


class FaceAnalysis:
    """Private LatentSync adapter for the legacy two-file buffalo_l layout."""

    def __init__(self, name, root, allowed_modules, *, providers, provider_options):
        if name != "buffalo_l" or set(allowed_modules) != set(_FILES):
            raise ValueError("Expected buffalo_l detection and landmark_2d_106")
        directory = Path(root).expanduser() / "models" / name
        paths = {task: directory / filename for task, filename in _FILES.items()}
        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(f"Missing local InsightFace model: {path}")
            # Never interpret a managed package as an unmanaged ONNX pair.
            for parent in (directory, path.resolve(strict=True).parent):
                if (parent / "manifest.json").exists():
                    raise ValueError(f"Manifest-based model packages are unsupported: {parent}")

        # The parent checks driver-visible CUDA memory. The worker
        # verifies each active provider and device before calling prepare().
        sizes = [path.stat().st_size for path in paths.values()]
        check_allocation(5 * max(sizes) + sum(sizes) + 64 * 2**20, "cpu",
                         "LatentSync ONNX metadata, model bytes and ORT sessions")
        preload_cuda_libraries(providers)
        self.models = {}
        for task, path in paths.items():
            data = path.read_bytes()
            if task == "detection":
                data = static_scrfd(data, _SIDE)
            session = onnxruntime.InferenceSession(
                data, providers=providers, provider_options=provider_options
            )
            inputs = session.get_inputs()
            if (len(inputs) != 1 or inputs[0].type != "tensor(float)"
                    or len(inputs[0].shape) != 4 or inputs[0].shape[1] != 3):
                raise ValueError(f"Expected one NCHW float32 input: {path}")
            model = SCRFD(session) if task == "detection" else Landmark(session, data)
            self.models[task] = model
        self.det_model = self.models["detection"]

    def prepare(self, ctx_id, det_thresh=0.5, det_size=(_SIDE, _SIDE)):
        if tuple(det_size) != (_SIDE, _SIDE):
            raise ValueError("LatentSync expects a 512 x 512 detector")
        self.det_model.det_thresh = det_thresh
        if ctx_id < 0:
            for model in self.models.values():
                model.session.set_providers(["CPUExecutionProvider"])

    def get(self, img, max_num=0, det_metric="default"):
        bboxes, kpss = self.det_model.detect(img, max_num=max_num, metric=det_metric)
        check_allocation(len(bboxes) * 4096, "cpu", "LatentSync faces and 106-point results")
        faces = []
        for i, row in enumerate(bboxes):
            face = Face(bbox=row[:4], kps=kpss[i], det_score=row[4])
            self.models["landmark_2d_106"].get(img, face)
            faces.append(face)
        return faces
