# -*- coding: utf-8 -*-
# @Organization  : insightface.ai
# @Author        : Jia Guo
# @Time          : 2021-05-04
# @Function      :


# Modified for LatentSync local two-model inference. See LICENSE.
import numpy as np
from .. import cv2
from ..native_budget import check_allocation


from .graph import node_names


def _transform(data, center, output_size, scale, rotation):
    # This path always uses zero rotation. Preserve the original NumPy
    # products before promoting the translations to float64 as in skimage.
    if rotation != 0:
        raise ValueError("LatentSync expects unrotated landmark input")
    cx = center[0] * scale
    cy = center[1] * scale
    matrix = np.array([[scale, 0, output_size / 2 - float(cx)],
                       [0, scale, output_size / 2 - float(cy)]], dtype=np.float64)
    return cv2.warpAffine(data, matrix, (output_size, output_size), borderValue=0.0), matrix


class Landmark:
    taskname = "landmark_2d_106"
    lmk_num = 106

    def __init__(self, session, data):
        self.session = session
        config, = session.get_inputs()
        output, = session.get_outputs()
        self.input_name = config.name
        self.input_size = tuple(config.shape[2:4][::-1])
        self.output_names = [output.name]
        if self.input_size != (192, 192) or len(output.shape) != 2 or output.shape[1] != 212:
            raise ValueError("Expected a 192 x 192 model with 106 two-dimensional landmarks")
        names = tuple(node_names(data))
        embedded = "bn_data" in names[:3] or (
            any(name.startswith(("Sub", "_minus")) for name in names)
            and any(name.startswith(("Mul", "_mul")) for name in names)
        )
        self.input_mean, self.input_std = (0.0, 1.0) if embedded else (127.5, 128.0)

    def get(self, img, face):
        check_allocation(img.nbytes + 192 * 192 * 32, "cpu", "Landmark crop, blob and output")
        bbox = face.bbox
        w, h = (bbox[2] - bbox[0]), (bbox[3] - bbox[1])
        center = (bbox[2] + bbox[0]) / 2, (bbox[3] + bbox[1]) / 2
        rotate = 0
        _scale = self.input_size[0]  / (max(w, h)*1.5)
        #print('param:', img.shape, bbox, center, self.input_size, _scale, rotate)
        aimg, M = _transform(img, center, self.input_size[0], _scale, rotate)
        input_size = tuple(aimg.shape[0:2][::-1])
        #assert input_size==self.input_size
        blob = cv2.dnn.blobFromImage(aimg, 1.0/self.input_std, input_size, (self.input_mean, self.input_mean, self.input_mean), swapRB=True)
        pred = self.session.run(self.output_names, {self.input_name : blob})[0][0]
        if pred.shape != (212,):
            raise ValueError("Unexpected 106-point output")
        pred = pred.reshape((-1, 2))
        pred[:, 0:2] += 1
        pred[:, 0:2] *= (self.input_size[0] // 2)
        IM = cv2.invertAffineTransform(M)
        pred = trans_points2d(pred, IM)
        face[self.taskname] = pred
        return pred


def trans_points2d(pts, M):
    check_allocation(pts.size * 4, "cpu", "Landmark inverse projection")
    new_pts = np.zeros(shape=pts.shape, dtype=np.float32)
    for i in range(pts.shape[0]):
        pt = pts[i]
        new_pt = np.array([pt[0], pt[1], 1.], dtype=np.float32)
        new_pt = np.dot(M, new_pt)
        #print('new_pt', new_pt.shape, new_pt)
        new_pts[i] = new_pt[0:2]

    return new_pts
