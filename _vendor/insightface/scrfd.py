# -*- coding: utf-8 -*-
# @Organization  : insightface.ai
# @Author        : Jia Guo
# @Time          : 2021-05-04
# @Function      :


# Modified for LatentSync local two-model inference. See LICENSE.
import numpy as np
from .. import cv2
from ..native_budget import check_allocation


def distance2bbox(points, distance, max_shape=None):
    """Decode distance prediction to bounding box.

    Args:
        points (Tensor): Shape (n, 2), [x, y].
        distance (Tensor): Distance from the given point to 4
            boundaries (left, top, right, bottom).
        max_shape (tuple): Shape of the image.

    Returns:
        Tensor: Decoded bboxes.
    """
    check_allocation(len(points) * 32, "cpu", "SCRFD box decoding")
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    if max_shape is not None:
        x1 = x1.clamp(min=0, max=max_shape[1])
        y1 = y1.clamp(min=0, max=max_shape[0])
        x2 = x2.clamp(min=0, max=max_shape[1])
        y2 = y2.clamp(min=0, max=max_shape[0])
    return np.stack([x1, y1, x2, y2], axis=-1)

def distance2kps(points, distance, max_shape=None):
    """Decode distance prediction to bounding box.

    Args:
        points (Tensor): Shape (n, 2), [x, y].
        distance (Tensor): Distance from the given point to 4
            boundaries (left, top, right, bottom).
        max_shape (tuple): Shape of the image.

    Returns:
        Tensor: Decoded bboxes.
    """
    check_allocation(distance.nbytes * 2, "cpu", "SCRFD keypoint decoding")
    preds = []
    for i in range(0, distance.shape[1], 2):
        px = points[:, i%2] + distance[:, i]
        py = points[:, i%2+1] + distance[:, i+1]
        if max_shape is not None:
            px = px.clamp(min=0, max=max_shape[1])
            py = py.clamp(min=0, max=max_shape[0])
        preds.append(px)
        preds.append(py)
    return np.stack(preds, axis=-1)


class SCRFD:
    taskname = "detection"
    nms_thresh = 0.4
    det_thresh = 0.5
    fmc = 3
    _feat_stride_fpn = (8, 16, 32)
    _num_anchors = 2
    input_mean = 127.5
    input_std = 128.0
    use_kps = True

    def __init__(self, session):
        self.session = session
        config, = session.get_inputs()
        self.input_name = config.name
        self.input_size = tuple(config.shape[2:4][::-1])
        if not all(isinstance(n, int) and n > 0 for n in self.input_size):
            raise ValueError("Expected fixed SCRFD session dimensions")
        outputs = session.get_outputs()
        if len(outputs) != 9 or len(outputs[0].shape) not in (2, 3):
            raise ValueError("Unexpected buffalo_l SCRFD outputs")
        self.output_names = [o.name for o in outputs]
        self.batched = len(outputs[0].shape) == 3
        self.center_cache = {}

    def _prepare_input_blob(self, img, input_size):
        blob = cv2.dnn.blobFromImage(
            img,
            1.0 / self.input_std,
            input_size,
            (self.input_mean, self.input_mean, self.input_mean),
            swapRB=True,
        )
        return np.ascontiguousarray(
            blob,
            dtype=getattr(self, 'input_dtype', np.float32),
        )

    def forward(self, img, threshold):
        scores_list = []
        bboxes_list = []
        kpss_list = []
        input_size = tuple(img.shape[0:2][::-1])
        check_allocation(img.size * 24, "cpu", "SCRFD input blob, feature grids and outputs")
        blob = self._prepare_input_blob(img, input_size)
        session = self.session
        net_outs = session.run(
            self.output_names,
            {self.input_name : blob},
        )

        input_height = blob.shape[2]
        input_width = blob.shape[3]
        fmc = self.fmc
        for idx, stride in enumerate(self._feat_stride_fpn):
            # If model support batch dim, take first output
            if self.batched:
                scores = net_outs[idx][0]
                bbox_preds = net_outs[idx + fmc][0]
                bbox_preds = bbox_preds * stride
                if self.use_kps:
                    kps_preds = net_outs[idx + fmc * 2][0] * stride
            # If model doesn't support batching take output as is
            else:
                scores = net_outs[idx]
                bbox_preds = net_outs[idx + fmc]
                bbox_preds = bbox_preds * stride
                if self.use_kps:
                    kps_preds = net_outs[idx + fmc * 2] * stride

            height = input_height // stride
            width = input_width // stride
            key = (height, width, stride)
            if key in self.center_cache:
                anchor_centers = self.center_cache[key]
            else:
                #solution-1, c style:
                #anchor_centers = np.zeros( (height, width, 2), dtype=np.float32 )
                #for i in range(height):
                #    anchor_centers[i, :, 1] = i
                #for i in range(width):
                #    anchor_centers[:, i, 0] = i

                #solution-2:
                #ax = np.arange(width, dtype=np.float32)
                #ay = np.arange(height, dtype=np.float32)
                #xv, yv = np.meshgrid(np.arange(width), np.arange(height))
                #anchor_centers = np.stack([xv, yv], axis=-1).astype(np.float32)

                #solution-3:
                anchor_centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
                #print(anchor_centers.shape)

                anchor_centers = (anchor_centers * stride).reshape( (-1, 2) )
                if self._num_anchors>1:
                    anchor_centers = np.stack([anchor_centers]*self._num_anchors, axis=1).reshape( (-1,2) )
                if len(self.center_cache)<100:
                    self.center_cache[key] = anchor_centers

            pos_inds = np.where(scores>=threshold)[0]
            bboxes = distance2bbox(anchor_centers, bbox_preds)
            pos_scores = scores[pos_inds]
            pos_bboxes = bboxes[pos_inds]
            scores_list.append(pos_scores)
            bboxes_list.append(pos_bboxes)
            if self.use_kps:
                kpss = distance2kps(anchor_centers, kps_preds)
                #kpss = kps_preds
                kpss = kpss.reshape( (kpss.shape[0], -1, 2) )
                pos_kpss = kpss[pos_inds]
                kpss_list.append(pos_kpss)
        return scores_list, bboxes_list, kpss_list

    def detect(
        self,
        img,
        input_size=None,
        max_num=0,
        metric='default',
        det_thresh=None,
    ):
        threshold = (
            getattr(self, 'det_thresh', 0.5)
            if det_thresh is None
            else float(det_thresh)
        )
        input_sizes = [self.input_size]
        check_allocation(self.input_size[0] * self.input_size[1] * 128, "cpu",
                         "SCRFD resize, blob, candidates and NMS")
        assert input_sizes
        pre_det_list = []
        kpss_det_list = []
        for input_size in input_sizes:
            pre_det, kpss = self._detect_candidates(
                img,
                input_size,
                threshold,
            )
            if pre_det.shape[0] == 0:
                continue
            pre_det_list.append(pre_det)
            if self.use_kps and kpss is not None:
                kpss_det_list.append(kpss)
        if not pre_det_list:
            det = np.empty((0, 5), dtype=np.float32)
            kpss = np.empty((0, 5, 2), dtype=np.float32) if self.use_kps else None
            return det, kpss
        pre_det = np.vstack(pre_det_list).astype(np.float32, copy=False)
        order = np.argsort(-pre_det[:, 4], kind='stable')
        pre_det = pre_det[order, :]
        if self.use_kps and len(kpss_det_list) == len(pre_det_list):
            kpss = np.vstack(kpss_det_list)[order, :, :]
        else:
            kpss = None
        keep = self.nms(pre_det)
        det = pre_det[keep, :]
        if kpss is not None:
            kpss = kpss[keep, :, :]
        if max_num > 0 and det.shape[0] > max_num:
            area = (det[:, 2] - det[:, 0]) * (det[:, 3] -
                                                    det[:, 1])
            img_center = img.shape[0] // 2, img.shape[1] // 2
            offsets = np.vstack([
                (det[:, 0] + det[:, 2]) / 2 - img_center[1],
                (det[:, 1] + det[:, 3]) / 2 - img_center[0]
            ])
            offset_dist_squared = np.sum(np.power(offsets, 2.0), 0)
            if metric=='max':
                values = area
            else:
                values = area - offset_dist_squared * 2.0  # some extra weight on the centering
            bindex = np.argsort(
                values)[::-1]  # some extra weight on the centering
            bindex = bindex[0:max_num]
            det = det[bindex, :]
            if kpss is not None:
                kpss = kpss[bindex, :]
        return det, kpss

    def _detect_candidates(self, img, input_size, threshold):
        im_ratio = float(img.shape[0]) / img.shape[1]
        model_ratio = float(input_size[1]) / input_size[0]
        if im_ratio>model_ratio:
            new_height = input_size[1]
            new_width = int(new_height / im_ratio)
        else:
            new_width = input_size[0]
            new_height = int(new_width * im_ratio)
        det_scale = float(new_height) / img.shape[0]
        check_allocation(img.nbytes + input_size[0] * input_size[1] * 16,
                         "cpu", "SCRFD frame copy, resize and padding")
        resized_img = cv2.resize(img, (new_width, new_height))
        det_img = np.zeros( (input_size[1], input_size[0], 3), dtype=np.uint8 )
        det_img[:new_height, :new_width, :] = resized_img

        scores_list, bboxes_list, kpss_list = self.forward(det_img, threshold)

        if len(scores_list) == 0 or sum(score.size for score in scores_list) == 0:
            kps_shape = (0, 5, 2) if self.use_kps else None
            return np.empty((0, 5), dtype=np.float32), np.empty(kps_shape, dtype=np.float32) if kps_shape else None
        scores = np.vstack(scores_list)
        scores_ravel = scores.ravel()
        order = np.argsort(-scores_ravel, kind='stable')
        bboxes = np.vstack(bboxes_list) / det_scale
        if self.use_kps:
            kpss = np.vstack(kpss_list) / det_scale
        pre_det = np.hstack((bboxes, scores)).astype(np.float32, copy=False)
        pre_det = pre_det[order, :]
        if self.use_kps:
            kpss = kpss[order,:,:]
        else:
            kpss = None
        return pre_det, kpss


    def nms(self, dets):
        thresh = self.nms_thresh
        x1 = dets[:, 0]
        y1 = dets[:, 1]
        x2 = dets[:, 2]
        y2 = dets[:, 3]
        scores = dets[:, 4]

        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = np.argsort(-scores, kind='stable')

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)

            inds = np.where(ovr <= thresh)[0]
            order = order[inds + 1]

        return keep
