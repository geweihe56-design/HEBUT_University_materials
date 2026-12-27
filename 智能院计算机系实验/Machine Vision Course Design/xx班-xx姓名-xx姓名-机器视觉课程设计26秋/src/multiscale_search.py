"""让同一检测器复用于多种图像尺寸，并在原图坐标下抑制重叠框。"""
from math import isfinite

import cv2
import numpy as np

if __package__:
    from .detectors import nms
else:
    from detectors import nms


class SceneSearch:
    """缓存一张灰度图在一个冻结模型下的候选扫描结果。"""

    def __init__(self, image, model, config):
        self.image = image
        self.model = model
        self.search = config["search"]
        self.height, self.width = image.shape
        self._scans = {}
        self._predictions = {}

    def _size(self, cap, vertical):
        if not isfinite(cap) or cap < 1 or not 0 < vertical <= 1:
            raise ValueError("A view needs a positive long-edge cap and vertical scale in (0, 1].")
        ratio = min(1.0, cap / max(self.width, self.height))
        return max(1, round(self.width * ratio)), max(1, round(self.height * ratio * vertical))

    def _scan(self, size):
        if size not in self._scans:
            width, height = size
            view = self.image
            if size != (self.width, self.height):
                view = cv2.resize(view, size, interpolation=cv2.INTER_AREA)
            boxes, scores = self.model.scan(view, widths=self.search["widths"], stride=self.search["stride"])
            # Independent factors account for vertical compression and integer resizing.
            scale = np.array([self.width / width, self.height / height] * 2)
            self._scans[size] = (np.asarray(boxes).reshape(-1, 4) * scale, np.asarray(scores).reshape(-1))
        return self._scans[size]

    def predict(self, views):
        """返回（长边上限，纵向缩放）视图下经 NMS 保留的全部框与分数。"""
        sizes = tuple(dict.fromkeys(self._size(cap, vertical) for cap, vertical in views))
        if not sizes:
            raise ValueError("At least one view is required.")
        if sizes not in self._predictions:
            candidates = [self._scan(size) for size in sizes]
            boxes = np.concatenate([b for b, _ in candidates])
            scores = np.concatenate([s for _, s in candidates])
            kept = nms(boxes, scores, iou=self.search["iou"])
            self._predictions[sizes] = boxes[kept], scores[kept]
        return self._predictions[sizes]
