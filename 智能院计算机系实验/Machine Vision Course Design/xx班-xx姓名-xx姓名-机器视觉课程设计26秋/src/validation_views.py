"""每张 UIUC 验证场景图的确定性视图；所有框均为半开区间 xyxy。

每个视图由视图名和原始清单的行 id 标识。'mixed' 中的两个副本保持原始目标顺序
（大副本在前）。同一张照片的不同视图属于相关观测。
"""
import cv2
import numpy as np


VIEW_NAMES = ("original", "enlarged", "mixed", "tall")


def _resize(image, boxes, width, height):
    h, w = image.shape
    interpolation = cv2.INTER_AREA if width < w and height < h else cv2.INTER_LINEAR
    scaled = cv2.resize(image, (width, height), interpolation=interpolation)
    return scaled, boxes * [width / w, height / h, width / w, height / h]


def make_views(row, image):
    """逐个产出视图：（视图名、二维灰度图、该视图坐标下的框）。"""
    h, w = image.shape
    if (w, h) != (row["width"], row["height"]):
        raise ValueError(f"Unexpected original dimensions for {row['id']}: {w}x{h}")
    boxes = np.asarray(row["boxes"], dtype=float).reshape(-1, 4)
    yield "original", image, boxes.tolist()

    enlarged, enlarged_boxes = _resize(image, boxes, w * 4, h * 4)
    yield "enlarged", enlarged, enlarged_boxes.tolist()

    copies = []
    for target in (384, 128):
        ratio = target / max(w, h)
        copies.append(_resize(image, boxes, max(1, round(w * ratio)), max(1, round(h * ratio))))
    large, small = copies[0][0], copies[1][0]
    canvas_h = max(large.shape[0], small.shape[0])
    canvas_w = large.shape[1] + 16 + small.shape[1]
    mixed = np.full((canvas_h, canvas_w), 128, dtype=image.dtype)
    mixed_boxes = []
    for x, (copy, scaled_boxes) in zip((0, large.shape[1] + 16), copies):
        copy_h, copy_w = copy.shape
        y = (canvas_h - copy_h) // 2
        mixed[y:y + copy_h, x:x + copy_w] = copy
        mixed_boxes.extend((scaled_boxes + [x, y, x, y]).tolist())
    yield "mixed", mixed, mixed_boxes

    # Make objects 40% taller than in the uniformly enlarged condition.
    tall, tall_boxes = _resize(image, boxes, w * 4, max(1, round(h * 5.6)))
    yield "tall", tall, tall_boxes.tolist()
