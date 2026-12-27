"""在修正图块划分前，复核平移或镜像后的近邻样本。"""

import numpy as np
from PIL import Image


def normalise(block):
    flat = block.reshape(len(block), -1).astype(np.float32)
    flat -= flat.mean(axis=1, keepdims=True)
    size = np.linalg.norm(flat, axis=1, keepdims=True)
    return flat / np.maximum(size, 1e-6)


def shifted_pairs(rows, resolve_path, threshold):
    """在 40×16 缩略图上，用共同的中央矩形与候选平移量做比较。"""
    images = []
    for row in rows:
        with Image.open(resolve_path(row["path"])) as im:
            images.append(np.asarray(im.resize((40, 16), Image.Resampling.BILINEAR)))
    arr = np.stack(images)
    central = normalise(arr[:, 3:13, 6:34])
    scores = np.full((len(rows), len(rows)), -1.0, np.float32)
    for frame in (arr, arr[:, :, ::-1]):
        for dy in range(-2, 3):
            for dx in range(-5, 6):
                shifted = normalise(frame[:, 3 + dy : 13 + dy, 6 + dx : 34 + dx])
                scores = np.maximum(scores, central @ shifted.T)
    scores = np.maximum(scores, scores.T)
    i, j = np.where(np.triu(scores >= threshold, k=1))
    return [
        (rows[a]["id"], rows[b]["id"], round(float(scores[a, b]), 5))
        for a, b in zip(i, j)
    ]
