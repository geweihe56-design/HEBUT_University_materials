"""传统滑窗汽车检测器。框坐标为半开区间 xyxy。"""
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize


WIDTH, HEIGHT = 80, 32
DEFAULT_WIDTHS = (64, 80, 100, 125, 156, 195)
_CELL = 8
_NBINS = 9
_CHUNK = 512


def read_gray(path):
    """以 Unicode 安全路径读图，并按 EXIF 方向把照片转正。"""
    image = cv2.imdecode(np.fromfile(Path(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    return image


def _gray(image):
    image = np.asarray(image)
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim != 2 or image.dtype != np.uint8 or not image.size:
        raise ValueError("Expected a nonempty uint8 grayscale or BGR image.")
    return image


def _resize(image, width, height):
    if image.shape == (height, width):
        return image
    interpolation = cv2.INTER_AREA if width < image.shape[1] else cv2.INTER_LINEAR
    return cv2.resize(image, (width, height), interpolation=interpolation)


def _cells(maps, x, y, cell_w, cell_h):
    cols = np.arange(WIDTH // cell_w, dtype=np.int32) * cell_w
    rows = np.arange(HEIGHT // cell_h, dtype=np.int32) * cell_h
    return maps[y[:, None, None] + rows[None, :, None],
                x[:, None, None] + cols[None, None, :]]


def _cell_sums(values, size):
    return cv2.boxFilter(values, -1, size, anchor=(0, 0), normalize=False,
                         borderType=cv2.BORDER_REPLICATE)


def _hog_maps(image, spatial):
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=1, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=1, borderType=cv2.BORDER_REPLICATE)
    magnitude, degrees = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    bins = np.mod(degrees, 180.0) * (_NBINS / 180.0)
    lower = bins.astype(np.int32)
    fraction = bins - lower
    first, second = lower % _NBINS, (lower + 1) % _NBINS
    # Box filtering gives every possible cell origin without recomputing the
    # gradient histogram for each overlapping candidate.
    channels = []
    for index in range(_NBINS):
        weights = ((first == index) * (1 - fraction) + (second == index) * fraction)
        channels.append((magnitude * weights).astype(np.float32))
    if spatial:
        channels.append(image.astype(np.float32) / (_CELL ** 2))
    return _cell_sums(np.stack(channels, axis=-1), (_CELL, _CELL))


def _hog_vectors(maps, x, y, spatial):
    cells = _cells(maps, x, y, _CELL, _CELL)
    hist = cells[..., :_NBINS]
    blocks = np.concatenate((hist[:, :-1, :-1], hist[:, :-1, 1:],
                             hist[:, 1:, :-1], hist[:, 1:, 1:]), axis=-1)
    def normalize(values):
        length = np.sqrt(np.sum(values * values, axis=-1, keepdims=True) + 1e-4)
        return values / length
    hog = normalize(np.minimum(normalize(blocks), .2)).reshape(len(x), -1)
    if not spatial:
        return hog
    means = cells[..., -1].reshape(len(x), -1)
    contrast = (means - means.mean(axis=1, keepdims=True)) / (means.std(axis=1, keepdims=True) + 6)
    return np.hstack((hog, .35 * contrast))


def _make_lbp_lut():
    lut = np.full(256, 9, dtype=np.uint8)
    for code in range(256):
        rotated = ((code >> 1) | (code << 7)) & 255
        if (rotated ^ code).bit_count() <= 2:
            lut[code] = code.bit_count()
    return lut


_LBP_LUT = _make_lbp_lut()


def _lbp_maps(image):
    padded = cv2.copyMakeBorder(image, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    h, w = image.shape
    code = np.zeros_like(image)
    ring = ((0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0))
    for bit, (r, c) in enumerate(ring):
        code |= (padded[r:r + h, c:c + w] >= image).astype(np.uint8) << bit
    bins = _LBP_LUT[code]
    channels = np.stack([(bins == index).astype(np.float32) for index in range(10)], axis=-1)
    return _cell_sums(channels, (16, 16))


def _axis_positions(size, window, stride):
    end = size - window
    points = np.arange(0, end + 1, stride, dtype=np.int32)
    if points[-1] != end:
        points = np.append(points, np.int32(end))
    return points


def _ncc(image, template):
    """在每个合法的左上角窗口处计算去均值归一化互相关。"""
    h, w = template.shape
    ny, nx = image.shape[0] - h + 1, image.shape[1] - w + 1
    kernel = np.ascontiguousarray(template - template.mean(dtype=np.float64), dtype=np.float64)
    # Correlation with a zero-mean template cancels the local image mean
    # from the numerator. Integral images supply the local variance below.
    numerator = cv2.filter2D(image, cv2.CV_64F, kernel, anchor=(0, 0),
                             borderType=cv2.BORDER_CONSTANT)[:ny, :nx]
    summed, squared = cv2.integral2(image, sdepth=cv2.CV_64F, sqdepth=cv2.CV_64F)
    def window_sum(integral):
        return integral[h:, w:] - integral[h:, :-w] - integral[:-h, w:] + integral[:-h, :-w]
    total = window_sum(summed)
    variance_sum = np.maximum(window_sum(squared) - total * total / (h * w), 0.)
    denominator = np.sqrt(variance_sum * np.sum(kernel * kernel))
    response = np.divide(numerator, denominator, out=np.zeros_like(numerator),
                         where=denominator > 1e-10)
    return np.clip(response, -1., 1.).astype(np.float32)


@dataclass
class Detector:
    method: str
    spatial: bool = False
    classifier: object = None
    template: object = None
    info: dict = field(default_factory=dict)

    def _template_scores(self, image):
        image = image.astype(np.float32)
        if self.method == "template":
            return _ncc(image, self.template)
        h, w = image.shape
        out_w, out_h = w - WIDTH + 1, h - HEIGHT + 1
        edges = (0, 27, 53, WIDTH)
        responses = []
        for left, right in zip(edges, edges[1:]):
            response = _ncc(image[:, left:left + out_w + right - left - 1],
                            self.template[:, left:right])
            responses.append(response[:out_h, :out_w])
        stacked = np.stack(responses)
        return (stacked.sum(axis=0) - stacked.min(axis=0)) * .5

    def _maps(self, image):
        if self.method == "side":
            return _lbp_maps(image)
        return _hog_maps(image, self.spatial)

    def _vectors(self, maps, x, y):
        if self.method == "side":
            return _cells(maps, x, y, 16, 16).reshape(len(x), -1) / 256
        return _hog_vectors(maps, x, y, self.spatial)

    def _patch_vectors(self, images):
        result = []
        for start in range(0, len(images), 64):
            # A replicated one-pixel edge keeps gradients and LBP independent
            # across patches while allowing extraction in one OpenCV call.
            patches = [cv2.copyMakeBorder(_resize(_gray(p), WIDTH, HEIGHT), 1, 1, 1, 1,
                                          cv2.BORDER_REPLICATE) for p in images[start:start + 64]]
            maps = self._maps(np.vstack(patches))
            y = np.arange(len(patches)) * (HEIGHT + 2) + 1
            result.append(self._vectors(maps, np.ones(len(patches), dtype=int), y))
        return np.vstack(result)

    def _decision(self, vectors):
        if self.method == "side":
            return self.classifier.predict_positive(vectors)
        coef = self.classifier.coef_[0].astype(np.float32, copy=False)
        return np.einsum("ij,j->i", vectors, coef) + np.float32(self.classifier.intercept_[0])

    def score_patches(self, images):
        if len(images) == 0:
            return np.empty(0, dtype=np.float32)
        if self.method in ("template", "parts"):
            return np.asarray([self._template_scores(_resize(_gray(p), WIDTH, HEIGHT))[0, 0]
                               for p in images], dtype=np.float32)
        return self._decision(self._patch_vectors(images))

    def scan(self, gray, *, widths=DEFAULT_WIDTHS, stride=8):
        """返回全部候选框及分数，尚未做阈值筛选和 NMS。"""
        gray = _gray(gray)
        if not isinstance(stride, (int, np.integer)) or stride < 1:
            raise ValueError("stride must be a positive integer in input pixels.")
        height, width = gray.shape
        all_boxes, all_scores = [], []
        for w in dict.fromkeys(int(v) for v in widths):
            if w < 1:
                raise ValueError("Candidate widths must be positive.")
            h = max(1, round(w * HEIGHT / WIDTH))
            if w > width or h > height:
                continue
            px, py = np.meshgrid(_axis_positions(width, w, stride),
                                 _axis_positions(height, h, stride))
            px, py = px.ravel(), py.ravel()
            scaled_w = max(WIDTH, round(width * WIDTH / w))
            scaled_h = max(HEIGHT, round(height * HEIGHT / h))
            pyramid = _resize(gray, scaled_w, scaled_h)
            x = np.minimum(np.rint(px * scaled_w / width).astype(int), scaled_w - WIDTH)
            y = np.minimum(np.rint(py * scaled_h / height).astype(int), scaled_h - HEIGHT)
            if self.method in ("template", "parts"):
                scores = self._template_scores(pyramid)[y, x]
            else:
                maps = self._maps(pyramid)
                scores = np.concatenate([
                    self._decision(self._vectors(maps, x[t:t + _CHUNK], y[t:t + _CHUNK]))
                    for t in range(0, len(x), _CHUNK)
                ])
            all_boxes.append(np.column_stack((px, py, px + w, py + h)))
            all_scores.append(scores)
        if not all_boxes:
            return np.empty((0, 4), np.int32), np.empty(0, np.float32)
        return np.vstack(all_boxes), np.concatenate(all_scores)


@dataclass
class LinearMargin:
    coef_: np.ndarray
    intercept_: np.ndarray
    iterations: int


def _class_weights(labels):
    counts = np.bincount(labels.astype(int), minlength=2)
    return len(labels) / (2 * counts[labels.astype(int)])


def _fit_svm(features, labels):
    # Append an intercept feature; its coefficient receives the same penalty.
    design = np.column_stack((features, np.ones(len(features)))).astype(np.float64)
    signs = labels.astype(np.float64) * 2 - 1
    costs = .1 * _class_weights(labels)
    def objective(theta):
        prediction = np.einsum("ij,j->i", design, theta)
        gap = np.maximum(1 - signs * prediction, 0)
        loss = .5 * np.dot(theta, theta) + np.dot(costs, gap * gap)
        gradient = theta - np.einsum("i,ij->j", 2 * costs * gap * signs, design)
        return loss, gradient
    solution = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                        options={"maxiter": 1500, "ftol": 1e-10, "gtol": 1e-5})
    if not solution.success:
        raise RuntimeError(f"SVM optimization failed: {solution.message}")
    return LinearMargin(solution.x[None, :-1], solution.x[-1:], int(solution.nit))


@dataclass
class RandomTrees:
    roots: np.ndarray
    features: np.ndarray
    thresholds: np.ndarray
    left: np.ndarray
    right: np.ndarray
    positive_fraction: np.ndarray
    depth: int

    def predict_positive(self, vectors):
        # All trees traverse together. At a leaf, both branches point to itself.
        rows = np.arange(len(vectors))[:, None]
        nodes = np.broadcast_to(self.roots, (len(vectors), len(self.roots)))
        for _ in range(self.depth):
            go_right = vectors[rows, self.features[nodes]] > self.thresholds[nodes]
            nodes = np.where(go_right, self.right[nodes], self.left[nodes])
        return self.positive_fraction[nodes].mean(axis=1)


def _fit_random_trees(features, labels, seed, trees=48, min_leaf=2, max_depth=24):
    rng = np.random.default_rng(seed)
    weights = _class_weights(labels)
    num_features = max(1, int(np.sqrt(features.shape[1])))
    split_features, cuts, left, right, fractions = [], [], [], [], []
    depth_reached = 0
    def grow(ids, depth):
        nonlocal depth_reached
        depth_reached = max(depth_reached, depth)
        idx = len(fractions)
        sample_weights = weights[ids]
        pos_weights = sample_weights * labels[ids]
        total = sample_weights.sum()
        positives = pos_weights.sum()
        fractions.append(positives / total)
        split_features.append(0)
        cuts.append(0.)
        left.append(idx)
        right.append(idx)
        if len(ids) < 2 * min_leaf or depth == max_depth or np.all(labels[ids] == labels[ids[0]]):
            return idx
        selected = rng.choice(features.shape[1], num_features, replace=False)
        values = features[np.ix_(ids, selected)]
        thresholds = rng.uniform(values.min(axis=0), values.max(axis=0)).astype(np.float32)
        low = values <= thresholds
        sizes = low.sum(axis=0)
        valid = (sizes >= min_leaf) & (len(ids) - sizes >= min_leaf)
        if not np.any(valid):
            return idx
        # Weighted child Gini impurity = sum over children of 2*p*n/(p+n).
        wl = np.einsum("ij,i->j", low, sample_weights)
        pl = np.einsum("ij,i->j", low, pos_weights)
        wr, pr = total - wl, positives - pl
        score = 2 * pl * (wl - pl) / np.maximum(wl, 1e-15)
        score += 2 * pr * (wr - pr) / np.maximum(wr, 1e-15)
        best = np.argmin(np.where(valid, score, np.inf))
        split_features[idx], cuts[idx] = int(selected[best]), float(thresholds[best])
        left[idx] = grow(ids[low[:, best]], depth + 1)
        right[idx] = grow(ids[~low[:, best]], depth + 1)
        return idx
    roots = [grow(np.arange(len(labels)), 0) for _ in range(trees)]
    return RandomTrees(np.asarray(roots, dtype=np.int32), np.asarray(split_features, dtype=np.int32),
                       np.asarray(cuts, dtype=np.float32), np.asarray(left, dtype=np.int32),
                       np.asarray(right, dtype=np.int32), np.asarray(fractions, dtype=np.float32),
                       depth_reached)


def _mine_background(model, images, hard_per_image):
    """从每张训练背景图中收集得分最高的间隔违规子窗。"""
    mined, margins = [], []
    counts = {"mined_source_images": 0, "mined_windows_by_scale": {"0.65": 0, "0.85": 0}}
    if hard_per_image < 1:
        return mined, margins, counts
    for start in range(0, len(images), 16):
        windows, spans, scales = [], [], []
        for img in images[start:start + 16]:
            h, w = img.shape
            first = len(windows)
            for scale in (.65, .85):
                cw, ch = max(1, round(w * scale)), max(1, round(h * scale))
                for y in np.unique(np.linspace(0, h - ch, 3).astype(int)):
                    for x in np.unique(np.linspace(0, w - cw, 3).astype(int)):
                        windows.append(img[y:y + ch, x:x + cw])
                        scales.append(str(scale))
            spans.append((first, len(windows)))
        scores = model.score_patches(windows)
        for first, last in spans:
            selected = np.argsort(-scores[first:last], kind="stable")[:hard_per_image] + first
            counts["mined_source_images"] += int(np.any(scores[selected] > -1))
            for idx in selected:
                if scores[idx] > -1:
                    mined.append(windows[idx])
                    margins.append(float(scores[idx]))
                    counts["mined_windows_by_scale"][scales[idx]] += 1
    return mined, margins, counts


def fit_detector(method, train_images, train_labels, *, mine=True, flip=True, spatial=True,
                 seed=2601, hard_per_image=2):
    if method not in {"template", "parts", "hog", "main", "side"}:
        raise ValueError(f"Unknown method {method!r}.")
    images = [_gray(p) for p in train_images]
    labels = np.asarray(train_labels)
    if labels.shape != (len(images),) or set(np.unique(labels)) != {0, 1}:
        raise ValueError("Training requires one binary label per image and both classes.")
    positive = [p for p, label in zip(images, labels) if label == 1]
    negative = [p for p, label in zip(images, labels) if label == 0]
    model = Detector(method, spatial=method == "main" and spatial)
    model.info = {"method": method, "seed": seed, "train_positive": len(positive),
                  "train_negative": len(negative), "augmented_positive": 0, "mined": 0,
                  "mined_above_zero": 0, "spatial_contrast": model.spatial,
                  "hard_per_image": hard_per_image if method == "main" and mine else 0}
    if method in ("template", "parts"):
        patches = np.stack([_resize(p, WIDTH, HEIGHT) for p in positive]).astype(np.float32)
        patches -= patches.mean(axis=(1, 2), keepdims=True)
        patches /= patches.std(axis=(1, 2), keepdims=True) + 1
        model.template = np.ascontiguousarray(patches.mean(axis=0))
        return model
    if method == "main" and flip:
        images += [cv2.flip(p, 1) for p in positive]
        labels = np.append(labels, np.ones(len(positive), dtype=labels.dtype))
        model.info["augmented_positive"] = len(positive)
    features = model._patch_vectors(images)
    if method == "side":
        model.classifier = _fit_random_trees(features, labels, seed)
        model.info.update(trees=len(model.classifier.roots), tree_nodes=len(model.classifier.left),
                          deepest_tree=model.classifier.depth)
        return model
    model.classifier = _fit_svm(features, labels)
    model.info["solver_iterations_initial"] = model.classifier.iterations
    if method == "main" and mine:
        difficult, margins, counts = _mine_background(model, negative, hard_per_image)
        model.info.update(counts)
        model.info["mined"] = len(difficult)
        model.info["mined_above_zero"] = sum(s >= 0 for s in margins)
        if difficult:
            features = np.vstack((features, model._patch_vectors(difficult)))
            labels = np.append(labels, np.zeros(len(difficult), dtype=labels.dtype))
            model.classifier = _fit_svm(features, labels)
            model.info["solver_iterations_final"] = model.classifier.iterations
    return model


def nms(boxes, scores, iou=.35):
    """经贪心重叠抑制后，返回按分数排序且顺序稳定的原始索引。"""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    order = np.argsort(-np.asarray(scores), kind="stable")
    if len(boxes) != len(order) or not 0 <= iou <= 1:
        raise ValueError("Invalid box/score lengths or NMS IoU.")
    area = np.prod(np.maximum(boxes[:, 2:] - boxes[:, :2], 0), axis=1)
    keep = []
    while len(order):
        best = order[0]
        keep.append(best)
        others = order[1:]
        intersection = np.maximum(np.minimum(boxes[best, 2:], boxes[others, 2:]) -
                                  np.maximum(boxes[best, :2], boxes[others, :2]), 0).prod(axis=1)
        union = area[best] + area[others] - intersection
        order = others[intersection <= iou * union]
    return np.asarray(keep, dtype=int)
