"""半开区间 xyxy、按分数排序的一对一 IoU 匹配，以及精度包络 AP。"""
import numpy as np


def ious(box, boxes):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    if not len(boxes):
        return np.empty(0)
    a = np.asarray(box, dtype=float)
    overlap = np.maximum(0, np.minimum(a[2:], boxes[:, 2:]) - np.maximum(a[:2], boxes[:, :2])).prod(axis=1)
    union = np.prod(a[2:] - a[:2]) + (boxes[:, 2:] - boxes[:, :2]).prod(axis=1) - overlap
    return np.divide(overlap, union, out=np.zeros_like(union), where=union > 0)


def rank_matches(rows, predictions):
    truth = {r["id"]: np.asarray(r["boxes"], dtype=float).reshape(-1, 4) for r in rows}
    used = {i: set() for i in truth}
    candidates = [(float(s), i, k, b) for i in truth for k, (b, s) in enumerate(zip(*predictions[i]))]
    candidates.sort(key=lambda v: -v[0])
    scores, true, assignment = [], [], []
    for score, i, k, box in candidates:
        ok = False
        j = -1
        if len(used[i]) < len(truth[i]):
            overlaps = ious(box, truth[i])
            for taken in used[i]:
                overlaps[taken] = -1
            j = int(overlaps.argmax())
            ok = overlaps[j] >= .5
        if ok:
            used[i].add(j)
        scores.append(score)
        true.append(int(ok))
        assignment.append((i, k, j if ok else -1))
    return np.array(scores), np.array(true, dtype=int), assignment


def measure(rows, predictions, threshold, ranked=None):
    scores, flags, assignment = ranked if ranked is not None else rank_matches(rows, predictions)
    n_gt = sum(len(r["boxes"]) for r in rows)
    tp_curve = np.cumsum(flags)
    precision_curve = tp_curve / np.arange(1, 1 + len(flags))
    recall_curve = tp_curve / max(1, n_gt)
    precision_envelope = np.maximum.accumulate(np.r_[precision_curve, 0.][::-1])[::-1]
    increments = np.diff(np.r_[0., recall_curve, 1.])
    ap = float(np.sum(increments * precision_envelope)) if n_gt else None
    n = int(np.sum(scores >= threshold))
    tp = int(tp_curve[n - 1]) if n else 0
    fp, fn = n - tp, n_gt - tp
    negatives = {r["id"] for r in rows if not r["boxes"]}
    empty_fp = sum(i in negatives for i, _, _ in assignment[:n])
    report = dict(images=len(rows), objects=n_gt, tp=tp, fp=fp, fn=fn, precision=tp/max(1,n),
                  recall=tp/max(1,n_gt), f1=2*tp/max(1, n + n_gt), ap50=ap, empty_images=len(negatives),
                  empty_fp=empty_fp, empty_fp_per_image=empty_fp/len(negatives) if negatives else None)
    return report, recall_curve, precision_curve


def best_cut(rows, ranked):
    scores, flags, _ = ranked
    if not len(scores):
        return 0.
    n_gt = sum(len(r["boxes"]) for r in rows)
    f1 = 2 * np.cumsum(flags) / np.maximum(1, np.arange(1, 1+len(scores)) + n_gt)
    # Only the end of a score tie corresponds to a realizable threshold.
    ends = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])
    return float(scores[ends[np.argmax(f1[ends])]])
