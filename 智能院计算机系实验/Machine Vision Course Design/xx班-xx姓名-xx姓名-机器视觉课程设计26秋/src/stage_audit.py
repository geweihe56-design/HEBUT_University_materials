"""回放冻结的检测结果，找出每辆车首次失去合格候选的阶段。"""
import argparse
from collections import Counter

import numpy as np

from multiscale_experiment import FROZEN, fingerprints, get_detector, save_table
from multiscale_search import SceneSearch
from run_experiments import (CONFIG, OUT, REAL, dump, gray, ious, load, manifest, nms,
                             rank_matches, scan, split_fingerprints)

DEST = OUT / "stages"
STAGES = ("search", "classifier", "nms", "assignment", "hit")


def candidates(row, model, config, split, choice):
    """严格按初版或双尺度方案执行搜索，并在抑制之前返回结果。"""
    if choice is None:
        boxes, scores, _ = scan([row], model, config["search"], real=split == "real")[row["id"]]
    else:
        engine = SceneSearch(gray(row), model, config)
        sizes = dict.fromkeys(engine._size(*view) for view in choice["views"])
        scans = [engine._scan(size) for size in sizes]
        boxes, scores = [np.concatenate(parts) for parts in zip(*scans)]
    keep = nms(boxes, scores, iou=config["search"]["iou"])
    return boxes, scores.astype(float), keep


def verify_prediction(stored, boxes, scores, keep):
    """比较抑制后保留的全部框与分数，即使低于所选阈值。"""
    b = np.asarray(stored["boxes"]).reshape(-1, 4)
    s = np.asarray(stored["scores"])
    np.testing.assert_allclose(boxes[keep], b, rtol=0, atol=1e-8, err_msg=stored["id"])
    np.testing.assert_allclose(scores[keep], s, rtol=0, atol=1e-5, err_msg=stored["id"])
    return dict(id=stored["id"], scanned=len(scores), kept=len(keep),
                max_box_error=float(np.max(abs(boxes[keep]-b), initial=0)),
                max_score_error=float(np.max(abs(scores[keep]-s), initial=0)))


def first_suppressor(index, keep, boxes, threshold):
    """使用与贪心 NMS 相同的严格判定：交集 > 阈值 × 并集。"""
    target = boxes[index]
    retained = boxes[keep]
    overlap = np.maximum(0, np.minimum(target[2:], retained[:, 2:]) -
                         np.maximum(target[:2], retained[:, :2])).prod(axis=1)
    union = np.prod(target[2:]-target[:2]) + np.prod(retained[:, 2:]-retained[:, :2], axis=1) - overlap
    winners = np.flatnonzero(overlap > threshold * union)
    if not len(winners):
        raise RuntimeError("Missing suppressor for a removed box.")
    k = winners[0]
    return int(keep[k]), float(overlap[k]/union[k])


def inspect(row, boxes, scores, keep, cut, nms_threshold):
    """归因以真值车辆为单位；无关的误检框不计作候选覆盖。"""
    image_id = row["id"]
    above = np.flatnonzero(scores >= cut)
    final = keep[scores[keep] >= cut]
    # Low-scoring boxes never suppress higher scores, so these orders must agree.
    if not np.array_equal(above[nms(boxes[above], scores[above], nms_threshold)], final):
        raise RuntimeError(f"Threshold and greedy NMS do not commute on {image_id}.")
    _, _, pairs = rank_matches([row], {image_id: (boxes[final], scores[final])})
    assigned = {j: int(final[k]) for _, k, j in pairs if j >= 0}
    truth = row["boxes"]
    if not truth:
        return []
    primary = int(np.argmax([(x2-x1)*(y2-y1) for x1,y1,x2,y2 in truth]))
    events = []
    for j, gt in enumerate(truth):
        overlap = ious(gt, boxes)
        eligible = np.flatnonzero(overlap >= .5)
        accepted = eligible[scores[eligible] >= cut]
        surviving = final[overlap[final] >= .5]

        def describe(index):
            return dict(index=int(index), box=boxes[index].tolist(), score=float(scores[index]),
                        iou=float(overlap[index]))

        closest = describe(np.argmax(overlap)) if len(overlap) else None
        best = describe(eligible[scores[eligible].argmax()]) if len(eligible) else None
        winner = None
        if j in assigned:
            stage = "hit"
            winner = describe(assigned[j])
        elif not len(eligible):
            stage = "search"
        elif not len(accepted):
            stage = "classifier"
        elif not len(surviving):
            stage = "nms"
            k, mutual = first_suppressor(best["index"], final, boxes, nms_threshold)
            winner = dict(**describe(k), iou_with_suppressed=mutual)
            if winner["score"] < best["score"] or winner["iou"] >= .5:
                raise RuntimeError(f"Invalid suppression evidence on {image_id}.")
        else:
            stage = "assignment"
            winner = describe(surviving[0])
            winner["assigned_to"] = next(t for t, k in assigned.items() if k == winner["index"])
        events.append(dict(id=image_id, gt_index=j, primary=j == primary, target=gt,
                           stage=stage, threshold=cut, nms_iou=nms_threshold,
                           n_eligible=len(eligible), n_above_cut=len(accepted),
                           n_surviving=len(surviving), closest=closest,
                           highest_eligible=best, winner=winner))
    return events


def summarize(split, mode, events, total_images):
    for label in ("all", "primary", "others"):
        group = [e for e in events if label == "all" or (label == "primary") == e["primary"]]
        counts = Counter(e["stage"] for e in group)
        n_images = total_images if label == "all" else len({e["id"] for e in group})
        yield dict(split=split, mode=mode, group=label, images=n_images, objects=len(group),
                   covered=sum(e["n_eligible"] > 0 for e in group),
                   above_cut=sum(e["n_above_cut"] > 0 for e in group),
                   after_nms=sum(e["n_surviving"] > 0 for e in group),
                   **{stage: counts[stage] for stage in STAGES})


def replay(datasets):
    config, frozen = load(CONFIG), load(FROZEN)
    if config["sha256"] != split_fingerprints() or frozen["sha256"] != fingerprints():
        raise RuntimeError("The splits, models or search code have changed since validation.")
    balanced = frozen["choices"]["balanced"]
    recall = frozen["choices"]["recall"]
    if any(balanced[key] != recall[key] for key in ("model", "views")):
        raise RuntimeError("The two operating points must share a classifier and views.")
    records, summary, checks, transitions = [], [], [], []
    for split, rows in datasets.items():
        outcomes = {}
        for choice, cuts, path in (
            (None, {"main": config["thresholds"]["main"]}, OUT/split/"main_predictions.json"),
            (balanced, {"balanced": balanced["threshold"], "recall": recall["threshold"]},
             OUT/"multiscale"/f"balanced_{split}_predictions.json")
        ):
            print(f"Checking {split} against {path.name}", flush=True)
            model = get_detector(choice["model"] if choice else "main")
            archive = load(path)
            old = {item["id"]: item for item in archive}
            if len(archive) != len(rows) or set(old) != {row["id"] for row in rows}:
                raise ValueError("Archive and manifest differ.")
            events = {mode: [] for mode in cuts}
            for row in rows:
                boxes, scores, keep = candidates(row, model, config, split, choice)
                saved = old[row["id"]]
                check = verify_prediction(saved, boxes, scores, keep)
                checks.append(dict(split=split, archive=path.name, **check))
                for mode, cut in cuts.items():
                    if not np.array_equal(scores[keep] >= cut, np.asarray(saved["scores"]) >= cut):
                        raise ValueError(f"Frozen threshold changes an archived decision on {row['id']}.")
                    events[mode].extend(inspect(row, boxes, scores, keep, cut, config["search"]["iou"]))
            for mode, items in events.items():
                summaries = list(summarize(split, mode, items, len(rows)))
                print(summaries[0], flush=True)
                summary.extend(summaries)
                records.extend(dict(split=split, mode=mode, **ev) for ev in items)
                outcomes[mode] = {(e["id"], e["gt_index"]): e["stage"] for e in items}
        baseline = load(OUT/split/"errors.json")
        expected = {(e["id"], e["gt_index"]): e["stage"] for e in baseline["events"] if e["kind"] == "FN"}
        if expected != {k: v for k,v in outcomes["main"].items() if v != "hit"}:
            raise ValueError(f"Mismatch with archived misses for {split}.")
        for (name, j), stage in outcomes["main"].items():
            transitions.append(dict(split=split, id=name, gt_index=j, main=stage,
                                    balanced=outcomes["balanced"][name, j], recall=outcomes["recall"][name, j]))
    dump(DEST/"objects.json", records)
    save_table(DEST/"verification.csv", checks)
    save_table(DEST/"summary.csv", summary)
    save_table(DEST/"transitions.csv", transitions)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-only", action="store_true", help="Use the last successful audit.")
    args = parser.parse_args()
    datasets = dict(public_test=manifest("public_test"), real=load(REAL/"manifest.json"))
    events = load(DEST/"objects.json") if args.figure_only else replay(datasets)
    plot_examples(events, datasets)


def plot_examples(events, datasets):
    """在输入灰度图的对应裁剪中，展示初版与双尺度均衡模式下的全部 NMS 漏检。"""
    from matplotlib import font_manager, pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib import patheffects as effects

    rows = {row["id"]: row for items in datasets.values() for row in items}
    examples = [e for mode in ("main", "balanced") for e in events
                if e["mode"] == mode and e["stage"] == "nms"]
    if not examples:
        print("No NMS misses found.")
        return
    fonts = [f for f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "SimSun")
             if f in font_manager.get_font_names()]
    zh = bool(fonts)
    headings = (["真值与候选数量", "抑制前的最高分合格框", "NMS 保留的竞争框"] if zh
                else ["Target and candidate counts", "Top eligible candidate", "Suppressor retained by NMS"])
    # Report overlays only. Do not modify the original photo or the detector's input.
    privacy = {"scale/scale2.jpg": [(56, 832, 130, 110), (1438, 505, 69, 27)],
               "light/light5.jpg": [(310, 537, 60, 30), (473, 529, 59, 31)]}
    with plt.rc_context({"font.family": fonts+["DejaVu Sans"]}):
        fig, axes = plt.subplots(len(examples), 3, figsize=(12, 2.6*len(examples)+.4), squeeze=False)
        for r, e in enumerate(examples):
            image = gray(rows[e["id"]])
            h, w = image.shape
            gt = e["target"]
            before, after = e["highest_eligible"], e["winner"]
            region = np.asarray([gt, before["box"], after["box"]])
            left, top = region[:, :2].min(axis=0)
            right, bottom = region[:, 2:].max(axis=0)
            width = max(right-left, (bottom-top)*1.88) * 1.20
            height = width / 1.88
            x = min(max(0, (left+right-width)/2), max(0, w-width))
            y = min(max(0, (top+bottom-height)/2), max(0, h-height))
            if width > w:
                x = (w-width)/2
            if height > h:
                y = (h-height)/2
            name = e["id"].split("/")[-1].split(".")[0]
            mode = ("初版" if e["mode"] == "main" else "平衡") if zh else e["mode"]
            for c, (ax, detail) in enumerate(zip(axes[r], [None, before, after])):
                ax.imshow(image, cmap="gray", vmin=0, vmax=255, extent=(0, w, h, 0))
                ax.set(xlim=(x,x+width), ylim=(y+height,y), xticks=[], yticks=[])
                ax.spines[:].set_visible(False)
                if r == 0:
                    ax.set_title(headings[c], fontsize=16, pad=12)
                for px, py, pw, ph in privacy.get(e["id"], []):
                    ax.add_patch(Rectangle((px,py), pw, ph, color="#353a40", linewidth=0))
                outlines = [(gt, "#2af892", "-")]
                if detail:
                    outlines.append((detail["box"], "#ffb000" if c == 1 else "#22c9ff", "--"))
                for (x1, y1, x2, y2), color, style in outlines:
                    rect = Rectangle((x1,y1), x2-x1, y2-y1, edgecolor=color, fill=False,
                                     linestyle=style, linewidth=2.3, clip_on=False)
                    rect.set_path_effects([effects.withStroke(linewidth=3.4, foreground="#121c27")])
                    ax.add_patch(rect)
                if not detail:
                    label = (f"{name}  {mode}   {e['n_eligible']} → {e['n_above_cut']} → 0")
                else:
                    tag = "分数" if zh else "Score"
                    label = f"{tag} {detail['score']:.3f}    IoU {detail['iou']:.3f}"
                ax.set_xlabel(label, fontsize=14, labelpad=6)
        fig.subplots_adjust(top=.932, bottom=.058, left=.017, right=.983, hspace=.31, wspace=.085)
        fig.savefig(DEST/"nms_trace.png", dpi=180, bbox_inches="tight", pad_inches=.06, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
