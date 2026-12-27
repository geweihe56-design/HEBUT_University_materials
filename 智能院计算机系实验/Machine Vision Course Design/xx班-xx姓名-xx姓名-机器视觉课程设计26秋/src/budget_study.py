"""固定每图描述子预算下的两轮自适应汽车候选搜索。

先在 scene_val 上运行 select，再运行 evaluate，用冻结的选择评价两个测试集。
不训练模型或改动此前的实验。
"""
import argparse
import hashlib
import time

import cv2
import numpy as np
from scipy.stats import qmc

from multiscale_experiment import FROZEN, MODEL_PATHS, get_detector, save_table
from multiscale_search import SceneSearch
from run_experiments import (CONFIG, OUT, PUBLIC, REAL, ROOT, dump, env, gray, ious,
                             load, manifest, measure, nms, plt, rank_matches,
                             report, serialize_predictions)
from src.detectors import HEIGHT, WIDTH, _axis_positions, _resize


OUTPUT = OUT / "budget"
SETTINGS = ROOT / "configs/budget.json"
LIMIT = 256
SEEDS = [64, 128, 192]
NEIGHBORS = 8
REPEATS = 3


def fingerprints(choice):
    paths = [CONFIG, FROZEN, MODEL_PATHS[choice["model"]], PUBLIC / "scene_val.json"]
    paths += [ROOT / "src" / name for name in ("budget_study.py", "evaluation.py",
              "detectors.py", "run_experiments.py", "multiscale_search.py",
              "multiscale_experiment.py", "project_paths.py")]
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths}


class Grid:
    """复现 Detector.scan 的几何网格与共享特征图，但不对全部窗口评分。"""

    def __init__(self, image, model, config, views):
        self.model, self.layers = model, []
        search = config["search"]
        scanner = SceneSearch(image, model, config)
        sizes = dict.fromkeys(scanner._size(*v) for v in views)
        boxes = []
        for width, height in sizes:
            view = image
            if (width, height) != (scanner.width, scanner.height):
                view = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            scale = np.array([scanner.width / width, scanner.height / height] * 2)
            for w in dict.fromkeys(search["widths"]):
                h = max(1, round(w * HEIGHT / WIDTH))
                if w > width or h > height:
                    continue
                xx = _axis_positions(width, w, search["stride"])
                yy = _axis_positions(height, h, search["stride"])
                px, py = (u.ravel() for u in np.meshgrid(xx, yy))
                sw = max(WIDTH, round(width * WIDTH / w))
                sh = max(HEIGHT, round(height * HEIGHT / h))
                x = np.minimum(np.rint(px * sw / width).astype(int), sw - WIDTH)
                y = np.minimum(np.rint(py * sh / height).astype(int), sh - HEIGHT)
                maps = model._maps(_resize(view, sw, sh))
                self.layers.append((len(xx), len(yy), x, y, maps))
                boxes.append(np.column_stack((px, py, px+w, py+h)) * scale)
        self.boxes = np.vstack(boxes) if boxes else np.empty((0, 4))
        self.calls = 0

    def order(self):
        """Halton 点 → 金字塔层（按该层窗口数成比例）、列、行。"""
        count = len(self.boxes)
        if not count:
            return np.empty(0, int)
        nx, ny = np.asarray([(a, b) for a, b, *_ in self.layers]).T
        ends = np.cumsum(nx * ny)
        u, v, z = qmc.Halton(3, scramble=False).random(4*LIMIT).T
        layer = np.searchsorted(ends, u*count, side="right")
        start = np.r_[0, ends[:-1]][layer]
        ids = start + (v*nx[layer]).astype(int) + (z*ny[layer]).astype(int)*nx[layer]
        # Retain each first occurrence; append any untouched grid indices in scan order.
        sequence = np.r_[ids, np.arange(count)]
        return sequence[np.sort(np.unique(sequence, return_index=True)[1])]

    def score(self, ids):
        scores = np.empty(len(ids), np.float32)
        start = 0
        for _, _, x, y, maps in self.layers:
            mask = (ids >= start) & (ids < start + len(x))
            local = ids[mask] - start
            if len(local):
                features = self.model._vectors(maps, x[local], y[local])
                self.calls += len(features)
                scores[mask] = self.model._decision(features)
            start += len(x)
        return scores


def refine(boxes, seeds, scores, remaining):
    top = np.argsort(-scores, kind="stable")[:NEIGHBORS]
    priority = np.zeros(len(remaining))
    candidates = boxes[remaining]
    for k in top:
        weight = np.exp((scores[k] - scores[top[0]]) / 2)
        priority = np.maximum(priority, weight * ious(boxes[seeds[k]], candidates))
    return remaining[np.argsort(-priority, kind="stable")]


def detect(row, model, config, choice, first, adaptive):
    start = time.perf_counter()
    grid = Grid(gray(row), model, config, choice["views"])
    order = grid.order()
    budget = min(LIMIT, len(order))
    seeds = order[:min(first, budget)]
    initial = grid.score(seeds)
    remaining = order[len(seeds):]
    if adaptive and len(remaining):
        remaining = refine(grid.boxes, seeds, initial, remaining)
    second = remaining[:budget-len(seeds)]
    scores = np.r_[initial, grid.score(second)]
    ids = np.r_[seeds, second]
    boxes = grid.boxes[ids]
    keep = nms(boxes, scores, iou=config["search"]["iou"])
    pred = boxes[keep], scores[keep]
    ms = (time.perf_counter() - start)*1000
    assert grid.calls == len(np.unique(ids)) == budget
    return pred, ms, (len(order), boxes, scores, len(seeds))


def trace(row, raw, cut):
    """离线真值诊断，严格位于搜索与计时循环之外。"""
    pool, boxes, scores, first = raw
    n_seed, n_final, n_scored = 0, 0, 0
    for gt in row["boxes"]:
        match = ious(gt, boxes) >= .5
        n_seed += int(match[:first].any())
        n_final += int(match.any())
        n_scored += int((match & (scores >= cut)).any())
    return dict(id=row["id"], group=row["group"], objects=len(row["boxes"]),
                pool=pool, scored=len(scores), seeds=first, seed_covered=n_seed,
                covered=n_final, above_cut=n_scored)


def run(rows, config, choice, first, split, repeats=1):
    model = get_detector(choice["model"])
    cut = choice["threshold"]
    methods = ["uniform", "adaptive"]
    predictions = {m: {} for m in methods}
    times = {m: {} for m in methods}
    traces = {m: {} for m in methods}
    # Alternate the order across images and repeats; no sharing of cached feature maps.
    for i, row in enumerate(rows):
        key = row["id"]
        for repeat in range(repeats):
            for m in methods[::(-1)**(i+repeat)]:
                pred, ms, raw = detect(row, model, config, choice, first, m == "adaptive")
                if repeat == 0:
                    predictions[m][key] = pred
                    traces[m][key] = trace(row, raw, cut)
                    times[m][key] = []
                else:
                    assert all(np.array_equal(a, b) for a,b in zip(pred, predictions[m][key]))
                times[m][key].append(ms)
        for field in ("pool", "scored", "seed_covered"):
            assert traces["uniform"][key][field] == traces["adaptive"][key][field]
    summaries, details, curves = [], [], {}
    for m in methods:
        pred = predictions[m]
        duration = {k: float(np.median(v)) for k, v in times[m].items()}
        if split != "scene_val":
            serialize_predictions(OUTPUT / f"{split}_{m}_predictions.json", rows, pred, duration)
        for key, tr in traces[m].items():
            details.append(dict(split=split, method=m, **tr, ms=duration[key],
                           **{f"run{i+1}_ms": v for i,v in enumerate(times[m][key])}))
        for group in ["all", *sorted(set(r["group"] for r in rows))]:
            subset = [r for r in rows if group == "all" or r["group"] == group]
            ranks = rank_matches(subset, pred)
            metric = report(subset, pred, duration, cut, ranks)
            subset_trace = [traces[m][r["id"]] for r in subset]
            counts = {k: sum(tr[k] for tr in subset_trace)
                      for k in ("pool", "scored", "seed_covered", "covered", "above_cut")}
            summaries.append(dict(split=split, method=m, group=group, first=first,
                                  **counts, **metric))
            if group == "all":
                curves[m] = measure(rows, pred, cut, ranks)
    return summaries, details, curves


def figure(curves):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.45), layout="constrained")
    for ax, (split, data), title in zip(axes, curves.items(),
            ["UIUC test  (60 images, 69 cars)", "Campus  (51 images, 103 cars)"]):
        for m, color, style in (("uniform", "#26728e", "--"), ("adaptive", "#ad4722", "-")):
            metrics, recall, precision = data[m]
            label = f"{m.title()}   AP {metrics['ap50']:.3f}"
            ax.step(np.r_[0., recall], np.r_[1., precision], where="post", color=color,
                    lw=1.65, ls=style, label=label)
            ax.scatter(metrics["recall"], metrics["precision"], color=color,
                       s=46, edgecolor="white", linewidth=.9, zorder=4)
        ax.set(title=title, xlabel="Recall", ylabel="Precision",
               xlim=(-.01,1.01), ylim=(-.015,1.035))
        ax.grid(alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower left" if split == "public_test" else "upper right",
                  frameon=False, fontsize=10)
    fig.savefig(OUTPUT / "pr.png", dpi=220)
    plt.close(fig)


def select(config, choice):
    rows = manifest("scene_val")
    table = []
    for n in SEEDS:
        stats, _, _ = run(rows, config, choice, n, "scene_val")
        table.extend(stats)
    options = [s for s in table if s["method"] == "adaptive" and s["group"] == "all"]
    best = max(options, key=lambda s: (s["ap50"], s["f1"], s["first"]))
    save_table(OUTPUT / "validation.csv", table)
    dump(SETTINGS, dict(learned_on="scene_val", model=choice, search=config["search"],
                        max_windows=LIMIT, first_candidates=SEEDS, top=NEIGHBORS,
                        first=best["first"], selection="max adaptive AP50, then F1, then larger first",
                        repeats=REPEATS, sha256=fingerprints(choice)))
    print("Frozen first-pass count:", best["first"])


def evaluate(config, choice):
    frozen = load(SETTINGS)
    if frozen["sha256"] != fingerprints(choice) or frozen["model"] != choice:
        raise ValueError("Algorithm or input changed. Re-run select before evaluation.")
    table, per_image, curves = [], [], {}
    for split, rows in (("public_test", manifest("public_test")),
                        ("real", load(REAL / "manifest.json"))):
        print("Evaluating", split, flush=True)
        stats, details, curves[split] = run(rows, config, choice, frozen["first"], split, REPEATS)
        table.extend(stats)
        per_image.extend(details)
    save_table(OUTPUT / "evaluation.csv", table)
    save_table(OUTPUT / "per_image.csv", per_image)
    dump(OUTPUT / "environment.json", env())
    figure(curves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["select", "evaluate"])
    args = parser.parse_args()
    config, prior = load(CONFIG), load(FROZEN)
    choice = prior["choices"]["balanced"]
    required = [CONFIG, MODEL_PATHS[choice["model"]], PUBLIC / "scene_val.json",
                ROOT / "src/detectors.py", ROOT / "src/evaluation.py",
                ROOT / "src/multiscale_search.py"]
    for path in required:
        if hashlib.sha256(path.read_bytes()).hexdigest() != prior["sha256"][path.relative_to(ROOT).as_posix()]:
            parser.error(f"Rebuild the dual-scale validation first: {path.name} changed.")
    {"select": select, "evaluate": evaluate}[args.stage](config, choice)
