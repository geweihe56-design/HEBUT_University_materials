"""用 Python 标准库独立复算存档预测，免下载 UIUC，免加载模型。

从提交目录运行 python src/verify_results.py。核验存档指标和配置一致性，
不重新推理或计时。失败时返回非零状态并指出文件或指标。
"""
import csv
import hashlib
import json
import math
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import fmean, median
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
BASE = ("template", "hog", "main", "side")
TEST = ("public_test", "real")
LOCATION = ("mean_tp_iou", "mean_center_dx_per_gt_width", "mean_center_dy_per_gt_height",
            "mean_width_ratio", "mean_height_ratio")


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))


def read_csv(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def indexed(rows, field="id"):
    index = {(tuple(r[k] for k in field) if isinstance(field, tuple) else r[field]): r for r in rows}
    require(len(index) == len(rows), f"Duplicate {field}")
    return index


def verify_inputs():
    configs = {}
    count = 0
    for name in ("config", "scale_normalization", "multiscale", "budget", "traditional_tune",
                 "nanodet_tune", "box_calibration", "nanodet"):
        configs[name] = read_json(f"configs/{name}.json")
        hashes = ({"data/public/scene_val.json": configs[name]["settings"]["scene_val_sha256"]}
                  if name == "nanodet" else configs[name]["sha256"])
        for ref, digest in hashes.items():
            if name == "box_calibration":
                ref = "data/public/" + ref
            path = ROOT / ("data/" + ref if ref.startswith("public/") else ref)
            require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"SHA-256 mismatch: {ref}")
            count += 1
    settings = configs["nanodet"]["settings"]
    require(settings == configs["nanodet_tune"]["model"], "NanoDet settings differ between experiments")
    model = Path(os.environ.get("UIUC_CACHE") or ROOT.parent / "data") / "object_detection_nanodet_2022nov.onnx"
    if model.is_file():
        require(hashlib.sha256(model.read_bytes()).hexdigest() == settings["sha256"], "NanoDet model hash")
        print("Verified external NanoDet weights.")
    else:
        print("External NanoDet weights absent; rescoring archived predictions only.")

    splits = {}
    for first, second in (("train", "patch_val"), ("scene_val", "public_test")):
        for name in (first, second):
            splits[name] = indexed(read_json(f"data/public/{name}.json"))
        for key in ("id", "path", "cluster"):
            a, b = ({r[key] for r in splits[s].values()} for s in (first, second))
            require(not a & b, f"{first}/{second}: shared {key} {a & b}")

    real = indexed(read_json("data/real_data/manifest.json"))
    metadata = indexed(read_csv("data/real_data/capture.csv"), "filename")
    require(real.keys() == metadata.keys(), "Photo registration differs from manifest")
    digests = set()
    for name, row in real.items():
        require(all(row[k] == v for k, v in metadata[name].items()), f"Metadata: {name}")
        labels = read_json(f"data/real_data/labels/{name}.json")
        w, h = row["width"], row["height"]
        require(labels["filename"] == name and labels["size"] == [w, h]
                and labels["objects"] == row["objects"]
                and [obj["box"] for obj in labels["objects"]] == row["boxes"], f"Labels: {name}")
        require(all(0 <= a < c <= w and 0 <= b < d <= h for a, b, c, d in row["boxes"]),
                f"Out-of-bounds ground truth: {name}")
        require(row["path"] == f"data/real_data/images/{name}", f"Photo path: {name}")
        digest = hashlib.sha256((ROOT / row["path"]).read_bytes()).digest()
        require(digest not in digests, f"Duplicate photo: {name}")
        digests.add(digest)
    print(f"Verified {count} SHA-256 entries, disjoint public splits and {len(real)} photo/label pairs.")
    return configs, {"scene_val": splits["scene_val"], "public_test": splits["public_test"], "real": real}


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    return intersection / (area(a) + area(b) - intersection)


def rescore(rows, pred, threshold):
    require(pred.keys() == rows.keys(), "Prediction IDs differ from manifest")
    remaining = {i: dict(enumerate(r["boxes"])) for i, r in rows.items()}
    objects = sum(len(boxes) for boxes in remaining.values())
    empty = {i for i, boxes in remaining.items() if not boxes}
    primary = {i: max(boxes, key=lambda j: area(boxes[j])) for i, boxes in remaining.items() if boxes}
    candidates = []
    # 同分时依次保持清单次序和原预测顺序。
    for image_id in rows:
        p = pred[image_id]
        for score, box in zip(p["scores"], p["boxes"], strict=True):
            require(all(map(math.isfinite, [score, *box])) and box[2] > box[0] and box[3] > box[1],
                    f"Invalid prediction: {image_id}")
            candidates.append((score, image_id, box))
    candidates.sort(key=lambda item: -item[0])

    tp = fp = primary_tp = empty_fp = total_hits = 0
    # 只需记录 TP 位置的精确率，两个 TP 之间的 FP 不增加召回且只会降低精确率。
    precision_at_hit, locations = [], []
    for rank, (score, image_id, box) in enumerate(candidates, 1):
        available = remaining[image_id]
        # 字典按真值清单顺序遍历，IoU 相同则 max 保留较早的编号。
        j, overlap = max(((k, iou(box, gt)) for k, gt in available.items()),
                         key=lambda pair: pair[1], default=(-1, 0))
        hit = overlap >= .5
        if hit:
            gt = available.pop(j)
            total_hits += 1
            precision_at_hit.append(total_hits / rank)
            if score >= threshold:
                w, h = gt[2] - gt[0], gt[3] - gt[1]
                locations.append((overlap, (box[0] + box[2] - gt[0] - gt[2]) / (2*w),
                                  (box[1] + box[3] - gt[1] - gt[3]) / (2*h),
                                  (box[2] - box[0]) / w, (box[3] - box[1]) / h))
        if score >= threshold:
            tp += hit
            fp += not hit
            primary_tp += hit and primary[image_id] == j
            empty_fp += image_id in empty
    envelope = ap_sum = 0.
    for precision in reversed(precision_at_hit):
        envelope = max(envelope, precision)
        ap_sum += envelope
    loc = {key: fmean(x[k] for x in locations) if tp else None for k, key in enumerate(LOCATION)}
    return dict(images=len(rows), objects=objects, threshold=threshold, tp=tp, fp=fp, fn=objects - tp,
                precision=tp / max(1, tp + fp), recall=tp / max(1, objects),
                f1=2 * tp / max(1, tp + fp + objects), ap50=ap_sum / objects if objects else None,
                empty_images=len(empty), empty_fp=empty_fp,
                empty_fp_per_image=empty_fp / len(empty) if empty else None,
                primary_objects=len(primary), primary_tp=primary_tp, **loc)


def compare(label, actual, reference):
    for key, x in actual.items():
        y = reference[key]
        ok = y in ("", None) if x is None else math.isclose(x, float(y), abs_tol=1e-10, rel_tol=0)
        require(ok, f"{label}: {key} computed {x}, stored {y}")


def visible_data(datasets, cfg):
    # 两组公开图沿用原车辆顺序，实拍已按可见车身标注。
    matched = indexed(read_csv("results/visible/boxes.csv"), ("split", "id", "index"))
    visible = {"real": datasets["real"]}
    offsets = []
    total = len(matched)
    for split in ("scene_val", "public_test"):
        path = ROOT / f"data/public/visible_{split}.json"
        if split == "public_test":
            # 测试标注不参与训练和参数选择，单独记录本版存档的哈希。
            digest = "a5ea13289eaf95308203d4a3a6c759532c74fc1c9c1c488b59d6d39fbabf0e7d"
            require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, "Visible test labels changed")
        labels = read_json(path)
        require(labels.keys() == datasets[split].keys(), f"Visible IDs: {split}")
        visible[split] = {}
        for name, row in datasets[split].items():
            visible[split][name] = dict(row, boxes=labels[name])
            for j, (a, b) in enumerate(zip(row["boxes"], labels[name], strict=True), 1):
                rec = matched.pop((split, name, str(j)))
                require(a == json.loads(rec["window"]) and b == json.loads(rec["visible"])
                        and all(type(n) is int for n in b) and 0 <= b[0] < b[2] <= row["width"]
                        and 0 <= b[1] < b[3] <= row["height"], f"Visible box: {split}/{name}/{j}")
                w, h = a[2]-a[0], a[3]-a[1]
                compare(name, dict(iou=iou(a,b), width_ratio=(b[2]-b[0])/w, height_ratio=(b[3]-b[1])/h), rec)
                if split == "scene_val":
                    offsets.append([(b[k]-a[k])/size for k, size in enumerate((w, h, w, h))])
    require(not matched and cfg["split"] == "scene_val" and cfg["count"] == len(offsets),
            "Unexpected box records or calibration split")
    delta = [median(column) for column in zip(*offsets)]
    require(delta == cfg["delta_ltrb"], "Calibration does not match validation-only medians")
    print(f"Verified {total} visible boxes, visible test SHA-256 and {len(offsets)} calibration pairs.")
    return visible


def adjusted_predictions(pred, delta, threshold, saved, split, method):
    def transform(box):
        w, h = box[2]-box[0], box[3]-box[1]
        return [v + d*size for v, d, size in zip(box, delta, (w,h,w,h), strict=True)]
    revised = {}
    for name, row in pred.items():
        boxes = [transform(b) for b in row["boxes"]]
        revised[name] = dict(row, boxes=boxes)
        record = saved.pop((split, method, name))
        kept = [j for j, score in enumerate(row["scores"]) if score >= threshold]
        require(record["boxes"] == [boxes[j] for j in kept]
                and record["scores"] == [row["scores"][j] for j in kept],
                f"Adjusted prediction: {split}/{method}/{name}")
    return revised


def verify_choices(configs):
    # 验证表格的选择逻辑。
    def trials(folder):
        return [{k: float(v) for k, v in row.items()} for row in read_csv(f"results/{folder}/validation.csv")]
    traditional = trials("traditional_tune")
    choices = configs["traditional_tune"]["choices"]
    best = max(traditional, key=lambda r: (r["mean_f1"], r["mean_f2"]))
    recall = max((r for r in traditional if r["mean_precision"] >= .75),
                 key=lambda r: (r["mean_f2"], r["mean_f1"]))
    require(choices["balanced"] == best and choices["recall"] == recall and choices["original"] in traditional,
            "Traditional validation choice")
    nano = trials("nanodet_tune")
    for mode in ("f1", "f2"):
        winner = max(nano, key=lambda r: (r[mode], r["ap"], -r["grid"], -r["ratio"], r["cut"]))
        require(configs["nanodet_tune"]["choices"][mode] == winner, "NanoDet validation choice: " + mode)
    candidates = [r for r in read_csv("results/budget/validation.csv")
                  if r["method"] == "adaptive" and r["group"] == "all"]
    winner = max(candidates, key=lambda r: (float(r["ap50"]), float(r["f1"]), int(r["first"])))
    require(int(winner["first"]) == configs["budget"]["first"], "Adaptive search validation choice")
    print(f"Checked winning settings against {len(traditional)} traditional, {len(nano)} NanoDet "
          f"and {len(candidates)} adaptive validation candidates.")


@lru_cache(maxsize=8)
def predictions(path):
    return indexed(read_json(path))


def check(label, rows, path, threshold, reference, *, group="all", adjusted=None, timing=True):
    pred = predictions(path)
    require(rows.keys() == pred.keys(), f"Image IDs for {path}")
    if group != "all":
        rows = {name: r for name, r in rows.items() if r["group"] == group}
        pred = {name: pred[name] for name in rows}
    if adjusted:
        pred = adjusted_predictions(pred, adjusted[0], threshold, *adjusted[1:])
    result = rescore(rows, pred, threshold)
    if "primary_n" in reference:
        result["primary_n"] = result.pop("primary_objects")
    if "primary_tp" not in reference:
        del result["primary_objects"], result["primary_tp"]
    if "mean_tp_iou" not in reference:
        for key in LOCATION:
            del result[key]
    if "threshold" not in reference:
        del result["threshold"]
    if timing:  # 可逐图追溯的平均时间；分轮重测或额外校准时间不与源记录混算。
        result["ms_per_image"] = fmean(p["ms"] for p in pred.values())
    compare(label, result, reference)


def verify_budget(rec, traces, rows, cfg):
    split, method, group = rec["split"], rec["method"], rec["group"]
    subset = []
    for name, row in rows.items():
        if group != "all" and group != row["group"]:
            continue
        trace = traces[split, method, name]
        n = min(int(trace["pool"]), cfg["max_windows"])
        require(int(trace["objects"]) == len(row["boxes"]) and trace["group"] == row["group"]
                and int(trace["scored"]) == n and int(trace["seeds"]) == min(cfg["first"], n),
                f"Budget mismatch: {split}/{name}")
        other = traces[split, "uniform", name]
        require(all(trace[x] == other[x] for x in ("pool", "scored", "seeds", "seed_covered")),
                f"Search budgets differ: {split}/{name}")
        subset.append(trace)
    summary = {k: sum(int(t[k]) for t in subset)
               for k in ("pool", "scored", "seed_covered", "covered", "above_cut")}
    compare(f"budget/{split}/{method}/{group}", dict(first=cfg["first"], **summary), rec)


def table(path, fields, expected):
    records = indexed(read_csv("results/" + path + ".csv"), fields)
    require(records.keys() == set(expected), f"Missing or extra rows in {path}")
    return records


def main():
    start = perf_counter()
    cfg, data = verify_inputs()
    visible = visible_data(data, cfg["box_calibration"])
    verify_choices(cfg)
    counts = Counter()
    cuts = dict(cfg["config"]["thresholds"])
    cuts.update({mode: c["threshold"] for mode, c in cfg["multiscale"]["choices"].items()})
    cuts.update(original640=cuts["main"], previous224=cfg["scale_normalization"]["threshold"],
                nanodet=cfg["nanodet"]["threshold"])
    cuts["uniform"] = cuts["adaptive"] = cfg["budget"]["model"]["threshold"]

    for split, rows in data.items():
        folder = "validation" if split == "scene_val" else split
        metrics = read_json(f"results/{folder}/metrics.json")
        for method in BASE:
            check(f"{split}/{method}", rows, f"results/{folder}/{method}_predictions.json",
                  cuts[method], metrics[method])
            counts["base"] += 1
    for (s, m), rec in table("multiscale/evaluation", ("split", "mode"),
                             ((s, m) for s in TEST for m in ("original640", "previous224", "balanced", "recall"))).items():
        check(f"multiscale/{s}/{m}", data[s], rec["predictions"], cuts[m], rec, timing=m in ("balanced", "recall"))
        counts["multiscale"] += 1
    for (s, m), rec in table("scale_normalization/evaluation", ("split", "method"),
                             ((s, m) for s in TEST for m in ("baseline", "adjusted"))).items():
        original = m == "baseline"
        path = f"results/{s}/main_predictions.json" if original else f"results/scale_normalization/{s}_predictions.json"
        require(int(rec["cap"]) == (cfg["config"]["real_long_edge"] if original else cfg["scale_normalization"]["cap"]),
                "Scale cap changed")
        check(f"scale/{s}/{m}", data[s], path, cuts["main"], rec, timing=not original)
        counts["scale_normalization"] += 1

    methods = {
        "scene_val": (*BASE, "nanodet"),
        "public_test": (*BASE, "nanodet", "no_mining", "previous224", "balanced", "recall", "uniform", "adaptive"),
        "real": (*BASE, "nanodet", "previous224", "balanced", "recall", "uniform", "adaptive"),
    }
    expected = ((s, rule, m) for s in data for m in methods[s]
                for rule in (("visible",) if s == "real" else ("window", "visible")))
    records = table("visible/evaluation", ("split", "rule", "method"), expected)
    for (s, rule, m), rec in records.items():
        rows = visible[s] if rule == "visible" else data[s]
        check(f"{s}/{rule}/{m}", rows, rec["predictions"], cuts[m], rec)
        counts["visible"] += 1

    saved = indexed(read_json("results/visible/calibrated_at_threshold.json"), ("split", "method", "id"))
    expected = ((s, m, k) for s in TEST for m in (*BASE, "balanced") for k in ("raw", "adjusted"))
    records = table("visible/calibration", ("split", "method", "setting"), expected)
    for (s, m, setting), rec in records.items():
        adjustment = (cfg["box_calibration"]["delta_ltrb"], saved, s, m) if setting == "adjusted" else None
        check(f"calibration/{s}/{m}/{setting}", visible[s], rec["source"], cuts[m], rec,
              adjusted=adjustment, timing=not adjustment)
        counts["calibration"] += 1
    require(not saved, "Unexpected calibrated prediction rows")

    for name, window_rule, field in (("traditional_tune", "official", "threshold"), ("nanodet_tune", "window", "cut")):
        choices = cfg[name]["choices"]
        expected = ((s, rule, mode) for s, rule in (("public_test", window_rule), ("public_test", "visible"),
                                                     ("real", "visible")) for mode in choices)
        for (s, rule, m), rec in table(name + "/evaluation", ("split", "rule", "mode"), expected).items():
            rows = visible[s] if rule == "visible" else data[s]
            check(f"{name}/{s}/{rule}/{m}", rows, rec["predictions"], choices[m][field], rec)
            counts[name] += 1

    check("nanodet/validation", data["scene_val"], "results/nanodet/scene_val_predictions.json",
          cuts["nanodet"], read_json("results/nanodet/validation.json"))
    counts["nanodet_validation"] += 1
    traces = indexed(read_csv("results/budget/per_image.csv"), ("split", "method", "id"))
    require(len(traces) == 2 * sum(len(data[s]) for s in TEST), "Incorrect budget trace count")
    for name in ("budget", "nanodet"):
        budget = name == "budget"
        expected = ((s, group, m) for s in TEST for group in {"all", *(r["group"] for r in data[s].values())}
                    for m in (("uniform", "adaptive") if budget else ("nanodet",)))
        records = read_csv(f"results/{name}/evaluation.csv")
        if not budget:
            for r in records:
                r["method"] = "nanodet"
        records = indexed(records, ("split", "group", "method"))
        require(records.keys() == set(expected), "Missing or extra group rows: " + name)
        for (s, group, m), rec in records.items():
            if budget:
                verify_budget(rec, traces, data[s], cfg["budget"])
            path = f"results/{name}/{s}" + (f"_{m}" if budget else "") + "_predictions.json"
            check(f"{name}/{s}/{m}/{group}", data[s], path, cuts[m], rec, group=group)
            counts[name] += 1

    print("Verified rows: " + ", ".join(f"{name}={n}" for name, n in counts.items()))
    print(f"PASS: {counts.total()} archived evaluations in {perf_counter()-start:.2f} s.")


if __name__ == "__main__":
    main()
