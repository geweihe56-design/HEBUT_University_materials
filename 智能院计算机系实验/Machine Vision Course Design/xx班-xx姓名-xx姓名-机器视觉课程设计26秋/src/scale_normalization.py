"""在 UIUC 整图验证集上选择检测输入尺寸，然后进行评价。"""
import argparse
import csv
import hashlib
import time
from pathlib import Path

import cv2
import numpy as np

from run_experiments import (CONFIG, OUT, PUBLIC, REAL, ROOT, dump, get_model,
                             gray, load, manifest, model_path, post, rank_matches,
                             report, serialize_predictions, split_fingerprints)


CAPS = (160, 192, 224, 256, 320, 640)
RESULTS = OUT / "scale_normalization"
FROZEN = ROOT / "configs" / "scale_normalization.json"
METRICS = ("images", "objects", "tp", "fp", "fn", "precision", "recall", "f1",
           "ap50", "empty_images", "empty_fp", "empty_fp_per_image", "ms_per_image")


def fingerprints():
    files = (CONFIG, model_path("main"), PUBLIC / "scene_val.json", Path(__file__),
             ROOT / "src/detectors.py", ROOT / "src/run_experiments.py", ROOT / "src/evaluation.py")
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files}


def run(rows, model, config, cap, magnification=1):
    """所有预测与真值均使用原图像素坐标。"""
    raw = {}
    for row in rows:
        start = time.perf_counter()
        image = gray(row)
        h, w = image.shape
        if magnification != 1:
            image = cv2.resize(image, (w * magnification, h * magnification),
                               interpolation=cv2.INTER_LINEAR)
        ih, iw = image.shape
        if max(iw, ih) > cap:
            ratio = cap / max(iw, ih)
            shape = (max(1, round(iw * ratio)), max(1, round(ih * ratio)))
            image = cv2.resize(image, shape, interpolation=cv2.INTER_AREA)
        sh, sw = image.shape
        boxes, scores = model.scan(image, widths=config["search"]["widths"],
                                   stride=config["search"]["stride"])
        boxes = boxes * np.array([w / sw, h / sh, w / sw, h / sh])
        raw[row["id"]] = (boxes, scores, (time.perf_counter() - start) * 1000)
    pred, times = post(raw, config["search"])
    ranks = rank_matches(rows, pred)
    cut = config["thresholds"]["main"]
    stats = report(rows, pred, times, cut, ranked=ranks)
    return {key: stats[key] for key in METRICS}, pred, times, ranks


def write_csv(filename, rows):
    RESULTS.mkdir(parents=True, exist_ok=True)
    target = RESULTS / filename
    with target.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select(model, config):
    rows = manifest("scene_val")
    trials = []
    for cap in CAPS:
        original = run(rows, model, config, cap)[0]
        enlarged = run(rows, model, config, cap, magnification=4)[0]
        trials.append(dict(cap=cap, images_per_view=len(rows), objects_per_view=original["objects"],
                           original_f1=original["f1"], original_ap=original["ap50"],
                           enlarged_f1=enlarged["f1"], enlarged_ap=enlarged["ap50"],
                           mean_f1=(original["f1"] + enlarged["f1"]) / 2,
                           mean_ap=(original["ap50"] + enlarged["ap50"]) / 2))
        print(f"cap={cap}: mean validation F1={trials[-1]['mean_f1']:.4f}", flush=True)
    winner = max(trials, key=lambda row: (row["mean_f1"], row["mean_ap"], -row["cap"]))
    write_csv("validation.csv", trials)
    dump(FROZEN, dict(cap=winner["cap"], candidate_caps=CAPS, synthetic_magnification=4,
                      selection="max mean F1 across original and 4x versions of the same "
                                "UIUC scene_val images, then mean AP, then smaller cap",
                      model="main", threshold=config["thresholds"]["main"],
                      search=config["search"], sha256=fingerprints()))
    print(f"Frozen cap={winner['cap']}", flush=True)


def primary_hits(rows, ranks, cut):
    primary = {}
    for row in rows:
        if row["boxes"]:
            areas = [(x2-x1)*(y2-y1) for x1,y1,x2,y2 in row["boxes"]]
            primary[row["id"]] = int(np.argmax(areas))
    scores, flags, assignments = ranks
    tp = sum(1 for score, flag, (image_id, _, gt) in zip(scores, flags, assignments)
             if score >= cut and flag and gt == primary[image_id])
    return len(primary), tp


def evaluate(model, config):
    frozen = load(FROZEN)
    if frozen["sha256"] != fingerprints():
        raise ValueError("The frozen validation inputs changed. Re-run select.")
    records = []
    for split, rows in (("public_test", manifest("public_test")),
                        ("real", load(REAL / "manifest.json"))):
        for method, cap in (("baseline", config["real_long_edge"]), ("adjusted", frozen["cap"])):
            print(f"Evaluating {split}, {method}, cap={cap}", flush=True)
            stats, pred, times, ranks = run(rows, model, config, cap)
            n, hits = primary_hits(rows, ranks, frozen["threshold"])
            records.append(dict(split=split, method=method, cap=cap, **stats,
                                primary_objects=n, primary_tp=hits))
            if method == "adjusted":
                serialize_predictions(RESULTS / (split + "_predictions.json"), rows, pred, times)
            else:
                expected = load(OUT / split / "metrics.json")["main"]
                if any(not np.isclose(stats[key], expected[key]) for key in ("tp", "fp", "fn", "ap50")):
                    raise RuntimeError(f"Baseline reproduction mismatch on {split}.")
    write_csv("evaluation.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "evaluate", "all"))
    args = parser.parse_args()
    config = load(CONFIG)
    if split_fingerprints() != config["sha256"]:
        parser.error("Detector source or original splits changed after training.")
    model = get_model("main")
    if args.stage in ("select", "all"):
        select(model, config)
    if args.stage in ("evaluate", "all"):
        evaluate(model, config)
