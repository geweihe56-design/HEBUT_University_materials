"""只在公开验证集上选择 UIUC 训练的汽车检测器与搜索几何设置。"""
import argparse
import csv
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from multiscale_search import SceneSearch
from run_experiments import (CONFIG, OUT, PUBLIC, REAL, ROOT, dump, get_model, gray,
                             load, manifest, measure, model_path, rank_matches, report,
                             serialize_predictions, split_fingerprints)
from scale_normalization import primary_hits
from validation_views import VIEW_NAMES, make_views


OUTPUT = OUT / "multiscale"
FROZEN = ROOT / "configs/multiscale.json"
MODEL_PATHS = {"main": model_path("main"), "augmented": OUTPUT / "robust_main.pkl"}
PROFILES = {
    "single224": [(224, 1.0)],
    "two224": [(224, 1.0), (448, 1.0)],
    "near_tall_far": [(224, .75), (448, 1.0)],
    "near_both_far": [(224, 1.0), (224, .75), (448, 1.0)],
    "very_wide_range": [(160, 1.0), (224, .75), (512, 1.0)],
    "near_and_mid": [(160, .75), (320, 1.0)],
    "single_two_shapes": [(224, 1.0), (224, .75)]
}


def fingerprints():
    paths = [CONFIG, PUBLIC / "train.json", PUBLIC / "patch_val.json", PUBLIC / "scene_val.json",
             *MODEL_PATHS.values()]
    for name in ("run_experiments.py", "detectors.py", "evaluation.py", "robust_training.py",
                 "multiscale_search.py", "validation_views.py", "multiscale_experiment.py"):
        paths.append(ROOT / "src" / name)
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def get_detector(kind):
    if kind == "main":
        return get_model("main")
    with MODEL_PATHS[kind].open("rb") as stream:
        return pickle.load(stream)


def validation_images():
    for row in manifest("scene_val"):
        yield row, gray(row)
    # Six empty controls, each made from four different held-out negative patches.
    negatives = sorted((r for r in manifest("patch_val") if r["label"] == 0), key=lambda r: r["id"])
    rng = np.random.default_rng(2603)
    for idx, group in enumerate(rng.choice(len(negatives), 24, replace=False).reshape(6, 4)):
        a, b, c, d = [gray(negatives[i]) for i in group]
        image = np.vstack((np.hstack((a, b)), np.hstack((c, d))))
        h, w = image.shape
        yield {"id": f"negative-control-{idx+1}", "width": w, "height": h, "boxes": []}, image


def score_validation(model_name, config, thresholds):
    model = get_detector(model_name)
    stats = []
    truth = {view: [] for view in VIEW_NAMES}
    predictions = {view: {key: {} for key in PROFILES} for view in VIEW_NAMES}
    for row, image in validation_images():
        for view, observed, boxes in make_views(row, image):
            image_id = row["id"]
            truth[view].append({"id": image_id, "boxes": boxes})
            scanner = SceneSearch(observed, model, config)
            for name, geometry in PROFILES.items():
                predictions[view][name][image_id] = scanner.predict(geometry)

    for name in PROFILES:
        records = [dict(model=model_name, profile=name, threshold=cut) for cut in thresholds]
        for view in VIEW_NAMES:
            pred = predictions[view][name]
            ranks = rank_matches(truth[view], pred)
            for entry in records:
                m = measure(truth[view], pred, entry["threshold"], ranked=ranks)[0]
                entry[f"{view}_f1"] = m["f1"]
                entry[f"{view}_f2"] = 5*m["tp"] / max(1, 5*m["tp"] + 4*m["fn"] + m["fp"])
                entry[f"{view}_ap"] = m["ap50"]
        for entry in records:
            for key in ("f1", "f2", "ap"):
                entry[f"mean_{key}"] = sum(entry[f"{v}_{key}"] for v in VIEW_NAMES) / len(VIEW_NAMES)
        stats.extend(records)
    return stats


def save_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def select(config):
    old_cut = config["thresholds"]["main"]
    thresholds = [-.25, 0., old_cut, .55, .8, 1.1]
    records = []
    for name in MODEL_PATHS:
        print(f"Validating {name} across {len(PROFILES)} search profiles.", flush=True)
        records.extend(score_validation(name, config, thresholds))
    choices = {}
    for mode, key in (("balanced","f1"), ("recall","f2")):
        def criterion(row):
            return (row[f"mean_{key}"], row["mean_ap"], -len(PROFILES[row["profile"]]),
                    -abs(row["threshold"]-old_cut), row["model"]=="main")
        best = max(records, key=criterion)
        choices[mode] = {"model": best["model"], "profile": best["profile"],
                         "views": PROFILES[best["profile"]], "threshold": best["threshold"],
                         "mean_f1": best["mean_f1"], "mean_f2": best["mean_f2"],
                         "mean_ap": best["mean_ap"]}
    save_table(OUTPUT / "validation.csv", records)
    dump(FROZEN, dict(choices=choices, profiles=PROFILES, thresholds=thresholds,
                      validation_views=VIEW_NAMES, empty_controls=dict(count=6, seed=2603),
                      selection="mean validation F1 (balanced) or F2 (recall), then mean AP, fewer views, threshold nearest original, original classifier",
                      sha256=fingerprints()))
    print(json.dumps(choices, ensure_ascii=False), flush=True)


def predict_split(rows, choice, config):
    pred, times = {}, {}
    model = get_detector(choice["model"])
    for row in rows:
        start = time.perf_counter()
        pred[row["id"]] = SceneSearch(gray(row), model, config).predict(choice["views"])
        times[row["id"]] = (time.perf_counter() - start)*1000
    return pred, times, rank_matches(rows, pred)


def evaluate(frozen, config):
    fixed = [("original640", dict(model="main", views=[(640, 1.)], threshold=config["thresholds"]["main"])),
             ("previous224", dict(model="main", views=[(224, 1.)], threshold=config["thresholds"]["main"]))]
    fields = ("images","objects","tp","fp","fn","precision","recall","f1","ap50",
              "empty_images","empty_fp","empty_fp_per_image","primary_objects","primary_tp","ms_per_image")
    records = []
    for split, rows in (("public_test", manifest("public_test")), ("real", load(REAL / "manifest.json"))):
        cache = {}
        for mode, choice in fixed + list(frozen["choices"].items()):
            geometry = (choice["model"], tuple(map(tuple, choice["views"])))
            if geometry not in cache:
                print(f"Evaluating {split} {mode}", flush=True)
                pred, times, ranks = predict_split(rows, choice, config)
                if mode == "original640":
                    path = OUT / split / "main_predictions.json"
                elif mode == "previous224":
                    path = OUT / "scale_normalization" / f"{split}_predictions.json"
                else:
                    path = OUTPUT / f"{mode}_{split}_predictions.json"
                    serialize_predictions(path, rows, pred, times)
                cache[geometry] = pred, times, ranks, path
            pred, times, ranks, path = cache[geometry]
            cut = choice["threshold"]
            metrics = report(rows, pred, times, cut, ranked=ranks)
            metrics["primary_objects"], metrics["primary_tp"] = primary_hits(rows, ranks, cut)
            if mode == "original640":
                expected = load(OUT / split / "metrics.json")["main"]
                if any(metrics[k] != expected[k] for k in ("tp", "fp", "fn")):
                    raise ValueError(f"Baseline mismatch for {split}")
            records.append(dict(split=split, mode=mode, model=choice["model"],
                                views=str(choice["views"]), threshold=cut,
                                predictions=path.relative_to(ROOT).as_posix(),
                                **{k: metrics[k] for k in fields}))
    save_table(OUTPUT / "evaluation.csv", records)


def predict(path, choice, config, output):
    with Image.open(path) as raw:
        photo = ImageOps.exif_transpose(raw).convert("RGB")
    engine = SceneSearch(np.asarray(photo.convert("L")), get_detector(choice["model"]), config)
    boxes, scores = engine.predict(choice["views"])
    keep = scores >= choice["threshold"]
    print(json.dumps(dict(image=path.name, boxes=boxes[keep].tolist(), scores=scores[keep].tolist()),
                     ensure_ascii=False))
    if output:
        if output.resolve() == path.resolve():
            raise ValueError("Choose an output path different from the original photo.")
        draw = ImageDraw.Draw(photo)
        for box in boxes[keep]:
            draw.rectangle(tuple(box), outline="#f08100", width=max(2, round(photo.width/450)))
        photo.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["select","evaluate","predict"])
    parser.add_argument("--mode", choices=["balanced", "recall", "previous224"], default="balanced")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--output-image", type=Path)
    args = parser.parse_args()
    config = load(CONFIG)
    if split_fingerprints() != config["sha256"]:
        parser.error("Original detector or data split has changed.")
    if args.stage == "select":
        select(config)
        return
    frozen = load(FROZEN)
    if frozen["sha256"] != fingerprints():
        parser.error("Version mismatch: regenerate selection before inference.")
    if args.stage == "evaluate":
        evaluate(frozen, config)
        return
    if not args.image:
        parser.error("predict requires --image")
    if args.mode == "previous224":
        choice = dict(model="main", views=[(224, 1.)], threshold=config["thresholds"]["main"])
    else:
        choice = frozen["choices"][args.mode]
    predict(args.image, choice, config, args.output_image)


if __name__ == "__main__":
    main()
