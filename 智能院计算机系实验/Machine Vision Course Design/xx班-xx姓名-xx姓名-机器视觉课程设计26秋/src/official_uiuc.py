"""使用两个未改动的 Java 评价器，对固定的 UIUC 子集评分。"""

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from project_paths import CACHE, CONFIG, PUBLIC, ROOT

DATA = CACHE / "CarData"
RESULTS = ROOT / "results"
METHODS = ("template", "hog", "main", "side")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def encode_box(box, group):
    """把检测返回的矩形换算为官方原生窗口，并保持其中心不变。"""
    x1, y1, x2, y2 = box
    if not all(math.isfinite(t) for t in box) or x2 <= x1 or y2 <= y1:
        raise ValueError(f"Bad rectangle {box}")
    width = 100 if group == "single" else max(1, round(x2 - x1))
    height = (2 * width) // 5
    left = round((x1 + x2 - width) / 2)
    top = round((y1 + y2 - height) / 2)
    fields = (top, left) if group == "single" else (top, left, width)
    return "(" + ",".join(map(str, fields)) + ")"


def run_one(java, method, manifest, predictions, threshold, group):
    chosen = {int(r["id"][1:]): r for r in manifest if r["group"] == group}
    suffix = "" if group == "single" else "_Scale"
    original_path = DATA / f"trueLocations{suffix}.txt"
    original = {
        int(line.split(":")[0]): line.strip()
        for line in original_path.read_text().splitlines()
        if line.strip()
    }
    gt_lines = []
    det_lines = []
    total = 0
    for idx in range(170 if group == "single" else 108):
        gt = f"{idx}:"
        det = f"{idx}:"
        if idx in chosen:
            row = chosen[idx]
            gt = original[idx]
            pred = predictions[row["id"]]
            if len(pred["scores"]) != len(pred["boxes"]):
                raise ValueError(f"Unpaired boxes and scores in {row['id']}")
            pairs = sorted(zip(pred["scores"], pred["boxes"]), key=lambda p: -p[0])
            windows = [
                encode_box(box, group) for score, box in pairs if score >= threshold
            ]
            total += len(windows)
            if windows:
                det += " " + " ".join(windows)
        gt_lines.append(gt)
        det_lines.append(det)
    # UIUC also writes a per-image break-up file to its working directory.
    with tempfile.TemporaryDirectory(prefix="uiuc-eval-", dir=RESULTS) as scratch:
        for name, lines in [("truth.txt", gt_lines), ("found.txt", det_lines)]:
            (Path(scratch) / name).write_text("\n".join(lines) + "\n", encoding="ascii")
        cmd = [java, "-cp", str(DATA), f"Evaluator{suffix}", "truth.txt", "found.txt"]
        out = subprocess.run(cmd, cwd=scratch, capture_output=True, check=True)
    log = (out.stdout + out.stderr).decode("utf-8", errors="replace")
    tp, gt = map(
        int, re.search(r"Correct detections\s*:\s*(\d+) out of (\d+)", log).groups()
    )
    fp = int(re.search(r"False detections\s*:\s*(\d+)", log)[1])
    n_gt = sum(len(r["boxes"]) for r in chosen.values())
    if tp + fp != total or gt != n_gt:
        raise ValueError(
            f"Official scoring counts disagree: {gt}/{n_gt} GT, {tp + fp}/{total} detections"
        )
    row = dict(
        method=method, group=group, images=len(chosen), gt=gt, tp=tp, fp=fp, fn=gt - tp
    )
    return row, [line.strip() for line in log.splitlines() if line.strip()]


def metrics(row):
    tp, fp, fn = (row[k] for k in ("tp", "fp", "fn"))
    return dict(
        row,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", choices=["public_test", "scene_val"], default="public_test"
    )
    args = parser.parse_args()
    java = shutil.which("java")
    if not java:
        raise SystemExit("Java runtime missing. Install Java and add java to PATH.")
    if not (DATA / "Evaluator.class").is_file():
        raise SystemExit(
            "Missing official Java classes. Run python src/prepare_data.py --fetch"
        )
    manifest_path = PUBLIC / (args.split + ".json")
    manifest = load(manifest_path)
    ids = {r["id"] for r in manifest}
    source = RESULTS / ("validation" if args.split == "scene_val" else args.split)
    target = RESULTS / "official_uiuc" / args.split
    cfg = CONFIG
    thresholds = load(cfg)["thresholds"]
    summary = []
    inputs = {"config_sha256": hashlib.sha256(cfg.read_bytes()).hexdigest()}
    inputs["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    inputs["official_source"] = "https://cogcomp.seas.upenn.edu/Data/Car/CarData.tar.gz"
    official_files = ("Evaluator.class", "Evaluator_Scale.class", "Point.class",
                      "Point_Scale.class", "trueLocations.txt", "trueLocations_Scale.txt")
    inputs["official_files_sha256"] = {
        name: hashlib.sha256((DATA / name).read_bytes()).hexdigest() for name in official_files
    }
    official_output = {}
    for name in METHODS:
        preds = source / (name + "_predictions.json")
        inputs[name + "_predictions_sha256"] = hashlib.sha256(
            preds.read_bytes()
        ).hexdigest()
        raw = load(preds)
        predictions = {p["id"]: p for p in raw}
        if len(raw) != len(manifest) or set(predictions) != ids:
            raise ValueError(
                f"Prediction IDs do not uniquely match the requested split: {preds}"
            )
        totals = {key: 0 for key in ("images", "gt", "tp", "fp", "fn")}
        official_output[name] = {}
        for group in ("single", "multi"):
            row, official_output[name][group] = run_one(
                java,
                name,
                manifest,
                predictions,
                thresholds[name],
                group,
            )
            summary.append(metrics(row))
            for key in totals:
                totals[key] += row[key]
        summary.append(metrics(dict(method=name, group="pooled", **totals)))
    version = subprocess.run([java, "-version"], capture_output=True, check=True)
    inputs["java_version"] = (
        (version.stderr + version.stdout).decode(errors="replace").strip()
    )
    inputs["official_output"] = official_output
    target.mkdir(parents=True, exist_ok=True)
    with (target / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    (target / "provenance.json").write_text(
        json.dumps(inputs, indent=2) + "\n", encoding="utf-8"
    )
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
