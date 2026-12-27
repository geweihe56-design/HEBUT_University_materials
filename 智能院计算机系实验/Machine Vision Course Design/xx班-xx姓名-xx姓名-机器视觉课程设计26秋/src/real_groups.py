"""按整图条件和逐车属性统计冻结检测器在实拍集上的表现。"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation import measure, rank_matches
from src.project_paths import REAL, CONFIG


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_table(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def relative_size(box, width):
    fraction = (box[2] - box[0]) / width
    if fraction < .12:
        return "small"
    return "medium" if fraction < .30 else "large"


def summarize(rows, predictions, threshold, method):
    image_stats, object_stats = [], []
    for field in ["group", "scene", "background"]:
        subsets = defaultdict(list)
        for row in rows:
            subsets[row[field]].append(row)
        for value, group in sorted(subsets.items()):
            metrics, _, _ = measure(group, predictions, threshold)
            image_stats.append(dict(method=method, field=field, value=value, **metrics))

    scores, flags, matches = rank_matches(rows, predictions)
    found = {(image_id, target) for score, flag, (image_id, _, target) in zip(scores, flags, matches)
             if score >= threshold and flag}
    subsets = defaultdict(list)
    for row in rows:
        for idx, obj in enumerate(row["objects"]):
            attributes = dict(view=obj["view"], occlusion=obj["occlusion"],
                              relative_width=relative_size(obj["box"], row["width"]))
            for field, value in attributes.items():
                subsets[field, value].append((row["id"], idx))
    for (field, value), group in sorted(subsets.items()):
        tp = sum(key in found for key in group)
        object_stats.append(dict(method=method, field=field, value=value, images=len({i for i, _ in group}),
                                 objects=len(group), tp=tp, fn=len(group)-tp, recall=tp/len(group)))
    return image_stats, object_stats


def main():
    folder = ROOT / "results/real"
    rows = load(REAL / "manifest.json")
    cuts = load(CONFIG)["thresholds"]
    images, objects = [], []
    for method in ["template", "hog", "main", "side"]:
        raw = load(folder / f"{method}_predictions.json")
        predictions = {r["id"]:(r["boxes"],r["scores"]) for r in raw}
        if set(predictions) != {r["id"] for r in rows}:
            raise ValueError("照片清单与预测记录不一致，请用当前清单重新运行 real")
        a,b = summarize(rows,predictions,cuts[method],method)
        images.extend(a)
        objects.extend(b)
    write_table(folder/"conditions.csv",images)
    write_table(folder/"object_recall.csv",objects)
    print("整图条件与逐车召回统计已写入 results/real。")


if __name__ == "__main__":
    main()
