"""把 UIUC 原版 Java 评价器用于公开测试上的四个固定工作点。"""

import csv
import shutil

from official_uiuc import DATA, RESULTS, load, metrics, run_one
from project_paths import PUBLIC, ROOT


def main():
    java = shutil.which("java")
    if java is None:
        raise SystemExit("Install a Java runtime and add java to PATH.")
    if not (DATA / "Evaluator.class").is_file():
        raise SystemExit("Download the official files with python src/prepare_data.py --fetch.")

    target = RESULTS / "multiscale"
    with (target / "evaluation.csv").open(encoding="utf-8-sig", newline="") as stream:
        settings = [row for row in csv.DictReader(stream) if row["split"] == "public_test"]
    modes = {row["mode"] for row in settings}
    if len(settings) != 4 or modes != {"original640", "previous224", "balanced", "recall"}:
        raise ValueError("Expected all four operating points. Run multiscale_experiment.py evaluate.")

    manifest = load(PUBLIC / "public_test.json")
    expected_ids = {row["id"] for row in manifest}
    rows = []
    for setting in settings:
        mode = setting["mode"]
        path = ROOT / setting["predictions"]
        threshold = float(setting["threshold"])
        raw = load(path)
        predictions = {row["id"]: row for row in raw}
        if len(raw) != len(manifest) or set(predictions) != expected_ids:
            raise ValueError(f"Unexpected public-test prediction IDs in {path}")
        totals = dict.fromkeys(("images", "gt", "tp", "fp", "fn"), 0)
        for group in ("single", "multi"):
            row, _ = run_one(java, mode, manifest, predictions, threshold, group)
            rows.append(metrics(dict(row, threshold=threshold)))
            for key in totals:
                totals[key] += row[key]
        pooled = metrics(dict(method=mode, group="pooled", **totals, threshold=threshold))
        rows.append(pooled)
        print(mode, {key: pooled[key] for key in ("tp", "fp", "fn", "precision", "recall", "f1")})

    with (target / "official_uiuc.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
