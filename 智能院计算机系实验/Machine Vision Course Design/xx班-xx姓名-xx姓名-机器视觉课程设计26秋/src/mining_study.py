"""选参之后，对难负样本数量做验证诊断。"""
import numpy as np
from run_experiments import OUT, dump, fit_detector, get_model, gray, load, manifest
from run_experiments import post, rank_matches, report, scan
from src.evaluation import best_cut, ious
from src.project_paths import CONFIG


def operating_errors(rows, predictions, ranked, threshold):
    truth = {r["id"]: np.asarray(r["boxes"]).reshape(-1, 4) for r in rows}
    hits = set()
    false = []
    scores, _, assignment = ranked
    for score, (image, index, target) in zip(scores, assignment):
        if score < threshold:
            break
        if target >= 0:
            hits.add((image, target))
            continue
        box = predictions[image][0][index]
        best_iou = float(np.max(ious(box, truth[image]), initial=0))
        kind = "duplicate" if best_iou >= .5 else "localization" if best_iou >= .1 else "background"
        false.append(dict(image=image, box=box.tolist(), score=float(score), best_iou=best_iou, kind=kind))
    return hits, false


def compare_errors(before, after):
    """用贪心空间配对描述误检的留存情况，不把它当作新的指标。"""
    old_hits, old_fp = before
    new_hits, new_fp = after
    paired = set()
    removed = []
    for item in old_fp:
        candidates = [i for i, other in enumerate(new_fp)
                      if i not in paired and other["image"] == item["image"]]
        overlaps = ious(item["box"], [new_fp[i]["box"] for i in candidates])
        if len(overlaps) and overlaps.max() >= .5:
            paired.add(candidates[int(overlaps.argmax())])
        else:
            removed.append(item)
    added = [item for i, item in enumerate(new_fp) if i not in paired]
    def frequency(items):
        return {k: sum(x["kind"] == k for x in items)
                for k in ("background", "localization", "duplicate")}
    return dict(paired_fp=len(paired), removed_fp=removed, added_fp=added,
                old_fp_by_type=frequency(old_fp), new_fp_by_type=frequency(new_fp),
                removed_by_type=frequency(removed), added_by_type=frequency(added),
                new_misses=sorted(old_hits - new_hits), recovered=sorted(new_hits - old_hits))


def main():
    config = load(CONFIG)
    train_rows, validation = manifest("train"), manifest("scene_val")
    patches = [gray(r) for r in train_rows]
    labels = [r["label"] for r in train_rows]
    anchor = config["thresholds"]["main"]
    metrics, errors = {}, {}
    for cap in (0, 1, 2, 4):
        if cap == 2:
            model = get_model("main")
        else:
            model = fit_detector("main", patches, labels, mine=cap > 0, hard_per_image=cap,
                                 seed=config["seed"])
        raw = scan(validation, model, config["search"])
        pred, times = post(raw, config["search"])
        ranked = rank_matches(validation, pred)
        cut = best_cut(validation, ranked)
        fixed = report(validation, pred, times, anchor, ranked)
        tuned = report(validation, pred, times, cut, ranked)
        metrics[str(cap)] = dict(training=model.info, same_threshold=fixed, calibrated=tuned)
        if cap in (0, 2):
            errors[cap] = {
                "same_threshold": operating_errors(validation, pred, ranked, anchor),
                "calibrated": operating_errors(validation, pred, ranked, cut)
            }
        print(f"cap={cap}: mined={model.info['mined']}, FP={tuned['fp']}, FN={tuned['fn']}, AP={tuned['ap50']:.4f}", flush=True)
    diff = {key: compare_errors(errors[0][key], errors[2][key]) for key in errors[0]}
    dump(OUT / "validation" / "mining_study.json", {
        "split": "scene_val", "stage": "post-selection diagnosis only", "fixed_geometry": config["search"],
        "quantities": metrics, "comparison_no_mining_to_two": diff
    })


if __name__ == "__main__":
    main()
