"""用 UIUC 官方窗口与补充的可见框，对同一批存档预测分别评分。
不含拟合参数、网络访问或重新训练。原有图表可由划分清单、补充标签、
原始照片和存档预测重新生成。
"""
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image, ImageOps

from run_experiments import (CONFIG, OUT, PUBLIC, REAL, ROOT, image_path, ious,
                             load, manifest, measure, plt, rank_matches, report)
from multiscale_experiment import save_table
from real_groups import summarize

DEST = OUT / "visible"
COLOR = {"template":"#795594", "hog":"#9a6704", "main":"#2166ac", "side":"#687980",
         "balanced":"#08765d", "nanodet":"#c34723"}
LABEL = {"template":"Template", "hog":"HOG", "main":"Main 640", "side":"LBP",
         "balanced":"Dual scale", "nanodet":"NanoDet"}


def labels(split):
    source = manifest(split)
    visible = load(PUBLIC/f"visible_{split}.json")
    assert {r["id"] for r in source} == set(visible)
    tight, details = [], []
    for r in source:
        target = visible[r["id"]]
        tight.append(dict(r, boxes=target))
        for j, (a,b) in enumerate(zip(r["boxes"],target, strict=True)):
            assert 0 <= b[0] < b[2] <= r["width"] and 0 <= b[1] < b[3] <= r["height"]
            details.append(dict(split=split, id=r["id"], index=j+1, window=a, visible=b,
                                iou=ious(a,[b])[0], width_ratio=(b[2]-b[0])/(a[2]-a[0]),
                                height_ratio=(b[3]-b[1])/(a[3]-a[1])))
    return source, tight, details


def paths(split):
    base = OUT/("validation" if split=="scene_val" else split)
    cuts = load(CONFIG)["thresholds"]
    for key in ("template","hog","main","side"):
        yield key, base/f"{key}_predictions.json", cuts[key]
    if split != "scene_val":
        if split == "public_test":
            yield "no_mining", base/"no_mining_predictions.json", cuts["no_mining"]
        yield "previous224", OUT/f"scale_normalization/{split}_predictions.json", cuts["main"]
        choices = load(ROOT/"configs/multiscale.json")["choices"]
        for key in ("balanced","recall"):
            yield key, OUT/f"multiscale/balanced_{split}_predictions.json", choices[key]["threshold"]
        for key in ("uniform","adaptive"):
            yield key, OUT/f"budget/{split}_{key}_predictions.json", load(ROOT/"configs/budget.json")["model"]["threshold"]
    yield "nanodet", OUT/f"nanodet/{split}_predictions.json", load(ROOT/"configs/nanodet.json")["threshold"]


def load_predictions(path):
    data = load(path)
    return ({r["id"]:(np.asarray(r["boxes"]).reshape(-1,4),np.asarray(r["scores"])) for r in data},
            {r["id"]:r["ms"] for r in data})


def match_counts(rows, rank, cut):
    counts = {r["id"]:[0,0,len(r["boxes"])] for r in rows}
    scores, flags, assignments = rank
    for score, tp, (i,_,_) in zip(scores,flags,assignments):
        if score < cut:
            break
        counts[i][0 if tp else 1] += 1
        counts[i][2] -= int(tp)
    return np.array(list(counts.values()))


def paired(counts):
    # Resample whole images with all of their vehicles and empty frames kept together.
    records = []
    for (split,rule), data in counts.items():
        rng = np.random.default_rng(260912)
        n = len(data["main"])
        index = rng.integers(0, n, (5000, n))
        def f1(c):
            tp,fp,fn = np.moveaxis(c, -1, 0)
            return 2*tp/np.maximum(1, 2*tp+fp+fn)
        for a,b in [("main","hog"),("balanced","main"),("nanodet","balanced"),("adaptive","uniform")]:
            delta = f1(data[a][index].sum(1)) - f1(data[b][index].sum(1))
            low,high = np.percentile(delta,[2.5,97.5])
            records.append(dict(split=split,rule=rule,images=n,objects=data[a][:,[0,2]].sum(),
                                method=a,reference=b,delta_f1=f1(data[a].sum(0))-f1(data[b].sum(0)),
                                p025=low,p975=high,seed=260912,replicates=len(index)))
    save_table(DEST/"paired_f1.csv",records)


def curves(series):
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":9}):
        fig,axes = plt.subplots(1,3,figsize=(12,3.85),layout="constrained")
        for ax, (split,rule), title in zip(axes,series,
                ("UIUC · official windows","UIUC · visible bodies","Campus · visible bodies")):
            for method,(rec,prec,m) in series[(split,rule)].items():
                if method not in LABEL or (rule!="visible" and method not in ("main","balanced","nanodet")):
                    continue
                ax.step(np.r_[0,rec],np.r_[prec[0],prec],where="post",lw=1.35,color=COLOR[method],
                        label=f"{LABEL[method]}   {m['ap50']:.3f}")
                ax.scatter(m["recall"],m["precision"],s=33,edgecolors="white",linewidth=.6,
                           zorder=3,color=COLOR[method])
            ax.set(xlim=(-.015,1.015),ylim=(-.015,1.035),xlabel="Recall",ylabel="Precision")
            ax.set_title(title,loc="left",weight="bold",pad=10)
            ax.grid(alpha=.15)
            ax.spines[["right","top"]].set_visible(False)
            ax.legend(loc="upper right" if split=="real" else "lower left",fontsize=8,
                      framealpha=.9,edgecolor="none",handlelength=1.6)
        fig.savefig(DEST/"pr.png",dpi=200)
        plt.close(fig)


def examples(real):
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":10}):
        fig, axes = plt.subplots(2,3,figsize=(11.5,5.9),layout="constrained")
        samples = ["scale/scale3.jpg","background/background7.jpg"]
        for row_axes,name in zip(axes,samples):
            r = next(x for x in real if x["id"]==name)
            with Image.open(image_path(r["path"])) as src:
                image = ImageOps.exif_transpose(src).convert("RGB")
            for ax,method in zip(row_axes,["Ground truth","balanced","nanodet"]):
                ax.imshow(image)
                if method=="Ground truth":
                    boxes,colors = r["boxes"], ["#35eeaa"]*len(r["boxes"])
                    title = Path(name).stem + "  /  " + str(len(boxes)) + (" label" if len(boxes)==1 else " labels")
                else:
                    _,path,cut = next(e for e in paths("real") if e[0]==method)
                    pred,_ = load_predictions(path)
                    scores,flags,_ = rank_matches([r],pred)
                    boxes = pred[name][0][pred[name][1]>=cut]
                    tp = int(flags[scores>=cut].sum())
                    colors = ["#40dcff" if flag else "#ff653e" for flag in flags[scores>=cut]]
                    title = f"{LABEL[method]}   {tp} TP   {len(boxes)-tp} FP"
                for (a,b,c,d),color in zip(boxes,colors):
                    ax.add_patch(Rectangle((a,b),c-a,d-b,fill=False,lw=1.75,color=color))
                ax.set_title(title,loc="left",fontsize=11,weight="bold")
                ax.axis("off")
        fig.savefig(DEST/"campus.png",dpi=170)
        plt.close(fig)


def main():
    DEST.mkdir(exist_ok=True,parents=True)
    summary, comparison, attributes = [], [], []
    series, counts = defaultdict(dict),defaultdict(dict)
    real = load(REAL/"manifest.json")
    for split in ("scene_val","public_test","real"):
        if split != "real":
            original,visible,details = labels(split)
            comparison.extend(details)
            sets = [("window", original),("visible", visible)]
        else:
            sets = [("visible", real)]
        for method,path,cut in paths(split):
            pred,times = load_predictions(path)
            for rule,rows in sets:
                assert pred.keys()=={r["id"] for r in rows}
                if split == "real":
                    attributes.extend(summarize(rows, pred, cut, method)[1])
                ranks = rank_matches(rows,pred)
                m = report(rows,pred,times,cut,ranks)
                summary.append(dict(split=split,rule=rule,method=method,
                                    predictions=path.relative_to(ROOT).as_posix(),**m))
                if split!="scene_val":
                    _,rec,prec = measure(rows,pred,cut,ranks)
                    series[split,rule][method] = (rec,prec,m)
                    counts[split,rule][method] = match_counts(rows,ranks,cut)
                print(split,rule,method,m["tp"],m["fp"],m["fn"],
                      *(round(m[k],4) for k in ("precision","recall","f1","ap50")))
    save_table(DEST/"evaluation.csv",summary)
    save_table(DEST/"boxes.csv",comparison)
    save_table(DEST/"object_recall.csv",attributes)
    paired(counts)
    curves(series)
    examples(real)


if __name__=="__main__":
    main()

