"""只对冻结的增强线性 SVM 重新调整几何设置与判别规则。"""
import argparse
import hashlib
import itertools
import time
from pathlib import Path

import cv2
import numpy as np

from multiscale_experiment import get_detector, save_table, validation_images, MODEL_PATHS
from multiscale_search import SceneSearch
from run_experiments import (ROOT, PUBLIC, REAL, CONFIG, OUT, dump, load, gray, measure,
                             nms, plt, rank_matches, report, serialize_predictions)
from scale_normalization import primary_hits
from validation_views import make_views, VIEW_NAMES
from visible_study import labels, load_predictions

DEST = OUT/"traditional_tune"
FROZEN = ROOT/"configs/traditional_tune.json"
VIEWS = (*VIEW_NAMES, "near", "far")
GRID = dict(near=[128,160,192,224], vertical=[.65,.75,.9,1.],
            far=[256,320,384], bonus=[0.,.35,.7])
CUTS = [.55,.7,.8,.9,1.,1.1,1.2,1.3,1.4,1.5,1.6]
ANCHOR = dict(near=160, vertical=.75, far=320, bonus=0., threshold=1.1)


def fingerprint():
    paths = [CONFIG, MODEL_PATHS["augmented"], PUBLIC/"visible_scene_val.json",
             PUBLIC/"scene_val.json", PUBLIC/"patch_val.json", Path(__file__)]
    paths += [ROOT/"src"/n for n in ("multiscale_search.py", "multiscale_experiment.py",
                                      "detectors.py", "evaluation.py", "validation_views.py")]
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def simulations(row, image):
    yield from make_views(row, image)
    h,w = image.shape
    b = np.array(row["boxes"], dtype=float).reshape(-1,4)
    # Use annotations solely to generate validation crops, never for test inference.
    if len(b):
        car = b[np.prod(b[:,2:]-b[:,:2], axis=1).argmax()]
        cx,cy = (car[:2]+car[2:])/2
        cw, ch = car[2:]-car[:2]
    else:
        cx,cy,cw,ch = w/2,h/2,w*.5,h*.5
    ww,hh = min(w,round(1.4*cw)), min(h,round(1.65*ch))
    x = max(0, min(w-ww,round(cx-ww/2)))
    y = max(0, min(h-hh,round(cy-hh/2)))
    clipped = np.clip(b-[x,y,x,y], 0, [ww,hh,ww,hh])
    remaining = (clipped[:,2:]-clipped[:,:2]).prod(1) / (b[:,2:]-b[:,:2]).prod(1)
    scale = [480/ww, 288/hh]*2
    yield "near", cv2.resize(image[y:y+hh,x:x+ww],(480,288)), (clipped[remaining>=.5]*scale).tolist()
    # Half the original relative size by centering the scene on a uniform canvas.
    canvas = np.full((2*h,2*w), 128, np.uint8)
    x,y = w//2,h//2
    canvas[y:y+h,x:x+w] = image
    yield "far", canvas, (b+[x,y,x,y]).tolist()


def dual(engine, g, floor=None):
    # For validation remove scores below the smallest cut; they cannot suppress earlier boxes.
    views = [(g["near"], g["vertical"], g["bonus"]), (g["far"], 1., 0.)]
    arrays = []
    for cap, ratio, offset in views:
        boxes, scores = engine._scan(engine._size(cap,ratio))
        scores = scores.astype(float) + offset
        if floor is not None:
            use = scores >= floor
            boxes, scores = boxes[use], scores[use]
        arrays.append((boxes,scores))
    b,s = (np.concatenate(values) for values in zip(*arrays))
    kept = nms(b,s,engine.search["iou"])
    return b[kept],s[kept]


def select():
    model = get_detector("augmented")
    cfg = load(CONFIG)
    visible = load(PUBLIC/"visible_scene_val.json")
    configs = [dict(zip(GRID,values)) for values in itertools.product(*GRID.values())]
    truth = {v:[] for v in VIEWS}
    preds = [{v:{} for v in VIEWS} for _ in configs]
    for j,(row,image) in enumerate(validation_images(),1):
        row = dict(row, boxes=visible.get(row["id"],row["boxes"]))
        for name,transformed,boxes in simulations(row,image):
            truth[name].append(dict(id=row["id"],boxes=boxes))
            engine = SceneSearch(transformed,model,cfg)
            for pred,g in zip(preds,configs):
                pred[name][row["id"]] = dual(engine,g,min(CUTS))
        if j % 5 == 0:
            print("Validation",j,flush=True)
    stats = []
    for g,pred in zip(configs,preds):
        entries = [dict(**g,threshold=cut) for cut in CUTS]
        for v in VIEWS:
            ranked = rank_matches(truth[v],pred[v])
            for entry in entries:
                m = measure(truth[v],pred[v],entry["threshold"],ranked)[0]
                entry[v+"_f1"] = m["f1"]
                entry[v+"_f2"] = 5*m["tp"]/max(1,5*m["tp"]+4*m["fn"]+m["fp"])
                entry[v+"_precision"] = m["precision"]
        for entry in entries:
            for metric in ("f1","f2","precision"):
                entry["mean_"+metric] = sum(entry[v+"_"+metric] for v in VIEWS)/len(VIEWS)
        stats.extend(entries)
    save_table(DEST/"validation.csv", stats)
    choices = {"original": next(r for r in stats if all(r[k]==v for k,v in ANCHOR.items()))}
    choices["balanced"] = max(stats,key=lambda r:(r["mean_f1"],r["mean_f2"]))
    choices["recall"] = max((r for r in stats if r["mean_precision"]>=.75),
                            key=lambda r:(r["mean_f2"],r["mean_f1"]))
    frozen = dict(model="augmented", grid=GRID, cuts=CUTS, choices=choices, sha256=fingerprint(),
                  criterion="macro F1, then F2 / macro F2 with macro precision >= 0.75, then F1",
                  validation={v:dict(images=len(t),objects=sum(len(r["boxes"]) for r in t))
                              for v,t in truth.items()})
    dump(FROZEN,frozen)
    print(frozen["validation"],choices,flush=True)

def evaluate():
    frozen = load(FROZEN)
    if frozen["sha256"] != fingerprint():
        raise RuntimeError("Re-run select after changes to validation, model or code.")
    config, model = load(CONFIG), get_detector("augmented")
    data = {"public_test": labels("public_test")[:2], "real": [load(REAL/"manifest.json")]}
    table = []
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":10}):
        fig,axes = plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
        axes = iter(axes)
        for split,sets in data.items():
            runs = {}
            for mode,g in frozen["choices"].items():
                if mode == "original":
                    path = OUT/f"multiscale/balanced_{split}_predictions.json"
                    pred,times = load_predictions(path)
                else:
                    pred,times = {},{}
                    for row in sets[0]:
                        start = time.perf_counter()
                        pred[row["id"]] = dual(SceneSearch(gray(row),model,config),g)
                        times[row["id"]] = (time.perf_counter()-start)*1000
                    path = DEST/f"{mode}_{split}_predictions.json"
                    serialize_predictions(path,sets[0],pred,times)
                runs[mode] = (pred,times,g["threshold"],path.relative_to(ROOT).as_posix())
            for rows,rule in zip(sets,["official","visible"] if split=="public_test" else ["visible"]):
                ax = next(axes)
                for (mode,(pred,times,cut,path)),color in zip(runs.items(),["#666666","#037157","#b44219"]):
                    rank = rank_matches(rows,pred)
                    m = report(rows,pred,times,cut,rank)
                    m["primary_n"],m["primary_tp"] = primary_hits(rows,rank,cut)
                    table.append(dict(split=split,rule=rule,mode=mode,predictions=path,**m))
                    _,x,y = measure(rows,pred,cut,rank)
                    ax.step(np.r_[0,x],np.r_[1,y],where="post",lw=1.3,color=color,
                            label=f"{mode.capitalize()}   AP {m['ap50']:.3f}")
                    ax.scatter(m["recall"],m["precision"],color=color,s=34,zorder=3,edgecolor="white",lw=.55)
                title = "Campus · visible" if split=="real" else "UIUC · "+rule
                ax.set(xlabel="Recall",ylabel="Precision",xlim=(-.01,1.015),ylim=(-.02,1.02))
                ax.set_title(title,loc="left")
                ax.legend(loc="upper right" if split=="real" else "lower left",fontsize=8,frameon=False)
                ax.grid(alpha=.18)
                ax.spines[["right","top"]].set_visible(False)
        fig.savefig(DEST/"pr.png",dpi=180)
        plt.close(fig)
    save_table(DEST/"evaluation.csv",table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["select","evaluate"])
    args = parser.parse_args()
    if args.action == "select":
        select()
    else:
        evaluate()
