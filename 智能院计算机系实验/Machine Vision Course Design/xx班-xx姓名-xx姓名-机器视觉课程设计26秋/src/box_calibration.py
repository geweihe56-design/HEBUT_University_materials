"""在 scene_val 上估计窗口到可见车身的统一修正量；在 NMS 之后应用，不重新评分。"""
import argparse
import hashlib
import time

import numpy as np
from matplotlib.patches import Rectangle

from run_experiments import (ROOT, REAL, PUBLIC, dump, load, manifest, gray, plt,
                             measure, rank_matches, report)
from multiscale_experiment import save_table
from visible_study import DEST, labels, load_predictions, paths

PARAM = ROOT/"configs/box_calibration.json"
METHODS = ("template","hog","main","side","balanced")
NAMES = {"main":"#2771aa","balanced":"#047459"}


def sources():
    return {p:hashlib.sha256((PUBLIC/p).read_bytes()).hexdigest()
            for p in ("scene_val.json","visible_scene_val.json")}


def select():
    original, visible, _ = labels("scene_val")
    fractions = []
    for a,b in zip(original,visible,strict=True):
        for window,car in zip(a["boxes"], b["boxes"],strict=True):
            box = np.array(window,dtype=float)
            size = box[2:]-box[:2]
            fractions.append((np.array(car)-box)/np.tile(size,2))
    cfg = dict(sha256=sources(), count=len(fractions), split="scene_val",
               rule="median signed edge offsets relative to width or height, after NMS",
               delta_ltrb=np.median(fractions,axis=0).tolist())
    dump(PARAM,cfg)
    print(cfg)


def calibrate(pred, times, delta):
    revised, elapsed = {}, {}
    for image_id,(boxes,scores) in pred.items():
        start = time.perf_counter()
        sizes = boxes[:,2:]-boxes[:,:2]
        revised[image_id] = (boxes + np.tile(sizes,(1,2))*delta,scores)
        elapsed[image_id] = times[image_id]+(time.perf_counter()-start)*1000
    return revised,elapsed


def evaluate():
    cfg = load(PARAM)
    if cfg["sha256"] != sources():
        raise ValueError("Validation labels changed. Run select")
    delta = np.array(cfg["delta_ltrb"])
    if not np.all((delta[:2]>=0)&(delta[2:]<=0)&(1+delta[2:]>delta[:2])):
        raise ValueError("Expected a positive-area inner rectangle")
    table, detections = [], []
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":9}):
        fig,axs = plt.subplots(1,3,figsize=(12,3.4), layout="constrained")
        for split,ax in zip(("public_test","real"),axs[1:]):
            rows = labels(split)[1] if split=="public_test" else load(REAL/"manifest.json")
            for key,path,cut in paths(split):
                if key not in METHODS:
                    continue
                pred,times = load_predictions(path)
                adjusted,elapsed = calibrate(pred,times,delta)
                for row in rows:
                    boxes,scores=adjusted[row["id"]]
                    keep=scores>=cut
                    detections.append(dict(split=split,method=key,id=row["id"],
                                           boxes=boxes[keep].tolist(),scores=scores[keep].tolist()))
                for tag,q,ms in (("raw",pred,times),("adjusted",adjusted,elapsed)):
                    rank = rank_matches(rows,q)
                    m = report(rows,q,ms,cut,rank)
                    table.append(dict(split=split,method=key,setting=tag,
                                      source=path.relative_to(ROOT).as_posix(),**m))
                    if key in NAMES:
                        _,x,y = measure(rows,q,cut,rank)
                        label = ("Main" if key=="main" else "Dual")+" "+tag
                        ax.step(np.r_[0,x],np.r_[y[0],y],where="post",color=NAMES[key],
                                ls="--" if tag=="raw" else "-",label=label,lw=1.4)
                        ax.scatter(m["recall"],m["precision"],s=22,c=NAMES[key],
                                   marker="x" if tag=="raw" else "o",zorder=4)
                print(split,key,m["tp"],m["fp"],m["fn"],m["f1"],m["ap50"])
            ax.set_title("UIUC · visible bodies" if split=="public_test" else "Campus · visible bodies",
                         weight="bold", loc="left")
            ax.set(xlim=(-.01,1.01),ylim=(-.01,1.01),xlabel="Recall",ylabel="Precision")
            ax.spines[["right","top"]].set_visible(False)
            ax.grid(alpha=.16)
            ax.legend(loc="lower left" if split=="public_test" else "upper right",fontsize=8,frameon=False)
        # One validation object. No test box is used to compute the offsets.
        a,b,_ = labels("scene_val")
        row = a[0]
        ident = row["id"]
        box = np.array(row["boxes"][0])
        inner = box + np.tile(box[2:]-box[:2],2)*delta
        ax = axs[0]
        ax.imshow(gray(row),cmap="gray",vmin=0,vmax=255)
        for rect,color,name,ls in [(box,"#f6b736","Window","-"),(b[0]["boxes"][0],"#49edc8","Visible","-"),
                                   (inner,"#ad5ae0","Adjusted","--")]:
            l,t,r,d=rect
            ax.add_patch(Rectangle((l,t),r-l,d-t,fill=False,color=color,lw=1.7,label=name,ls=ls))
        ax.legend(loc="upper center",ncol=3,bbox_to_anchor=(.5,-.02),frameon=False,fontsize=8)
        ax.axis("off")
        ax.set_title(f"Validation · {ident}",loc="left",weight="bold")
        fig.savefig(DEST/"calibration.png",dpi=180)
        plt.close(fig)
    save_table(DEST/"calibration.csv",table)
    dump(DEST/"calibrated_at_threshold.json", detections)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("select","evaluate"))
    (select if parser.parse_args().task=="select" else evaluate)()

