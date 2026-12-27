"""在不接触测试观测的前提下，选择 NanoDet 的切块方式及分数与几何设置。"""
import argparse
import hashlib
import itertools
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from nanodet_study import get_net, infer_rgb, PARAM as BASE, settings, MAX_KEEP
from run_experiments import (ROOT, REAL, PUBLIC, OUT, image_path, nms, load, dump, manifest,
                             rank_matches, report, measure, serialize_predictions)
from scale_normalization import primary_hits
from real_groups import summarize
from multiscale_experiment import save_table, validation_images
from validation_views import make_views
from visible_study import labels

OUTPUT = OUT/"nanodet_tune"
CFG = ROOT/"configs/nanodet_tune.json"
GRIDS = {1:1.,2:.60,3:.42}
NMS = (.3,.5)
RATIOS = (0., 1.25, 1.5)
CUTS = (.20,.25,.30,.35,.40,.45,.50,.55,.60,.65)


def fingerprints():
    inputs = [BASE, PUBLIC/"scene_val.json", PUBLIC/"visible_scene_val.json", PUBLIC/"patch_val.json",
              Path(__file__).resolve(),ROOT/"src/nanodet_study.py",ROOT/"src/validation_views.py",
              ROOT/"src/multiscale_experiment.py",ROOT/"src/detectors.py",ROOT/"src/evaluation.py"]
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}


def tiled(net, image, full, grid):
    if grid == 1:
        return full
    boxes,scores = [full[0]], [full[1]]
    h,w = image.shape[:2]
    tw,th = round(w*GRIDS[grid]),round(h*GRIDS[grid])
    for y in np.linspace(0,h-th,grid).round().astype(int):
        for x in np.linspace(0,w-tw,grid).round().astype(int):
            b,s = infer_rgb(net,image[y:y+th,x:x+tw])
            # Reject partial boxes touching a cut made inside the photo.
            keep = (((x==0)|(b[:,0]>.02*tw)) & ((y==0)|(b[:,1]>.02*th)) &
                    ((x+tw==w)|(b[:,2]<.98*tw)) & ((y+th==h)|(b[:,3]<.98*th)))
            boxes.append(b[keep]+[x,y,x,y])
            scores.append(s[keep])
    return np.vstack(boxes),np.concatenate(scores)


def merge(raw, ratio, overlap):
    b,s = raw
    valid = (b[:,2]-b[:,0]) >= ratio*(b[:,3]-b[:,1])
    b,s = b[valid],s[valid]
    keep = nms(b,s,overlap)[:MAX_KEEP]
    return b[keep],s[keep]


def validation():
    tight = {r["id"]:r["boxes"] for r in labels("scene_val")[1]}
    inputs = list(validation_images())
    for row,im in inputs:
        r = dict(row,boxes=tight.get(row["id"],[]))
        for name,arr,boxes in make_views(r,im):
            if name in ("original","mixed","tall"):
                yield name,dict(id=r["id"],boxes=boxes),np.repeat(arr[:,:,None],3,axis=2)
    # Six mosaics of four distinct scenes, plus one four-background control.
    for i in range(0,28,4):
        canvas = np.full((440,736,3),128,np.uint8)
        boxes = []
        for j,(r,im) in enumerate(inputs[i:i+4]):
            h,w = im.shape
            assert h<=220 and w<=368
            x = (j%2)*368+(368-w)//2
            y = (j//2)*220+(220-h)//2
            canvas[y:y+h,x:x+w] = im[:,:,None]
            boxes.extend([[a+x,b+y,c+x,d+y] for a,b,c,d in tight.get(r["id"],[])])
        yield "mosaic",dict(id="mosaic"+str(i//4),boxes=boxes),canvas


def select(net):
    raw,rows = {},{}
    for idx,(view,row,im) in enumerate(validation()):
        rows.setdefault(view,[]).append(row)
        full = infer_rgb(net,im)
        for grid in GRIDS:
            raw.setdefault((view,grid),{})[row["id"]] = tiled(net,im,full,grid)
        if idx%20==0:
            print("Validation",idx,flush=True)
    old_cut = load(BASE)["threshold"]
    trials = []
    for grid,ratio,overlap in itertools.product(GRIDS,RATIOS,NMS):
        metrics = [dict(grid=grid,ratio=ratio,nms=overlap,cut=c) for c in (*CUTS,old_cut)]
        for view,truth in rows.items():
            pred = {i:merge(result,ratio,overlap) for i,result in raw[view,grid].items()}
            ranked = rank_matches(truth,pred)
            for record in metrics:
                m = measure(truth,pred,record["cut"],ranked)[0]
                record[view+"_f1"] = m["f1"]
                record[view+"_f2"] = 5*m["tp"]/max(1,5*m["tp"]+m["fp"]+4*m["fn"])
                record[view+"_ap"] = m["ap50"]
        for record in metrics:
            for metric in ("f1","f2","ap"):
                record[metric] = float(np.mean([record[view+"_"+metric] for view in rows]))
            trials.append(record)
    choices = {}
    for name in ("f1","f2"):
        top = max(trials,key=lambda a:(a[name],a["ap"],-a["grid"],-a["ratio"],a["cut"]))
        choices[name] = top
    save_table(OUTPUT/"validation.csv",trials)
    summary = {k:dict(images=len(v),objects=sum(len(r["boxes"]) for r in v)) for k,v in rows.items()}
    dump(CFG,dict(choices=choices,views=summary,grid_fraction=GRIDS,model=settings(),
                  sha256=fingerprints(),rule="max mean metric, AP, fewer passes, lower aspect limit, higher threshold"))
    print(choices,flush=True)


def evaluate(net):
    config = load(CFG)
    if config["sha256"]!=fingerprints() or config["model"]!=settings():
        raise ValueError("Changed setup; run select first")
    table,attrs,images = [],[],[]
    for split in ("public_test","real"):
        truth = manifest(split) if split=="public_test" else load(REAL/"manifest.json")
        cache = {}
        for mode,choice in config["choices"].items():
            key = (choice["grid"],choice["ratio"],choice["nms"])
            cut = choice["cut"]
            if key not in cache:
                pred,times = {},{}
                for row in truth:
                    start = time.perf_counter()
                    with Image.open(image_path(row["path"])) as f:
                        im = np.array(ImageOps.exif_transpose(f).convert("RGB"))
                    data = tiled(net,im,infer_rgb(net,im),key[0])
                    pred[row["id"]] = merge(data,key[1],key[2])
                    times[row["id"]] = (time.perf_counter()-start)*1000
                path = OUTPUT/f"{mode}_{split}_predictions.json"
                serialize_predictions(path,truth,pred,times)
                cache[key] = pred,times,path
            pred,times,path = cache[key]
            if split=="real":
                image_stats,object_stats = summarize(truth,pred,cut,mode)
                attrs.extend(object_stats)
                images.extend(image_stats)
            for rule,rows in ([("window",truth),("visible",labels(split)[1])] if split=="public_test"
                              else [("visible",truth)]):
                rank = rank_matches(rows,pred)
                m = report(rows,pred,times,cut,rank)
                m["primary_objects"],m["primary_tp"] = primary_hits(rows,rank,cut)
                line = dict(split=split,rule=rule,mode=mode,predictions=path.relative_to(ROOT).as_posix(),**m)
                print(line,flush=True)
                table.append(line)
    save_table(OUTPUT/"evaluation.csv",table)
    save_table(OUTPUT/"object_recall.csv",attrs)
    save_table(OUTPUT/"conditions.csv",images)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("select","evaluate"))
    args = parser.parse_args()
    (select if args.task=="select" else evaluate)(get_net(False))

