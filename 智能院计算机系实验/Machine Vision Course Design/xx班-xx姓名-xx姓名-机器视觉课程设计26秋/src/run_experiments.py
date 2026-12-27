"""UIUC 课程实验的可复现训练 / 验证 / 测试流程。"""
import argparse
import hashlib
import json
import pickle
import platform
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Times New Roman", "serif"]
import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.detectors import fit_detector, nms
from src.evaluation import best_cut, ious, measure, rank_matches
from src.project_paths import CONFIG, PUBLIC, REAL, image_path

OUT = ROOT / "results"
METHODS = ("template", "hog", "main", "side")
DEFAULT = dict(widths=[64,80,100,125,156,195], stride=8, iou=.35)
LABELS = {"template":"Mean-template NCC", "hog":"HOG classifier", "main":"Full detector", "side":"LBP classifier"}
cv2.setNumThreads(1)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def manifest(name):
    return load(PUBLIC / (name + ".json"))


def split_fingerprints():
    # These logical keys are part of the original frozen configuration.
    names = ("train", "patch_val", "scene_val", "public_test")
    paths = {f"public/{n}.json": PUBLIC / f"{n}.json" for n in names}
    paths["src/detectors.py"] = ROOT / "src" / "detectors.py"
    return {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}


def gray(row):
    with Image.open(image_path(row["path"])) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("L"))


def model_path(name):
    return OUT / "models" / (name + ".pkl")


def get_model(name):
    with model_path(name).open("rb") as f:
        return pickle.load(f)


def train(name, rows, *, method=None, **options):
    print("Training", name, flush=True)
    start = time.perf_counter()
    model = fit_detector(method or name, [gray(r) for r in rows], [int(r["label"]) for r in rows], **options)
    # Only the four deployed detectors need reloadable checkpoints.
    if name not in METHODS:
        return model
    path = model_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(model, f)
    dump(path.with_suffix(".json"), {"method":method or name, "options":options, "time_s":time.perf_counter()-start, "info":model.info})
    return model


def scan(rows, model, cfg, *, occlude=False, real=False):
    outputs = {}
    for row in rows:
        start = time.perf_counter()
        original = gray(row)
        image = original
        if occlude:
            # Uniform middle vertical strip per target. Test labels define this controlled intervention only.
            image = image.copy()
            for x1,y1,x2,y2 in row["boxes"]:
                left, right = round(x1 + (x2-x1)*.35), round(x1 + (x2-x1)*.65)
                image[round(y1):round(y2), left:right] = 128
        h,w = image.shape
        if real and max(h,w)>640:
            ratio = 640/max(h,w)
            image = cv2.resize(image, (max(1, round(w*ratio)),max(1, round(h*ratio))), interpolation=cv2.INTER_AREA)
        hh,ww = image.shape
        boxes, scores = model.scan(image, widths=tuple(cfg["widths"]), stride=cfg["stride"])
        boxes = np.asarray(boxes, dtype=float).reshape(-1,4)*np.array([w/ww,h/hh,w/ww,h/hh])
        outputs[row["id"]] = (boxes, np.asarray(scores).reshape(-1), (time.perf_counter()-start)*1000)
    return outputs


def post(raw, cfg, *, suppress=True, vote=False):
    predictions, times = {}, {}
    for i,(b,s,base_ms) in raw.items():
        start = time.perf_counter()
        ids = nms(b,s,iou=cfg["iou"]) if suppress else np.argsort(-s,kind="stable")
        final = b[ids].copy()
        # Box voting only changes coordinates, leaves number and order of detections intact.
        if vote:
            for k,j in enumerate(ids):
                overlap = ious(b[j], b)
                neighbors = np.flatnonzero((overlap >= .55) & (s >= s[j]-.50))
                if len(neighbors):
                    weights = np.exp(np.minimum(s[neighbors]-s[j],0.))
                    final[k] = np.average(b[neighbors], axis=0, weights=weights)
        predictions[i] = (final,s[ids])
        times[i] = base_ms + (time.perf_counter()-start)*1000
    return predictions,times


def report(rows, pred, times, cut, ranked=None):
    ranked=rank_matches(rows,pred) if ranked is None else ranked
    metrics,_,_ = measure(rows,pred,cut,ranked)
    metrics.update(threshold=float(cut), ms_per_image=float(np.mean([times[r["id"]] for r in rows])) if rows else None)
    truth={row["id"]:row["boxes"] for row in rows}
    loc=[]
    for score,(i,k,j) in zip(ranked[0],ranked[2]):
        if score<cut:
            break
        if j<0:
            continue
        g=np.asarray(truth[i][j],dtype=float)
        b=np.asarray(pred[i][0][k],dtype=float)
        gw,gh=g[2:]-g[:2]
        dx,dy=.5*((b[2:]+b[:2])-(g[2:]+g[:2]))
        loc.append([ious(b,[g])[0],dx/gw,dy/gh,(b[2]-b[0])/gw,(b[3]-b[1])/gh])
    names=("mean_tp_iou","mean_center_dx_per_gt_width","mean_center_dy_per_gt_height","mean_width_ratio","mean_height_ratio")
    averages=np.mean(loc,axis=0).tolist() if loc else [None]*len(names)
    metrics.update(zip(names,averages))
    return metrics


def val_score(rows, raw, cfg, cut=None, **post_options):
    p,t = post(raw,cfg,**post_options)
    ranks = rank_matches(rows,p)
    cut = best_cut(rows,ranks) if cut is None else cut
    return report(rows,p,t,cut,ranks),p,t


def classification(model, rows, training):
    # Fixed patch threshold learned on train; all accuracy values below are for the held-out patch split.
    train_scores = np.asarray(model.score_patches([gray(r) for r in training]))
    y = np.asarray([r["label"] for r in training],dtype=int)
    idx = np.argsort(-train_scores,kind="stable")
    ordered = train_scores[idx]
    f1 = 2*np.cumsum(y[idx])/(y.sum()+np.arange(1,len(y)+1))
    ends = np.flatnonzero(np.r_[ordered[1:] != ordered[:-1], True])
    cut = float(ordered[ends[np.argmax(f1[ends])]])
    s = np.asarray(model.score_patches([gray(r) for r in rows]))
    y = np.asarray([r["label"] for r in rows],dtype=int)
    predicted = s>=cut
    tp, fp = int(np.sum(predicted & (y==1))),int(np.sum(predicted & (y==0)))
    fn, tn = int(np.sum(~predicted & (y==1))),int(np.sum(~predicted & (y==0)))
    return dict(n=len(y), tp=tp, fp=fp, fn=fn, tn=tn, threshold=cut, accuracy=(tp+tn)/len(y),
                precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn), f1=2*tp/max(1,2*tp+fp+fn))


def serialize_predictions(path, rows, pred, times):
    dump(path,[dict(id=r["id"], boxes=pred[r["id"]][0].tolist(), scores=pred[r["id"]][1].tolist(),
                    ms=times[r["id"]]) for r in rows])


def curves(rows, predictions, path):
    fig, ax = plt.subplots(figsize=(6,4.4),layout="constrained")
    for method, pred in predictions.items():
        _, recall, precision = measure(rows,pred,0)
        ax.step(np.r_[0,recall],np.r_[1,precision],where="post",label=LABELS.get(method,method),lw=1.4)
    ax.set(xlim=(0,1.01),ylim=(0,1.03),xlabel="Recall",ylabel="Precision")
    ax.legend(loc="upper right" if path.parent.name=="real" else "lower left",fontsize=8)
    ax.grid(alpha=.25)
    fig.savefig(path,dpi=160)
    plt.close(fig)


def detection_examples(rows, predictions, cuts, path):
    """在固定场景上比较各方法，并加入实拍空场景作对照。"""
    real = path.parent.name == "real"
    chosen = {}
    for row in rows:
        if not real or row["boxes"]:
            chosen.setdefault(row.get("group", "scene"), row)
    if real:
        empty=next((row for row in rows if not row["boxes"]),None)
        if empty is not None:
            chosen["empty"]=empty
    fig, axes = plt.subplots(len(chosen), len(predictions), squeeze=False,
                             figsize=(3.5*len(predictions),2.7*len(chosen)),layout="constrained")
    from matplotlib.patches import Rectangle
    for row_number, ((group,row), ax_row) in enumerate(zip(chosen.items(), axes)):
        for column, ((name, pred), ax) in enumerate(zip(predictions.items(), ax_row)):
            ax.imshow(gray(row),cmap="gray",vmin=0,vmax=255)
            b,s=pred[row["id"]]
            for boxes, color in [(row["boxes"],"#25ea7d"),(b[s>=cuts[name]],"#f86d32")]:
                for x1,y1,x2,y2 in boxes:
                    ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,color=color,lw=1.2))
            if not real or row_number == 0:
                ax.set_title(LABELS[name],fontsize=10)
            if real and column == 0:
                ax.text(-.035,.5,group,transform=ax.transAxes,
                        rotation=90,ha="right",va="center",fontsize=11)
            ax.axis("off")
    if real:
        fig.legend(handles=[Rectangle((0,0),1,1,fill=False,color=c,lw=2,label=t)
                            for t,c in (("Ground truth","#25ea7d"),("Detection","#f86d32"))],
                   loc="outside lower center",ncol=2,frameon=False)
    fig.savefig(path,dpi=135)
    plt.close(fig)


def baseline():
    rows, tr, patches = manifest("scene_val"),manifest("train"),manifest("patch_val")
    data = {}
    for name in ("template","hog"):
        model=train(name,tr)
        raw=scan(rows,model,DEFAULT)
        m,p,t=val_score(rows,raw,DEFAULT)
        diag=diagnose(rows,p,raw,m["threshold"])
        data[name]={"detection":m,"classification":classification(model,patches,tr),
                    "errors":diag["counts"]}
        dump(OUT/"validation"/"baseline.json",data)
    return data


def tune():
    baseline_file=OUT/"validation"/"baseline.json"
    if not baseline_file.exists():
        baseline()
    rows,tr,patches=manifest("scene_val"),manifest("train"),manifest("patch_val")
    labels={"no_mining":{"mine":False},"no_flip":{"flip":False},"no_spatial":{"spatial":False}}
    main=train("main",tr)
    anchor_raw=scan(rows,main,DEFAULT)
    anchor,_,_=val_score(rows,anchor_raw,DEFAULT)
    cut=anchor["threshold"]
    # Four one-factor sweeps share the unmodified anchor.
    params={}
    candidates=[(anchor,DEFAULT,anchor_raw)]
    for key,values in [
        ("widths",[[80,100,125],DEFAULT["widths"],[45,55,64,72,80,90,100,112,125,140,156,175,195,220]]),
        ("stride",[4,8,12]),("iou",[.20,.35,.50]),("threshold",[cut-.35,cut,cut+.35])]:
        params[key]=[]
        for v in values:
            cfg=dict(DEFAULT)
            candidate_cut=cut
            if key=="threshold":
                candidate_cut=v
            else:
                cfg[key]=v
            raw=anchor_raw if (cfg["widths"]==DEFAULT["widths"] and cfg["stride"]==DEFAULT["stride"]) else scan(rows,main,cfg)
            m,_,_=val_score(rows,raw,cfg,candidate_cut)
            params[key].append(dict(value=v,**m))
            if key!="threshold":
                candidates.append((m,cfg,raw))
    # Select a measured configuration; break metric ties by AP then fewer widths/larger stride.
    _,cfg,raw=max(candidates,key=lambda d:(d[0]["f1"],d[0]["ap50"],-len(d[1]["widths"]),d[1]["stride"]))
    m,p,t=val_score(rows,raw,cfg)
    serialize_predictions(OUT/"validation"/"main_predictions.json",rows,p,t)
    cuts={"main":m["threshold"]}
    metrics={"main":m}
    cls={"main":classification(main,patches,tr)}
    for name in ("template","hog","side","parts"):
        model=get_model(name) if name in ("template","hog") else train(name,tr)
        # Use the same geometry for direct comparison. Each detector chooses its own operating score.
        rm=scan(rows,model,cfg)
        met,pred_v,times_v=val_score(rows,rm,cfg)
        if name!="parts":
            serialize_predictions(OUT/"validation"/(name+"_predictions.json"),rows,pred_v,times_v)
        cuts[name]=met["threshold"]
        metrics[name]=met
        if name!="parts":
            cls[name]=classification(model,patches,tr)
    ablations={"full":m}
    recalibrated={}
    for label, options in labels.items():
        model=train(label,tr,method="main",**options)
        trial_raw=scan(rows,model,cfg)
        met,trial_pred,trial_time=val_score(rows,trial_raw,cfg)
        ablations[label]=report(rows,trial_pred,trial_time,cuts["main"])
        recalibrated[label]=met
        cuts[label]=met["threshold"]
    ablations["no_nms"],_,_=val_score(rows,raw,cfg,cuts["main"],suppress=False)
    fixed_cfg=dict(search=cfg,thresholds=cuts,learned_on="scene_val",
                   selection="one-factor configurations ranked at fixed anchor threshold by F1, then AP; final cut maximizes validation F1",
                   real_long_edge=640,seed=2601,sha256=split_fingerprints())
    dump(OUT/"validation"/"parameters.json",params)
    dump(OUT/"validation"/"ablations.json",ablations)
    dump(OUT/"validation"/"ablations_recalibrated.json",recalibrated)
    dump(OUT/"validation"/"classification.json",cls)
    dump(OUT/"validation"/"metrics.json",metrics)
    dump(CONFIG,fixed_cfg)
    return fixed_cfg

def diagnose(rows, predictions, raw, cut):
    ranks=rank_matches(rows,predictions)
    scores,flags,assignments=ranks
    matched={r["id"]:set() for r in rows}
    pairs={r["id"]:[] for r in rows}
    for score,(i,k,j) in zip(scores,assignments):
        if score<cut:
            break
        if j>=0:
            matched[i].add(j)
        pairs[i].append((k,j))
    events=[]
    hard_hits=[]
    counts={name:0 for name in ("search","classifier","nms","assignment","duplicate","localization","background")}
    gt_status={}
    for row in rows:
        i=row["id"]
        b,s,_=raw[i]
        pb,ps=predictions[i]
        gt=row["boxes"]
        gt_status[i]=sorted(matched[i])
        for j,g in enumerate(gt):
            if j in matched[i]:
                continue
            ov=ious(g,b)
            stage="search"
            candidate=None
            if len(b):
                best=int(np.argmax(ov))
                potential=np.flatnonzero(ov>=.5)
                if len(potential):
                    best=int(potential[np.argmax(s[potential])])
                    stage="classifier" if s[best]<cut else "nms"
                    if np.any((ious(g,pb)>=.5) & (ps>=cut)):
                        stage="assignment"
                candidate=dict(box=b[best].tolist(), score=float(s[best]), iou=float(ov[best]))
            event=dict(id=i,kind="FN",stage=stage,gt_index=j,target=g,example=candidate,
                       max_candidate_iou=float(ov.max()) if len(ov) else 0.,threshold=cut)
            if stage=="nms":
                kept=np.flatnonzero(ps>=cut)
                if len(kept):
                    overlaps=ious(candidate["box"],pb[kept])
                    k=kept[int(np.argmax(overlaps))]
                    event["overlapping_kept"]=dict(box=pb[k].tolist(),score=float(ps[k]),iou_with_candidate=float(overlaps.max()))
            events.append(event)
            counts[stage]+=1
        for k,j in pairs[i]:
            if j>=0:
                hard_hits.append(dict(id=i,kind="TP",stage="difficult",target=gt[j],
                                      box=pb[k].tolist(),score=float(ps[k]),threshold=cut,
                                      iou=float(ious(pb[k],[gt[j]])[0])))
                continue
            ov=ious(pb[k],gt)
            best=int(ov.argmax()) if len(ov) else -1
            iou=float(ov[best]) if len(ov) else 0.
            kind="duplicate" if iou>=.5 else ("localization" if iou>=.1 else "background")
            events.append(dict(id=i,kind="FP",stage=kind,score=float(ps[k]),box=pb[k].tolist(),
                               iou=iou,target=gt[best] if len(ov) else None, threshold=cut))
            counts[kind]+=1
    hard_hits.sort(key=lambda e:(e["iou"], e["score"]-cut))
    return dict(counts=counts, events=events,matched_indices=gt_status,hard_hits=hard_hits)


def example_images(rows,diag,path):
    lookup={r["id"]:r for r in rows}
    used=set()
    groups=set()
    real=path.parent.name=="real"
    stages=("search","classifier","nms","assignment","localization","duplicate","background")
    if real:
        # Reserve scarce NMS and assignment examples before sampling common errors.
        stages=("nms","assignment","search","classifier","localization","duplicate","background")
    chosen=[]
    for pass_no in range(8):
        for stage in stages:
            candidates=[e for e in diag["events"] if e["stage"]==stage and e["id"] not in used]
            if candidates and len(chosen)<12:
                e=candidates[0]
                if real:
                    # Cover the represented conditions and show empty-image false positives.
                    e=min(candidates,key=lambda c: (
                        stage=="background" and bool(lookup[c["id"]]["boxes"]),
                        lookup[c["id"]]["group"] in groups))
                    groups.add(lookup[e["id"]]["group"])
                used.add(e["id"])
                chosen.append(e)
    if len(chosen)<8:
        for e in diag["events"]:
            if e not in chosen:
                chosen.append(e)
                if len(chosen)>=8:
                    break
    if len(chosen)<8:
        for e in diag["hard_hits"]:
            if e["id"] not in used:
                chosen.append(e)
                used.add(e["id"])
                if len(chosen)>=8:
                    break
    path.mkdir(parents=True,exist_ok=True)
    for idx,e in enumerate(chosen,1):
        row=lookup[e["id"]]
        im=Image.fromarray(gray(row)).convert("RGB")
        orig_w,orig_h=im.size
        if real:
            im.thumbnail((850,540),Image.Resampling.LANCZOS)
        x_scale,y_scale=im.width/orig_w,im.height/orig_h
        draw=ImageDraw.Draw(im)
        for box,color in [(e.get("target"),"lime"),(e.get("box"),"red"),((e.get("example") or {}).get("box"),"orange"),((e.get("overlapping_kept") or {}).get("box"),"deepskyblue")]:
            if box is not None:
                x1,y1,x2,y2=box
                left,top=round(x1*x_scale),round(y1*y_scale)
                right=max(left,round(x2*x_scale)-1)
                bottom=max(top,round(y2*y_scale)-1)
                width=min(4,max(1,(min(right-left,bottom-top)+1)//3)) if real else 2
                draw.rectangle((left,top,right,bottom),outline=color,width=width)
        if not real:
            im.thumbnail((850,540))
            if im.width<250 and im.height<200:
                im=im.resize((im.width*2,im.height*2),Image.Resampling.NEAREST)
        name=f"error_{idx:02d}.png"
        im.save(path/name)
        e=dict(e)
        e["file"]=name
        chosen[idx-1]=e
    dump(path/"examples.json",chosen)


def close_cars(row):
    b=row["boxes"]
    for j,a in enumerate(b):
        for c in b[:j]:
            h=min(a[3]-a[1],c[3]-c[1])
            if min(a[3],c[3])-max(a[1],c[1]) < .3*h:
                continue
            gap=max(0,a[0]-c[2],c[0]-a[2])
            if gap<=.5*min(a[2]-a[0],c[2]-c[0]):
                return True
    return False


def evaluate(rows, dataset, cfg, *, real=False, methods=METHODS):
    target=OUT/dataset
    target.mkdir(parents=True,exist_ok=True)
    cuts=cfg["thresholds"]
    search=cfg["search"]
    metrics,groups,pr,extensions={},{},{},{}
    if not real:
        # Fixed comparison models are reproduced from the training split before scoring any scene.
        training_rows = manifest("train")
        if "template" in methods:
            parts = train("parts", training_rows, seed=cfg["seed"])
        if "main" in methods:
            before_model = train("no_mining", training_rows, method="main", mine=False, seed=cfg["seed"])
    by_id={r["id"]:r for r in rows}
    for name in methods:
        print("Evaluating",dataset,name,flush=True)
        model=get_model(name)
        raw=scan(rows,model,search,real=real)
        pred,t=post(raw,search)
        cut=cuts[name]
        metrics[name]=report(rows,pred,t,cut)
        serialize_predictions(target/(name+"_predictions.json"),rows,pred,t)
        groups[name]={g:report([r for r in rows if r.get("group")==g],pred,t,cut)
                      for g in sorted({r.get("group") for r in rows if r.get("group") is not None})}
        pr[name]=pred
        if name=="main":
            diag=diagnose(rows,pred,raw,cut)
            dump(target/"errors.json",diag)
            example_images(rows,diag,target/"examples")
            if not real:
                # No NMS contrast holds model and score threshold fixed.
                un,ut=post(raw,search,suppress=False)
                no_nms=report(rows,un,ut,cut)
                # Directly count duplicates in retained high-score predictions; no need to rank low-scoring windows again.
                at_cut={i:(b[s>=cut],s[s>=cut]) for i,(b,s) in un.items()}
                no_counts=diagnose(rows,at_cut,raw,cut)["counts"]
                dump(target/"nms.json",{"before":no_nms,"after":metrics[name],"before_errors":no_counts,"after_errors":diag["counts"]})
                vote,vt=post(raw,search,vote=True)
                close=[r for r in rows if close_cars(r)]
                extensions["box_voting"]={"standard":metrics[name],"voted":report(rows,vote,vt,cut),
                  "close_standard":report(close,pred,t,cut),"close_voted":report(close,vote,vt,cut),
                  "close_image_ids":[r["id"] for r in close]}
        if (not real) and name=="template":
            ext={}
            for detector in ("template","parts"):
                local = model if detector == "template" else parts
                for occ in (False,True):
                    if not occ and detector=="template":
                        ext["template_clean"]=metrics[name]
                        continue
                    r=scan(rows,local,search,occlude=occ)
                    pp,tt=post(r,search)
                    ext[detector+("_occluded" if occ else "_clean")]=report(rows,pp,tt,cuts[detector])
            extensions["occlusion"]=ext
        dump(target/"metrics.json",metrics)
    if not real and "main" in methods:
        raw=scan(rows,before_model,search)
        pred,t=post(raw,search)
        cut=cuts["no_mining"]
        nm=report(rows,pred,t,cut)
        before=diagnose(rows,pred,raw,cut)
        after=load(target/"errors.json")
        changed={"newly_detected":[],"new_misses":[]}
        for i in by_id:
            old=set(before["matched_indices"][i])
            new=set(after["matched_indices"][i])
            changed["newly_detected"] += [[i,j] for j in sorted(new-old)]
            changed["new_misses"] += [[i,j] for j in sorted(old-new)]
        dump(target/"mining.json",dict(before=nm,after=metrics["main"],
            before_at_main_threshold=report(rows,pred,t,cuts["main"]),
            before_errors=before["counts"],after_errors=after["counts"],**changed))
        serialize_predictions(target/"no_mining_predictions.json",rows,pred,t)
        dump(target/"extensions.json",extensions)
    dump(target/"groups.json",groups)
    curves(rows,pr,target/"pr.png")
    detection_examples(rows,pr,cuts,target/"detections.png")
    return metrics


def env():
    import PIL, os
    return dict(python=sys.version.split()[0],platform=platform.platform(),processor=platform.processor(),
      numpy=np.__version__,opencv=cv2.__version__,matplotlib=matplotlib.__version__,pillow=PIL.__version__,
      cpu_threads=os.cpu_count(),opencv_threads=cv2.getNumThreads())


def main_cli():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["baseline","tune","public","all","real","predict","rescore"])
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--method",choices=METHODS,default="main")
    parser.add_argument("--image",type=Path)
    parser.add_argument("--predictions",type=Path)
    parser.add_argument("--real-size",action="store_true",help="Use the frozen 640 px long-edge preprocessing.")
    args=parser.parse_args()
    if args.stage in ("all","baseline"):
        baseline()
    if args.stage in ("all","tune"):
        tune()
    if args.stage in ("all","public"):
        cfg=load(CONFIG)
        if cfg["sha256"]!=split_fingerprints():
            parser.error("The detector source or a split manifest changed after validation. Run all to rebuild.")
        evaluate(manifest("public_test"),"public_test",cfg)
        dump(OUT/"summary.json", {
            "environment": env(),
            "public_test": "public_test/metrics.json",
            "public_validation": "validation/metrics.json",
            "config": "../configs/config.json",
        })
    if args.stage=="real":
        if not args.manifest:
            parser.error("real requires --manifest")
        if args.manifest.resolve()==(REAL/"manifest.json").resolve():
            from real_data import validate
            validate()
        rows=load(args.manifest)
        if not rows:
            parser.error("no real scenes")
        evaluate(rows,"real",load(CONFIG),real=True)
    if args.stage=="predict":
        if not args.image:
            parser.error("predict requires --image")
        row=dict(id=args.image.stem,path=str(image_path(args.image) if not args.image.is_file() else args.image.resolve()))
        cfg=load(CONFIG)
        p,t=post(scan([row],get_model(args.method),cfg["search"],real=args.real_size),cfg["search"])
        b,s=p[row["id"]]
        keep=s>=cfg["thresholds"][args.method]
        print(json.dumps(dict(id=row["id"], boxes=b[keep].tolist(),scores=s[keep].tolist(),ms=t[row["id"]])))
    if args.stage=="rescore":
        if not args.manifest or not args.predictions:
            parser.error("rescore requires --manifest and --predictions")
        rows=load(args.manifest)
        records=load(args.predictions)
        p={v["id"]:(v["boxes"],v["scores"]) for v in records}
        if set(p)!={r["id"] for r in rows}:
            parser.error("manifest image IDs differ from prediction IDs")
        cut=load(CONFIG)["thresholds"][args.method]
        print(json.dumps(measure(rows,p,cut)[0],indent=2))


if __name__=="__main__":
    main_cli()
