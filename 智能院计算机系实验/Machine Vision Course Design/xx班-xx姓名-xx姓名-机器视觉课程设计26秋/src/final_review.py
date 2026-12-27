"""生成配对 PR 曲线、逐图诊断与图像相似度复核清单。"""
from itertools import combinations

import cv2
import numpy as np

from run_experiments import ROOT, OUT, REAL, gray, load, manifest, measure, plt, rank_matches
from visible_study import load_predictions, labels
from multiscale_experiment import save_table

DEST = OUT/"nanodet_tune"


def similarity(rows):
    vectors = []
    for row in rows:
        patch=cv2.resize(gray(row),(64,40),interpolation=cv2.INTER_AREA).astype(float)
        patch -= patch.mean()
        vectors.append(patch/max(np.linalg.norm(patch),1e-10))
    v=np.stack(vectors)
    a=v.reshape(len(v),-1)
    scores=a@a.T
    reverse=a@v[:,:,::-1].reshape(len(v),-1).T
    records=[dict(photo1=rows[i]["id"],photo2=rows[j]["id"],
                  max_correlation=max(scores[i,j],reverse[i,j]),flipped=reverse[i,j]>scores[i,j])
             for i,j in combinations(range(len(v)),2)]
    records.sort(key=lambda d:-d["max_correlation"])
    save_table(OUT/"real/similarity_top10.csv",records[:10])
    print("Compared",len(records),"pairs",records[0])


def variants(split):
    base=load(ROOT/"configs/nanodet.json")
    yield "NanoDet", OUT/f"nanodet/{split}_predictions.json",base["threshold"]
    cfg=load(ROOT/"configs/nanodet_tune.json")["choices"]
    for mode in ("f1","f2"):
        source=mode if any(cfg[mode][k]!=cfg["f1"][k] for k in ("grid","nms","ratio")) else "f1"
        yield "Tiles "+mode.upper(),DEST/f"{source}_{split}_predictions.json",cfg[mode]["cut"]
    traditional=load(ROOT/"configs/traditional_tune.json")["choices"]
    for mode in ("balanced","recall"):
        yield "HOG "+mode, OUT/f"traditional_tune/{mode}_{split}_predictions.json",traditional[mode]["threshold"]


def main():
    real=load(REAL/"manifest.json")
    similarity(real)
    rows_by_id = {r["id"]:dict(photo=r["id"],group=r["group"],targets=len(r["boxes"])) for r in real}
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":9}):
        fig,axes=plt.subplots(1,3,figsize=(12,3.6),layout="constrained")
        for ax,rows,title in zip(axes,(manifest("public_test"),labels("public_test")[1],real),
                                  ("UIUC · windows","UIUC · visible bodies","Campus · visible bodies")):
            split="real" if rows is real else "public_test"
            for (name,path,cut),color,marker in zip(variants(split),["#c54e25","#116992","#116992"],["o","o","x"]):
                pred,_=load_predictions(path)
                m,x,y=measure(rows,pred,cut)
                if name!="Tiles F2":
                    ax.step(np.r_[0,x],np.r_[y[0],y],where="post",color=color,lw=1.45)
                ax.scatter(m["recall"],m["precision"],label=f"{name}   F1 {m['f1']:.3f}",
                           marker=marker,c=color,s=29,zorder=5)
            ax.set(xlim=(-.02,1.02),ylim=(-.02,1.035),xlabel="Recall",ylabel="Precision")
            ax.set_title(title,loc="left",weight="bold")
            ax.grid(alpha=.15)
            ax.spines[["right","top"]].set_visible(False)
            ax.legend(frameon=False,loc="upper right",fontsize=8)
        fig.savefig(DEST/"pr.png",dpi=160)
        plt.close(fig)
    for name,path,cut in variants("real"):
        pred,_=load_predictions(path)
        for row in real:
            ident=row["id"]
            scores,flags,events=rank_matches([row],pred)
            hits=[j for s,(_,_,j) in zip(scores,events) if s>=cut and j>=0]
            stats=rows_by_id[ident]
            stats[name+"_tp"]=len(hits)
            stats[name+"_fp"]=int((scores>=cut).sum())-len(hits)
            stats[name+"_fn"]=len(row["boxes"])-len(hits)
            stats[name+"_hit_ids"]=" ".join(str(j+1) for j in sorted(hits))
            areas=[(r-l)*(b-t) for l,t,r,b in row["boxes"]]
            stats[name+"_primary"]=int(np.argmax(areas) in hits) if areas else ""
    save_table(DEST/"per_photo.csv",list(rows_by_id.values()))


if __name__=="__main__":
    main()

