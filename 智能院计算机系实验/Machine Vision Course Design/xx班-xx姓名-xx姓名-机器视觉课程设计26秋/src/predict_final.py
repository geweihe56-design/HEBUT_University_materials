"""对任意照片运行一种冻结检测器。JSON 坐标以 EXIF 转正后的输入为准。"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from run_experiments import CONFIG, ROOT, load
from traditional_tune import dual, fingerprint, FROZEN, get_detector, SceneSearch
from nanodet_tune import CFG, fingerprints, merge, tiled
from nanodet_study import get_net, infer_rgb, PARAM


def predict(image, method, fetch=False):
    if method in ("balanced", "recall"):
        config=load(FROZEN)
        if config["sha256"]!=fingerprint():
            raise ValueError("Check the frozen traditional detector")
        choice=config["choices"][method]
        engine=SceneSearch(np.asarray(image.convert("L")),get_detector("augmented"),load(CONFIG))
        b,s=dual(engine,choice)
        cut=choice["threshold"]
    else:
        net=get_net(fetch)
        rgb=np.asarray(image)
        b,s=infer_rgb(net,rgb)
        cut=load(PARAM)["threshold"]
        if method!="nano":
            config=load(CFG)
            if config["sha256"]!=fingerprints():
                raise ValueError("Check NanoDet tuning settings")
            choice=config["choices"][method]
            b,s=merge(tiled(net,rgb,(b,s),choice["grid"]),choice["ratio"],choice["nms"])
            cut=choice["cut"]
    return dict(method=method,threshold=cut,boxes=b[s>=cut].tolist(),scores=s[s>=cut].tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path)
    p.add_argument("--method",choices=("balanced","recall","nano","f1","f2"),default="recall")
    p.add_argument("--fetch",action="store_true",help="Download verified OpenCV weights if needed")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    with Image.open(args.image) as im:
        image=ImageOps.exif_transpose(im).convert("RGB")
    result=predict(image,args.method,args.fetch)
    if args.output:
        original=ROOT/"data/real_data/images"
        if args.output.resolve()==args.image.resolve() or args.output.resolve().is_relative_to(original.resolve()):
            raise ValueError("Output must be outside original photos")
        args.output.parent.mkdir(exist_ok=True,parents=True)
        d=ImageDraw.Draw(image)
        for box in result["boxes"]:
            d.rectangle(box,outline="#00e5a8",width=max(2,image.width//300))
        image.save(args.output)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()

