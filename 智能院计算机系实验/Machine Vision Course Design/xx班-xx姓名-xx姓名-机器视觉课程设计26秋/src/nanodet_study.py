"""冻结的 NanoDet-Plus 参照模型。不做微调，在 scene_val 上选取汽车类的判别阈值。
模型与解码参考：https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet
本适配器按形状配对输出，只保留 car 类别通道，并使用本项目的 NMS 与 IoU 评价。
"""
import argparse
import hashlib
import time
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.special import softmax

from run_experiments import (OUT, ROOT, PUBLIC, REAL, best_cut, dump, image_path, load,
    manifest, nms, rank_matches, report, serialize_predictions)
from project_paths import CACHE
from scale_normalization import primary_hits
from multiscale_experiment import save_table

MODEL = CACHE / "object_detection_nanodet_2022nov.onnx"
URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/object_detection_nanodet/" + MODEL.name
SHA = "4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186"
OUTPUT = OUT / "nanodet"
PARAM = ROOT / "configs/nanodet.json"
SIDE, CAR, NMS_IOU, MAX_KEEP = 416, 2, .5, 100


def get_net(fetch):
    if fetch and not MODEL.is_file():
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=90) as stream:
            data = stream.read()
        if hashlib.sha256(data).hexdigest() != SHA:
            raise ValueError("Downloaded model does not match published LFS hash")
        MODEL.write_bytes(data)
    if not MODEL.exists():
        raise FileNotFoundError("Run select --fetch to cache " + MODEL.name)
    data = MODEL.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Incorrect NanoDet weights")
    net = cv2.dnn.readNetFromONNX(np.frombuffer(data, np.uint8))
    net.setInput(np.zeros((1, 3, SIDE, SIDE), np.float32))
    net.forward(net.getUnconnectedOutLayersNames())  # warm-up, excluded from all timings
    return net


def infer(net, row):
    with Image.open(image_path(row["path"])) as f:
        rgb = np.array(ImageOps.exif_transpose(f).convert("RGB"))
    return infer_rgb(net, rgb)


def infer_rgb(net, rgb):
    h, w = rgb.shape[:2]
    r = SIDE / max(w, h)
    nw, nh = round(w*r), round(h*r)
    dx, dy = (SIDE-nw)//2, (SIDE-nh)//2
    pad = np.zeros((SIDE, SIDE, 3), dtype=np.float32)
    pad[dy:dy+nh, dx:dx+nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    pad -= (103.53, 116.28, 123.675)
    pad /= (57.375, 57.12, 58.395)
    net.setInput(cv2.dnn.blobFromImage(pad))
    # OpenCV releases can return all class tensors first, or alternate class and box.
    tensors = {out.shape[1:]: out[0] for out in net.forward(net.getUnconnectedOutLayersNames())}
    if len(tensors) != 6:
        raise ValueError("Unexpected NanoDet graph")
    boxes, scores = [], []
    for stride in (8, 16, 32):
        side = SIDE // stride
        count = side**2
        s = tensors[(count, 80)][:, CAR]
        logits = tensors[(count, 32)].reshape(count, 4, 8)
        distances = (softmax(logits, axis=-1) @ np.arange(8)) * stride
        gy, gx = np.divmod(np.arange(count), side)
        centers = np.column_stack([gx, gy])*stride + (stride-1)*.5
        xyxy = np.hstack((centers-distances[:, :2], centers+distances[:, 2:]))
        xyxy -= (dx, dy, dx, dy)
        xyxy *= (w/nw, h/nh, w/nw, h/nh)
        xyxy = np.clip(xyxy, 0, [w,h,w,h])
        ok = np.all(xyxy[:, 2:] > xyxy[:, :2], axis=1)
        boxes.append(xyxy[ok])
        scores.append(s[ok])
    b, s = np.vstack(boxes), np.concatenate(scores)
    keep = nms(b, s, NMS_IOU)[:MAX_KEEP]
    return b[keep], s[keep]


def predict(rows, net, split):
    pred, times = {}, {}
    for row in rows:
        start = time.perf_counter()
        pred[row["id"]] = infer(net, row)
        times[row["id"]] = (time.perf_counter()-start)*1000
    serialize_predictions(OUTPUT / (split+"_predictions.json"), rows, pred, times)
    return pred, times


def settings():
    return dict(url=URL, sha256=SHA, side=SIDE, class_index=CAR, nms=NMS_IOU, max_detections=MAX_KEEP,
                pretrained="OpenCV Zoo NanoDet-Plus-m 1.5x, COCO, frozen",
                scene_val_sha256=hashlib.sha256((PUBLIC/"scene_val.json").read_bytes()).hexdigest())


def select(net):
    rows = manifest("scene_val")
    pred, times = predict(rows, net, "scene_val")
    ranks = rank_matches(rows, pred)
    cut = best_cut(rows, ranks)
    result = report(rows, pred, times, cut, ranks)
    dump(PARAM, dict(settings=settings(), threshold=cut, selected_by="best scene_val F1, highest threshold on ties"))
    dump(OUTPUT/"validation.json", result)
    print(result)


def evaluate(net):
    cfg = load(PARAM)
    if cfg["settings"] != settings():
        raise ValueError("Settings/validation changed. Run select again")
    cut = cfg["threshold"]
    table = []
    for split, rows in (("public_test", manifest("public_test")), ("real", load(REAL/"manifest.json"))):
        pred, times = predict(rows, net, split)
        for group in ["all"] + sorted(set(r["group"] for r in rows)):
            sub = rows if group == "all" else [r for r in rows if r["group"] == group]
            ranks = rank_matches(sub, pred)
            line = dict(split=split, group=group, **report(sub, pred, times, cut, ranks))
            line["primary_objects"], line["primary_tp"] = primary_hits(sub, ranks, cut)
            table.append(line)
            if group == "all":
                print(line)
    save_table(OUTPUT/"evaluation.csv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("select","evaluate"))
    parser.add_argument("--fetch", action="store_true", help="Cache verified weights outside the submission")
    args = parser.parse_args()
    (select if args.task == "select" else evaluate)(get_net(args.fetch))


