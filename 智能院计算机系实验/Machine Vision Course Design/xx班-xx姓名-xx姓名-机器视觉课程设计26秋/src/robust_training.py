"""不使用测试数据，训练增强版的 UIUC HOG + 空间灰度候选模型。"""
import hashlib
import json
import os
import pickle
import tempfile
from pathlib import Path

import cv2
import numpy as np

from run_experiments import classification, fit_detector, gray, load, manifest, ROOT, CONFIG


OUTPUT = ROOT / "results/multiscale/robust_main.pkl"
SEED = 260112


def perturb(image, donor, rng, occlude):
    """对位置和亮度做抖动；可选地插入一条窄的背景竖条。"""
    h, w = image.shape
    transform = np.array([[rng.uniform(.90, 1.12), rng.uniform(-.18, .18)],
                          [rng.uniform(-.045, .045), rng.uniform(.90, 1.12)]])
    center = np.array([(w-1)/2, (h-1)/2])
    offset = center - transform @ center + rng.uniform(-1, 1, 2) * [.03*w, .05*h]
    patch = cv2.warpAffine(image, np.column_stack([transform, offset]), (w, h),
                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    gamma, gain, bias = rng.uniform(.65, 1.55), rng.uniform(.8, 1.18), rng.uniform(-13, 13)
    lut = np.clip(gain * 255 * (np.arange(256) / 255) ** gamma + bias, 0, 255)
    patch = cv2.LUT(patch, lut.round().astype(np.uint8))
    if occlude:
        sw = max(1, round(w * rng.uniform(.05, .12)))
        sh = max(1, round(h * rng.uniform(.55, 1.0)))
        x, y = rng.integers(w-sw+1), rng.integers(h-sh+1)
        background = cv2.resize(donor, (w, h), interpolation=cv2.INTER_LINEAR)
        patch[y:y+sh, x:x+sw] = background[y:y+sh, x:x+sw]
    return patch


def main():
    rows = manifest("train")
    config = load(CONFIG)
    train_hash = hashlib.sha256((ROOT / "data/public/train.json").read_bytes()).hexdigest()
    if train_hash != config["sha256"]["public/train.json"]:
        raise RuntimeError("Training manifest differs from the original frozen split.")
    originals = [gray(row) for row in rows]
    labels = [row["label"] for row in rows]
    negatives = [image for image, label in zip(originals, labels) if label == 0]
    rng = np.random.default_rng(SEED)
    images = list(originals)
    augmented_labels = list(labels)
    for image, label in zip(originals, labels):
        for occlude in (False, True):
            donor = negatives[rng.integers(len(negatives))]
            images.append(perturb(image, donor, rng, occlude))
            augmented_labels.append(label)
    model = fit_detector("main", images, augmented_labels, seed=SEED, hard_per_image=2)
    model.info.update(original_positive=sum(labels), original_negative=len(negatives),
                      transformed_copies_per_patch=2, train_manifest_sha256=train_hash,
                      transformation="affine jitter and gamma for both copies; "
                                     "in the second, a 5-12% wide strip from a training background")
    OUTPUT.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=OUTPUT.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            pickle.dump(model, file, protocol=pickle.HIGHEST_PROTOCOL)
        except BaseException:
            file.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, OUTPUT)
    finally:
        temp.unlink(missing_ok=True)
    print("Saved", OUTPUT, flush=True)
    metrics = classification(model, manifest("patch_val"), rows)
    print(json.dumps(dict(training=model.info, held_out_patches=metrics), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
