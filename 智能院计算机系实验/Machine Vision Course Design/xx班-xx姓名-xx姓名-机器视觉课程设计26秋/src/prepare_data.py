"""获取并校验 UIUC 官方压缩包，重建固定划分的数据清单。"""

import argparse
import hashlib
import json
import random
import re
import tarfile
import urllib.request
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageOps

from patch_similarity import shifted_pairs
from project_paths import CACHE, PUBLIC as OUTPUT, image_path, public_reference

URL = "https://cogcomp.seas.upenn.edu/Data/Car/CarData.tar.gz"
SHA256 = "d5769bff063ad77c933dab50d3a238886c8a0a3fda509d9b0fb0434d8c901480"
SEED = 260901


def json_write(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    archive = CACHE / "CarData.tar.gz"
    if not archive.exists():
        temporary = archive.with_suffix(".part")
        urllib.request.urlretrieve(URL, temporary)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != SHA256:
            raise ValueError("Downloaded UIUC file failed SHA-256 verification")
        temporary.replace(archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Wrong archive checksum: {archive}")
    with tarfile.open(archive) as tar:
        for f in tar.getmembers():
            if f.isfile() and f.name.endswith((".pgm", ".txt", ".java", ".class")):
                tar.extract(f, CACHE, filter="data")


def signature(image):
    small = image.resize((32, 16), Image.Resampling.BILINEAR)
    a = np.asarray(small, dtype=np.float32).ravel()
    a = a - a.mean()
    return a / max(np.linalg.norm(a), 1.0e-6)


class Groups:
    def __init__(self, keys):
        self.parent = {k: k for k in keys}

    def root(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def merge(self, i, j):
        a, b = sorted((self.root(i), self.root(j)))
        self.parent[b] = a


def near_groups(entries, cut):
    keys = [row["id"] for row in entries]
    groups = Groups(keys)
    features = []
    for row in entries:
        with Image.open(image_path(row["path"])) as im:
            features.append(signature(im))
    a = np.stack(features)
    mirror = a.reshape(-1, 16, 32)[:, :, ::-1].reshape(len(a), -1)
    near = np.maximum(a @ a.T, a @ mirror.T)
    for i, j in zip(*np.where(np.triu(near >= cut, k=1))):
        groups.merge(keys[i], keys[j])
    return groups, a


def scene_pool():
    rows = []
    for group, folder, ann, n_expected, count in (
        ("single", "TestImages", "trueLocations.txt", 170, 200),
        ("multi", "TestImages_Scale", "trueLocations_Scale.txt", 108, 139),
    ):
        lines = [
            line
            for line in (CACHE / "CarData" / ann).read_text().splitlines()
            if line.strip()
        ]
        assert len(lines) == n_expected
        n_boxes = 0
        for line in lines:
            idx, fields = line.split(":")
            path = CACHE / "CarData" / folder / f"test-{idx.strip()}.pgm"
            with Image.open(path) as im:
                w, h = im.size
            boxes = []
            for item in re.findall(r"\(([^)]+)\)", fields):
                values = list(map(int, item.strip().split(",")))
                y, x = values[:2]
                width = values[2] if len(values) == 3 else 100
                height = (width * 2) // 5
                boxes.append(
                    [max(0, x), max(0, y), min(w, x + width), min(h, y + height)]
                )
            n_boxes += len(boxes)
            rows.append(
                dict(
                    id=group[0] + str(int(idx)),
                    path=public_reference(path),
                    group=group,
                    width=w,
                    height=h,
                    boxes=boxes,
                )
            )
        assert n_boxes == count
    groups, _ = near_groups(rows, 0.92)
    for line in (
        (OUTPUT / "scene_groups.txt").read_text(encoding="utf-8-sig").splitlines()
    ):
        ids = line.partition("#")[0].split()
        for k in ids[1:]:
            groups.merge(ids[0], k)
    for r in rows:
        r["cluster"] = groups.root(r["id"])
    return rows


def choose_scenes(rows, rng):
    """在任何训练或调参之前确定划分；同一轮中每个簇至多抽取一张。"""
    used_clusters = set()
    out = {}
    for split, count in [("scene_val", 12), ("public_test", 30)]:
        chosen = []
        for scale in ["multi", "single"]:
            candidates = [
                r
                for r in rows
                if r["group"] == scale and r["cluster"] not in used_clusters
            ]
            rng.shuffle(candidates)
            seen, selected = set(), []
            for r in candidates:
                if r["cluster"] not in seen:
                    selected.append(r)
                    seen.add(r["cluster"])
                if len(selected) == count:
                    break
            if len(selected) != count:
                raise RuntimeError("Insufficient independent scenes")
            used_clusters.update(seen)
            chosen.extend(selected)
        out[split] = chosen
    return out


def split_patches(scene_splits, rng):
    rows = []
    for f in sorted((CACHE / "CarData/TrainImages").glob("*.pgm")):
        label = int(f.name.startswith("pos"))
        with Image.open(f) as im:
            w, h = im.size
        rows.append(
            dict(
                id=f.stem,
                path=public_reference(f),
                label=label,
                group="car" if label else "background",
                width=w,
                height=h,
            )
        )
    assert Counter(r["label"] for r in rows) == {1: 550, 0: 500}
    groups, signatures = near_groups(rows, 0.95)
    # UIUC has no published sequence/car identifiers. Keep adjacent five-file
    # batches intact, link cross-batch appearances, and retain every match.
    evidence = []
    for label in (0, 1):
        subset = [r for r in rows if r["label"] == label]
        prefix = "pos" if label else "neg"
        for row in subset:
            index = int(row["id"].split("-")[1])
            groups.merge(row["id"], f"{prefix}-{index // 5 * 5}")
        for left, right, score in shifted_pairs(subset, image_path, 0.90 if label else 0.91):
            groups.merge(left, right)
            evidence.append(
                dict(left=left, right=right, reason="shifted_NCC", score=score)
            )
    for line in (
        (OUTPUT / "patch_groups.txt").read_text(encoding="utf-8-sig").splitlines()
    ):
        ids = line.partition("#")[0].split()
        for item in ids[1:]:
            groups.merge(ids[0], item)
            evidence.append(
                dict(left=ids[0], right=item, reason="contact_sheet_review")
            )
    for row in rows:
        row["cluster"] = groups.root(row["id"])
    # Remove whole patch clusters matching official scene windows in either evaluation split.
    crops = []
    for split in scene_splits.values():
        for row in split:
            with Image.open(image_path(row["path"])) as im:
                for box in row["boxes"]:
                    region = im.crop(box)
                    crops.extend(
                        [signature(region), signature(ImageOps.mirror(region))]
                    )
    excluded_clusters = {
        rows[i]["cluster"]
        for i in np.where(np.max(signatures @ np.stack(crops).T, axis=1) >= 0.95)[0]
    }
    keep = [r for r in rows if r["cluster"] not in excluded_clusters]
    excluded = [r for r in rows if r["cluster"] in excluded_clusters]
    training, validation = [], []
    for label in [0, 1]:
        members = defaultdict(list)
        for row in keep:
            if row["label"] == label:
                members[row["cluster"]].append(row)
        cluster_ids = sorted(members)
        rng.shuffle(cluster_ids)
        target = round(sum(map(len, members.values())) * 0.2)
        assigned = 0
        for k in cluster_ids:
            bucket = members[k]
            if assigned + len(bucket) <= target:
                validation.extend(bucket)
                assigned += len(bucket)
            else:
                training.extend(bucket)
    assert not {r["cluster"] for r in training} & {r["cluster"] for r in validation}
    assigned = {
        r["id"]: name
        for name, subset in [
            ("train", training),
            ("patch_val", validation),
            ("patch_excluded", excluded),
        ]
        for r in subset
    }
    for e in evidence:
        if assigned[e["left"]] != assigned[e["right"]]:
            raise RuntimeError("Patch grouping failed")
        e["split"] = assigned[e["left"]]
    json_write(OUTPUT / "patch_group_audit.json", evidence)
    return {"train": training, "patch_val": validation, "patch_excluded": excluded}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch", action="store_true", help="Download/verify/unpack official data"
    )
    args = parser.parse_args()
    if args.fetch:
        fetch()
    OUTPUT.mkdir(exist_ok=True)
    rng = random.Random(SEED)
    scenes = choose_scenes(scene_pool(), rng)
    patches = split_patches(scenes, rng)
    stat = {}
    for key, rows in {**patches, **scenes}.items():
        rows.sort(key=lambda r: r["id"])
        stat[key] = {
            "images": len(rows),
            "groups": dict(Counter(r["group"] for r in rows)),
            "objects": sum(len(r["boxes"]) for r in rows)
            if key in scenes
            else sum(r["label"] for r in rows),
        }
        if key == "patch_excluded":
            stat[key]["ids"] = [r["id"] for r in rows]
        else:
            json_write(OUTPUT / (key + ".json"), rows)
    json_write(OUTPUT / "statistics.json", stat)
    print(json.dumps(stat, ensure_ascii=True))


if __name__ == "__main__":
    main()
