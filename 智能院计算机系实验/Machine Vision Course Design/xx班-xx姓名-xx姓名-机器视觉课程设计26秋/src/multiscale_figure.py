"""根据已保存的测试预测绘制尺度对照图与全分数 PR 曲线。"""
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image, ImageOps

from evaluation import measure, rank_matches
from project_paths import ROOT


def index_records(path):
    return {item["id"]: item for item in json.loads(path.read_text(encoding="utf-8"))}


def pr_figure(multi, choices):
    balanced, recall = choices["balanced"], choices["recall"]
    if any(balanced[key] != recall[key] for key in ("model", "views")):
        raise ValueError("The two thresholds must share a model and search views to use one PR curve.")
    datasets = [("public_test", "UIUC 公开测试集", "data/public/public_test.json"),
                ("real", "校园实拍测试集", "data/real_data/manifest.json")]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), sharey=True)
    for ax, (split, title, manifest) in zip(axes, datasets):
        rows = list(index_records(ROOT / manifest).values())
        variants = [("原方案 640 px", ROOT / f"results/{split}/main_predictions.json", "#5b6572", "--"),
                    ("输入尺度 224 px", ROOT / f"results/scale_normalization/{split}_predictions.json", "#b8660f", "-."),
                    ("双尺度", multi / f"balanced_{split}_predictions.json", "#006fa8", "-")]
        for label, path, color, linestyle in variants:
            records = index_records(path)
            predictions = {i: (r["boxes"], r["scores"]) for i, r in records.items()}
            ranked = rank_matches(rows, predictions)
            metrics, x, y = measure(rows, predictions, balanced["threshold"], ranked)
            if len(x):
                ax.step(np.r_[0, x], np.r_[y[0], y], where="post", color=color, linestyle=linestyle,
                        linewidth=1.5, label=f"{label}  (AP {metrics['ap50']:.3f})")
            if label == "双尺度":
                for choice, name, marker in [(balanced, "F1 优先", "o"), (recall, "召回优先", "D")]:
                    threshold = choice["threshold"]
                    point = measure(rows, predictions, threshold, ranked)[0]
                    ax.scatter(point["recall"], point["precision"], marker=marker, s=65, zorder=5,
                               facecolor="white" if marker == "o" else color, edgecolor=color,
                               linewidth=1.8, label=f"{name}  (阈值 {threshold:g})")
        ax.set_title(f"{title}（{len(rows)} 张）", fontsize=14, pad=9)
        ax.set(xlabel="召回率", xlim=(-.015, 1.015), ylim=(-.018, 1.025),
               xticks=np.arange(0, 1.01, .2), yticks=np.arange(0, 1.01, .2))
        ax.grid(color="#dce0e3", linewidth=.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower left" if split == "public_test" else "upper right",
                  framealpha=.94, edgecolor="none", fontsize=10)
    axes[0].set_ylabel("精确率")
    fig.tight_layout(w_pad=3)
    fig.savefig(multi / "pr.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    real = ROOT / "results/real"
    scaled = ROOT / "results/scale_normalization"
    multi = ROOT / "results/multiscale"
    configs = ROOT / "configs"
    ref = json.loads((configs / "config.json").read_text(encoding="utf-8"))
    cap = json.loads((configs / "scale_normalization.json").read_text(encoding="utf-8"))
    choices = json.loads((configs / "multiscale.json").read_text(encoding="utf-8"))["choices"]
    methods = [(f"原方案 · {ref['real_long_edge']} px", ref["thresholds"]["main"], real / "main_predictions.json"),
               (f"输入尺度调整 · {cap['cap']} px", cap["threshold"], scaled / "real_predictions.json"),
               ("验证集 F1 优先方案", choices["balanced"]["threshold"], multi / "balanced_real_predictions.json")]
    truth = index_records(ROOT / "data/real_data/manifest.json")
    styles = [("#24bc78", "-", "人工标注"), ("#0087e0", "--", "正确匹配的预测"), ("#e66b00", ":", "误检")]
    system_fonts = font_manager.get_font_names()
    fonts = [f for f in ("Times New Roman", "Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans") if f in system_fonts]
    with plt.rc_context({"font.family": fonts}):
        fig, axes = plt.subplots(2, 3, figsize=(13.6, 7.5))
        for col, (title, threshold, path) in enumerate(methods):
            records = index_records(path)
            for i, image_id in enumerate(("scale/scale3.jpg", "background/background1.jpg")):
                row = truth[image_id]
                with Image.open(ROOT / row["path"]) as src:
                    image = ImageOps.exif_transpose(src).convert("RGB")
                record = records[image_id]
                boxes, scores = record["boxes"], record["scores"]
                ranked, flags, assignments = rank_matches([row], {image_id: (boxes, scores)})
                outlines = [(box, 0) for box in row["boxes"]]
                tp = fp = 0
                for score, matched, (_, k, _) in zip(ranked, flags, assignments):
                    if score < threshold:
                        break
                    outlines.append((boxes[k], 1 if matched else 2))
                    tp += int(matched)
                    fp += int(not matched)

                ax = axes[i, col]
                ax.imshow(image, extent=(0, image.width, image.height, 0))
                for (x1, y1, x2, y2), kind in outlines:
                    color, linestyle, _ = styles[kind]
                    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                           edgecolor=color, linestyle=linestyle, linewidth=1.8))
                ax.set(xticks=[], yticks=[])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if i == 0:
                    ax.set_title(title, fontsize=14)
                ax.set_xlabel(f"{image_id.split('/')[-1]}　命中 {tp}/{len(row['boxes'])}　误检 {fp}", fontsize=11)

        handles = [Line2D([0], [0], color=c, linestyle=s, linewidth=2.4, label=n) for c, s, n in styles]
        fig.legend(handles=handles, loc="lower center", frameon=False, ncol=3, fontsize=12)
        fig.subplots_adjust(left=.012, right=.988, top=.94, bottom=.115, wspace=.055, hspace=.21)
        fig.savefig(multi / "comparison.png", dpi=155, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        pr_figure(multi, choices)


if __name__ == "__main__":
    main()
