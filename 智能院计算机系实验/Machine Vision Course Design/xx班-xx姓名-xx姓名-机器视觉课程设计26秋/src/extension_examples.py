"""重算并核验两项公开扩展，然后绘制三张报告用图。"""
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Rectangle, Patch

from run_experiments import (CONFIG, OUT, close_cars, fit_detector, get_model,
                             gray, ious, load, manifest, measure, plt, post,
                             rank_matches, report, scan, split_fingerprints)

HERE = OUT / "public_test"
GT, HIT, MISS = "#00deac", "#ff9725", "#f25274"
FONTS = font_manager.get_font_names()
CHINESE = next((n for n in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC")
                if n in FONTS), None)


def label(cn, en):
    return cn if CHINESE else en


def verify(result, archived):
    for key, expected in archived.items():
        if key == "ms_per_image":
            continue  # Timings depend on the current machine and load.
        if expected is None:
            if result[key] is not None:
                raise ValueError(f"Unexpected value of {key}")
        elif not np.isclose(result[key], expected, rtol=1e-7, atol=1e-9):
            raise ValueError(f"{key} changed: {result[key]} vs. {expected}")


def replay(rows, config):
    archive = load(HERE / "extensions.json")
    thresholds, cfg = config["thresholds"], config["search"]
    train = manifest("train")
    # In-memory reconstruction only. No training output goes to results/models.
    parts = fit_detector("parts", [gray(r) for r in train],
                         [r["label"] for r in train], seed=config["seed"])
    raw, pred, curves = {}, {}, {}
    for name, model in (("template", get_model("template")), ("parts", parts)):
        for masked in (False, True):
            key = name + ("_occluded" if masked else "_clean")
            raw[key] = scan(rows, model, cfg, occlude=masked)
            pred[key], times = post(raw[key], cfg)
            cut = thresholds[name]
            verify(report(rows, pred[key], times, cut), archive["occlusion"][key])
            curves[key] = measure(rows, pred[key], cut)
    close = [r for r in rows if close_cars(r)]
    voting = archive["box_voting"]
    if [r["id"] for r in close] != voting["close_image_ids"]:
        raise ValueError("Near-neighbor group changed")
    proposals = scan(rows, get_model("main"), cfg)
    cut = thresholds["main"]
    for key in ("standard", "voted"):
        pred[key], times = post(proposals, cfg, vote=(key == "voted"))
        verify(report(rows, pred[key], times, cut), voting[key])
        verify(report(close, pred[key], times, cut), voting["close_" + key])
        curves[key] = measure(rows, pred[key], cut)
    print("Verified all eight archived conditions (excluding time).")
    return raw, pred, curves


def outline(ax, box, color, style="-"):
    x, y, right, bottom = box
    ax.add_patch(Rectangle((x, y), right-x, bottom-y, edgecolor=color,
                           linestyle=style, linewidth=1.8, fill=False, clip_on=False))


def show(ax, image, gt, ratio):
    h, w = image.shape
    x1, y1, x2, y2 = np.asarray(gt).reshape(-1, 4).T
    # Crop for legibility *after* matching on the original full image.
    span = min(w, (x2.max()-x1.min()) * 1.34, h*ratio)
    cx = np.clip((x1.min()+x2.max())/2, span/2, w-span/2)
    cy = np.clip((y1.min()+y2.max())/2, span/ratio/2, h-span/ratio/2)
    ax.imshow(image, cmap="gray", vmin=0, vmax=255, extent=(0,w,h,0))
    ax.set_xlim(cx-span/2, cx+span/2)
    ax.set_ylim(cy+span/ratio/2, cy-span/ratio/2)
    ax.set_axis_off()
    for box in gt:
        outline(ax, box, GT)


def legend(fig, entries):
    patches = [Patch(fill=False, edgecolor=c, linestyle=ls, linewidth=1.9, label=t)
               for c, ls, t in entries]
    fig.legend(handles=patches, loc="lower center", ncol=len(entries), fontsize=11,
               handlelength=2.5, frameon=False)


def get_window(record, gt):
    boxes, scores, _ = record
    overlap = ious(gt, boxes)
    j = np.where(overlap >= .5, scores, -np.inf).argmax()
    if overlap[j] < .5:
        raise ValueError("Expected a qualifying candidate")
    return boxes[j], scores[j], overlap[j]


def occlusion_figure(by_id, raw, pred, cuts):
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 5.5))
    fig.subplots_adjust(left=.02, right=.98, top=.915, bottom=.16, hspace=.45, wspace=.045)
    for axes_row, key in zip(axes, ("m2", "m63")):
        row = by_id[key]
        gt, = row["boxes"]
        clean = gray(row)
        masked = clean.copy()
        x1,y1,x2,y2 = gt
        masked[round(y1):round(y2), round(x1+.35*(x2-x1)):round(x1+.65*(x2-x1))] = 128
        show(axes_row[0], clean, [gt], 2.05)
        axes_row[0].set_title(key + label("   原图", "   Original"), fontsize=12)
        original = []
        for ax, model, title in zip(axes_row[1:], ("template", "parts"),
               (label("遮挡后完整模板", "Masked, whole"), label("遮挡后局部模板", "Masked, parts"))):
            show(ax, masked, [gt], 2.05)
            original.append(get_window(raw[model+"_clean"][key], gt)[1])
            tag = model+"_occluded"
            box, score, overlap = get_window(raw[tag][key], gt)
            hit = measure([row], pred[tag], cuts[model])[0]["tp"] > 0
            if hit != (score >= cuts[model]):
                raise ValueError("Additional suppression or assignment error in example")
            outline(ax, box, HIT if hit else MISS, "--")
            result = label("命中", "Hit") if hit else label("漏检", "Miss")
            ax.set_title(f"{title}   {result}", fontsize=12)
            ax.text(.5, -.075, label("得分", "Score") + f" {score:.3f}     IoU {overlap:.3f}",
                    va="top", ha="center", transform=ax.transAxes, fontsize=11)
            print(f"{key} {model}: clean={original[-1]:.4f} masked={score:.4f} "
                  f"IoU={overlap:.4f} threshold={cuts[model]:.4f} {result}")
        axes_row[0].text(.5, -.075, label("完整", "Whole") + f" {original[0]:.3f}    " +
                          label("局部", "Parts") + f" {original[1]:.3f}",
                          va="top", ha="center", transform=axes_row[0].transAxes, fontsize=11)
    legend(fig, [(GT, "-", label("标注", "Ground truth")),
                 (HIT, "--", label("过阈值候选", "Above cut")),
                 (MISS, "--", label("未过阈值候选", "Below cut"))])
    fig.savefig(HERE / "extension_examples.png", dpi=190, bbox_inches="tight", pad_inches=.06)
    plt.close(fig)


def voting_figure(by_id, pred, cut):
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.45))
    fig.subplots_adjust(left=.02, right=.98, top=.92, bottom=.14, hspace=.43, wspace=.045)
    for axes_row, key in zip(axes, ("m107", "m100")):
        row = by_id[key]
        for ax, mode, title in zip(axes_row, ("standard", "voted"),
                  (label("投票前", "Before voting"), label("投票后", "After voting"))):
            boxes, scores = pred[mode][key]
            ranked, flags, assignments = rank_matches([row], pred[mode])
            hits = {j:k for s, ok, (_,k,j) in zip(ranked, flags, assignments) if ok and s >= cut}
            if len(hits) != 2:
                raise ValueError("Expected two matched cars")
            show(ax, gray(row), row["boxes"], 2.15)
            result = []
            for j in sorted(hits, key=lambda idx: row["boxes"][idx][0]):
                k = hits[j]
                outline(ax, boxes[k], HIT, "--")
                result.append((scores[k], ious(boxes[k], [row["boxes"][j]])[0]))
            ax.set_title(f"{key}    {title}", fontsize=12)
            ax.text(.5, -.065, label("左车", "Left") + f"   IoU {result[0][1]:.3f}        " +
                    label("右车", "Right") + f"   IoU {result[1][1]:.3f}",
                    transform=ax.transAxes, ha="center", va="top", fontsize=11)
            print(key, mode, "left/right score and IoU", result)
    legend(fig, [(GT, "-", label("标注", "Ground truth")), (HIT, "--", label("命中框", "Matched box"))])
    fig.savefig(HERE / "extension_voting.png", dpi=190, bbox_inches="tight", pad_inches=.06)
    plt.close(fig)


def pr_figure(curves):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), layout="constrained")
    for ax, keys, labels, title in [
        (axes[0], ["template_clean", "parts_clean", "template_occluded", "parts_occluded"],
         [label("完整原图", "Whole, clean"), label("局部原图", "Parts, clean"),
          label("完整遮挡", "Whole, masked"), label("局部遮挡", "Parts, masked")],
         label("模板与受控遮挡", "Template matching")),
        (axes[1], ["standard", "voted"], [label("投票前", "Before"), label("投票后", "After")],
         label("邻窗投票", "Box voting"))]:
        for i, (key, name) in enumerate(zip(keys, labels)):
            stats, recall, precision = curves[key]
            color = ["#146587", "#b04a1c", "#257963", "#7951a0"][i]
            style = ("-", "-", "--", "--")[i] if len(keys)==4 else ("-", "--")[i]
            ax.step(np.r_[0., recall], np.r_[1., precision], where="post", color=color,
                    ls=style, lw=1.55, label=f"{name}   AP {stats['ap50']:.4f}")
            ax.scatter(stats["recall"], stats["precision"], s=75 if i==0 else 36,
                       color=color, edgecolor="white", linewidth=.7, zorder=5+i)
        ax.set(title=title, xlabel=label("召回率", "Recall"), ylabel=label("精确率", "Precision"),
               xlim=(-.01,1.01), ylim=(-.015,1.035))
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(alpha=.2)
        ax.legend(loc="upper right" if len(keys)==4 else "lower left", fontsize=10, frameon=False)
    fig.savefig(HERE / "extension_pr.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    cfg = load(CONFIG)
    if split_fingerprints() != cfg["sha256"]:
        raise ValueError("Detector or splits differ from the frozen experiment")
    rows = manifest("public_test")
    by_id = {r["id"]: r for r in rows}
    raw, pred, curves = replay(rows, cfg)
    with plt.rc_context({"font.family": CHINESE or "DejaVu Sans"}):
        occlusion_figure(by_id, raw, pred, cfg["thresholds"])
        voting_figure(by_id, pred, cfg["thresholds"]["main"])
        pr_figure(curves)
