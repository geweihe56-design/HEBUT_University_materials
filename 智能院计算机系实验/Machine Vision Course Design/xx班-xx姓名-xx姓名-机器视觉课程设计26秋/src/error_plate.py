"""把最多 8 个选定的错误示例拼成一张报告用图。"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]


def make_plate(folder):
    directory = folder / "examples"
    examples = json.loads((directory / "examples.json").read_text(encoding="utf-8"))[:8]
    if not examples:
        return
    real = folder.name == "real"
    tile_w, tile_h = (600, 345) if real else (450, 224)
    header = 44 if real else 0
    plate = Image.new("RGB",(2*tile_w, header+((len(examples)+1)//2)*tile_h),"white")
    draw = ImageDraw.Draw(plate)
    try:
        font = ImageFont.truetype("times.ttf",22)
    except OSError:
        font = ImageFont.load_default(size=22)
    if real:
        x=12
        for label,color in (("Ground truth","lime"),("Final detection","red"),
                            ("Candidate","orange"),("Kept by NMS","deepskyblue")):
            draw.rectangle((x,10,x+31,29),outline=color,width=4)
            draw.text((x+39,5),label,fill="black",font=font)
            x+=round(draw.textlength(label,font=font))+66
    for i,event in enumerate(examples):
        x,y=(i%2)*tile_w,header+(i//2)*tile_h
        with Image.open(directory/event["file"]) as im:
            scale = min((tile_w-12)/im.width, (tile_h-38)/im.height)
            content=im.convert("RGB").resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.LANCZOS)
        plate.paste(content,(x+(tile_w-content.width)//2,y+31))
        identifier=event["id"]
        if real:
            filename=Path(identifier).stem
            identifier=filename if filename.startswith(Path(identifier).parent.name) else str(Path(identifier).with_suffix("")).replace("\\","/")
        text = f'({chr(97+i)})   {identifier}     {event["kind"]} / {event["stage"]}'
        draw.text((x+8,y+2),text,fill="black",font=font)
    plate.save(folder/"error_plate.png")


def make_primary_example(folder):
    """在同一张实拍场景中，对照标注面积最大的车与一辆较小的车。"""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    from PIL import ImageOps
    if __package__:
        from .evaluation import ious, rank_matches
    else:
        from evaluation import ious, rank_matches

    image_id = "scale/scale3.jpg"
    manifest = json.loads((ROOT / "data/real_data/manifest.json").read_text(encoding="utf-8"))
    row = next((item for item in manifest if item["id"] == image_id), None)
    if row is None or len(row["boxes"]) < 2:
        return
    records = json.loads((folder / "main_predictions.json").read_text(encoding="utf-8"))
    record = next(item for item in records if item["id"] == image_id)
    threshold = json.loads((ROOT / "configs/config.json").read_text(encoding="utf-8"))["thresholds"]["main"]
    boxes, scores = record["boxes"], record["scores"]
    ranked, flags, matches = rank_matches([row], {image_id: (boxes, scores)})
    hits = {gt: pred for score, flag, (_, pred, gt) in zip(ranked, flags, matches)
            if score >= threshold and flag}
    objects = row["boxes"]
    by_area = sorted(range(len(objects)), key=lambda i: (objects[i][2]-objects[i][0]) *
                     (objects[i][3]-objects[i][1]), reverse=True)
    primary = by_area[0]
    secondary = next((i for i in by_area[1:] if i in hits), by_area[1])
    x1, y1, x2, y2 = objects[secondary]
    pad_x, pad_y = .26*(x2-x1), .55*(y2-y1)
    with Image.open(ROOT / row["path"]) as original:
        photo = ImageOps.exif_transpose(original).convert("RGB")
    width, height = photo.size
    colors = {primary: "#1a9aff", secondary: "#14bb73"}
    predict_color = "#e67700"

    def outline(ax, box, color, style="-"):
        left, top, right, bottom = box
        ax.add_patch(Rectangle((left, top), right-left, bottom-top, fill=False,
                               linewidth=2, edgecolor=color, linestyle=style))

    available = set(font_manager.get_font_names())
    preferred = ("Times New Roman", "Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans")
    with plt.rc_context({"font.family": [f for f in preferred if f in available]}):
        fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.7), gridspec_kw={"width_ratios": [1.1, 1]})
        fig.subplots_adjust(left=.02, right=.98, top=.89, bottom=.15, wspace=.05)
        for ax in axes:
            ax.imshow(photo, extent=(0, width, height, 0))
            for obj in (primary, secondary):
                outline(ax, objects[obj], colors[obj])
                if obj in hits:
                    outline(ax, boxes[hits[obj]], predict_color, "--")
            ax.set_axis_off()
        axes[0].set_title("完整画面 · 主体车" + ("检出" if primary in hits else "漏检"), fontsize=14)
        axes[1].set_xlim(max(0, x1-pad_x), min(width, x2+pad_x))
        axes[1].set_ylim(min(height, y2+pad_y), max(0, y1-pad_y))
        detail = "远车漏检"
        if secondary in hits:
            overlap = ious(boxes[hits[secondary]], [objects[secondary]])[0]
            detail = f"远车检出（IoU = {overlap:.3f}）"
        axes[1].set_title("远车放大 · " + detail, fontsize=14)
        entries = [Patch(fill=False, edgecolor=color, linestyle=style, linewidth=2, label=name)
                   for name, color, style in (("主体车标注", colors[primary], "-"),
                                              ("远车标注", colors[secondary], "-"),
                                              ("与标注匹配的预测", predict_color, "--"))]
        fig.legend(handles=entries, loc="lower center", ncol=3, frameon=False, fontsize=12)
        fig.savefig(folder / "primary_example.png", dpi=160, facecolor="white", bbox_inches="tight")
        plt.close(fig)


def make_scale_comparison(folder):
    """在指定的两张原片上展示全部阈上窗口。"""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    from PIL import ImageOps
    if __package__:
        from .evaluation import rank_matches
    else:
        from evaluation import rank_matches

    def indexed(path):
        return {row["id"]: row for row in json.loads(path.read_text(encoding="utf-8-sig"))}

    truth = indexed(ROOT / "data/real_data/manifest.json")
    original = json.loads((ROOT / "configs/config.json").read_text(encoding="utf-8"))
    adjusted = json.loads((ROOT / "configs/scale_normalization.json").read_text(encoding="utf-8"))
    series = [(original["real_long_edge"], indexed(ROOT / "results/real/main_predictions.json")),
              (adjusted["cap"], indexed(folder / "real_predictions.json"))]
    examples = ["scale/scale3.jpg", "background/background1.jpg"]
    colors = ("#24bc78", "#0087e0", "#e66b00")
    styles = ("-", "--", ":")
    names = ("人工标注", "正确匹配的预测", "误检")
    fonts = font_manager.get_font_names()
    with plt.rc_context({"font.family": [f for f in ("Times New Roman", "Microsoft YaHei",
                                                       "Noto Sans CJK SC", "DejaVu Sans") if f in fonts]}):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7.6))
        for image_id, pair in zip(examples, axes):
            row = truth[image_id]
            with Image.open(ROOT / row["path"]) as source:
                photo = ImageOps.exif_transpose(source).convert("RGB")
            for ax, (cap, records) in zip(pair, series):
                prediction = records[image_id]
                boxes, scores = prediction["boxes"], prediction["scores"]
                ranked, flags, assignments = rank_matches([row], {image_id: (boxes, scores)})
                outlines = [(box, 0) for box in row["boxes"]]
                tp = fp = 0
                for score, matched, (_, index, _) in zip(ranked, flags, assignments):
                    if score < adjusted["threshold"]:
                        break
                    outlines.append((boxes[index], 1 if matched else 2))
                    tp += int(matched)
                    fp += int(not matched)
                ax.imshow(photo, extent=(0, photo.width, photo.height, 0))
                for (x1, y1, x2, y2), kind in outlines:
                    ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False, edgecolor=colors[kind],
                                           linestyle=styles[kind], linewidth=1.8))
                ax.set_title(f"{Path(image_id).stem} · {cap} px · 命中 {tp}/{len(row['boxes'])} · 误检 {fp}")
                ax.set_axis_off()
        legend = [Patch(fill=False, edgecolor=c, linestyle=s, label=n, linewidth=2)
                  for c, s, n in zip(colors, styles, names)]
        fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False)
        fig.tight_layout(rect=(0, .05, 1, 1))
        fig.savefig(folder / "comparison.png", dpi=145, facecolor="white", bbox_inches="tight")
        plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=["public_test","real","scale_normalization"],default="public_test")
    args=p.parse_args()
    folder = ROOT / "results" / args.split
    if args.split == "scale_normalization":
        make_scale_comparison(folder)
    else:
        make_plate(folder)
        if args.split == "real":
            make_primary_example(folder)
