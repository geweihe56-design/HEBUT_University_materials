"""登记原片、逐车画可见框，并生成实验程序读取的实拍清单。"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from project_paths import REAL as BASE, ROOT

from PIL import Image, ImageOps


META = BASE / "capture.csv"
FIELDS = ["filename", "scene", "background", "group", "device", "captured_at", "sequence"]
GROUPS = ["normal", "light", "background", "angle", "scale", "occlusion"]
VIEWS = ["side", "near_side"]
OCCLUSIONS = ["none", "partial", "heavy"]


def photos():
    return sorted(p for p in (BASE / "images").rglob("*") if p.is_file()
                  and not p.name.startswith("复用_")
                  and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"})


def photo_id(path):
    return path.relative_to(BASE / "images").as_posix()


def label_path(path):
    return BASE / "labels" / (photo_id(path) + ".json")


def store(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def read_meta():
    if not META.exists():
        return []
    with META.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def register():
    rows = read_meta()
    known = {r["filename"] for r in rows}
    for path in photos():
        name = photo_id(path)
        if name in known:
            continue
        with Image.open(path) as im:
            exif = im.getexif()
            stamp = exif.get_ifd(34665).get(36867) or exif.get(306, "")
            device = str(exif.get(272, "")).strip()
        row = dict.fromkeys(FIELDS, "")
        row.update(filename=name, device=device, captured_at=stamp,
                   group=path.parent.name if path.parent.name in GROUPS else "")
        rows.append(row)
    tmp = META.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(META)
    print(f"采集登记表共 {len(rows)} 行。请补齐场景、背景、条件组、设备、时间和拍摄序列。")


def annotate():
    import tkinter as tk
    from tkinter import messagebox, ttk
    from PIL import ImageTk

    paths = photos()
    if not paths:
        raise SystemExit("请先把原片放进 data/real_data/images。")
    root = tk.Tk()
    root.title("实拍汽车标注")
    info = tk.StringVar()
    tk.Label(root, textvariable=info).pack()
    canvas = tk.Canvas(root, highlightthickness=0)
    canvas.pack()
    toolbar = tk.Frame(root)
    toolbar.pack()
    state = {"index": next((i for i,p in enumerate(paths) if not label_path(p).exists()), 0),
             "anchor": None, "dirty": False}
    view = tk.StringVar(value=VIEWS[0])
    occ = tk.StringVar(value=OCCLUSIONS[0])
    for title, var, options in [("下一框视角", view, VIEWS), ("遮挡", occ, OCCLUSIONS)]:
        tk.Label(toolbar, text=title).pack(side="left")
        ttk.Combobox(toolbar, textvariable=var, values=options, state="readonly", width=10).pack(side="left")
    review = tk.Frame(root)
    review.pack()
    tk.Label(review, text="框号").pack(side="left")
    box_number = ttk.Combobox(review, state="readonly", width=5)
    box_number.pack(side="left")
    deleted = []

    def draw():
        canvas.delete("all")
        canvas.create_image(0, 0, image=state["preview"], anchor="nw")
        selected = box_number.get()
        box_number.configure(values=tuple(range(1, len(state["objects"]) + 1)))
        delete_button.configure(state="normal" if selected else "disabled")
        restore_button.configure(state="normal" if deleted else "disabled")
        for i, obj in enumerate(state["objects"], 1):
            x1,y1,x2,y2 = to_screen(obj["box"])
            active = str(i) == selected
            tag = "selected_box" if active else "box"
            canvas.create_rectangle(x1,y1,x2,y2,outline="#ff9900" if active else "#00e676",
                                    width=4 if active else 2, tags=tag)
            canvas.create_text(x1+2,y1+2,text=str(i),fill="yellow",anchor="nw",tags=tag)
        canvas.tag_raise("selected_box")
        path = paths[state["index"]]
        info.set(f'{state["index"]+1}/{len(paths)}  {photo_id(path)}    已画 {len(state["objects"])} 辆    拖动对角线画框，空场景直接保存')

    def to_screen(box):
        w,h = state["size"]
        dw,dh = state["display_size"]
        return [box[0]*dw/w,box[1]*dh/h,box[2]*dw/w,box[3]*dh/h]

    def load():
        path = paths[state["index"]]
        with Image.open(path) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
        state["size"] = im.size
        im.thumbnail((min(1250,root.winfo_screenwidth()-45), min(850,root.winfo_screenheight()-180)))
        state["display_size"] = im.size
        state["preview"] = ImageTk.PhotoImage(im)
        canvas.config(width=im.width,height=im.height)
        label = label_path(path)
        state["objects"] = json.loads(label.read_text(encoding="utf-8"))["objects"] if label.exists() else []
        state.update(anchor=None,dirty=False)
        box_number.set("")
        deleted.clear()
        draw()

    def press(event):
        state["anchor"] = (event.x,event.y)

    def drag(event):
        if state["anchor"] is not None:
            canvas.delete("draft")
            canvas.create_rectangle(*state["anchor"], event.x,event.y, outline="yellow", tags="draft")

    def release(event):
        if state["anchor"] is None:
            return
        a,b = state["anchor"]
        w,h = state["size"]
        dw,dh = state["display_size"]
        x1,x2 = sorted(max(0,min(w,round(x*w/dw))) for x in (a,event.x))
        y1,y2 = sorted(max(0,min(h,round(y*h/dh))) for y in (b,event.y))
        if x2>x1 and y2>y1:
            state["objects"].append(dict(box=[x1,y1,x2,y2],view=view.get(),occlusion=occ.get()))
            state["dirty"] = True
        state["anchor"] = None
        draw()

    def move(n):
        if state["dirty"] and not messagebox.askyesno("未保存","放弃本图未保存改动？"):
            return
        state["index"] = (state["index"] + n) % len(paths)
        load()

    def save():
        path = paths[state["index"]]
        if not state["objects"] and not messagebox.askyesno("确认空图","确认这张照片没有需标注的汽车？"):
            return
        store(label_path(path), dict(filename=photo_id(path), size=state["size"], objects=state["objects"]))
        state["dirty"] = False
        move(1)

    def remove_at(index):
        deleted.append((index, state["objects"].pop(index)))
        box_number.set("")
        state["dirty"] = True
        draw()

    def undo():
        if state["objects"]:
            remove_at(len(state["objects"]) - 1)

    def remove_selected():
        if box_number.get():
            remove_at(int(box_number.get()) - 1)

    def restore_deleted():
        if deleted:
            index, obj = deleted.pop()
            state["objects"].insert(index, obj)
            box_number.set(str(index + 1))
            state["dirty"] = True
            draw()

    canvas.bind("<Button-1>",press)
    canvas.bind("<B1-Motion>",drag)
    canvas.bind("<ButtonRelease-1>",release)
    for title,cmd in [("上一张",lambda:move(-1)),("下一张",lambda:move(1)),("撤销末框",undo),("保存并下一张",save)]:
        tk.Button(toolbar,text=title,command=cmd).pack(side="left")
    box_number.bind("<<ComboboxSelected>>", lambda event: draw())
    delete_button = tk.Button(review, text="删除选中框", command=remove_selected)
    delete_button.pack(side="left")
    restore_button = tk.Button(review, text="恢复刚删的框", command=restore_deleted)
    restore_button.pack(side="left")
    root.protocol("WM_DELETE_WINDOW",lambda: root.destroy() if not state["dirty"] or messagebox.askyesno("退出","放弃本图未保存改动？") else None)
    load()
    root.mainloop()


def validate():
    rows = read_meta()
    meta = {r["filename"]:r for r in rows}
    paths = photos()
    errors = []
    records = []
    digests = {}
    if len(meta) != len(rows):
        errors.append("capture.csv 有重复文件名")
    for name in set(meta)-{photo_id(p) for p in paths}:
        errors.append(f"{name} 登记表有记录，原片缺失")
    for path in paths:
        name = photo_id(path)
        try:
            row = meta[name]
            if not all(row.get(f,"").strip() for f in FIELDS) or row["group"] not in GROUPS:
                raise ValueError("请补齐采集登记与有效条件组")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in digests:
                raise ValueError("原片内容重复 "+digests[digest])
            digests[digest] = name
            with Image.open(path) as im:
                w,h = ImageOps.exif_transpose(im).size
            data = json.loads(label_path(path).read_text(encoding="utf-8"))
            if data["size"] != [w,h] or data["filename"] != name or not isinstance(data["objects"],list):
                raise ValueError("标签文件名、尺寸或对象列表有误")
            for obj in data["objects"]:
                box = obj["box"]
                x1,y1,x2,y2 = box
                if (not all(type(v) is int for v in box) or not (0<=x1<x2<=w and 0<=y1<y2<=h)
                    or obj["view"] not in VIEWS or obj["occlusion"] not in OCCLUSIONS):
                    raise ValueError("目标框越界、为空或属性无效")
            records.append(dict(**row, id=name, path=path.relative_to(ROOT).as_posix(), width=w,height=h,
                                boxes=[o["box"] for o in data["objects"]],objects=data["objects"]))
        except (OSError,ValueError,KeyError,TypeError) as exc:
            errors.append(f"{name} — {exc}")
    counts = Counter(r["group"] for r in records)
    positive_groups = {r["group"] for r in records if r["boxes"]}
    total = sum(len(r["boxes"]) for r in records)
    empty = sum(not r["boxes"] for r in records)
    scenes = len({r["scene"] for r in records})
    bgs = len({r["background"] for r in records})
    print(f"有效图 {len(records)}，空图 {empty}，汽车 {total}，地点 {scenes}，背景 {bgs}，各条件图数 {dict(counts)}")
    if len(records)<45 or empty<8 or total<60 or max(scenes,bgs)<3:
        errors.append("数量未达到 45 张、8 张无车、60 辆、3 个地点或背景")
    if "normal" not in positive_groups or len(positive_groups-{"normal"})<3:
        errors.append("需有车的常规组及至少三种变化组")
    if errors:
        raise SystemExit("\n".join(errors))
    store(BASE / "manifest.json", records)
    print("清单已写入 data/real_data/manifest.json。请人工确认无连拍近重复、无训练或调试图混入。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["register","annotate","validate"])
    opts = parser.parse_args()
    (BASE / "images").mkdir(parents=True,exist_ok=True)
    (BASE / "labels").mkdir(parents=True,exist_ok=True)
    {"register":register,"annotate":annotate,"validate":validate}[opts.action]()
