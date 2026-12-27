# -*- coding: utf-8 -*-
"""生成 CEC2010 / CEC2013 复现结果可视化图（SimHei 字体）。"""
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

try:
    fm.findfont("SimHei")
    plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    ZH = True
except Exception:
    ZH = False


def load(outdir="results"):
    data = {}
    for suite in ["cec2010", "cec2013"]:
        rows = []
        path = os.path.join(outdir, f"results_{suite}.csv")
        if not os.path.exists(path):
            continue
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append(r)
        data[suite] = sorted(rows, key=lambda r: int(r["idx"]))
    return data


def plot_suite(suite, rows, outname):
    idx = [int(r["idx"]) for r in rows]
    med = [float(r["median"]) for r in rows]
    fopt = [float(r["f_opt"]) for r in rows]
    labels = [f"F{i}" for i in idx]
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(idx))
    colors = ["#c0392b" if m <= 1e-6 else "#0f2f5c" for m in med]
    bars = ax.bar(x, med, color=colors, alpha=0.85)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_xlabel("函数编号" if ZH else "Function")
    ax.set_ylabel("最优适应度（对数刻度）" if ZH else "Best fitness (log)")
    title = f"CEC{'2010' if suite=='cec2010' else '2013'} 复现结果（RCI-PSO, 1000-D）"
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    # 在柱顶标注数值
    for xi, m in zip(x, med):
        ax.text(xi, m * 1.5, f"{m:.2e}", ha="center", va="bottom",
                fontsize=7, rotation=45)
    fig.tight_layout()
    fig.savefig(outname, dpi=150)
    print(f"已保存: {outname}")


if __name__ == "__main__":
    data = load()
    plot_suite("cec2010", data["cec2010"], "fig_results_cec2010.png")
    plot_suite("cec2013", data["cec2013"], "fig_results_cec2013.png")
