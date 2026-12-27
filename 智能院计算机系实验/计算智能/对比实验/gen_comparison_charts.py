# -*- coding: utf-8 -*-
"""
三算法对比可视化（学术深蓝/墨绿，SimHei，200dpi，16:9，适合 PPT）
读取 results/comparison_summary.csv 与 comparison_raw.csv 生成：
1 fig_cmp_rank.png      平均排名对比（两套件，排名越低越好）
2 fig_cmp_cec2010.png   CEC2010 20 函数误差对比（对数轴，带3次标准差）
3 fig_cmp_cec2013.png   CEC2013 15 函数误差对比
4 fig_cmp_wins.png      各算法胜出函数数对比
"""
import csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from collections import defaultdict

for fp in ["/usr/share/fonts/truetype/SimHei.ttf",
           "/usr/share/fonts/truetype/wqy/simhei.ttf"]:
    if os.path.exists(fp):
        try:
            font_manager.fontManager.addfont(fp)
        except Exception:
            pass
plt.rcParams["font.sans-serif"] = ["SimHei", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 12

C = {"RCI-PSO": "#1E3C78", "SDLSO": "#9DC3E6", "APSODEE": "#519D78"}
MK = {"RCI-PSO": "o", "SDLSO": "s", "APSODEE": "^"}
ALGS = ["RCI-PSO", "SDLSO", "APSODEE"]
SUITES = [("cec2010", 20, "CEC2010"), ("cec2013", 15, "CEC2013")]
FLOOR = 1e-20
os.makedirs("charts", exist_ok=True)


def load():
    raw = defaultdict(list)
    with open("results/comparison_raw.csv", newline="") as f:
        for r in csv.DictReader(f):
            raw[(r["suite"], int(r["func"]), r["alg"])].append(float(r["best"]))
    return raw


def err_mean_std(raw, suite, func, alg):
    v = np.array(raw.get((suite, func, alg), []))
    if len(v) == 0:
        return np.nan, np.nan, 0
    return max(v.mean(), FLOOR), max(v.std(), 0), len(v)


# ---------- 图1：平均排名 ----------
def plot_rank(raw):
    fig, ax = plt.subplots(figsize=(10, 6))
    suite_names = [s[2] for s in SUITES]
    x = np.arange(len(suite_names))
    w = 0.25
    rank_vals = {a: [] for a in ALGS}
    for suite, nfunc, _ in SUITES:
        ranks = {a: [] for a in ALGS}
        for func in range(1, nfunc + 1):
            # 排名用真实均值（不施加显示下限 FLOOR），避免机器精度函数被人为压平
            means = {}
            for a in ALGS:
                v = np.array(raw.get((suite, func, a), []))
                means[a] = v.mean() if len(v) else np.nan
            if all(np.isfinite(list(means.values()))):
                order = sorted(ALGS, key=lambda a: means[a])
                for rk, a in enumerate(order, 1):
                    ranks[a].append(rk)
        for a in ALGS:
            rank_vals[a].append(np.mean(ranks[a]) if ranks[a] else np.nan)

    for i, a in enumerate(ALGS):
        bars = ax.bar(x + (i - 1) * w, rank_vals[a], w, label=a,
                      color=C[a], edgecolor="white", linewidth=1.2, zorder=3)
        for b, v in zip(bars, rank_vals[a]):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(suite_names, fontsize=13)
    ax.set_ylabel("平均排名（越低越好）")
    ax.set_title("三算法在 CEC2010 / CEC2013 上的平均排名（1000-D，3 次独立运行）",
                 fontsize=14, fontweight="bold", pad=12)
    ax.set_ylim(1, 3.2)
    ax.invert_yaxis()
    ax.grid(axis="y", ls="--", alpha=0.4, zorder=0)
    ax.legend(loc="upper right", framealpha=0.95, fontsize=12)
    ax.text(0.5, -0.13, "排名依据：每个函数上 3 次平均误差越小排名越高（1=最优）",
            transform=ax.transAxes, ha="center", fontsize=10, color="#666666")
    plt.tight_layout()
    plt.savefig("charts/fig_cmp_rank.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("saved fig_cmp_rank.png")


# ---------- 图2/3：逐函数误差对比 ----------
def plot_funcs(raw, suite, nfunc, title, fname):
    fig, ax = plt.subplots(figsize=(15, 6.5))
    x = np.arange(1, nfunc + 1)
    w = 0.26
    for i, a in enumerate(ALGS):
        means = np.array([err_mean_std(raw, suite, f, a)[0] for f in range(1, nfunc + 1)])
        stds = np.array([err_mean_std(raw, suite, f, a)[1] for f in range(1, nfunc + 1)])
        valid = np.isfinite(means)
        ax.bar(x[valid] + (i - 1) * w, means[valid], w, label=a,
               color=C[a], edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"F{f}" for f in range(1, nfunc + 1)], fontsize=10)
    ax.set_ylabel("平均误差（log，3 次运行均值）")
    ax.set_xlabel("测试函数")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.grid(axis="y", ls="--", alpha=0.4, zorder=0)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02),
              framealpha=0.95, fontsize=12)
    plt.tight_layout()
    plt.savefig(f"charts/{fname}", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"saved {fname}")


# ---------- 图4：胜场数 ----------
def plot_wins(raw):
    fig, ax = plt.subplots(figsize=(10, 6))
    suite_names = [s[2] for s in SUITES]
    x = np.arange(len(suite_names))
    w = 0.25
    totals = {s[0]: s[1] for s in SUITES}
    for i, a in enumerate(ALGS):
        vals = []
        for suite, nfunc, _ in SUITES:
            win = 0
            for func in range(1, nfunc + 1):
                # 用真实均值判定胜出（不施加显示下限 FLOOR）
                means = {}
                for aa in ALGS:
                    v = np.array(raw.get((suite, func, aa), []))
                    means[aa] = v.mean() if len(v) else np.nan
                if all(np.isfinite(list(means.values()))):
                    if min(means, key=means.get) == a:
                        win += 1
            vals.append(win)
        bars = ax.bar(x + (i - 1) * w, vals, w, label=a,
                      color=C[a], edgecolor="white", linewidth=1.2, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.2, str(v),
                    ha="center", va="bottom", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}（{totals[s]} 函数）" for s, _, n in SUITES], fontsize=13)
    ax.set_ylabel("平均误差最低的函数数")
    ax.set_title("三算法胜出函数数量对比（1000-D，3 次独立运行）",
                 fontsize=14, fontweight="bold", pad=12)
    ax.grid(axis="y", ls="--", alpha=0.4, zorder=0)
    ax.legend(loc="upper right", framealpha=0.95, fontsize=12)
    ax.set_ylim(0, max([s[1] for s in SUITES]) + 2)
    plt.tight_layout()
    plt.savefig("charts/fig_cmp_wins.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("saved fig_cmp_wins.png")


def main():
    raw = load()
    ncov = len(raw)
    print(f"载入 {ncov} 个 (套件,函数,算法) 组合")
    if ncov == 0:
        print("无数据"); return
    plot_rank(raw)
    plot_funcs(raw, "cec2010", 20,
               "CEC2010 各函数三算法平均误差对比（1000-D）", "fig_cmp_cec2010.png")
    plot_funcs(raw, "cec2013", 15,
               "CEC2013 各函数三算法平均误差对比（1000-D）", "fig_cmp_cec2013.png")
    plot_wins(raw)


if __name__ == "__main__":
    main()
