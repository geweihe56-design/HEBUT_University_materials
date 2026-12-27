# -*- coding: utf-8 -*-
"""
消融实验可视化
==============
读取 analyze_results.py 输出的 stats/detail CSV, 生成论文第IV-D节三组消融结论的
对比图表 (中文字体, matplotlib), 输出到 figures/ 目录:

  fig1_exp1_ranks.png    : IV-D.1 RCI机制有效性 —— 各变体 Friedman 平均秩次 + #Best
  fig2_exp1_heatmap.png  : IV-D.1 逐函数 log10(最优值) 热力图
  fig3_exp2_fixedTS.png  : IV-D.2 自适应 vs 固定TS —— 平均秩次 vs TS 曲线
  fig4_exp3_tsmax.png    : IV-D.3 TSmax 敏感性 —— 平均秩次 vs TSmax 曲线
  fig5_convergence.png   : 代表函数上的收敛曲线 (RCI 与各变体)
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "results")
FIG = os.path.join(BASE, "figures")
os.makedirs(FIG, exist_ok=True)

# ---------- 中文字体 ----------
def _setup_font():
    for name in ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "WenQuanYi Micro Hei",
                 "Source Han Sans SC", "PingFang SC", "Microsoft YaHei", "SimHei"]:
        try:
            font_manager.findfont(name, fallback_to_default=False)
            plt.rcParams["font.family"] = name
            break
        except Exception:
            continue
    plt.rcParams["axes.unicode_minus"] = False

_setup_font()


def _load(tag):
    stats = pd.read_csv(os.path.join(OUT, f"stats_{tag}.csv"), index_col=0)
    detail = pd.read_csv(os.path.join(OUT, f"detail_{tag}.csv"), index_col=0)
    detail.columns = detail.columns.astype(int)      # 函数列名 -> int
    return stats, detail


def _avg_rank(se, stats):
    return stats.loc[se, "avg_rank"]


# ---------------------------------------------------------------------------
# 图1: IV-D.1 各变体平均秩次 + #Best (柱状图)
# ---------------------------------------------------------------------------
def fig1_exp1_ranks(stats, tag, order):
    cfg = ["RCI", "2R", "2RD", "2CP", "2RP", "2RDP"]
    labels = ["RCI-PSO", "RCI-PSO-2R", "RCI-PSO-2RD",
              "RCI-PSO-2CP", "RCI-PSO-2RP", "RCI-PSO-2RDP"]
    vals = [stats.loc[c, "avg_rank"] for c in cfg]
    nbs = [int(stats.loc[c, "n_best"]) for c in cfg]
    x = np.arange(len(cfg))
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    colors = ["#c0392b" if c == "RCI" else "#5b8ff9" for c in cfg]
    bars = ax.bar(x, vals, color=colors, edgecolor="k", lw=0.6, width=0.62)
    for xi, v, nb in zip(x, vals, nbs):
        ax.text(xi, v + 0.02, f"{v:.2f}\n({nb} best)", ha="center",
                va="bottom", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Friedman 平均秩次 (越小越优)")
    ax.set_ylim(0, max(vals) * 1.25 + 0.2)
    ax.set_title("IV-D.1  RCI机制消融: 各变体在 CEC2010 上的平均秩次与最优函数数")
    ax.grid(axis="y", ls="--", alpha=0.4)
    ax.legend([bars[0]], ["RCI-PSO (完整机制)"], loc="upper left")
    plt.tight_layout()
    p = os.path.join(FIG, f"fig1_exp1_ranks_{tag}.png")
    plt.savefig(p, dpi=150); plt.close()
    print("saved", p)


# ---------------------------------------------------------------------------
# 图2: IV-D.1 逐函数 log10(最优值) 热力图
# ---------------------------------------------------------------------------
def fig2_exp1_heatmap(detail, tag, funcs=range(1, 21)):
    cfg = ["RCI", "2R", "2RD", "2CP", "2RP", "2RDP"]
    labels = ["RCI-PSO", "RCI-PSO-2R", "RCI-PSO-2RD",
              "RCI-PSO-2CP", "RCI-PSO-2RP", "RCI-PSO-2RDP"]
    M = detail.loc[cfg, list(funcs)].astype(float).values
    M = np.where(M <= 0, 1e-320, M)          # 防止 log(0)
    L = np.log10(M)
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    im = ax.imshow(L, aspect="auto", cmap="RdYlGn_r")
    ax.set_xticks(range(len(funcs)))
    ax.set_xticklabels([f"F{i}" for i in funcs], fontsize=8)
    ax.set_yticks(range(len(cfg)))
    ax.set_yticklabels(labels, fontsize=9)
    # RCI 行加框突出
    ax.add_patch(plt.Rectangle((-0.5, 0 - 0.5), len(funcs), 1,
                                fill=False, edgecolor="#c0392b", lw=2.2))
    for i in range(len(cfg)):
        for j in range(len(funcs)):
            ax.text(j, i, f"{L[i, j]:.1f}", ha="center", va="center",
                    fontsize=6.5, color="k")
    ax.set_title("IV-D.1  各变体在 CEC2010 每个函数上的 log10(最优适应度)"
                 " (绿=更优, 红=更差; 红框=RCI-PSO)")
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label("log10(best fitness)")
    plt.tight_layout()
    p = os.path.join(FIG, f"fig2_exp1_heatmap_{tag}.png")
    plt.savefig(p, dpi=150); plt.close()
    print("saved", p)


# ---------------------------------------------------------------------------
# 图3: IV-D.2 自适应 vs 固定 TS (平均秩次随 TS 变化)
# ---------------------------------------------------------------------------
def fig3_exp2_fixedTS(stats, tag):
    tss = [5, 10, 15, 20, 25, 30, 35, 40]
    ranks = [stats.loc[f"TS-fixed-{ts}", "avg_rank"] for ts in tss]
    nbs = [int(stats.loc[f"TS-fixed-{ts}", "n_best"]) for ts in tss]
    adaptive_rank = stats.loc["RCI", "avg_rank"]
    adaptive_nb = int(stats.loc["RCI", "n_best"])

    fig, ax1 = plt.subplots(figsize=(8.4, 4.4))
    ax1.plot(tss, ranks, "o-", color="#e67e22", lw=1.8, ms=7, label="固定 TS 的平均秩次")
    ax1.axhline(adaptive_rank, color="#c0392b", ls="--", lw=1.6,
                label=f"自适应TS (RCI-PSO): {adaptive_rank:.2f}")
    ax1.set_xticks(tss)
    ax1.set_xlabel("固定拓扑规模 TS")
    ax1.set_ylabel("Friedman 平均秩次 (越小越优)")
    ax1.set_ylim(0, max(ranks) * 1.3 + 0.3)
    ax1.grid(ls="--", alpha=0.4)

    ax2 = ax1.twinx()
    ax2.bar(tss, nbs, color="#d0e0ff", alpha=0.6, width=3.2, label="固定TS最优函数数")
    ax2.scatter([], [])
    ax2.set_ylabel("取得最优的函数个数 #Best")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
    ax1.set_title("IV-D.2  自适应拓扑调整 vs 固定TS (CEC2010): 平均秩次与最优函数数")
    plt.tight_layout()
    p = os.path.join(FIG, f"fig3_exp2_fixedTS_{tag}.png")
    plt.savefig(p, dpi=150); plt.close()
    print("saved", p)


# ---------------------------------------------------------------------------
# 图4: IV-D.3 TSmax 敏感性
# ---------------------------------------------------------------------------
def fig4_exp3_tsmax(stats, tag):
    tsm = [5, 10, 15, 20, 25, 30, 35, 40]
    ranks = [stats.loc[f"TSmax-{t}", "avg_rank"] for t in tsm]
    nbs = [int(stats.loc[f"TSmax-{t}", "n_best"]) for t in tsm]
    best = min(tsm, key=lambda t: stats.loc[f"TSmax-{t}", "avg_rank"])

    fig, ax1 = plt.subplots(figsize=(8.4, 4.4))
    ax1.plot(tsm, ranks, "s-", color="#16a085", lw=1.8, ms=7,
             label="TSmax 的平均秩次")
    ax1.scatter([best], [stats.loc[f"TSmax-{best}", "avg_rank"]],
                color="#c0392b", s=90, zorder=5, marker="*",
                label=f"最优 TSmax={best}")
    for t, r in zip(tsm, ranks):
        ax1.annotate(f"{r:.2f}", (t, r), textcoords="offset points",
                     xytext=(0, 8), ha="center", fontsize=8)
    ax1.axvline(25, color="gray", ls=":", lw=1)
    ax1.set_xticks(tsm)
    ax1.set_xlabel("TS$_{max}$")
    ax1.set_ylabel("Friedman 平均秩次 (越小越优)")
    ax1.set_ylim(0, max(ranks) * 1.35 + 0.3)
    ax1.grid(ls="--", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=9)

    ax2 = ax1.twinx()
    ax2.bar(tsm, nbs, color="#e8d5ff", alpha=0.6, width=2.6)
    ax2.set_ylabel("取得最优的函数个数 #Best")
    ax1.set_title("IV-D.3  TS$_{max}$ 敏感性 (CEC2010): 平均秩次随 TS$_{max}$ 变化")
    plt.tight_layout()
    p = os.path.join(FIG, f"fig4_exp3_tsmax_{tag}.png")
    plt.savefig(p, dpi=150); plt.close()
    print("saved", p)


# ---------------------------------------------------------------------------
# 图5: 收敛曲线 (需 history 数据; 单独脚本捕获)
# ---------------------------------------------------------------------------
def fig5_convergence(hist_csv, func_label, out_name):
    df = pd.read_csv(hist_csv)
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for cfg, grp in df.groupby("config"):
        h = np.array(grp["best"].iloc[0]) if isinstance(grp["best"].iloc[0], str) else grp["best"]
        pts = np.array(grp["hist_points"].iloc[0].strip("[]").split(","), dtype=float)
        h = np.array(grp["best"].iloc[0].strip("[]").split(","), dtype=float)
        ax.semilogy(pts, h, lw=1.8, label=cfg if cfg != "RCI" else "RCI-PSO")
    ax.set_xlabel("适应度评估次数 FEs")
    ax.set_ylabel("当前全局最优适应度 (log)")
    ax.set_title(f"收敛曲线 — {func_label}")
    ax.grid(ls="--", alpha=0.4)
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    p = os.path.join(FIG, out_name)
    plt.savefig(p, dpi=150); plt.close()
    print("saved", p)


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "full_D1000_1000x_r1"
    stats, detail = _load(tag)
    fig1_exp1_ranks(stats, tag, None)
    fig2_exp1_heatmap(detail, tag, funcs=list(detail.columns))
    fig3_exp2_fixedTS(stats, tag)
    fig4_exp3_tsmax(stats, tag)
    # fig5 收敛曲线: 若存在 capture_history.py 生成的 hist_*.csv 则绘制
    import glob
    for hcsv in sorted(glob.glob(os.path.join(OUT, "hist_*.csv"))):
        flabel = os.path.basename(hcsv).replace("hist_", "").replace(".csv", "")
        fig5_convergence(hcsv, f"CEC2010 {flabel}", f"fig5_convergence_{flabel}.png")
    print("[plots] done.")
