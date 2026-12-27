# -*- coding: utf-8 -*-
"""生成 RCI-PSO 复现结果的高质量可视化图表（体现论文特点与算法优点，可直接放入 PPT）。
配色：学术深蓝/墨绿（贴合用户偏好）。全部图表输出 16:9，白底。
"""
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import Patch

OUT = "charts"
os.makedirs(OUT, exist_ok=True)

# 字体：SimHei（用户偏好）
try:
    fm.findfont("SimHei")
    plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
except Exception:
    pass

# ---- 学术配色（sci_bluegreen 风格）----
DEEP   = "#1E3C78"   # 深海蓝（主）
INDIGO = "#5385BD"   # 靛蓝
GREEN  = "#519D78"   # 森绿（强调/新方法）
DARK   = "#18263A"   # 深靛墨（标题）
GREY   = "#69788C"   # 蓝灰（正文）
LIGHT  = "#E8EEF5"   # 浅蓝面板

# ---- 数据加载 ----
def load_results():
    data = {}
    for suite in ["cec2010", "cec2013"]:
        rows = []
        with open(f"results/results_{suite}.csv", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append({"idx": int(r["idx"]), "median": float(r["median"])})
        data[suite] = sorted(rows, key=lambda x: x["idx"])
    return data

# CEC2010 函数可分离性分组（1完全可分离 / 2部分可分离 / 3完全不可分离）
CEC2010_TYPE = {}
for i in range(1, 21):
    if i in (1, 2, 3):
        CEC2010_TYPE[i] = 1
    elif i in (19, 20):
        CEC2010_TYPE[i] = 3
    else:
        CEC2010_TYPE[i] = 2
CEC2013_TYPE = {1: 1}
for i in range(2, 16):
    CEC2013_TYPE[i] = 2  # CEC2013 部分不可分离/旋转

TYPE_COLOR = {1: GREEN, 2: INDIGO, 3: DEEP}
TYPE_LABEL = {1: "完全可分离", 2: "部分可分离/旋转", 3: "完全不可分离"}

# ============================================================
# 图 1：更新概率曲线（论文 Fig.2 对拍）—— 体现 RCI 机制
# ============================================================
def fig_update_probability():
    from rci_pso import update_probability
    NP = 900
    TS_LIST = [2, 5, 10, 20, 40]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    colors = ["#9BC7DF", INDIGO, DEEP, GREEN, "#3D9F3C"]
    for TS, c in zip(TS_LIST, colors):
        probs = [update_probability(r, NP, TS) for r in range(NP)]
        ax.plot(range(NP), probs, label=f"TS={TS}", color=c, linewidth=2.2)
    ax.set_xlabel("粒子排名（由优到劣）", fontsize=13)
    ax.set_ylabel("更新概率", fontsize=13)
    ax.set_title("随机对比交互下的粒子更新概率（NP=900，与论文 Fig.2 对拍）",
                 fontsize=15, color=DARK, fontweight="bold")
    ax.legend(title="交互规模 TS", fontsize=11, frameon=False)
    ax.grid(alpha=0.25)
    ax.set_ylim(0, 1.08)
    ax.set_xticks(np.arange(0, NP + 1, 100))
    # 标注关键特性
    ax.annotate("最优粒子\n更新概率 = 0", xy=(0, 0), xytext=(60, 0.25),
                arrowprops=dict(arrowstyle="->", color=GREY), fontsize=11, color=GREY)
    ax.annotate("最差粒子\n更新概率 = 1", xy=(NP - 1, 1), xytext=(680, 0.78),
                arrowprops=dict(arrowstyle="->", color=GREY), fontsize=11, color=GREY)
    fig.tight_layout()
    p = os.path.join(OUT, "fig1_update_probability.png")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


# ============================================================
# 图 2：收敛曲线（CEC2010 F1）—— 体现强大收敛能力
# ============================================================
def fig_convergence():
    if not os.path.exists("conv_f1.npz"):
        print("skip fig2 (no conv_f1.npz)"); return
    d = np.load("conv_f1.npz")
    hist = d["hist"]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.semilogy(range(len(hist)), hist, color=DEEP, linewidth=2.4)
    ax.set_xlabel("进化代数", fontsize=13)
    ax.set_ylabel("最优适应度（对数刻度）", fontsize=13)
    ax.set_title("RCI-PSO 在 CEC2010 F1（1000-D）上的收敛过程",
                 fontsize=15, color=DARK, fontweight="bold")
    ax.grid(alpha=0.25, which="both")
    # 标注起止
    ax.annotate(f"初始 ~{hist[0]:.1e}", xy=(0, hist[0]), xytext=(200, hist[0] * 0.2),
                arrowprops=dict(arrowstyle="->", color=GREY), fontsize=11, color=GREY)
    ax.annotate(f"最终 {hist[-1]:.1e}", xy=(len(hist) - 1, hist[-1]),
                xytext=(len(hist) * 0.5, 1e-6), arrowprops=dict(arrowstyle="->", color=GREEN),
                fontsize=12, color=GREEN, fontweight="bold")
    fig.tight_layout()
    p = os.path.join(OUT, "fig2_convergence_f1.png")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


# ============================================================
# 图 3 / 4：CEC2010 / CEC2013 逐函数结果（对数柱状，按可分离性着色）
# ============================================================
def fig_suite(suite, rows, tmap, outname, title):
    idx = [r["idx"] for r in rows]
    med = [r["median"] for r in rows]
    types = [tmap[i] for i in idx]
    colors = [TYPE_COLOR[t] for t in types]
    fig, ax = plt.subplots(figsize=(11, 5.8))
    bars = ax.bar([str(i) for i in idx], med, color=colors, alpha=0.9, edgecolor="white")
    ax.set_yscale("log")
    ax.set_ylabel("最优适应度（对数刻度）", fontsize=13)
    ax.set_xlabel("测试函数", fontsize=13)
    ax.set_title(title, fontsize=15, color=DARK, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    # 值标注
    for b, m in zip(bars, med):
        ax.text(b.get_x() + b.get_width() / 2, m * 1.4, f"{m:.1e}",
                ha="center", va="bottom", fontsize=7.5, rotation=45, color=DARK)
    # 图例
    handles = [Patch(facecolor=TYPE_COLOR[t], label=TYPE_LABEL[t]) for t in (1, 2, 3)]
    ax.legend(handles=handles, fontsize=11, frameon=False, loc="upper right")
    fig.tight_layout()
    p = os.path.join(OUT, outname)
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


# ============================================================
# 图 5：算法优点对比 —— 按可分离性分组的平均表现 + 论文排名
# ============================================================
def fig_advantages(rows, tmap, suite_label):
    # 按类型分组几何平均
    g = {1: [], 2: [], 3: []}
    for r in rows:
        t = tmap[r["idx"]]
        g[t].append(r["median"])
    gmean = {t: float(np.exp(np.mean(np.log(v)))) for t, v in g.items() if v}
    labels = [TYPE_LABEL[t] for t in (1, 2, 3)]
    vals = [gmean.get(t, np.nan) for t in (1, 2, 3)]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    colors = [TYPE_COLOR[t] for t in (1, 2, 3)]
    bars = ax.bar(labels, vals, color=colors, alpha=0.9, width=0.55)
    ax.set_yscale("log")
    ax.set_ylabel("平均最优适应度（对数刻度）", fontsize=13)
    ax.set_title(f"RCI-PSO 在不同可分离性函数上的表现（{suite_label}）",
                 fontsize=15, color=DARK, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.4, f"{v:.1e}",
                ha="center", va="bottom", fontsize=12, color=DARK, fontweight="bold")
    fig.tight_layout()
    p = os.path.join(OUT, f"fig5_advantages_{suite_label}.png")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


# ============================================================
# 图 6：论文 Table I 统计结论 —— RCI-PSO 平均排名最低（12 种方法中）
# ============================================================
def fig_paper_ranking():
    # 论文 Table I 报告：RCI-PSO 在 12 种方法中平均排名最低
    suites = ["CEC2010-1000", "CEC2013-1000"]
    ranks = [1.75, 2.20]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    bars = ax.bar(suites, ranks, color=[INDIGO, GREEN], alpha=0.9, width=0.4)
    ax.set_ylabel("平均排名（12 种方法中，越低越优）", fontsize=13)
    ax.set_title("RCI-PSO 在 1000-D 大规模优化中的平均排名（论文 Table I）",
                 fontsize=15, color=DARK, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 3)
    for b, v in zip(bars, ranks):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}",
                ha="center", va="bottom", fontsize=15, color="#C0392B", fontweight="bold")
    # 结论标注
    ax.text(0.5, -0.32,
            "来源：论文 Table I —— 两个套件上均为 12 种对比方法中平均排名最低，显著优于其余方法",
            transform=ax.transAxes, ha="center", fontsize=11, color=GREY)
    fig.tight_layout()
    p = os.path.join(OUT, "fig6_paper_ranking.png")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


if __name__ == "__main__":
    data = load_results()
    fig_update_probability()
    fig_convergence()
    fig_suite("cec2010", data["cec2010"], CEC2010_TYPE, "fig3_cec2010.png",
              "CEC2010（20 函数，1000-D）复现结果 · RCI-PSO")
    fig_suite("cec2013", data["cec2013"], CEC2013_TYPE, "fig4_cec2013.png",
              "CEC2013（15 函数，1000-D）复现结果 · RCI-PSO")
    fig_advantages(data["cec2010"], CEC2010_TYPE, "CEC2010")
    fig_advantages(data["cec2013"], CEC2013_TYPE, "CEC2013")
    fig_paper_ranking()
    print("全部图表生成完成")
