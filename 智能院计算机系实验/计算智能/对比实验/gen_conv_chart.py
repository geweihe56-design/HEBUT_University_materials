# -*- coding: utf-8 -*-
"""
三算法收敛曲线对比图（2x2 子图）：F1/F4/F10/F19，CEC2010 1000-D。
横轴为真实函数评价次数 FEs，纵轴为当前最优误差（对数）。
数据源 results/conv_compare.npz。
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for fp in ["/usr/share/fonts/truetype/SimHei.ttf",
           "/usr/share/fonts/truetype/wqy/simhei.ttf"]:
    if os.path.exists(fp):
        try:
            font_manager.fontManager.addfont(fp)
        except Exception:
            pass
plt.rcParams["font.sans-serif"] = ["SimHei", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

C = {"RCI-PSO": "#1E3C78", "SDLSO": "#9DC3E6", "APSODEE": "#519D78"}
LW = {"RCI-PSO": 2.8, "SDLSO": 2.0, "APSODEE": 2.2}
ALGS = ["RCI-PSO", "SDLSO", "APSODEE"]
FUNCS = [1, 4, 10, 19]
TITLES = {1: "F1 · 完全可分离", 4: "F4 · 部分可分离",
          10: "F10 · 部分可分离", 19: "F19 · 不可分离"}

z = np.load("results/conv_compare.npz")

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for ax, f in zip(axes.ravel(), FUNCS):
    for a in ALGS:
        y = z[f"F{f}_{a}"]
        xf = z[f"F{f}_{a}_fes"]
        if xf.size == 0 or xf.size != y.size:
            # 兜底：无 FEs 时按点数线性映射
            xf = np.linspace(1, 3_000_000, y.size)
        # 误差减去理论最优已在测试函数内处理，这里直接画
        ax.semilogy(xf, np.maximum(y, 1e-20), color=C[a], lw=LW[a],
                    label=a, zorder=3 if a == "RCI-PSO" else 2)
    ax.set_title(TITLES[f], fontsize=14, fontweight="bold", pad=8)
    ax.set_xlabel("函数评价次数 FEs", fontsize=11)
    ax.set_ylabel("最优误差（log）", fontsize=11)
    ax.set_xlim(0, 3_000_000)
    ax.grid(True, ls="--", alpha=0.4, zorder=0)
    ax.legend(loc="upper right", fontsize=10, framealpha=0.95)

fig.suptitle("RCI-PSO / SDLSO / APSODEE 收敛曲线对比（CEC2010，1000-D）",
             fontsize=16, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.97])
os.makedirs("charts", exist_ok=True)
out = "charts/fig_cmp_convergence.png"
plt.savefig(out, dpi=200, bbox_inches="tight")
print("saved", out)
