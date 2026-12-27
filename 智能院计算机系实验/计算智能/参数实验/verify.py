# -*- coding: utf-8 -*-
"""
正确性验证：复现论文 Fig.2 的"更新概率-粒子排名"曲线（NP=900, TS=2/5/10/20/40）。
并绘制一次典型运行的收敛曲线。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from rci_pso import update_probability, RCIPSO
from test_functions import get_suite

# 字体：优先 SimHei（用户偏好），否则英文
try:
    fm.findfont("SimHei")
    plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    ZH = True
except Exception:
    ZH = False

NP = 900
TS_LIST = [2, 5, 10, 20, 40]

def fig2_update_probability(out="fig2_update_probability.png"):
    fig, ax = plt.subplots(figsize=(7, 5))
    for TS in TS_LIST:
        probs = [update_probability(r, NP, TS) for r in range(NP)]
        ax.plot(range(NP), probs, label=f"TS={TS}", linewidth=1.5)
    ax.set_xlabel("Particle Rank (粒子排名)" if ZH else "Particle Rank")
    ax.set_ylabel("Update Probability (更新概率)" if ZH else "Update Probability")
    ax.set_title("Update Probability of Different Particles (NP=900)" + ("\n(与论文 Fig.2 对拍)" if ZH else ""))
    ax.legend(); ax.grid(alpha=0.3)
    ax.set_ylim(0, 1.05)
    fig.tight_layout(); fig.savefig(out, dpi=150)
    print(f"已保存: {out}")
    return fig

def convergence_curve(out="convergence_f1.png"):
    eval_f, lb, ub, fopt = get_suite("cec2010", 1, 1000)
    pso = RCIPSO(dim=1000, NP=900, phi=0.3, lb=lb, ub=ub, seed=7)
    _, best, fes, hist = pso.optimize(eval_f, 300000, track_best=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.semilogy(range(len(hist)), hist, color="#0f2f5c", linewidth=1.5)
    ax.set_xlabel("Generation (代数)" if ZH else "Generation")
    ax.set_ylabel("Best Fitness (最优适应度, log)" if ZH else "Best Fitness (log)")
    ax.set_title("RCI-PSO Convergence on CEC2010 F1 (1000-D)" + ("\n(收敛行为验证)" if ZH else ""))
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(out, dpi=150)
    print(f"已保存: {out}  (best={best:.4e}, fes={fes})")
    return fig

if __name__ == "__main__":
    fig2_update_probability()
    convergence_curve()
