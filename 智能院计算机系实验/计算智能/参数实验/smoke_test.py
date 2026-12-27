# -*- coding: utf-8 -*-
"""冒烟测试：验证 RCI-PSO 能运行、能收敛，并测量性能。"""
import time
import numpy as np
from rci_pso import RCIPSO
from test_functions import get_suite

def smoke(suite, idx, dim, fes_budget, NP, seed=1):
    eval_f, lb, ub, fopt = get_suite(suite, idx, dim)
    pso = RCIPSO(dim=dim, NP=NP, phi=0.3, lb=lb, ub=ub, seed=seed)
    t0 = time.time()
    bestX, best, fes, hist = pso.optimize(eval_f, fes_budget, track_best=True)
    dt = time.time() - t0
    init = pso.fitness.min()
    return init, best, fes, dt, hist

if __name__ == "__main__":
    # CEC2010 F1 (shifted elliptic, 1000D)
    init, best, fes, dt, hist = smoke("cec2010", 1, 1000, 200000, 900)
    print(f"[CEC2010 F1 1000D] 初始最优={init:.4e} -> 最终最优={best:.4e}")
    print(f"消耗评价={fes}  耗时={dt:.1f}s  平均评价速率={fes/dt:.0f}/s")
    print(f"收敛前5步: {[f'{v:.3e}' for v in hist[:5]]}")
    print(f"收敛后5步: {[f'{v:.3e}' for v in hist[-5:]]}")
