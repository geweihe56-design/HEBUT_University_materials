# -*- coding: utf-8 -*-
"""采集 CEC2010 F1 与 F3 的收敛轨迹并保存，供可视化。"""
import numpy as np
from rci_pso import RCIPSO
from test_functions import get_suite


def collect(func_idx, out):
    eval_f, lb, ub, fopt = get_suite("cec2010", func_idx, 1000)
    pso = RCIPSO(dim=1000, NP=900, phi=0.3, lb=lb, ub=ub, seed=7)
    best_X, best, fes, hist = pso.optimize(eval_f, 3000000, track_best=True)
    np.savez(out, hist=np.asarray(hist), fes=fes, best=best)
    print(f"{out}: best={best:.3e}, gens={len(hist)}")


if __name__ == "__main__":
    collect(1, "conv_f1.npz")
