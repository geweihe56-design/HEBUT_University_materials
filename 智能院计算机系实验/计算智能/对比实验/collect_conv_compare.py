# -*- coding: utf-8 -*-
"""
三算法收敛曲线对比采集：在代表函数上各跑 1 次，记录最优适应度轨迹。
选 F1(可分离) / F4(部分) / F10(部分) / F19(不可分离)，CEC2010 1000-D。
输出 results/conv_compare.npz 供绘图。
"""
import time, numpy as np
from test_functions import get_suite
from rci_pso import RCIPSO
from sdlso import SDLSO
from apsodee import APSODEE

FES = 3_000_000
FUNCS = [1, 4, 10, 19]
ALGS = {
    "RCI-PSO": lambda lb, ub, s: RCIPSO(1000, NP=900, phi=0.3, lb=lb, ub=ub, seed=7),
    "SDLSO":   lambda lb, ub, s: SDLSO(1000, NP=400, lb=lb, ub=ub, seed=7),
    "APSODEE": lambda lb, ub, s: APSODEE(1000, N=1000, phi=0.3, lb=lb, ub=ub, seed=7),
}

out = {}
for f in FUNCS:
    eval_f, lb, ub, fopt = get_suite("cec2010", f, 1000)
    for name, ctor in ALGS.items():
        opt = ctor(lb, ub, 7)
        t0 = time.time()
        bx, bf, used, hist = opt.optimize(eval_f, FES, track_best=True)
        hist = np.array(hist, dtype=float)
        hfes = np.array(getattr(opt, "hist_fes", []), dtype=float)
        out[f"F{f}_{name}"] = hist
        out[f"F{f}_{name}_fes"] = hfes
        print(f"F{f} {name:8s} 最终={bf:.3e} 轨迹{hist.size}点 {time.time()-t0:.0f}s", flush=True)
        np.savez("results/conv_compare.npz", **out)
print("收敛轨迹已保存 results/conv_compare.npz")
