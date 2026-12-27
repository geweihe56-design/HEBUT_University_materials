# -*- coding: utf-8 -*-
"""冒烟测试：三算法在 CEC2010 F1(可分离) 与 F19(不可分离) 上小规模验证 + 计时。"""
import time, sys
import numpy as np
from test_functions import get_suite
from rci_pso import RCIPSO
from sdlso import SDLSO
from apsodee import APSODEE

ALGS = {
    "RCI-PSO": lambda dim, lb, ub, seed: RCIPSO(dim, NP=900, phi=0.3, lb=lb, ub=ub, seed=seed),
    "SDLSO":   lambda dim, lb, ub, seed: SDLSO(dim, NP=400, lb=lb, ub=ub, seed=seed),
    "APSODEE": lambda dim, lb, ub, seed: APSODEE(dim, N=1000, phi=0.3, lb=lb, ub=ub, seed=seed),
}

FES = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000
for func_idx in [1, 19]:
    eval_f, lb, ub, fopt = get_suite("cec2010", func_idx, 1000)
    print(f"\n===== CEC2010 F{func_idx}  f_opt={fopt:.2e}  FEs={FES:,} =====")
    for name, ctor in ALGS.items():
        opt = ctor(1000, lb, ub, seed=42)
        t0 = time.time()
        bx, bf, used, _ = opt.optimize(eval_f, FES)
        dt = time.time() - t0
        assert np.isfinite(bf), f"{name} 非有限值!"
        print(f"  {name:8s} best={bf:.4e}  用时={dt:6.1f}s  -> 300万约 {dt*3_000_000/FES/60:.1f} 分钟")
print("\n冒烟测试通过。")
