# -*- coding: utf-8 -*-
"""
收敛历史捕获 (供 fig5 收敛曲线)
==============================
在主扫描之外, 对若干代表函数记录各配置的每代全局最优历史, 生成:
  results/hist_{func}_*.csv
代表函数: F5(单组 Rastrigin), F17(完全不可分离 Rastrigin), F20(完全不可分离 Rosenbrock)
"""
import os, csv, numpy as np
from cec2010 import CEC2010
from rci_pso import run_rci

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "results")
os.makedirs(OUT, exist_ok=True)

FUNCS = {5: "single-rastrigin", 17: "nonsep-rastrigin", 20: "nonsep-rosenbrock"}
CONFIGS = ["RCI", "2R", "2RD", "2CP", "2RP", "2RDP"]


def capture(D=1000, FES_max=1000*1000, funcs=FUNCS, configs=CONFIGS):
    suite = CEC2010(D=D, m=50, seed=0)
    for fi, flabel in funcs.items():
        rows = []
        for cfg in configs:
            seed = 1000 * fi
            res = run_rci(suite.F[fi], D=D, NP=900, phi=0.3, FES_max=FES_max,
                          seed=seed, variant=cfg, track=True, sampling="fast")
            rows.append(dict(config=cfg, func=fi,
                             hist_points="[" + ",".join(map(str, res["hist_points"])) + "]",
                             best="[" + ",".join(f"{v:.6e}" for v in res["history"]) + "]"))
        path = os.path.join(OUT, f"hist_{fi}_{flabel}.csv")
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["config", "func", "hist_points", "best"])
            w.writeheader(); w.writerows(rows)
        print("saved", path)


if __name__ == "__main__":
    capture()
