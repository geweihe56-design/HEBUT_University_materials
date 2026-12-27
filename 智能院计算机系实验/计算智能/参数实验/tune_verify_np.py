# -*- coding: utf-8 -*-
"""
针对性验证 NP 影响（论文实验A 结论2）：
固定 φ=0.3, 用与论文更接近的 300 万评价预算, 比较 NP ∈ {700, 900, 1200}。
看 NP=900 是否如论文所述变优（此前 50 万预算下 NP 越小越好）。
"""
import os, csv, time
import numpy as np
from multiprocessing import Pool

from rci_pso import RCIPSO
from test_functions import get_suite

NP_LIST = [700, 900, 1200]
PHI     = 0.3
FUNCS   = [1, 4, 10, 14, 19, 20]
FES     = 3_000_000   # 对齐论文主实验预算
DIM     = 1000
SEED    = 7
NPROC   = 2
OUT     = "results/tune_verify_np.csv"


def run_single(args):
    np_, phi, func_idx = args
    eval_f, lb, ub, fopt = get_suite("cec2010", func_idx, DIM)
    pso = RCIPSO(dim=DIM, NP=np_, phi=phi, lb=lb, ub=ub, seed=SEED)
    _, best, fes, _ = pso.optimize(eval_f, FES)
    return {"NP": np_, "phi": phi, "func": func_idx, "best": best, "fes": fes}


def main():
    combos = [(np_, PHI, f) for np_ in NP_LIST for f in FUNCS]
    print(f"组合数: {len(combos)} = {len(NP_LIST)}NP × {len(FUNCS)}函数 × 300万评价")
    t0 = time.time()
    results = []
    with Pool(NPROC) as pool:
        for i, r in enumerate(pool.imap_unordered(run_single, combos)):
            results.append(r)
            print(f"  进度 {i+1}/{len(combos)} 用时 {time.time()-t0:.0f}s", flush=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["NP", "phi", "func", "best", "fes"])
        w.writeheader()
        for r in sorted(results, key=lambda x: (x["NP"], x["func"])):
            w.writerow(r)
    print(f"已保存 {OUT}，总用时 {time.time()-t0:.0f}s")

    # 排名: 每个函数在 3 个 NP 间排名
    print("\n=== 各函数 best vs NP (300万预算) ===")
    print("func | NP=700 | NP=900 | NP=1200 | 最优NP")
    rank_sum = {n: [] for n in NP_LIST}
    for f in FUNCS:
        bests = {n: next(r["best"] for r in results if r["NP"] == n and r["func"] == f)
                 for n in NP_LIST}
        order = sorted(NP_LIST, key=lambda n: bests[n])
        rank = {n: i + 1 for i, n in enumerate(order)}
        for n in NP_LIST:
            rank_sum[n].append(rank[n])
        bn = min(bests, key=bests.get)
        print(f"F{f:<3} | {bests[700]:.2e} | {bests[900]:.2e} | {bests[1200]:.2e} | NP={bn}")
    print("\n=== 平均排名 ===")
    for n in NP_LIST:
        print(f"NP={n}: 平均排名 {np.mean(rank_sum[n]):.2f}")


if __name__ == "__main__":
    main()
