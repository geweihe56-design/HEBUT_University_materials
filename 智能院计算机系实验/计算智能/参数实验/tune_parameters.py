# -*- coding: utf-8 -*-
"""
复现论文实验 A —— Parameter Fine-Tuning of RCI-PSO
(论文: RCI-PSO, IEEE TEVC vol.28 no.4, 2024, 第 IV-A 节)

论文设定: 在 1000-D CEC2010 LSOPs 上, 网格搜索两个参数:
    - 粒子数     NP ∈ [700, 1200]
    - 控制参数   φ  ∈ [0.1, 0.5]
论文结论: ① φ=0.3 总最优(与 NP 无关); ② NP=900 且 φ=0.3 平均排名最低。

本脚本因计算资源(2核3GB)限制, 用 6 个代表函数(覆盖三类可分离性)替代全部 20 个,
但网格保持完整 30 组。可通过修改下方常量切换为全量。
运行: python3 tune_parameters.py
"""
import os, csv, time, itertools
import numpy as np
from multiprocessing import Pool

from rci_pso import RCIPSO
from test_functions import get_suite

# ---------------- 可配置参数 ----------------
NP_LIST  = [700, 800, 900, 1000, 1100, 1200]     # 论文: NP 700~1200
PHI_LIST = [0.1, 0.2, 0.3, 0.4, 0.5]            # 论文: φ 0.1~0.5
FUNCS    = [1, 4, 10, 14, 19, 20]               # 代表函数: 完全可分离(1)/部分可分离旋转(4,10,14)/完全不可分离(19,20)
FES      = 500_000                             # 每函数评价预算(论文主实验为300万, 调参为可行降至50万)
DIM      = 1000
SEED     = 7                                     # 固定种子保证可比
NPROC    = 2                                     # 并行核数(2核机器)
OUT      = "results/tune_results.csv"

os.makedirs("results", exist_ok=True)


def run_single(args):
    """运行单个 NP×φ×func 组合, 返回 best fitness。"""
    np_, phi, func_idx = args
    eval_f, lb, ub, fopt = get_suite("cec2010", func_idx, DIM)
    pso = RCIPSO(dim=DIM, NP=np_, phi=phi, lb=lb, ub=ub, seed=SEED)
    _, best, fes, _ = pso.optimize(eval_f, FES)
    return {"NP": np_, "phi": phi, "func": func_idx, "best": best, "fes": fes}


def main():
    # 全网格组合
    combos = [(np_, phi, f) for np_, phi, f in itertools.product(NP_LIST, PHI_LIST, FUNCS)]
    print(f"总组合数: {len(combos)} = {len(NP_LIST)}NP × {len(PHI_LIST)}φ × {len(FUNCS)}函数")

    t0 = time.time()
    results = []
    if NPROC > 1:
        with Pool(NPROC) as pool:
            for i, r in enumerate(pool.imap_unordered(run_single, combos)):
                results.append(r)
                if (i + 1) % 30 == 0:
                    print(f"  进度 {i+1}/{len(combos)}, 用时 {time.time()-t0:.0f}s")
    else:
        for i, args in enumerate(combos):
            results.append(run_single(args))
            if (i + 1) % 30 == 0:
                print(f"  进度 {i+1}/{len(combos)}, 用时 {time.time()-t0:.0f}s")

    # 保存原始结果
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["NP", "phi", "func", "best", "fes"])
        w.writeheader()
        for r in sorted(results, key=lambda x: (x["NP"], x["phi"], x["func"])):
            w.writerow(r)
    print(f"原始结果已保存: {OUT} (用时 {time.time()-t0:.0f}s)")

    # ---- 计算排名 ----
    # 对每个函数, 在所有 30 组配置间按 best 排名(越小越好, 排名1=最优)
    # 然后每组配置取 6 个函数的平均排名
    rank_data = {}   # (NP,phi) -> {func: rank}
    for f in FUNCS:
        fbest = {r["NP"]: r["best"] for r in results if r["func"] == f}
        # 同 NP 下可能有不同 phi, 这里用 (NP,phi) 全组合
        items = [(r["NP"], r["phi"], r["best"]) for r in results if r["func"] == f]
        items.sort(key=lambda x: x[2])  # best 升序
        rank_map = {}
        for rank, (np_, phi, _) in enumerate(items, start=1):
            rank_map[(np_, phi)] = rank
        for k, v in rank_map.items():
            rank_data.setdefault(k, {})[f] = v

    # 汇总: 平均排名 + 平均适应度(几何)
    summary = []
    for (np_, phi), fmap in rank_data.items():
        ranks = list(fmap.values())
        bests = [next(r["best"] for r in results if r["NP"] == np_ and r["phi"] == phi and r["func"] == f)
                 for f in FUNCS]
        summary.append({
            "NP": np_, "phi": phi,
            "avg_rank": float(np.mean(ranks)),
            "best_rank": int(min(ranks)),
            "avg_best": float(np.exp(np.mean(np.log(np.maximum(bests, 1e-300))))),
        })
    summary.sort(key=lambda x: x["avg_rank"])

    out2 = "results/tune_summary.csv"
    with open(out2, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["NP", "phi", "avg_rank", "best_rank", "avg_best"])
        w.writeheader()
        for s in summary:
            w.writerow(s)
    print(f"汇总已保存: {out2}")
    print("\n=== 平均排名 Top 10 配置 ===")
    for s in summary[:10]:
        print(f"  NP={s['NP']:>4}  φ={s['phi']:.1f}  平均排名={s['avg_rank']:.2f}  平均适应度={s['avg_best']:.2e}")


if __name__ == "__main__":
    main()
