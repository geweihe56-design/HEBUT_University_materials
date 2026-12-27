# -*- coding: utf-8 -*-
"""
消融实验运行脚本
================
在 CEC2010 (1000-D) 上运行论文第IV-D节消融研究涉及的全部算法配置,
保存每个 (配置, 函数, 运行) 的最优适应度。

算法配置(共23个):
  Exp1 RCI机制有效性: RCI, 2R, 2RD, 2CP, 2RP, 2RDP     (6)
  Exp2 自适应 vs 固定TS: 自适应RCI + TS=5,10,15,20,25,30,35,40  (9)
  Exp3 TSmax敏感性:     TSmax=5,10,15,20,25,30,35,40   (8)

用 multiprocessing 在多个核上并行; 各配置在同一函数上使用相同的初始随机种子
(common random numbers), 使对比更干净。
"""

import os
import time
import csv
import numpy as np
import multiprocessing as mp
from cec2010 import CEC2010
from rci_pso import run_rci, algorithm_configs

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT_DIR, exist_ok=True)

# 每个 worker 进程只构建一次 CEC2010 套件(含大旋转矩阵), 避免逐任务重建
_SUITE = None
_SUITE_D = 1000


def _init_worker(D):
    global _SUITE, _SUITE_D
    _SUITE_D = D
    _SUITE = CEC2010(D=D, m=50, seed=0)


def _one_task(args):
    """单个 (config, function, run) 的计算任务. 返回一行结果."""
    cfg_name, func_idx, run_idx, D, FES_max, phi, seed_base = args
    import numpy as np
    from rci_pso import run_rci, algorithm_configs

    suite = _SUITE
    cfg = algorithm_configs()[cfg_name]
    # common random numbers: 同一函数下不同配置共享相同初始种群/随机流
    seed = seed_base + 1000 * func_idx + run_idx
    t0 = time.time()
    res = run_rci(suite.F[func_idx], D=D, NP=900, phi=phi,
                  FES_max=FES_max, seed=seed, **cfg)
    dt = time.time() - t0
    return dict(config=cfg_name, func=func_idx, run=run_idx,
                best=float(res["best_f"]), fes=res["fes"],
                n_update=res["n_update"], gen=res["gen"], time_s=dt)


def run_sweep(D=1000, FES_max=None, runs=1, phi=0.3, seed_base=0,
              nproc=None, configs=None, funcs=None, tag="default"):
    """运行消融扫描.

    tag: 结果文件名标记.
    """
    if FES_max is None:
        FES_max = 3000 * D
    if nproc is None:
        nproc = max(1, mp.cpu_count())
    all_cfgs = algorithm_configs()
    if configs is None:
        configs = list(all_cfgs.keys())
    if funcs is None:
        funcs = list(range(1, 21))

    out = os.path.join(OUT_DIR, f"raw_{tag}.csv")

    # ---- 增量保存: 载入已完成任务(断点续跑) ----
    done = set()
    rows = []
    if os.path.exists(out):
        with open(out) as fh:
            rd = csv.DictReader(fh)
            for r in rd:
                done.add((r["config"], int(r["func"]), int(r["run"])))
                rows.append(r)
        print(f"[resume] loaded {len(rows)} existing rows from {out}")

    tasks = [(c, fi, ri, D, FES_max, phi, seed_base)
             for c in configs for fi in funcs for ri in range(runs)
             if (c, fi, ri) not in done]

    print(f"[run] D={D} FES_max={FES_max} runs={runs} nproc={nproc} "
          f"tasks_to_run={len(tasks)} (total={len(configs)*len(funcs)*runs})")

    t0 = time.time()
    n_start = len(rows)
    if tasks:
        fh = open(out, "a", newline="")
        writer = None

        def _write_row(r):
            nonlocal writer
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=["config", "func", "run",
                                            "best", "fes", "n_update", "gen", "time_s"])
                if n_start == 0:
                    writer.writeheader()
            writer.writerow(r)
            fh.flush()                     # 每条完成即落盘

        with mp.Pool(nproc, initializer=_init_worker, initargs=(D,)) as pool:
            for k, row in enumerate(pool.imap_unordered(_one_task, tasks), 1):
                rows.append(row)
                _write_row(row)
                if k % 20 == 0 or k == len(tasks):
                    el = time.time() - t0
                    print(f"  [{k}/{len(tasks)}] {el:.0f}s done, "
                          f"avg {el/k:.1f}s/task", flush=True)
        fh.close()
    wall = time.time() - t0

    # 规范化输出
    with open(out, "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=["config", "func", "run", "best",
                                           "fes", "n_update", "gen", "time_s"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[run] done. wall={wall:.0f}s  rows={len(rows)}  saved -> {out}")
    return out


if __name__ == "__main__":
    import sys
    tag = sys.argv[1] if len(sys.argv) > 1 else "demo"
    D = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    fe = sys.argv[3] if len(sys.argv) > 3 else None   # e.g. 1500x or 1000x
    runs = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    np_ = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    # 可选第 6 参数: 逗号分隔的函数子集, 如 "1,2,3,5,7" (默认全部 20 个)
    funcs = None
    if len(sys.argv) > 6 and sys.argv[6].strip():
        funcs = [int(x) for x in sys.argv[6].split(",") if x.strip()]

    FES_max = None
    if fe is not None:
        # fe like "1000x" means 1000*D
        FES_max = int(float(fe.rstrip("x")) * D)
    run_sweep(D=D, FES_max=FES_max, runs=runs, nproc=np_, funcs=funcs,
              tag=f"D{D}_{fe or 'full'}x_r{runs}")
