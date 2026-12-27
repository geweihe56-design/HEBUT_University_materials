# -*- coding: utf-8 -*-
"""
正式实验：在 CEC2010(20) + CEC2013(15) 1000-D LSGO 套件上运行 RCI-PSO。
论文设置：NP=900, phi=0.3, TS_min=2, TS_max=25, FES_max=3000*D。
按函数并行（multiprocessing），每个函数跑 runs 次取 median/mean/std。
输出：results/results_<suite>.csv
"""
import os, time, csv, argparse, multiprocessing as mp
import numpy as np

from rci_pso import RCIPSO


def run_single_function(args):
    suite, idx, dim, NP, phi, runs, fes_mult, seed0 = args
    from test_functions import get_suite
    eval_f, lb, ub, fopt = get_suite(suite, idx, dim)
    fes_max = int(fes_mult * dim)
    bests = []
    t0 = time.time()
    for r in range(runs):
        pso = RCIPSO(dim=dim, NP=NP, phi=phi, lb=lb, ub=ub, seed=seed0 + r)
        _, best, _, _ = pso.optimize(eval_f, fes_max)
        bests.append(float(best))
    bests = np.array(bests)
    dt = time.time() - t0
    row = {
        "suite": suite, "idx": idx,
        "best_list": ";".join(f"{v:.6e}" for v in bests),
        "median": float(np.median(bests)),
        "mean": float(np.mean(bests)),
        "std": float(np.std(bests)),
        "f_opt": float(fopt),
        "runs": runs, "time_s": round(dt, 1),
    }
    print(f"[{suite} F{idx}] median={row['median']:.6e}  {dt:.0f}s", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["cec2010", "cec2013", "both"], default="both")
    ap.add_argument("--dim", type=int, default=1000)
    ap.add_argument("--np", type=int, default=900)
    ap.add_argument("--phi", type=float, default=0.3)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--fes-mult", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--funcs", default="", help="逗号分隔的指定函数编号，如 19,20；空则跑全部")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    suites = ["cec2010", "cec2013"] if args.suite == "both" else [args.suite]
    funcs_filter = [int(x) for x in args.funcs.split(",") if x.strip()] if args.funcs else None
    tasks = []
    for s in suites:
        n = 20 if s == "cec2010" else 15
        for i in range(1, n + 1):
            if funcs_filter and i not in funcs_filter:
                continue
            tasks.append((s, i, args.dim, args.np, args.phi, args.runs,
                          args.fes_mult, i * 1000 + 1))

    print(f"共 {len(tasks)} 个函数任务, workers={args.workers}, runs={args.runs}")
    t_all = time.time()
    with mp.Pool(processes=args.workers) as pool:
        results = pool.map(run_single_function, tasks)
    print(f"全部完成, 总耗时 {time.time()-t_all:.0f}s")

    # 按 suite 分写 CSV
    for s in suites:
        rows = [r for r in results if r["suite"] == s]
        rows.sort(key=lambda r: r["idx"])
        path = os.path.join(args.outdir, f"results_{s}.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"已写入: {path}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
