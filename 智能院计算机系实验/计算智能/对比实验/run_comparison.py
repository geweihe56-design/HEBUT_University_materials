# -*- coding: utf-8 -*-
"""
论文第二部分：算法对比实验
RCI-PSO vs SDLSO vs APSODEE
- CEC2010 (F1..F20) + CEC2013 (F1..F15)，1000-D
- 每函数每算法独立运行 3 次，记录 best/median/mean/std
- MaxFEs = 3000*D = 3,000,000
- 2 进程并行，结果增量写入 CSV（支持断点续跑）
"""
import os, csv, time, sys
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

DIM = 1000
FES = 3_000_000
RUNS = 3
OUT = "results/comparison_raw.csv"

# 每个 worker 内部缓存测试函数（CEC2013 Benchmark 不可 pickle）
_FUNC_CACHE = {}


def _get_func(suite, idx):
    key = (suite, idx)
    if key not in _FUNC_CACHE:
        from test_functions import get_suite
        _FUNC_CACHE[key] = get_suite(suite, idx, DIM)
    return _FUNC_CACHE[key]


def make_alg(name, lb, ub, seed):
    if name == "RCI-PSO":
        from rci_pso import RCIPSO
        return RCIPSO(DIM, NP=900, phi=0.3, lb=lb, ub=ub, seed=seed)
    if name == "SDLSO":
        from sdlso import SDLSO
        return SDLSO(DIM, NP=400, lb=lb, ub=ub, seed=seed)
    if name == "APSODEE":
        from apsodee import APSODEE
        return APSODEE(DIM, N=1000, phi=0.3, lb=lb, ub=ub, seed=seed)
    raise ValueError(name)


def run_one(arg):
    suite, idx, alg, run = arg
    eval_f, lb, ub, fopt = _get_func(suite, idx)
    seed = 100 + run  # 每个 run 用不同种子，保证 3 次独立
    opt = make_alg(alg, lb, ub, seed)
    t0 = time.time()
    bx, bf, used, _ = opt.optimize(eval_f, FES)
    dt = time.time() - t0
    return dict(suite=suite, func=idx, alg=alg, run=run,
                best=bf, f_opt=fopt, err=bf - fopt,
                fes=used, time_s=round(dt, 1))


def load_done():
    done = set()
    if os.path.exists(OUT):
        with open(OUT, newline="") as f:
            for r in csv.DictReader(f):
                done.add((r["suite"], int(r["func"]), r["alg"], int(r["run"])))
    return done


def main():
    jobs = []
    suites = [("cec2010", range(1, 21)), ("cec2013", range(1, 16))]
    algs = ["RCI-PSO", "SDLSO", "APSODEE"]
    for suite, rng in suites:
        for idx in rng:
            for alg in algs:
                for run in range(RUNS):
                    jobs.append((suite, idx, alg, run))

    done = load_done()
    todo = [j for j in jobs if j not in done]
    print(f"总任务 {len(jobs)}，已完成 {len(done)}，待运行 {len(todo)}", flush=True)

    os.makedirs("results", exist_ok=True)
    new_file = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["suite", "func", "alg", "run",
                                          "best", "f_opt", "err", "fes", "time_s"])
        if new_file:
            w.writeheader()
        t_start = time.time()
        with Pool(2) as pool:
            for k, res in enumerate(pool.imap_unordered(run_one, todo, chunksize=1)):
                w.writerow(res)
                f.flush()
                el = (time.time() - t_start) / 60
                print(f"[{k+1}/{len(todo)}] {res['suite']} F{res['func']} "
                      f"{res['alg']} run{res['run']} best={res['best']:.3e} "
                      f"({res['time_s']}s, 已用 {el:.1f}min)", flush=True)


if __name__ == "__main__":
    main()
