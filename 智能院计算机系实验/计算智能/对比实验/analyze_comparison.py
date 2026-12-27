# -*- coding: utf-8 -*-
"""
对比实验汇总分析：从 comparison_raw.csv 聚合
- 每(套件,函数,算法) 对 3 次独立运行取 best/median/mean/std
- 每函数按 mean 排名（越小越好），统计平均排名与胜场
- 输出 comparison_summary.csv / comparison_table.md
"""
import csv, os
import numpy as np
from collections import defaultdict

RAW = "results/comparison_raw.csv"
OUT_CSV = "results/comparison_summary.csv"
OUT_MD = "results/comparison_table.md"
ALGS = ["RCI-PSO", "SDLSO", "APSODEE"]
SUITES = [("cec2010", 20), ("cec2013", 15)]


def load_raw():
    data = defaultdict(list)
    with open(RAW, newline="") as f:
        for r in csv.DictReader(f):
            data[(r["suite"], int(r["func"]), r["alg"])].append(float(r["best"]))
    return data


def main():
    data = load_raw()
    rows = []
    rank_acc = {a: [] for a in ALGS}
    wins = {a: 0 for a in ALGS}
    per_suite_rank = {s: {a: [] for a in ALGS} for s, _ in SUITES}
    per_suite_wins = {s: {a: 0 for a in ALGS} for s, _ in SUITES}

    for suite, nfunc in SUITES:
        for func in range(1, nfunc + 1):
            means = {}
            for alg in ALGS:
                vals = data.get((suite, func, alg), [])
                if len(vals) == 0:
                    continue
                arr = np.array(vals)
                means[alg] = arr.mean()
                rows.append(dict(suite=suite, func=func, alg=alg,
                                 n=len(arr), best=arr.min(),
                                 median=np.median(arr), mean=arr.mean(),
                                 std=arr.std(ddof=0)))
            if len(means) == 3:
                order = sorted(ALGS, key=lambda a: means[a])
                for rk, alg in enumerate(order, 1):
                    rank_acc[alg].append(rk)
                    per_suite_rank[suite][alg].append(rk)
                wins[order[0]] += 1
                per_suite_wins[suite][order[0]] += 1

    if not rows:
        print("暂无数据")
        return

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["suite", "func", "alg", "n",
                                          "best", "median", "mean", "std"])
        w.writeheader()
        for r in sorted(rows, key=lambda x: (x["suite"], x["func"], x["alg"])):
            w.writerow({k: (f"{v:.6e}" if isinstance(v, float) else v)
                        for k, v in r.items()})

    # 生成 markdown 表格
    lines = ["# 三算法对比结果（3 次独立运行取均值）\n"]
    for suite, nfunc in SUITES:
        avail = sorted({f for (s, f, a) in data if s == suite})
        if not avail:
            continue
        lines.append(f"\n## {suite.upper()}（1000-D，每函数 MaxFEs=3,000,000）\n")
        header = "| 函数 | " + " | ".join(
            f"{a} 均值(std)" for a in ALGS) + " | 最优 |"
        lines.append(header)
        lines.append("|" + "---|" * (len(ALGS) + 2))
        for func in avail:
            cells = []
            means = {}
            for a in ALGS:
                vals = data.get((suite, func, a), [])
                if vals:
                    arr = np.array(vals)
                    means[a] = arr.mean()
                    cells.append(f"{arr.mean():.3e} ({arr.std():.1e})")
                else:
                    cells.append("—")
            best = min(means, key=means.get) if means else "—"
            lines.append(f"| F{func} | " + " | ".join(cells) + f" | **{best}** |")
        # 平均排名
        lines.append(f"\n**平均排名**（{suite}）：")
        for a in ALGS:
            rs = per_suite_rank[suite][a]
            if rs:
                lines.append(f"- {a}: {np.mean(rs):.2f}，胜 {per_suite_wins[suite][a]}/{len(rs)} 函数")
        lines.append("")

    lines.append("\n## 总体")
    for a in ALGS:
        if rank_acc[a]:
            lines.append(f"- {a}: 总平均排名 {np.mean(rank_acc[a]):.2f}，"
                         f"共胜 {wins[a]}/{len(rank_acc[a])} 函数")

    with open(OUT_MD, "w") as f:
        f.write("\n".join(lines))

    # 控制台输出
    print("=" * 60)
    for suite, _ in SUITES:
        for a in ALGS:
            rs = per_suite_rank[suite][a]
            if rs:
                print(f"{suite} {a:8s} 平均排名={np.mean(rs):.2f} "
                      f"胜{per_suite_wins[suite][a]}/{len(rs)}")
    print("-" * 60)
    print(f"汇总已写入 {OUT_CSV} 与 {OUT_MD}")


if __name__ == "__main__":
    main()
