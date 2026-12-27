# -*- coding: utf-8 -*-
"""
消融实验结果统计分析
====================
读取 run_experiment.py 生成的原始 CSV, 计算论文第IV-D节所需统计量:

  * 每个 (配置, 函数) 的最优适应度 (多轮取中位数/均值/标准差)
  * Friedman 平均秩次 (在每函数上对配置按最优适应度升序排名, 1=最优;
    越小越优)
  * 每配置在多少个函数上取得全体最佳 (#Best)
  * 两两比较的 Wilcoxon 秩和检验 w/t/l (需足够多独立运行; 当前演示实验
    为单轮, 将明确标注并仅报告秩次与#Best)
  * 按问题类别汇总 (可分离/部分可分离/完全不可分离)

输出:
  results/stats_{tag}.csv          : 每配置平均秩次 + #Best
  results/detail_{tag}.csv         : 每(配置,函数)最优值 宽表
  results/wtl_{tag}.csv            : 若有足够多轮, 生成 w/t/l 汇总
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "results")

PROP = {1:"sep",2:"sep",3:"sep",
        4:"single",5:"single",6:"single",7:"single",8:"single",
        9:"multi",10:"multi",11:"multi",12:"multi",
        13:"multi",14:"multi",15:"multi",
        16:"full",17:"full",18:"full",19:"full",20:"full"}


def friedman_ranks(pivot):
    """pivot: DataFrame(config x func), 值越小越好. 返回每配置的平均秩次.
    在每个函数列上按升序排名(1=最佳), 再对所有函数取平均.
    排名用 ties 平均秩. 返回 (avg_rank Series, rank_df)."""
    rank_df = pivot.rank(axis=0, ascending=True)   # 每列升序排名, 1=最小(最优)
    avg_rank = rank_df.mean(axis=1)
    return avg_rank, rank_df


def best_count(pivot):
    """每配置在多少个函数上取得该函数下的最小(最优)值."""
    best_idx = pivot.idxmin(axis=0)   # 每列最优配置
    return best_idx.value_counts().reindex(pivot.index).fillna(0).astype(int)


def wilcoxon_against(ref, pivot):
    """以 ref 配置为基准, 对其他每配置做配对 Wilcoxon(基于每函数的值).
    返回 {config: (wins, ties, losses)}; w = ref 显著优于该配置的函数数.
    需要每个配置在每函数上有多轮结果(此处仅演示秩次, 多轮时另行计算)."""
    out = {}
    for c in pivot.columns:
        if c == ref:
            out[c] = None
            continue
        w, t, l = 0, 0, 0
        for f in pivot.index:
            # 单值无法做检验; 此处仅占位. 多轮时用两列样本.
            a, b = pivot.loc[f, ref], pivot.loc[f, c]
            if a < b: w += 1
            elif a == b: t += 1
            else: l += 1
        out[c] = (w, t, l)
    return out


def load_raw(tag):
    path = os.path.join(OUT, f"raw_{tag}.csv")
    df = pd.read_csv(path)
    return df


def analyze(tag, base_ref="RCI", min_runs_for_wilcoxon=6):
    df = load_raw(tag)
    n_runs = df["run"].nunique()

    # 宽表: 行=config, 列=func, 值=最优适应度
    pivot = df.pivot_table(index="config", columns="func",
                           values="best", aggfunc="median")

    avg_rank, rank_df = friedman_ranks(pivot)
    nbest = best_count(pivot)

    stats_df = pd.DataFrame({
        "avg_rank": avg_rank.round(3),
        "n_best": nbest,
    }).sort_values("avg_rank")
    stats_df.to_csv(os.path.join(OUT, f"stats_{tag}.csv"))

    # 明细宽表(每配置每函数最优值, 科学计数)
    detail = pivot.copy()
    detail.to_csv(os.path.join(OUT, f"detail_{tag}.csv"))

    # w/t/l (相对基准配置) —— 演示实验单轮时以"逐函数胜平负"代替, 明确标注
    wtl = wilcoxon_against(base_ref, pivot.T)
    wtl_df = pd.DataFrame.from_dict(
        {c: (v if v else (np.nan, np.nan, np.nan))
         for c, v in wtl.items()}, orient="index",
        columns=["w", "t", "l"])
    wtl_df.to_csv(os.path.join(OUT, f"wtl_{tag}.csv"))

    print("=" * 70)
    print(f"[stats] tag={tag}  runs/config/function={n_runs}  "
          f"(w/t/l 为相对 {base_ref} 的逐函数计数, 非秩和检验)")
    print(stats_df.to_string())
    print("\n-- 按函数类别的平均秩次 --")
    cats = {"separable": [1,2,3], "single-group": list(range(4,9)),
            "multi-group": list(range(9,16)), "fully-nonsep": list(range(16,21))}
    for name, fs in cats.items():
        fs = [f for f in fs if f in rank_df.columns]   # 仅统计数据中实际存在的函数
        if not fs:
            continue
        rr = rank_df[fs].mean(axis=1)
        print(f"  {name:12s}: " +
              ", ".join(f"{c}:{rr[c]:.2f}" for c in rr.sort_values().index))
    print("=" * 70)
    return stats_df, detail, rank_df


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "full_D1000_1000x_r1"
    analyze(tag)
