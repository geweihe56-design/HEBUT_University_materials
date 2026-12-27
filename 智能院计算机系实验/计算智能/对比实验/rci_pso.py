# -*- coding: utf-8 -*-
"""
RCI-PSO: Random Contrastive Interaction for Particle Swarm Optimization
in High-Dimensional Environment
(Qiang Yang et al., IEEE TEVC, vol.28, no.4, 2024)

复现实现，严格按照论文 Algorithm 1 与公式(3)(4)(6)。
- 随机交互拓扑（当前进化信息，而非历史信息）
- 对比支配者引导：仅当拓扑中 >=2 个支配者时才更新，用 best 与 worst 两个支配者
- 动态拓扑尺寸调整：TS_t = TS_min + round((TS_max-TS_min)*sqrt(fes/MaxFEs))
"""

import numpy as np
from math import comb


class RCIPSO:
    def __init__(self, dim, NP=900, phi=0.3, TS_min=2, TS_max=25,
                 lb=-100.0, ub=100.0, seed=None):
        self.D = int(dim)
        self.NP = int(NP)
        self.phi = phi
        self.TS_min = int(TS_min)
        self.TS_max = int(TS_max)
        self.lb = float(lb)
        self.ub = float(ub)
        self.rng = np.random.default_rng(seed)

        # 位置均匀初始化于搜索空间
        self.X = self.rng.uniform(self.lb, self.ub, (self.NP, self.D))
        # 速度初始化为 0（与 CSO / LLSO 等大规模 PSO 变体一致）
        self.V = np.zeros((self.NP, self.D))
        self.fitness = np.full(self.NP, np.inf)

    def evaluate_swarm(self, eval_func):
        """对初始群体逐个评估适应度，返回消耗的评价次数。"""
        for i in range(self.NP):
            self.fitness[i] = eval_func(self.X[i])
        return self.NP

    def compute_TS(self, fes, fes_max):
        """动态拓扑尺寸，式(6)。"""
        ts = self.TS_min + round(
            (self.TS_max - self.TS_min) * np.sqrt(fes / fes_max))
        return max(self.TS_min, min(self.TS_max, int(ts)))

    def optimize(self, eval_func, fes_max, track_best=False, verbose=False):
        """
        主优化循环（Algorithm 1）。
        eval_func: 单个候选解 -> 适应度（越小越好）
        fes_max  : 最大适应度评价次数
        返回: best_X, best_fitness, 消耗的 fes 数
        """
        fes = self.evaluate_swarm(eval_func)
        best_idx = int(np.argmin(self.fitness))
        best_fit = self.fitness[best_idx]
        best_X = self.X[best_idx].copy()

        hist = [] if track_best else None
        hist_fes = [] if track_best else None

        while fes < fes_max:
            ts = self.compute_TS(fes, fes_max)
            # 为所有粒子一次性生成随机交互拓扑（替换抽样，保证 TS 个不同粒子）
            topo = np.array([
                self.rng.choice(self.NP, size=ts, replace=False)
                for _ in range(self.NP)
            ])

            for i in range(self.NP):
                peers = topo[i]
                # 支配者：f(X_j) <= f(X_i)
                dom = peers[self.fitness[peers] <= self.fitness[i]]
                if dom.size >= 2:
                    # 对比支配者：best(适应度最小) 与 worst(适应度最大)
                    fdom = self.fitness[dom]
                    best = dom[np.argmin(fdom)]
                    worst = dom[np.argmax(fdom)]

                    r1 = self.rng.random(self.D)
                    r2 = self.rng.random(self.D)
                    r3 = self.rng.random(self.D)
                    # 式(3)
                    self.V[i] = (r1 * self.V[i]
                                 + r2 * (self.X[best] - self.X[i])
                                 + self.phi * r3 * (self.X[worst] - self.X[i]))
                    # 式(4)
                    self.X[i] = self.X[i] + self.V[i]
                    # 位置越界处理：clamp 到搜索边界
                    np.clip(self.X[i], self.lb, self.ub, out=self.X[i])

                    self.fitness[i] = eval_func(self.X[i])
                    fes += 1

                    if self.fitness[i] < best_fit:
                        best_fit = self.fitness[i]
                        best_X = self.X[i].copy()

            if track_best:
                hist.append(best_fit)
                hist_fes.append(fes)
            if verbose:
                print(f"fes={fes}/{fes_max}  TS={ts}  best={best_fit:.6e}")

        self.hist_fes = hist_fes
        return best_X, best_fit, fes, hist


# 论文公式(5)：粒子 i 的隐式更新概率（用于对拍 Fig.2）
def update_probability(rank, NP, TS):
    """rank: 适应度排名（0 为最好，rank 越小越好）；rank 从 0 计。"""
    rank = int(rank)
    r = rank          # 排名（0-based），即论文中 rank(i)
    # 比粒子更好的粒子数 = rank（0-based 时恰好等于排名）
    better = r
    worse = NP - 1 - r
    total = comb(NP - 1, TS)
    # 拓扑中 0 个支配者 + 1 个支配者 的组合数
    n0 = comb(worse, TS)                      # 0 个支配者
    n1 = comb(better, 1) * comb(worse, TS - 1) if TS - 1 >= 0 and worse >= TS - 1 else 0  # 恰好1个支配者
    return 1.0 - (n0 + n1) / total
