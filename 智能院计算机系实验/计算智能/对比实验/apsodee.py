# -*- coding: utf-8 -*-
"""
APSODEE: Adaptive Particle Swarm Optimizer with Decoupled Exploration
and Exploitation for Large-Scale Optimization
(Dongyang Li et al., Swarm and Evolutionary Computation, vol.60, 100789, 2021)

严格按论文 Algorithm 1/2/3 与公式(6)(7)(8)(10)(12)(13) 实现：
- 解耦学习结构：探索 exemplar 与开发 exemplar 分别独立选择，同时作用
- 探索策略（Algorithm 1）：基于适应度地形的局部稀疏度 LSD，把拥挤区粒子
  引导到稀疏区。LSD 综合 con（拥挤度,式6）与 dis（分布,式7），式(8)
- 开发策略（Algorithm 2）：随机多子群，每组最优作为开发 exemplar，
  子群数 g_num=ceil(N/s)，式(10)；子群大小 s 随 FEs 从小到大三阶段自适应
- 主框架（Algorithm 3）：仅当粒子同时进入探索与开发更新集（交集）时才更新
      式(12) v_i = w*v_i + phi*r1*(p_expl - x_i) + r2*(p_exploit - x_i)
      式(13) x_i = x_i + v_i
  w,r1,r2 ∈ (0,1)；论文参数 N=1000, phi=0.3, S={2,4,8,10,20,25,40,50}
"""

import numpy as np
from math import ceil


class APSODEE:
    def __init__(self, dim, N=1000, phi=0.3, S=(2, 4, 8, 10, 20, 25, 40, 50),
                 lb=-100.0, ub=100.0, seed=None):
        self.D = int(dim)
        self.N = int(N)
        self.phi = float(phi)
        self.S = list(S)
        self.lb = float(lb)
        self.ub = float(ub)
        self.rng = np.random.default_rng(seed)

        self.X = self.rng.uniform(self.lb, self.ub, (self.N, self.D))
        self.V = np.zeros((self.N, self.D))
        self.fitness = np.full(self.N, np.inf)

    def evaluate_swarm(self, eval_func):
        for i in range(self.N):
            self.fitness[i] = eval_func(self.X[i])
        return self.N

    def compute_LSD(self):
        """式(6)(7)(8)：在适应度空间计算每个粒子的局部稀疏度 LSD。返回原索引顺序的 LSD。"""
        N = self.N
        order = np.argsort(self.fitness, kind="mergesort")  # 适应度升序
        sf = self.fitness[order]
        L = sf[-1] - sf[0]

        con = np.zeros(N)
        dis = np.zeros(N)
        if L > 1e-30 and N > 2:
            gap = sf[1:] - sf[:-1]          # 相邻适应度间隔，长度 N-1
            l1 = np.zeros(N)
            l2 = np.zeros(N)
            l1[1:] = gap                    # l_i,1 = f(i)-f(i-1)
            l2[:-1] = gap                   # l_i,2 = f(i+1)-f(i)
            con = (l1 + l2) / L
            mx = np.maximum(l1, l2)
            with np.errstate(divide="ignore", invalid="ignore"):
                dis = np.where(mx > 1e-30, np.minimum(l1, l2) / np.maximum(mx, 1e-30), 0.0)
            # 最优、最差粒子 LSD 置 0（论文规定）
            con[0] = 0.0
            con[-1] = 0.0
            dis[0] = 0.0
            dis[-1] = 0.0

        LSD = np.zeros(N)
        if con.max() > 1e-30 and dis.max() > 1e-30:
            LSD = (con / con.max()) * (dis / dis.max())
            LSD[0] = 0.0
            LSD[-1] = 0.0

        LSD_orig = np.zeros(N)
        LSD_orig[order] = LSD
        return LSD_orig

    def select_exploration(self, LSD):
        """Algorithm 1：返回探索 exemplar 索引数组（-1 表示该粒子不参与探索更新）。"""
        N = self.N
        expl = np.full(N, -1, dtype=int)
        rank_order = np.argsort(LSD, kind="mergesort")   # LSD 由小到大（拥挤->稀疏）
        rank = np.empty(N, dtype=int)
        rank[rank_order] = np.arange(N)

        r = self.rng.random()                              # 每代随机更新比例
        sel = np.nonzero(rank < N * r)[0]
        ks = rank[sel]
        valid = (ks + 1) < N
        sel = sel[valid]
        ks = ks[valid]
        # 从 LSD 更高（rank 更大）的粒子中随机选一个作为探索 exemplar
        offset = (self.rng.random(len(sel)) * (N - ks - 1)).astype(int)
        pick_rank = ks + 1 + offset
        expl[sel] = rank_order[pick_rank]
        return expl

    def select_exploitation(self, s):
        """Algorithm 2：返回开发 exemplar 索引数组（-1 表示不参与，即组内最优）。"""
        N = self.N
        g_num = ceil(N / s)                              # 式(10)
        perm = self.rng.permutation(N)
        # 前 g_num-1 组每组 s 个，最后一组取剩余
        labels = np.repeat(np.arange(g_num - 1), s)
        remain = N - labels.size
        if remain > 0:
            labels = np.concatenate([labels, np.full(remain, g_num - 1)])
        grp_id = np.empty(N, dtype=int)
        grp_id[perm] = labels[:N]

        # 每组适应度最优的粒子
        order_g = np.lexsort((self.fitness, grp_id))
        sg = grp_id[order_g]
        is_first = np.ones(N, dtype=bool)
        is_first[1:] = sg[1:] != sg[:-1]
        best_particles = order_g[is_first]
        best_groups = sg[is_first]
        group_best = np.empty(g_num, dtype=int)
        group_best[best_groups] = best_particles

        exploit = group_best[grp_id]
        return exploit

    def optimize(self, eval_func, fes_max, track_best=False, verbose=False):
        fes = self.evaluate_swarm(eval_func)
        best_idx = int(np.argmin(self.fitness))
        best_fit = self.fitness[best_idx]
        best_X = self.X[best_idx].copy()
        hist = [] if track_best else None
        hist_fes = [] if track_best else None
        N = self.N
        n_stage = len(self.S)

        while fes < fes_max:
            # 自适应子群大小：随 FEs 从小到大（n_stage 个阶段均分）
            stage = min(int(fes / fes_max * n_stage), n_stage - 1)
            s = self.S[stage]

            LSD = self.compute_LSD()
            expl = self.select_exploration(LSD)
            exploit = self.select_exploitation(s)

            upd1 = expl >= 0
            upd2 = exploit != np.arange(N)
            upd = np.nonzero(upd1 & upd2)[0]

            if upd.size > 0:
                w = self.rng.random((upd.size, self.D))
                r1 = self.rng.random((upd.size, self.D))
                r2 = self.rng.random((upd.size, self.D))
                self.V[upd] = (w * self.V[upd]
                               + self.phi * r1 * (self.X[expl[upd]] - self.X[upd])
                               + r2 * (self.X[exploit[upd]] - self.X[upd]))
                self.X[upd] = self.X[upd] + self.V[upd]
                np.clip(self.X[upd], self.lb, self.ub, out=self.X[upd])

                for i in upd:
                    val = eval_func(self.X[i])
                    self.fitness[i] = val
                    fes += 1
                    if val < best_fit:
                        best_fit = val
                        best_X = self.X[i].copy()

            if track_best:
                hist.append(best_fit)
                hist_fes.append(fes)
            if verbose and fes % (N * 20) < N:
                print(f"fes={fes}/{fes_max}  s={s}  best={best_fit:.6e}")

        self.hist_fes = hist_fes
        return best_X, best_fit, fes, hist
