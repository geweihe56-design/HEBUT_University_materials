# -*- coding: utf-8 -*-
"""
SDLSO: Adaptive Stochastic Dominant Learning Swarm Optimizer
(Qiang Yang et al., IEEE Trans. Cybernetics, vol.52, no.3, pp.1960-1976, 2022)

严格按论文 Algorithm 1 与公式(2)(3)(4) 实现：
- 每个粒子从当前群体随机选 2 个不同 exemplar（均不等于自身）
- 仅当两个 exemplar 都支配该粒子（f(x_b1)<=f(x_i) 且 f(x_b2)<=f(x_i)）时才更新
- 排序使 f(x_b1) <= f(x_b2) <= f(x_i)，b1 为更优 exemplar
- 式(2)  v_i = r1*v_i + r2*(x_b1 - x_i) + beta*r3*(x_b2 - x_i)
- 式(3)  x_i = x_i + v_i
- 式(4)  beta_i = 0.5 - 0.2*exp(-(f_i - f_b2 + xi)/(f_i - f_b1 + xi))   （beta∈[0.3,0.5]）
- r1,r2,r3 ∈ [0,1] 均匀随机；1000-D 论文取 NP=400
"""

import numpy as np


class SDLSO:
    def __init__(self, dim, NP=400, xi=1e-12, lb=-100.0, ub=100.0, seed=None):
        self.D = int(dim)
        self.NP = int(NP)
        self.xi = float(xi)
        self.lb = float(lb)
        self.ub = float(ub)
        self.rng = np.random.default_rng(seed)

        self.X = self.rng.uniform(self.lb, self.ub, (self.NP, self.D))
        self.V = np.zeros((self.NP, self.D))
        self.fitness = np.full(self.NP, np.inf)

    def evaluate_swarm(self, eval_func):
        for i in range(self.NP):
            self.fitness[i] = eval_func(self.X[i])
        return self.NP

    def optimize(self, eval_func, fes_max, track_best=False, verbose=False):
        fes = self.evaluate_swarm(eval_func)
        best_idx = int(np.argmin(self.fitness))
        best_fit = self.fitness[best_idx]
        best_X = self.X[best_idx].copy()
        hist = [] if track_best else None
        hist_fes = [] if track_best else None

        N = self.NP
        while fes < fes_max:
            # 为每个粒子随机抽 2 个不同且不等于自身的 exemplar
            # 向量化：抽随机排列偏移，保证 b1,b2,i 互不相同
            rnd1 = self.rng.integers(1, N, N)
            rnd2 = self.rng.integers(1, N - 1, N)
            b1 = (np.arange(N) + rnd1) % N
            b2 = (np.arange(N) + rnd2) % N
            # 处理 b2 与 b1 重合：若重合则再偏移 1
            coll = b2 == b1
            b2[coll] = (b2[coll] + 1) % N

            fb1 = self.fitness[b1]
            fb2 = self.fitness[b2]
            fi = self.fitness
            # 两个 exemplar 都支配当前粒子
            mask = (fb1 <= fi) & (fb2 <= fi)
            upd = np.nonzero(mask)[0]

            if upd.size > 0:
                # 保证 fb1 <= fb2（b1 更优）
                bi1 = b1[upd]
                bi2 = b2[upd]
                f1 = self.fitness[bi1]
                f2 = self.fitness[bi2]
                swap = f2 < f1
                tb = bi1[swap].copy()
                bi1[swap] = bi2[swap]
                bi2[swap] = tb
                f1i = np.where(swap, f2, f1)
                f2i = np.where(swap, f1, f2)
                f_up = self.fitness[upd]

                # 式(4) 自适应 beta
                num = f_up - f2i + self.xi
                den = f_up - f1i + self.xi
                beta = 0.5 - 0.2 * np.exp(-num / den)
                beta = beta[:, None]

                r1 = self.rng.random((upd.size, self.D))
                r2 = self.rng.random((upd.size, self.D))
                r3 = self.rng.random((upd.size, self.D))

                self.V[upd] = (r1 * self.V[upd]
                               + r2 * (self.X[bi1] - self.X[upd])
                               + beta * r3 * (self.X[bi2] - self.X[upd]))
                self.X[upd] = self.X[upd] + self.V[upd]
                np.clip(self.X[upd], self.lb, self.ub, out=self.X[upd])

                for k, i in enumerate(upd):
                    val = eval_func(self.X[i])
                    self.fitness[i] = val
                    fes += 1
                    if val < best_fit:
                        best_fit = val
                        best_X = self.X[i].copy()

            if track_best:
                hist.append(best_fit)
                hist_fes.append(fes)
            if verbose and fes % (N * 50) < N:
                print(f"fes={fes}/{fes_max}  best={best_fit:.6e}")

        self.hist_fes = hist_fes
        return best_X, best_fit, fes, hist
