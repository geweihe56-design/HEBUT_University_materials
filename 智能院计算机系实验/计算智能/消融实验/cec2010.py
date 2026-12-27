# -*- coding: utf-8 -*-
"""
CEC2010 大规模全局优化(Large-Scale Global Optimization, LSGO)基准函数集复现
==========================================================================
论文复现用途: 复现"随机对比交互粒子群优化(RCI-PSO)"论文第IV-D节消融实验所需的
测试问题集 (1000维 CEC2010 LSOPs)。

CEC2010 共20个函数, 全局最优值均为 0。按可分性分为三类:
  * F1-F3:  完全可分离 (fully separable)
  * F4-F15: 部分可分离 (partially separable, 由若干大小为 m 的组构成)
      - F4-F8: 单组 (m=50)
      - F9-F11: D/(2m) 组 (m=50), 其余 D/2 个变量可分离
      - F12-F15: D/m 组 (m=50), 全部变量成组
  * F16-F20: 完全不可分离 (fully non-separable, 整个 D 维为一个大旋转组)

说明(科学严谨性):
  官方CEC2010竞赛提供的平移偏移量 o 与旋转矩阵 M 以数据文件形式发布(未随论文
  分发)。这里按照竞赛的生成约定, 用固定随机种子复现生成这些数据:
    * 平移向量 o_i ~ U(-80, 80)
    * 每个组的旋转矩阵为正交阵(由随机矩阵经QR分解得到)
  采用"先平移、再按组分块旋转、对剩余可分离变量保持不变、最后施加基本函数"
  的标准构造方式。由于所有算法都面对完全相同的问题实例, 消融对比的相对结论
  是有效且可复现的; 但绝对数值与原论文(使用官方数据)会有差异。

基本函数:
  elliptic   : sum (10^6)^{(i-1)/(D-1)} * z_i^2
  rastrigin  : sum (z_i^2 - 10*cos(2*pi*z_i) + 10)
  ackley     : -20*exp(-0.2*sqrt(mean z^2)) - exp(mean cos(2*pi*z)) + 20 + e
  schwefel12 : sum_i ( sum_{j<=i} z_j )^2
  rosenbrock : sum_{i=1..D-1} (100*(z_i^2 - z_{i+1})^2 + (z_i - 1)^2)
"""

import os
import numpy as np

# ----------------------------------------------------------------------------
# 基本函数 (z 已平移/旋转, 长度任意, 但 elliptic 的权重依赖总维度 D)
# ----------------------------------------------------------------------------

def elliptic(z, D):
    """Shifted Elliptic: 对每个分量施加随维度递增的权值 (10^6)^{(i-1)/(D-1)}."""
    w = np.power(1e6, np.arange(D, dtype=np.float64) / (D - 1.0))
    return np.sum(w * z * z, axis=-1)


def rastrigin(z):
    z2 = z * z
    return np.sum(z2 - 10.0 * np.cos(2.0 * np.pi * z) + 10.0, axis=-1)


def ackley(z, D):
    s1 = np.sum(z * z, axis=-1) / D
    s2 = np.sum(np.cos(2.0 * np.pi * z), axis=-1) / D
    return -20.0 * np.exp(-0.2 * np.sqrt(s1)) - np.exp(s2) + 20.0 + np.e


def schwefel12(z):
    # sum_{i=1..D} ( sum_{j<=i} z_j )^2   —— 用累计和实现
    s = np.cumsum(z, axis=-1)
    return np.sum(s * s, axis=-1)


def rosenbrock(z):
    zc = z[..., :-1]
    zn = z[..., 1:]
    return np.sum(100.0 * (zc * zc - zn) ** 2 + (zc - 1.0) ** 2, axis=-1)


# ----------------------------------------------------------------------------
# 平移向量 与 旋转矩阵 的生成 (固定种子, 可复现)
# ----------------------------------------------------------------------------

def _generate_shift(D, seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(-80.0, 80.0, D)


def _orthonormal_matrix(n, seed):
    """生成 n x n 的正交矩阵 (Gram-Schmidt / QR)."""
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n, n))
    q, _ = np.linalg.qr(M)
    return q


# ----------------------------------------------------------------------------
# 每个函数的分组构造
# ----------------------------------------------------------------------------
# 返回: (group_list, group_size, rot_seed_base, type)
# group_list: 形如 [(indices, rot_matrix), ...] 的组; indices 是0基变量下标

DEFAULT_M = 50

def _build_groups(D, ftype, m, seed):
    """按 CEC2010 规定构造各函数的分组结构与旋转矩阵."""
    idx = np.arange(D)
    if ftype == "single":               # F4-F8: 1 组, 大小 m
        groups = [(idx[:m].copy(), _orthonormal_matrix(m, seed + 1000))]
        grouped = idx[:m].copy()
        separable = idx[m:].copy()
    elif ftype == "half_multi":          # F9-F11: D/(2m) 组
        ngroups = D // (2 * m)
        groups = []
        grouped = []
        for g in range(ngroups):
            block = idx[g * m:(g + 1) * m].copy()
            groups.append((block, _orthonormal_matrix(m, seed + 2000 + g)))
            grouped.extend(block)
        grouped = np.array(grouped)
        separable = np.setdiff1d(idx, grouped, assume_unique=True)
    elif ftype == "full_multi":          # F12-F15: D/m 组
        ngroups = D // m
        groups = []
        grouped = []
        for g in range(ngroups):
            block = idx[g * m:(g + 1) * m].copy()
            groups.append((block, _orthonormal_matrix(m, seed + 3000 + g)))
            grouped.extend(block)
        grouped = np.array(grouped)
        separable = np.array([], dtype=int)
    elif ftype == "full_rot":            # F16-F20: 单一大组, 大小 D
        groups = [(idx.copy(), _orthonormal_matrix(D, seed + 4000))]
        grouped = idx.copy()
        separable = np.array([], dtype=int)
    else:
        raise ValueError(ftype)
    return groups, grouped, separable


class CEC2010:
    """CEC2010 基准函数集合.

    用法:
        suite = CEC2010(D=1000, m=50, seed=0)
        f = suite.F[1]        # 第1个函数
        val = f(x)            # x: (N,D) 或 (D,), 返回标量或(N,) —— 支持批量评估
    """

    def __init__(self, D=1000, m=DEFAULT_M, seed=0):
        self.D = D
        self.m = m
        self.seed = seed
        self.F = [None] + [self._make_function(i, seed + i) for i in range(1, 21)]
        self.names = [None] + [
            "F1  Shifted Elliptic (sep)",
            "F2  Shifted Rastrigin (sep)",
            "F3  Shifted Ackley (sep)",
            "F4  Single-group Elliptic",
            "F5  Single-group Rastrigin",
            "F6  Single-group Ackley",
            "F7  Single-group Schwefel1.2",
            "F8  Single-group Rosenbrock",
            "F9  D/2m-groups Elliptic",
            "F10 D/2m-groups Rastrigin",
            "F11 D/2m-groups Ackley",
            "F12 D/2m-groups Schwefel1.2",
            "F13 D/m-groups Rosenbrock",
            "F14 D/m-groups Rastrigin",
            "F15 D/m-groups Schwefel1.2",
            "F16 Fully-nonsep Elliptic",
            "F17 Fully-nonsep Rastrigin",
            "F18 Fully-nonsep Ackley",
            "F19 Fully-nonsep Schwefel1.2",
            "F20 Fully-nonsep Rosenbrock",
        ]
        # 问题类型属性 (用于按类别汇总, 对应论文表I的分类)
        self.props = [None] + [
            "sep", "sep", "sep",
            "single", "single", "single", "single", "single",
            "multi", "multi", "multi", "multi",
            "multi", "multi", "multi",
            "full", "full", "full", "full", "full",
        ]

    def _make_function(self, i, seed):
        D, m = self.D, self.m
        o = _generate_shift(D, seed)

        if i == 1:            # 完全可分离
            def f1(x):
                z = np.asarray(x, dtype=np.float64) - o
                return elliptic(z, D)
            return f1
        if i == 2:
            def f2(x):
                z = np.asarray(x, dtype=np.float64) - o
                return rastrigin(z)
            return f2
        if i == 3:
            def f3(x):
                z = np.asarray(x, dtype=np.float64) - o
                return ackley(z, D)
            return f3

        # 部分可分离 / 完全不可分离: 统一构造 "平移 -> 分组旋转 -> 基本函数"
        if 4 <= i <= 8:
            ftype, basic = "single", self._basic(i)
        elif 9 <= i <= 12:
            ftype, basic = "half_multi", self._basic(i)
        elif 13 <= i <= 15:
            ftype, basic = "full_multi", self._basic(i)
        else:  # 16-20
            ftype, basic = "full_rot", self._basic(i)

        groups, grouped, separable = _build_groups(D, ftype, m, seed)

        def make(basic_fn):
            def fn(x):
                z = np.asarray(x, dtype=np.float64) - o
                # z: (N,D) 或 (D,)
                single = (z.ndim == 1)
                if single:
                    z = z[None, :]
                y = z.copy()
                for block, M in groups:
                    y[:, block] = z[:, block] @ M
                out = basic_fn(y, D)
                return out[0] if single else out
            return fn
        return make(basic)

    def _basic(self, i):
        D = self.D
        def ell(z, D):    return elliptic(z, D)
        def ras(z, D):    return rastrigin(z)
        def ack(z, D):    return ackley(z, D)
        def sch(z, D):    return schwefel12(z)
        # CEC2010 约定: Rosenbrock 基本函数内部带 +1 平移, 使全局最优位于 x*=o 且 f*=0
        def ros(z, D):    return rosenbrock(z + 1.0)
        table = {4: ell, 5: ras, 6: ack, 7: sch, 8: ros,
                 9: ell, 10: ras, 11: ack, 12: sch,
                 13: ros, 14: ras, 15: sch,
                 16: ell, 17: ras, 18: ack, 19: sch, 20: ros}
        return table[i]


# ----------------------------------------------------------------------------
# 快速自检
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    suite = CEC2010(D=50, m=25, seed=0)     # 用小维度自检
    x = np.zeros((1, 50))
    for i in range(1, 21):
        v = suite.F[i](x)
        # 全部函数在 x=0 处不应为0 (因为平移偏移o非零), 应为一个合理数值
        print(f"F{i:02d}: f(0) = {float(v):.6e}   prop={suite.props[i]}")
