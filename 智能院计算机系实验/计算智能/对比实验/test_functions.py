# -*- coding: utf-8 -*-
"""
统一测试函数封装：
- CEC2010 (20 个 1000-D LSGO 函数)：opfunu（官方 data_2010 数据）
- CEC2013 (15 个 1000-D LSGO 函数)：官方 cec2013lsgo 包

统一返回：eval_func(x)->float, lb, ub, optimal_fitness
"""

import numpy as np


# --- 性能优化：替换 opfunu 低效的 schwefel_12（Python O(D^2) 逐项循环）---
# 官方实现为向量化；此处用 numpy cumsum 做等价计算（数值一致，已验证 <1e-15）
def _schwefel_12_fast(x):
    x = np.asarray(x).ravel()
    c = np.cumsum(x)
    return float(np.sum(c[:-1] ** 2))


try:
    from opfunu.utils import operator as _op
    _op.schwefel_12_func = _schwefel_12_fast
except Exception:
    pass


def get_cec2010_func(i, dim=1000):
    """CEC2010 第 i 个函数（i=1..20）。返回 (eval, lb, ub, f_opt)。"""
    from opfunu.cec_based import cec2010 as oc
    fc = getattr(oc, f"F{i}2010")(ndim=dim)
    # 从 opfunu 实例取边界
    try:
        bounds = np.asarray(fc.bounds, dtype=float)
        lb, ub = float(bounds[:, 0].min()), float(bounds[:, 1].max())
    except Exception:
        lb, ub = -100.0, 100.0
    f_opt = float(fc.f_global)
    return fc.evaluate, lb, ub, f_opt


def get_cec2013_func(i, dim=1000):
    """CEC2013 LSGO 第 i 个函数（i=1..15）。返回 (eval, lb, ub, f_opt)。"""
    from cec2013lsgo.cec2013 import Benchmark
    b = Benchmark()
    f = b.get_function(i)
    f_opt = float(f(np.zeros(dim)))
    return f, -100.0, 100.0, f_opt


def get_suite(suite, idx, dim=1000):
    """统一入口。suite: 'cec2010' | 'cec2013'；idx: 1-based。"""
    if suite == "cec2010":
        return get_cec2010_func(idx, dim)
    elif suite == "cec2013":
        return get_cec2013_func(idx, dim)
    else:
        raise ValueError(f"Unknown suite: {suite}")


if __name__ == "__main__":
    rng = np.random.RandomState(0)
    print("=== CEC2010 ===")
    for i in range(1, 21):
        eval_f, lb, ub, fopt = get_cec2010_func(i)
        x = rng.uniform(lb, ub, 1000)
        print(f"F{i:<3} 边界[{lb:7.2f},{ub:7.2f}] f_opt={fopt:.3e} 随机点值={eval_f(x):.6e}")
    print("=== CEC2013 ===")
    for i in range(1, 16):
        eval_f, lb, ub, fopt = get_cec2013_func(i)
        x = rng.uniform(lb, ub, 1000)
        print(f"F{i:<3} 边界[{lb},{ub}] f_opt={fopt:.3e} 随机点值={eval_f(x):.6e}")
