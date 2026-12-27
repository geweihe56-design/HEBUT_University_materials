# -*- coding: utf-8 -*-
"""
RCI-PSO 及第IV-D节消融研究全部算法变体的复现
============================================
论文: "A Random Contrastive Interaction for Particle Swarm Optimization in
Large-Scale Environments" (RCI-PSO, IEEE TEVC 2023)

实现内容:
  1) 基准 RCI-PSO (论文算法1 + 公式(3)(4)(6)):
       - 每个粒子从当前群体随机选取 TS 个不同粒子构成交互拓扑
       - 仅当拓扑中至少存在两个支配者( f(x_j) <= f(x_i) )时才更新
       - 被更新的粒子由"最佳支配者"与"最差支配者"两个对比样本引导
       - 动态拓扑规模:  TS_i = TS_min + round((TS_max-TS_min)*sqrt(FEs/MaxFEs))
  2) 消融变体(IV-D.1, RCI 机制有效性):
       - RCI-PSO-2R : 从拓扑中随机选取两个粒子引导(无支配约束)
       - RCI-PSO-2RD: 从拓扑中随机选取两个"支配者"引导(有>=2支配约束)
       - RCI-PSO-2CP: 基于历史个人最优 pbest, 最佳/最差支配 pbest 引导
       - RCI-PSO-2RP: 基于 pbest, 随机两个 pbest 引导
       - RCI-PSO-2RDP: 基于 pbest, 随机两个"支配" pbest 引导
  3) 固定 TS 版本 (IV-D.2):  TS 固定为 5,10,15,20,25,30,35,40
  4) TSmax 敏感性版本 (IV-D.3): TS_max = 5,10,15,20,25,30,35,40

算法为按"整代"向量化的实现: 同一代内各粒子的更新互不依赖(引导者位置在
该代内保持不变), 因此可并行批量更新与批量评估, 效率较高。
"""

import numpy as np

VARIANT_DEFS = {
    # key: (use_pbest, guide_mode)  use_pbest: 是否基于历史个人最优
    # guide_mode: 'contrast'(最优+最差支配) | 'random2'(随机两个) | 'random2dom'(随机两个支配)
    "RCI":       dict(use_pbest=False, guide_mode="contrast"),
    "2R":        dict(use_pbest=False, guide_mode="random2"),
    "2RD":       dict(use_pbest=False, guide_mode="random2dom"),
    "2CP":       dict(use_pbest=True,  guide_mode="contrast"),
    "2RP":       dict(use_pbest=True,  guide_mode="random2"),
    "2RDP":      dict(use_pbest=True,  guide_mode="random2dom"),
}


def _sample_topology(NP, TS, rng, mode="fast"):
    """为每个粒子从其余 NP-1 个粒子中抽取 TS 个粒子构成交互拓扑, 返回 (NP,TS).

    mode:
      'fast' : 有放回抽样 O(NP*TS), 行内可能出现重复(概率很小, 影响可忽略);
               适用于大批量实验以显著降低每代开销.
      'distinct' : 无放回(argpartition), 保证行内互异, 严格符合论文"TS个不同粒子",
               复杂度 O(NP*(NP-1)).
    """
    base = np.arange(NP)[:, None]
    if mode == "fast":
        pos = rng.integers(0, NP - 1, (NP, TS))
        return np.where(pos < base, pos, pos + 1)
    else:
        r = rng.random((NP, NP - 1))
        pos = np.argpartition(r, TS - 1, axis=1)[:, :TS]
        return np.where(pos < base, pos, pos + 1)


def _pick_guides(idx, f_neigh, mask, mode, f_self, rng):
    """在拓扑邻居中为每个粒子挑选两个引导者(最佳与最差), 返回 (g_best, g_worst).

    f_neigh: (NP,TS) 邻居的适应度 (f 或 pbest_f, 取决于变体)
    mask:    (NP,TS) 支配掩码
    mode:
      'contrast'   : 最佳支配者 + 最差支配者 (论文默认, 确定性)
      'random2'    : 随机两个粒子 (用于2R/2RP, mask 不用于约束)
      'random2dom' : 随机两个支配者 (用于2RD/2RDP)
    """
    NP, TS = f_neigh.shape
    ar = np.arange(NP)
    if mode == "random2":
        # 随机两个拓扑粒子, 按适应度排序成 最佳/最差
        c1 = rng.integers(0, TS, NP)
        c2 = rng.integers(0, TS, NP)
        # 保证两列不同: 若相同则取下一个
        same = (c1 == c2)
        c2 = np.where(same, (c2 + 1) % TS, c2)
        g1 = idx[ar, c1]
        g2 = idx[ar, c2]
        f1 = f_neigh[ar, c1]
        f2 = f_neigh[ar, c2]
        swap = f1 > f2
        g_best = np.where(swap, g2, g1)
        g_worst = np.where(swap, g1, g2)
        return g_best, g_worst

    if mode == "contrast":
        # 最佳支配者 = 支配者中适应度最小; 最差支配者 = 适应度最大
        wbest = np.where(mask, f_neigh, np.inf)
        wworst = np.where(mask, f_neigh, -np.inf)
        g_best = idx[ar, np.argmin(wbest, axis=1)]
        g_worst = idx[ar, np.argmax(wworst, axis=1)]
        return g_best, g_worst

    if mode == "random2dom":
        # 随机两个支配者: 用随机权重, 支配者中最小权重 -> 一个随机支配者;
        # 支配者中最大权重 -> 另一个随机支配者 (权重连续, >=2 个支配者时必然不同)
        rw = rng.random((NP, TS))
        w1 = np.where(mask, rw, -np.inf)
        w2 = np.where(mask, rw, np.inf)
        g1 = idx[ar, np.argmax(w1, axis=1)]
        g2 = idx[ar, np.argmin(w2, axis=1)]
        # 按适应度排序成 最佳/最差
        f1 = f_neigh[ar, np.argmax(w1, axis=1)]
        f2 = f_neigh[ar, np.argmin(w2, axis=1)]
        swap = f1 > f2
        g_best = np.where(swap, g2, g1)
        g_worst = np.where(swap, g1, g2)
        return g_best, g_worst

    raise ValueError(mode)


def run_rci(func, D, NP=900, phi=0.3, TS_min=2, TS_max=25, FES_max=None,
            variant="RCI", seed=0, lower=-100.0, upper=100.0, fix_TS=None,
            track=True, sampling="fast"):
    """运行一个 RCI-PSO(或其消融变体)实例.

    参数:
      func    : CEC2010 单函数 (支持 (N,D)->(N,) 与 (D,)->标量)
      D       : 维度
      NP      : 群体规模 (论文默认 900)
      phi     : 控制最差支配者学习强度 (论文默认 0.3)
      TS_min  : 动态TS下界 (论文 2)
      TS_max  : 动态TS上界 (论文 25; 敏感性实验取不同值)
      FES_max : 最大适应度评估次数 (论文 3000*D)
      variant : RCI/2R/2RD/2CP/2RP/2RDP
      seed    : 随机种子
      fix_TS  : 若给定, 则固定拓扑规模为该值 (IV-D.2 固定TS实验)
      track   : 是否记录收敛历史(每代全局最优), 供画收敛曲线

    返回 dict: best_f, best_x, fes, history(list of best_f per eval-count sample),
               n_update(更新次数), gen(代数)
    """
    if FES_max is None:
        FES_max = 3000 * D
    cfg = VARIANT_DEFS[variant]
    use_pbest = cfg["use_pbest"]
    guide_mode = cfg["guide_mode"]
    rng = np.random.default_rng(seed)

    x = rng.uniform(lower, upper, (NP, D)).astype(np.float64)
    v = np.zeros((NP, D), dtype=np.float64)
    f = np.asarray(func(x), dtype=np.float64)

    pbest_x = x.copy()
    pbest_f = f.copy()

    fes = int(NP)
    best_idx = int(np.argmin(f))
    best_f = float(f[best_idx])
    best_x = x[best_idx].copy()

    # 收敛历史采样点(按 FES 进度)
    hist_points = np.unique(np.linspace(0, FES_max, 61, dtype=int)).tolist()
    hist_points = [p for p in hist_points if p >= 0]
    history = []
    hist_ptr = 0
    n_update = 0
    gen = 0

    while fes < FES_max:
        gen += 1
        # ---------- 拓扑规模 ----------
        if fix_TS is not None:
            TS = int(fix_TS)
        else:
            TS = TS_min + int(round((TS_max - TS_min) * np.sqrt(fes / FES_max)))
        TS = int(min(TS, NP - 1))
        if TS < 2:
            TS = 2

        idx = _sample_topology(NP, TS, rng, mode=sampling)   # (NP,TS)

        # ---------- 支配判定所用的适应度(当前 or pbest) ----------
        if use_pbest:
            val_neigh = pbest_f[idx]
            val_self = pbest_f
        else:
            val_neigh = f[idx]
            val_self = f
        mask = val_neigh <= val_self[:, None]           # 支配掩码

        # ---------- 选择引导者与更新掩码 ----------
        if guide_mode == "random2":
            update_mask = np.ones(NP, dtype=bool)       # 2R/2RP: 总是更新
        else:
            update_mask = mask.sum(axis=1) >= 2         # 至少两个支配者

        g_best, g_worst = _pick_guides(
            idx, val_neigh, mask, guide_mode, val_self, rng)

        # ---------- 批量更新 ----------
        if update_mask.any():
            iu = np.where(update_mask)[0]
            # 引导者位置(当前 or pbest)
            if use_pbest:
                xb = pbest_x[g_best[iu]]
                xw = pbest_x[g_worst[iu]]
            else:
                xb = x[g_best[iu]]
                xw = x[g_worst[iu]]

            r1 = rng.random((len(iu), D))
            r2 = rng.random((len(iu), D))
            r3 = rng.random((len(iu), D))

            v[iu] = r1 * v[iu] + r2 * (xb - x[iu]) + phi * r3 * (xw - x[iu])
            x[iu] = x[iu] + v[iu]

            # ---------- 批量评估 ----------
            f_new = np.asarray(func(x[iu]), dtype=np.float64)
            f[iu] = f_new
            fes += int(len(iu))
            n_update += int(len(iu))

            # ---------- 更新 pbest / 全局最优 ----------
            if use_pbest:
                imp = f_new < pbest_f[iu]
                if imp.any():
                    pbest_x[iu[imp]] = x[iu[imp]]
                    pbest_f[iu[imp]] = f_new[imp]
            cur_best = int(np.argmin(f))
            if f[cur_best] < best_f:
                best_f = float(f[cur_best])
                best_x = x[cur_best].copy()

        # ---------- 记录收敛历史 ----------
        while hist_ptr < len(hist_points) and fes >= hist_points[hist_ptr]:
            history.append(best_f)
            hist_ptr += 1

    # 补齐最后采样点
    while hist_ptr < len(hist_points):
        history.append(best_f)
        hist_ptr += 1

    return dict(best_f=best_f, best_x=best_x, fes=fes, history=history,
                hist_points=hist_points, n_update=n_update, gen=gen)


# ---------------------------------------------------------------------------
# 便捷封装: 按算法配置表运行
# ---------------------------------------------------------------------------
def algorithm_configs():
    """返回消融实验所需的全部算法配置 (名称 -> 参数字典)."""
    cfgs = {}
    # IV-D.1: RCI 机制有效性 (6个版本)
    for v in ["RCI", "2R", "2RD", "2CP", "2RP", "2RDP"]:
        cfgs[v] = dict(variant=v)
    # IV-D.2: 固定 TS (8个) —— 在基准 RCI 上固定 TS
    for ts in [5, 10, 15, 20, 25, 30, 35, 40]:
        cfgs[f"TS-fixed-{ts}"] = dict(variant="RCI", fix_TS=ts)
    # IV-D.3: TSmax 敏感性 (8个)
    for tsm in [5, 10, 15, 20, 25, 30, 35, 40]:
        cfgs[f"TSmax-{tsm}"] = dict(variant="RCI", TS_max=tsm)
    return cfgs


if __name__ == "__main__":
    from cec2010 import CEC2010
    import time
    suite = CEC2010(D=1000, m=50, seed=0)
    # 用 F1(便宜) 和 F20(最贵, 全旋转) 各测一次完整预算耗时
    for fi in [1, 20]:
        t0 = time.time()
        res = run_rci(suite.F[fi], D=1000, NP=900, phi=0.3,
                      FES_max=3000 * 1000, variant="RCI", seed=0)
        dt = time.time() - t0
        print(f"F{fi}: best={res['best_f']:.4e}  fes={res['fes']}  "
              f"gen={res['gen']}  time={dt:.1f}s")
