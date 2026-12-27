import sys
sys.path.insert(0, '/sessions/practical-tender-rubin/mnt/22年C题/玻璃分析/代码')
from data_common import load_f2_clean, COMP, COMP_SHORT, comp_matrix
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = "/sessions/practical-tender-rubin/mnt/22年C题/玻璃分析"
RES, FIG = f"{BASE}/结果表格", f"{BASE}/图表"
rng = np.random.default_rng(2022)

from fonts_common import setup_fonts
setup_fonts()

C_TYPE = {"高钾": "#1B9E77", "铅钡": "#7570B3"}

def savefig(fig, name):
    fig.savefig(f"{FIG}/{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [图] {name}")

f2, f1, f3 = load_f2_clean()
unw = f2[f2['状态'] == '未风化状态']

# ==================== 4a 相关矩阵计算 ====================
print("===== 4a CLR变换 + Spearman相关 =====")

def clr_transform(X):
    #中心对数比变换：clr(x)_j = ln(x_j / g(x))；0值以最小检出限一半替代
    X = X.astype(float)
    eps = 0.05  # 检出限的一半
    Xp = np.where(X > 0, X, eps)
    G = np.exp(np.log(Xp).mean(axis=1))
    return np.log(Xp / G[:, None])

def corr_matrix(X):
    n, p = X.shape
    R = np.zeros((p, p))
    P = np.ones((p, p))
    for i in range(p):
        for j in range(p):
            if i == j:
                R[i, j] = 1.0
                P[i, j] = 0.0
                continue
            r, pv = stats.spearmanr(X[:, i], X[:, j])
            R[i, j] = r
            P[i, j] = pv
    return R, P

res = {}
for T in ['高钾', '铅钡']:
    d = unw[unw['类型'] == T]
    X = comp_matrix(d)
    # 仅保留非恒0成分列
    use = [j for j in range(len(COMP)) if X[:, j].std() > 1e-9]
    Xc = clr_transform(X[:, use])
    R, P = corr_matrix(Xc)
    res[T] = dict(X=X, use=use, Xc=Xc, R=R, P=P, n=len(d))
    Rdf = pd.DataFrame(R, index=[COMP_SHORT[u] for u in use],columns=[COMP_SHORT[u] for u in use]).round(3)
    Rdf.to_csv(f"{RES}/表4-{'1' if T == '高钾' else '2'}_{T}玻璃CLR相关矩阵.csv",encoding='utf-8-sig')
    print(f"{T}: n={len(d)}，成分维度={len(use)}")

# 显著关联对（α=0.05）
def sig_pairs(R, P, labels):
    pairs = []
    p = R.shape[0]
    for i in range(p):
        for j in range(i + 1, p):
            if P[i, j] < 0.05:
                pairs.append((labels[i], labels[j], round(R[i, j], 3), round(P[i, j], 4)))
    return sorted(pairs, key=lambda x: -abs(x[2]))

pair_rows = []
for T in ['高钾', '铅钡']:
    lab = [COMP_SHORT[u] for u in res[T]['use']]
    for (a, b, r, p) in sig_pairs(res[T]['R'], res[T]['P'], lab):
        pair_rows.append([T, f"{a}-{b}", r, p, '正相关' if r > 0 else '负相关'])
pdf = pd.DataFrame(pair_rows, columns=['类型', '成分对', 'Spearman ρ', 'p值', '方向'])
pdf.to_csv(f"{RES}/表4-3_显著关联对汇总.csv", index=False, encoding='utf-8-sig')
for T in ['高钾', '铅钡']:
    sub = pdf[pdf['类型'] == T]
    print(f"\n{T}显著关联对（{len(sub)}对）：")
    print(sub.to_string(index=False))

# ==================== 4b 两类差异对比 ====================
print("\n===== 4b 两类关联结构差异 =====")
lab_k = [COMP_SHORT[u] for u in res['高钾']['use']]
lab_p = [COMP_SHORT[u] for u in res['铅钡']['use']]
set_k = {(a, b) if a < b else (b, a) for (a, b, r, p) in sig_pairs(res['高钾']['R'], res['高钾']['P'], lab_k)}
set_p = {(a, b) if a < b else (b, a) for (a, b, r, p) in sig_pairs(res['铅钡']['R'], res['铅钡']['P'], lab_p)}
common = set_k & set_p
only_k = set_k - set_p
only_p = set_p - set_k
print(f"高钾显著关联 {len(set_k)} 对，铅钡显著关联 {len(set_p)} 对")
print(f"共同关联 {len(common)} 对：{sorted(common)}")
print(f"高钾特有 {len(only_k)} 对：{sorted(only_k)}")
print(f"铅钡特有 {len(only_p)} 对：{sorted(only_p)}")

diff_rows = [
    ['显著关联对数', len(set_k), len(set_p)],
    ['共同关联对数', len(common), len(common)],
    ['特有关联对数', len(only_k), len(only_p)],
]
# 共同关联对的方向一致性
same_dir, opp_dir = 0, 0
Rk, Rp = res['高钾']['R'], res['铅钡']['R']
ik = {c: i for i, c in enumerate(lab_k)}
ip = {c: i for i, c in enumerate(lab_p)}
for (a, b) in common:
    rk = Rk[ik[a], ik[b]]
    rpb = Rp[ip[a], ip[b]]
    if rk * rpb > 0:
        same_dir += 1
    else:
        opp_dir += 1
diff_rows.append(['共同关联中同向对数', same_dir, same_dir])
diff_rows.append(['共同关联中反向对数', opp_dir, opp_dir])
dd = pd.DataFrame(diff_rows, columns=['指标', '高钾玻璃', '铅钡玻璃'])
dd.to_csv(f"{RES}/表4-4_两类关联差异对比.csv", index=False, encoding='utf-8-sig')
print(dd.to_string(index=False))

# 原始数据Spearman对照（未做CLR）
ctrl_rows = []
for T in ['高钾', '铅钡']:
    X = res[T]['X']
    use = res[T]['use']
    R, P = corr_matrix(X[:, use])
    ctrl_rows.append([T, '原始比例数据', R[np.triu_indices(R.shape[0], 1)].min(),
                      R[np.triu_indices(R.shape[0], 1)].max(),
                      int((P < 0.05).sum() / 2)])
    Rr, Pr = corr_matrix(clr_transform(X[:, use]))
    ctrl_rows.append([T, 'CLR变换后', Rr[np.triu_indices(Rr.shape[0], 1)].min(),
                      Rr[np.triu_indices(Rr.shape[0], 1)].max(),
                      int((Pr < 0.05).sum() / 2)])
cd = pd.DataFrame(ctrl_rows, columns=['类型', '口径', 'ρ最小值', 'ρ最大值', '显著关联对数'])
cd.to_csv(f"{RES}/表4-5_原始数据相关对照.csv", index=False, encoding='utf-8-sig')
print("\n原始数据 vs CLR变换 对照：")
print(cd.to_string(index=False))

# ==================== 图表 ====================
# 图4-1 相关矩阵热图
import matplotlib.colors as mcolors
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
for ax, T in zip(axes, ['高钾', '铅钡']):
    R, P = res[T]['R'], res[T]['P']
    lab = [COMP_SHORT[u] for u in res[T]['use']]
    p = R.shape[0]
    mask = np.zeros_like(R, dtype=bool)
    mask[np.triu_indices(p, 1)] = True
    vmax = max(0.6, np.abs(R).max())
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    im = ax.imshow(R, cmap='RdBu_r', norm=norm)
    ax.set_xticks(range(p), lab, rotation=90, fontsize=8)
    ax.set_yticks(range(p), lab, fontsize=8)
    ax.tick_params(axis='x', pad=1)
    for i in range(p):
        for j in range(p):
            if i != j:
                if P[i, j] < 0.05:
                    ax.scatter(j, i, s=14, c='white', edgecolor='k',linewidth=0.4, zorder=3)
                ax.text(j, i, f"{R[i, j]:.2f}", ha='center', va='center',
                        fontsize=6.8, color='0.1')
    ax.set_title(f"{T}玻璃（CLR变换后Spearman相关，n={res[T]['n']}）", fontsize=10.5)
    ax.set_aspect('equal')
# 色条：独立定位的 cax（位于整图右侧，与两个热力图面板留有明确间距）
fig.tight_layout(rect=[0, 0, 0.87, 1])
cax = fig.add_axes([0.885, 0.32, 0.012, 0.36])
cb = fig.colorbar(im, cax=cax)
cb.set_label('Spearman 相关系数 ρ', fontsize=9)
cb.ax.tick_params(labelsize=8)
fig.suptitle('两类玻璃化学成分相关矩阵（白点=显著关联 p<0.05）', fontsize=11, y=1.0)
savefig(fig, '图4-1_两类相关矩阵热图')

# 图4-2 显著关联网络对比
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
for ax, T in zip(axes, ['高钾', '铅钡']):
    R, P = res[T]['R'], res[T]['P']
    lab = [COMP_SHORT[u] for u in res[T]['use']]
    p = R.shape[0]
    ang = np.linspace(0, 2 * np.pi, p, endpoint=False)
    pos = {i: (np.cos(a), np.sin(a)) for i, a in enumerate(ang)}
    for i in range(p):
        for j in range(i + 1, p):
            if P[i, j] < 0.05:
                xi, yi = pos[i]
                xj, yj = pos[j]
                col = '#D95F02' if R[i, j] > 0 else '#2C7FB8'
                ax.plot([xi, xj], [yi, yj], color=col, lw=1.0 + 1.6 * abs(R[i, j]),
                        alpha=0.55, zorder=1)
    # 节点大小=该成分在类内的平均含量
    X = res[T]['X'][:, res[T]['use']]
    meanv = X.mean(axis=0)
    for i in range(p):
        ax.scatter(*pos[i], s=40 + 9 * meanv[i], color=C_TYPE[T],edgecolor='white', zorder=2)
        ax.text(pos[i][0] * 1.12, pos[i][1] * 1.12, lab[i], ha='center',
                va='center', fontsize=8.5)
    ax.set_xlim(-1.28, 1.28)
    ax.set_ylim(-1.28, 1.28)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(f"{T}玻璃（显著关联 {int((P < 0.05).sum() / 2)} 对）", fontsize=10.5)
handles = [plt.Line2D([0], [0], color='#D95F02', lw=2, label='正相关'),
           plt.Line2D([0], [0], color='#2C7FB8', lw=2, label='负相关')]
fig.suptitle('显著关联网络对比（线宽=|ρ|，节点大小=平均含量）', fontsize=11, y=1.0)
fig.tight_layout(rect=[0, 0.07, 1, 1])
fig.legend(handles=handles, frameon=False, fontsize=9, loc='lower center',bbox_to_anchor=(0.5, 0.02), ncol=2)
savefig(fig, '图4-2_显著关联网络对比')

# 图4-3 两类玻璃成分平行坐标图（标准化轮廓）
def comp_col(name):
    return COMP[COMP_SHORT.index(name)]

SIG8 = ['SiO2', 'K2O', 'CaO', 'Al2O3', 'Fe2O3', 'PbO', 'BaO', 'SrO']
cols8 = [comp_col(s) for s in SIG8]
X8 = np.nan_to_num(unw[cols8].values.astype(float), nan=0.0)
mu, sd = X8.mean(axis=0), X8.std(axis=0)
Z = (X8 - mu) / np.where(sd > 0, sd, 1)
fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
for ax, T, col_main in zip(axes, ['高钾', '铅钡'],[C_TYPE['高钾'], C_TYPE['铅钡']]):
    m = (unw['类型'] == T).values
    ZT = Z[m]
    for row in ZT:
        ax.plot(SIG8, row, color=col_main, alpha=0.32, lw=0.9)
    ax.plot(SIG8, ZT.mean(axis=0), color='#111111', lw=2.4, label='类内均值')
    ax.plot(SIG8, np.zeros(len(SIG8)), 'k:', lw=0.8, alpha=0.4)
    ax.set_title(f"{T}玻璃（n={len(ZT)}）", fontsize=10.5)
    ax.set_ylabel('标准化含量（z-score）', fontsize=9.5)
    ax.tick_params(axis='x', labelsize=8.8, rotation=20)
    ax.spines[['top', 'right']].set_visible(False)
fig.suptitle('两类玻璃未风化状态样本的显著成分标准化轮廓（平行坐标图）', fontsize=11.5, y=1.01)
fig.tight_layout(rect=[0, 0.11, 1, 1])
fig.legend([plt.Line2D([0], [0], color='#111111', lw=2.4)],
           ['类内均值（n=39，两种类型各自）'], frameon=False, fontsize=9.5,
           loc='lower center', bbox_to_anchor=(0.5, 0.03), ncol=1)
savefig(fig, '图4-3_两类玻璃平行坐标')

print("\n===== 问题4求解完成 =====")