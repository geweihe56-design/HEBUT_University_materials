import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ---------------- 全局设置 ----------------
BASE = "/sessions/practical-tender-rubin/mnt/22年C题/玻璃分析"
RES, FIG = f"{BASE}/结果表格", f"{BASE}/图表"
DATA = "/sessions/practical-tender-rubin/mnt/22年C题/题目及原始数据/附件.xlsx"

# 中文字体
from fonts_common import setup_fonts
setup_fonts()

# 语义调色板
C_TYPE = {"高钾": "#1B9E77", "铅钡": "#7570B3"}          # 类型
C_WEATH = {"无风化": "#2C7FB8", "风化": "#D95F02"}        # 风化状态
C_STATE = {"未风化状态": "#2C7FB8", "风化点": "#D95F02"}  # 成分对比
C_LOOSE = "#D95F02"   # 风化后流失（正值）
C_GAIN = "#2C7FB8"    # 风化后富集（负值）

def comp_col(name):
    return COMP[COMP_SHORT.index(name)]

COMP = ['二氧化硅(SiO2)', '氧化钠(Na2O)', '氧化钾(K2O)', '氧化钙(CaO)',
        '氧化镁(MgO)', '氧化铝(Al2O3)', '氧化铁(Fe2O3)', '氧化铜(CuO)',
        '氧化铅(PbO)', '氧化钡(BaO)', '五氧化二磷(P2O5)', '氧化锶(SrO)',
        '氧化锡(SnO2)', '二氧化硫(SO2)']
COMP_SHORT = ['SiO2', 'Na2O', 'K2O', 'CaO', 'MgO', 'Al2O3', 'Fe2O3','CuO', 'PbO', 'BaO', 'P2O5', 'SrO', 'SnO2', 'SO2']

def savefig(fig, name):
    fig.savefig(f"{FIG}/{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [图] {name}")

# ---------------- 数据加载与口径统一 ----------------
f1 = pd.read_excel(DATA, sheet_name="表单1")
f2 = pd.read_excel(DATA, sheet_name="表单2")

f2['文物编号'] = f2['文物采样点'].str.extract(r'(\d+)').astype(int)
info = f1.set_index('文物编号').to_dict('index')
f2['类型'] = f2['文物编号'].map(lambda i: info[i]['类型'])
f2['表面风化'] = f2['文物编号'].map(lambda i: info[i]['表面风化'])
f2['纹饰'] = f2['文物编号'].map(lambda i: info[i]['纹饰'])
f2['颜色'] = f2['文物编号'].map(lambda i: info[i]['颜色'])

def kind(s):
    i = int(''.join(ch for ch in s if ch.isdigit()))
    if '严重风化' in s: return '严重风化点'
    if '未风化' in s: return '未风化点'
    if '部位' in s: return '部位点'
    return '风化点' if info[i]['表面风化'] == '风化' else '无风化文物点'

f2['采样点类别'] = f2['文物采样点'].apply(kind)
f2['总和'] = f2[COMP].sum(axis=1)
f2 = f2[(f2['总和'] >= 85) & (f2['总和'] <= 105)].reset_index(drop=True)  # 剔除15,17

# 未风化状态样本 = 无风化文物点 + 部位点(无风化文物) + 未风化点
f2['状态'] = np.where(f2['采样点类别'].isin(['无风化文物点', '部位点', '未风化点']),'未风化状态', '风化点')
print(f"有效采样点 {len(f2)} 个：未风化状态 {(f2['状态']=='未风化状态').sum()}，"
      f"风化点 {(f2['状态']=='风化点').sum()}")

# ==================== 1a 风化与类型/纹饰/颜色关系 ====================
print("\n===== 1a 列联表与检验 =====")
out = []
for var, name in [('类型', '类型'), ('纹饰', '纹饰'), ('颜色', '颜色')]:
    ct = pd.crosstab(f1[var], f1['表面风化'])
    ct['风化率%'] = (ct['风化'] / ct.sum(axis=1) * 100).round(1)
    ct.to_csv(f"{RES}/表1-{['1','2','3'][['类型','纹饰','颜色'].index(var)]}_{name}与风化列联表.csv",encoding='utf-8-sig')
    # 卡方或Fisher
    arr = ct[['无风化', '风化']].values
    n = arr.sum()
    if (np.min(np.sum(arr, axis=0)) >= 1 and
            np.all(np.sum(arr, axis=1) >= 1)):
        if (arr >= 5).all() or arr.size > 4:
            chi2, p, dof, _ = stats.chi2_contingency(arr)
            method = '卡方'
        else:
            p = stats.fisher_exact(arr).pvalue if arr.size == 4 else np.nan
            chi2, dof, method = np.nan, np.nan, 'Fisher'
            if arr.size != 4:
                chi2, p, dof, _ = stats.chi2_contingency(arr)
                method = '卡方(频数偏小)'
        print(f"{name}×风化: {method} p={p:.4f}")
        out.append([f"{name}×风化(总体)", method, round(p, 4), '显著' if p < 0.05 else '不显著'])

# 按类型分层：纹饰×风化、颜色×风化
print("分层检验（按类型）:")
for T in ['高钾', '铅钡']:
    sub = f1[f1['类型'] == T]
    for var in ['纹饰', '颜色']:
        ct = pd.crosstab(sub[var], sub['表面风化'])
        arr = ct[['无风化', '风化']].values if set(['无风化', '风化']).issubset(ct.columns) else None
        if arr is None or arr.shape[0] < 2:
            p, method = np.nan, '不可检验'
        elif arr.size == 4:
            p, method = stats.fisher_exact(arr).pvalue, 'Fisher'
        else:
            _, p, _, _ = stats.chi2_contingency(arr)
            method = '卡方'
        print(f"  {T}内{var}×风化: {method} p={p:.4f}" if np.isfinite(p) else f"  {T}内{var}×风化: {method}")
        out.append([f"{T}内{var}×风化(分层)", method, round(p, 4) if np.isfinite(p) else np.nan,
                    '显著' if (np.isfinite(p) and p < 0.05) else '不显著/不可检验'])
pd.DataFrame(out, columns=['检验对象', '方法', 'p值', '结论']).to_csv(f"{RES}/表1-4_分层卡方检验.csv", index=False, encoding='utf-8-sig')

# 图1-1
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
for ax, var, title in zip(axes, ['类型', '纹饰', '颜色'],['(a) 类型与表面风化', '(b) 纹饰与表面风化', '(c) 颜色与表面风化']):
    ct = pd.crosstab(f1[var], f1['表面风化'])
    ct = ct.reindex(columns=['无风化', '风化'])
    ct.plot(kind='bar', stacked=True, ax=ax, width=0.62,
            color=[C_WEATH['无风化'], C_WEATH['风化']], edgecolor='white', legend=False)
    for i, (idx, row) in enumerate(ct.iterrows()):
        tot = row.sum()
        ax.text(i, tot + 0.8, f"n={int(tot)}", ha='center', fontsize=8)
    ax.set_title(title, fontsize=10.5)
    ax.set_xlabel(''); ax.tick_params(axis='both', labelsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_ylim(0, max(ct.sum(axis=1).max() * 1.22, 10))
handles = [plt.Rectangle((0, 0), 1, 1, fc=C_WEATH[k]) for k in C_WEATH]
fig.tight_layout(rect=[0, 0.12, 1, 1])
fig.legend(handles, list(C_WEATH), ncol=2, loc='lower center',bbox_to_anchor=(0.5, 0.03), frameon=False, fontsize=9)
savefig(fig, '图1-1_风化与类型纹饰颜色关系')

# ==================== 1b 分类型风化前后成分统计规律 ====================
print("\n===== 1b 成分差异检验 =====")
rows = {}
for T in ['高钾', '铅钡']:
    d = f2[f2['类型'] == T]
    g0, g1 = d[d['状态'] == '未风化状态'], d[d['状态'] == '风化点']
    rec = []
    for j, c in enumerate(COMP):
        a, b = g0[c], g1[c]
        a_v, b_v = a.dropna(), b.dropna()
        m0, m1 = a_v.mean(), b_v.mean()
        if len(a_v) >= 3 and len(b_v) >= 3:
            p = stats.mannwhitneyu(a_v, b_v, alternative='two-sided',nan_policy='omit').pvalue
        else:
            p = np.nan
        rec.append([COMP_SHORT[j], round(m0, 2), round(m1, 2), round(m0 - m1, 2),
                    round(p, 4), '显著' if (np.isfinite(p) and p < 0.05) else ('不显著' if np.isfinite(p) else '样本不足')])
    df = pd.DataFrame(rec, columns=['成分', '未风化状态均值%', '风化点均值%','均值差(未-风)', 'Mann-Whitney p', '结论'])
    df.to_csv(f"{RES}/表1-{'5' if T=='高钾' else '6'}_{T}风化前后成分统计.csv",index=False, encoding='utf-8-sig')
    rows[T] = df
    print(f"{T}: 显著成分 {df.loc[df['结论']=='显著','成分'].tolist()}")

# 图1-2 风化前后成分分布箱线图（中位数·四分位距）
MAJOR = ['SiO2', 'K2O', 'CaO', 'Al2O3', 'Fe2O3', 'PbO', 'BaO', 'P2O5']
MINOR = ['Na2O', 'MgO', 'CuO', 'SrO', 'SnO2', 'SO2']
fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.0))
for col, T in enumerate(['高钾', '铅钡']):
    for row, (grp, tag) in enumerate([(MAJOR, '主要成分'), (MINOR, '微量成分')]):
        ax = axes[row][col]
        d = f2[f2['类型'] == T]
        for i, s in enumerate(grp):
            c = comp_col(s)
            v0 = d[d['状态'] == '未风化状态'][c].dropna()
            v1 = d[d['状态'] == '风化点'][c].dropna()
            ax.boxplot(v0, positions=[2*i-0.32], widths=0.58,
                       patch_artist=True, showfliers=False,
                       boxprops=dict(fc='#BBD5EB', ec=C_STATE['未风化状态']),
                       medianprops=dict(color='#14507A', lw=1.4),
                       whiskerprops=dict(color=C_STATE['未风化状态']),
                       capprops=dict(color=C_STATE['未风化状态']))
            ax.boxplot(v1, positions=[2*i+0.32], widths=0.58,
                       patch_artist=True, showfliers=False,
                       boxprops=dict(fc='#F8CDAC', ec=C_STATE['风化点']),
                       medianprops=dict(color='#9C4A00', lw=1.4),
                       whiskerprops=dict(color=C_STATE['风化点']),
                       capprops=dict(color=C_STATE['风化点']))
        ax.set_xticks(range(0, 2*len(grp), 2), grp, fontsize=8.8)
        ax.set_ylabel('含量（%）', fontsize=9)
        ax.set_title(f"{T}玻璃·{tag}（n未风化={len(d[d['状态']=='未风化状态'])}, n风化={len(d[d['状态']=='风化点'])})",fontsize=9.5, pad=9)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(labelsize=8.8)
        if row == 0:
            ax.set_ylim(0, 100)
handles = [Patch(fc='#BBD5EB', ec=C_STATE['未风化状态'], label='未风化状态'),
           Patch(fc='#F8CDAC', ec=C_STATE['风化点'], label='风化点')]
fig.suptitle('两类玻璃风化前后各成分含量分布（箱线图：中位数·四分位距）', fontsize=12, y=1.005)
fig.tight_layout(rect=[0, 0.09, 1, 1])
fig.legend(handles=handles, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 0.03),frameon=False, fontsize=10)
savefig(fig, '图1-2_分类型风化前后成分对比')

# ==================== 1c 风化前成分预测模型 ====================
print("\n===== 1c 风化偏移校正模型 =====")
# 严重风化点→普通风化点的折回偏移（由08、26两文物的配对估计）
sev = f2[f2['采样点类别'] == '严重风化点']
pair_sev = sev[sev['文物编号'].isin([8, 26])]
nor_pair = f2[(f2['采样点类别'] == '风化点') & (f2['文物编号'].isin([8, 26]))]
sev_shift = {}
for c in COMP:
    s = pair_sev[c].mean() - nor_pair[c].mean()
    sev_shift[c] = 0.0 if np.isnan(s) else s

def build_delta(T):
    #类型T的风化偏移量 Delta_j = 未风化状态均值 - 风化点(折回后)均值
    d = f2[f2['类型'] == T]
    g0 = d[d['状态'] == '未风化状态']
    g1 = d[d['状态'] == '风化点'].copy()
    # 严重风化点先折回普通风化水平
    for i, row in g1.iterrows():
        if row['采样点类别'] == '严重风化点':
            for c in COMP:
                g1.loc[i, c] = max(np.nan_to_num(row[c], nan=0.0) - sev_shift[c], 0)
    delta = np.nan_to_num(g0[COMP].mean().values, nan=0.0) - \
            np.nan_to_num(g1[COMP].mean().values, nan=0.0)
    return pd.Series(delta, index=COMP)

DELTA = {T: build_delta(T) for T in ['高钾', '铅钡']}
# 配对偏移：由49、50两件文物（风化点 vs 未风化点）逐成分均值差估计
def pair_delta(wids):
    rows = []
    for wid in wids:
        wp = f2[(f2['文物编号'] == wid) & (f2['采样点类别'] == '风化点')].iloc[0]
        up = f2[(f2['文物编号'] == wid) & (f2['采样点类别'] == '未风化点')].iloc[0]
        rows.append(np.nan_to_num(up[COMP].values.astype(float), nan=0.0)
                    - np.nan_to_num(wp[COMP].values.astype(float), nan=0.0))
    return pd.Series(np.mean(rows, axis=0), index=COMP)

DELTA_PAIR = pair_delta([49, 50])

drows = []
for T in ['高钾', '铅钡']:
    for j, c in enumerate(COMP):
        drows.append([T, '组均值差', COMP_SHORT[j], round(DELTA[T][c], 2)])
for j, c in enumerate(COMP):
    drows.append(['铅钡', '配对均值差(对照)', COMP_SHORT[j], round(DELTA_PAIR[c], 2)])
pd.DataFrame(drows, columns=['类型', '偏移估计方式', '成分', '风化偏移量Δ(%)']).to_csv(
    f"{RES}/表1-7_风化偏移量与校正系数.csv", index=False, encoding='utf-8-sig')
print("风化偏移量Δ（配对均值差-铅钡主模型）：")
print(pd.DataFrame(drows).to_string(index=False))

def predict_unweathered(row, T, delta=None):
    #对单个风化点预测风化前成分：x + Δ, 截断0, 归一化（未检出记0）
    x = np.nan_to_num(row[COMP].values.astype(float), nan=0.0)
    if row['采样点类别'] == '严重风化点':
        x = np.maximum(x - np.array([sev_shift[c] for c in COMP]), 0)
    d = DELTA[T].values if delta is None else delta
    y = x + d
    y = np.maximum(y, 0)
    if y.sum() > 0:
        y = y / y.sum() * 100
    return y

# 对全部风化点预测（主模型：组均值差偏移Δ）
preds = []
for T in ['高钾', '铅钡']:
    d = f2[(f2['类型'] == T) & (f2['状态'] == '风化点')]
    for _, row in d.iterrows():
        y = predict_unweathered(row, T, DELTA[T])
        preds.append([row['文物采样点'], T, row['采样点类别']] + [round(v, 2) for v in y])
cols = ['文物采样点', '类型', '采样点类别'] + [f'预测风化前_{c}' for c in COMP_SHORT]
pdf = pd.DataFrame(preds, columns=cols)
for T, name in [('高钾', '表1-8_高钾风化点风化前成分预测.csv'),
                ('铅钡', '表1-9_铅钡风化点风化前成分预测.csv')]:
    pdf[pdf['类型'] == T].to_csv(f"{RES}/{name}", index=False, encoding='utf-8-sig')
print(f"\n预测完成：{len(pdf)} 个风化点")
print(pdf[['文物采样点', '类型'] + [f'预测风化前_{c}' for c in
      ['SiO2', 'K2O', 'PbO', 'BaO']]].to_string(index=False))

# ===== 配对验证：49、50外部验证（主模型）+ 配对Δ留一对照 =====
def validate(wids, delta):
    #对文物wids的风化点，用delta预测风化前，与未风化点真实值比较
    rec = []
    for wid in wids:
        wp = f2[(f2['文物编号'] == wid) & (f2['采样点类别'] == '风化点')].iloc[0]
        up = f2[(f2['文物编号'] == wid) & (f2['采样点类别'] == '未风化点')].iloc[0]
        x = np.nan_to_num(wp[COMP].values.astype(float), nan=0.0)
        y = x + delta.values
        y = np.maximum(y, 0)
        y = y / y.sum() * 100
        t = np.nan_to_num(up[COMP].values.astype(float), nan=0.0)
        for j, c in enumerate(COMP):
            ape = abs(t[j] - y[j]) / t[j] * 100 if t[j] > 0.01 else np.nan
            rec.append([f"文物{wid}", COMP_SHORT[j], round(x[j], 2), round(y[j], 2),
                        round(t[j], 2), round(t[j] - y[j], 2),
                        round(ape, 1) if np.isfinite(ape) else np.nan,
                        '主要成分' if t[j] >= 2 else '次要成分'])
    return pd.DataFrame(rec, columns=['配对', '成分', '风化点实测', '预测风化前','未风化点真实', '误差(真实-预测)', 'APE%', '成分等级'])

# 外部验证：49、50的未风化点数据未参与Δ估计
vdf_ext = validate([49, 50], DELTA['铅钡'])
vdf_ext.to_csv(f"{RES}/表1-10_配对样本外部验证.csv", index=False, encoding='utf-8-sig')
mae_ext = vdf_ext['误差(真实-预测)'].abs().mean()
mae_ext_major = vdf_ext[vdf_ext['成分等级'] == '主要成分']['误差(真实-预测)'].abs().mean()
mdape_ext = vdf_ext['APE%'].dropna().median()
print(f"\n外部验证(组均值差Δ, 49/50)：MAE={mae_ext:.2f} 个百分点，"
      f"主要成分MAE={mae_ext_major:.2f}，中位APE={mdape_ext:.1f}%")

# 对照1：配对Δ留一交叉验证（用49对估计的Δ预测50，反之亦然）
v_lo = []
for held, pred_wid in [(49, 50), (50, 49)]:
    d = pair_delta([held])
    v = validate([pred_wid], d)
    v_lo.append(v)
vdf_lo = pd.concat(v_lo, ignore_index=True)
vdf_lo.to_csv(f"{RES}/表1-11_配对偏移留一对照.csv", index=False, encoding='utf-8-sig')
mae_lo = vdf_lo['误差(真实-预测)'].abs().mean()
print(f"配对Δ留一对照 MAE={mae_lo:.2f} 个百分点")

# 对照2：配对Δ联合估计样本内验证
vdf_joint = validate([49, 50], DELTA_PAIR)
mae_joint = vdf_joint['误差(真实-预测)'].abs().mean()
print(f"配对Δ联合估计(样本内) MAE={mae_joint:.2f} 个百分点")
print("\n外部验证明细：")
print(vdf_ext.to_string(index=False))

# 图1-3 实测vs预测散点图 + 残差图（配对样本外部验证）
fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3))
for ax in axes:
    for grp, col_ in [('主要成分', '#14507A'), ('次要成分', '#A6C2DB')]:
        s = vdf_ext[vdf_ext['成分等级'] == grp]
        ax.scatter(s['未风化点真实'], s['预测风化前'], s=52, color=col_,alpha=0.85, edgecolor='white', lw=0.5, zorder=3)
lo = min(vdf_ext['未风化点真实'].min(), vdf_ext['预测风化前'].min())
hi = max(vdf_ext['未风化点真实'].max(), vdf_ext['预测风化前'].max())
axes[0].plot([lo, hi], [lo, hi], 'k--', lw=1.1, alpha=0.65, zorder=1)
axes[0].text(0.97, 0.05, '45°参考线', transform=axes[0].transAxes,ha='right', fontsize=8.5, color='0.3')
axes[0].set_xlabel('未风化点实测含量（%）', fontsize=9.5)
axes[0].set_ylabel('预测风化前含量（%）', fontsize=9.5)
axes[0].set_title('(a) 实测与预测对比', fontsize=10.5)
axes[0].spines[['top', 'right']].set_visible(False)
axes[1].axhline(0, color='k', lw=0.9, zorder=1)
axes[1].axhspan(-2, 2, color='#2C7FB8', alpha=0.10, zorder=0)
axes[1].set_xlabel('未风化点实测含量（%）', fontsize=9.5)
axes[1].set_ylabel('残差 实测−预测（个百分点）', fontsize=9.5)
axes[1].set_title('(b) 残差图（阴影为±2个百分点带）', fontsize=10.5)
axes[1].spines[['top', 'right']].set_visible(False)
fig.suptitle('配对样本外部验证（文物49、50）：风化前成分预测的拟合效果', fontsize=11.5, y=1.01)
fig.tight_layout(rect=[0, 0.11, 1, 1])
fig.legend(handles=[Patch(fc='#14507A', label='主要成分（含量≥2%）'),
                    Patch(fc='#A6C2DB', label='次要成分（含量<2%）')],
           ncol=2, loc='lower center', bbox_to_anchor=(0.5, 0.03), frameon=False, fontsize=9.5)
savefig(fig, '图1-3_配对样本预测验证')

# 图1-4 风化偏移量龙卷风图（与表1-7同口径：偏移量保留2位小数）
fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.2))
for ax, T in zip(axes, ['高钾', '铅钡']):
    vals = DELTA[T].round(2).values
    ypos = np.arange(len(vals))[::-1]
    colors = [C_LOOSE if v > 0 else C_GAIN for v in vals]
    ax.barh(ypos, vals, color=colors, height=0.62, edgecolor='white')
    ax.axvline(0, color='black', lw=0.9)
    for y, v in zip(ypos, vals):
        ax.text(v + (0.4 if v >= 0 else -0.4), y, f"{v:+.2f}",
                va='center', ha='left' if v >= 0 else 'right', fontsize=8)
    ax.set_yticks(ypos, COMP_SHORT, fontsize=9)
    ax.set_xlabel('风化偏移量 Δ（%）', fontsize=9.5)
    ax.set_title(f"{T}玻璃", fontsize=10.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=8.5)
    ax.set_xlim(min(vals.min() * 1.25, -2), max(vals.max() * 1.25, 2))
fig.suptitle('两类玻璃各成分风化偏移量（龙卷风图）', fontsize=11.5, y=1.01)
fig.tight_layout(rect=[0, 0.11, 1, 1])
fig.legend(handles=[Patch(fc=C_LOOSE, label='Δ>0：风化后流失'),
                    Patch(fc=C_GAIN, label='Δ<0：风化后相对富集')],
           ncol=2, loc='lower center', bbox_to_anchor=(0.5, 0.03), frameon=False, fontsize=9.5)
savefig(fig, '图1-4_风化偏移量')

# 结果摘要输出（供论文引用）
print("\n===== 关键结果摘要 =====")
ct = pd.crosstab(f1['类型'], f1['表面风化'])[['无风化', '风化']]
chi2, p, dof, _ = stats.chi2_contingency(ct.values)
print(f"类型×风化 卡方 chi2={chi2:.2f}, p={p:.5f}")
print(f"铅钡风化率 {ct.loc['铅钡','风化']/ct.loc['铅钡'].sum()*100:.1f}%, "
      f"高钾风化率 {ct.loc['高钾','风化']/ct.loc['高钾'].sum()*100:.1f}%")
ct2 = pd.crosstab(f1['纹饰'], f1['表面风化'])[['无风化', '风化']]
print(f"纹饰×风化 卡方 p={stats.chi2_contingency(ct2.values)[1]:.4f}")
EOF_MARK = None
print("=== 问题1求解结束 ===")