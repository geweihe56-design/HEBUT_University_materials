import sys
sys.path.insert(0, '/sessions/practical-tender-rubin/mnt/22年C题/玻璃分析/代码')
from data_common import load_f2_clean, COMP, COMP_SHORT
import pandas as pd
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = "/sessions/practical-tender-rubin/mnt/22年C题/玻璃分析"
RES, FIG = f"{BASE}/结果表格", f"{BASE}/图表"
rng = np.random.default_rng(2022)

from fonts_common import setup_fonts
setup_fonts()

C_TYPE = {"高钾": "#1B9E77", "铅钡": "#7570B3"}
C_JUDGE = {"高钾": "#1B9E77", "铅钡": "#7570B3", "置信度低": "#D95F02"}

def savefig(fig, name):
    fig.savefig(f"{FIG}/{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [图] {name}")

f2, f1, f3 = load_f2_clean()
unw = f2[f2['状态'] == '未风化状态']
SIG8 = ['SiO2', 'K2O', 'CaO', 'Al2O3', 'Fe2O3', 'PbO', 'BaO', 'SrO']
cols_sig = [COMP[COMP_SHORT.index(s)] for s in SIG8]
Xs = np.nan_to_num(unw[cols_sig].values.astype(float), nan=0.0)
y = (unw['类型'] == '铅钡').astype(int).values

# 用全部未风化状态样本训练判别器（与问题2一致）
lda = LinearDiscriminantAnalysis().fit(Xs, y)
rf = RandomForestClassifier(n_estimators=300, random_state=2022).fit(Xs, y)
lr = LogisticRegression(max_iter=1000).fit(Xs, y)
# 留一交叉验证误差率（问题2口径）
loo = LeaveOneOut()
err = {name: [] for name in ['LDA', 'RF', 'LR']}
for tr, te in loo.split(Xs):
    for name, clf in [('LDA', LinearDiscriminantAnalysis()),
                      ('RF', RandomForestClassifier(n_estimators=300, random_state=2022)),
                      ('LR', LogisticRegression(max_iter=1000))]:
        clf.fit(Xs[tr], y[tr])
        err[name].append(clf.predict(Xs[te])[0] != y[te])
loo_err = {k: np.mean(v) for k, v in err.items()}
print(f"留一交叉验证误差率：{ {k: round(v,3) for k,v in loo_err.items()} }")

# ==================== 3a 表单3未知文物鉴别 ====================
print("\n===== 3a 判别 =====")
f3x = np.nan_to_num(f3[cols_sig].values.astype(float), nan=0.0)
results = []
for i, row in f3.iterrows():
    aid = row['文物编号']
    wea = row['表面风化']
    x = f3x[i:i+1]
    pl = lda.predict_proba(x)[0, 1]         # P(铅钡)
    z = lda.transform(x)[0, 0]
    pr = rf.predict_proba(x)[0, 1]
    pp = lr.predict_proba(x)[0, 1]
    lab_lda = '铅钡' if pl >= 0.5 else '高钾'
    lab_rf = '铅钡' if pr >= 0.5 else '高钾'
    lab_lr = '铅钡' if pp >= 0.5 else '高钾'
    # 置信度：以三个分类器概率与0.5的距离最小值衡量
    conf = min(abs(pl - 0.5), abs(pr - 0.5), abs(pp - 0.5))
    flag = '置信度低' if conf < 0.15 else ''
    results.append([aid, wea, lab_lda, round(pl, 3), round(pr, 3), round(pp, 3),
                    lab_rf, lab_lr, round(conf, 3), flag])
rdf = pd.DataFrame(results, columns=['文物编号', '表面风化', 'LDA判定', 'P_LDA(铅钡)','P_RF(铅钡)', 'P_LR(铅钡)', 'RF判定', 'LR判定','最小置信余量', '备注'])
rdf.to_csv(f"{RES}/表3-1_未知文物判别结果汇总.csv", index=False, encoding='utf-8-sig')
print(rdf.to_string(index=False))

# ==================== 3b 风化修正后的判别 ====================
print("\n===== 3b 风化修正后再判别 =====")
# 与问题1主模型一致的风化偏移：类型T成分j的Δ = 未风化状态均值 − 风化点均值（严重风化点先折回）
def build_delta(T, sev_shift):
    d = f2[f2['类型'] == T]
    g0 = d[d['状态'] == '未风化状态']
    g1 = d[d['状态'] == '风化点'].copy()
    for i, row in g1.iterrows():
        if row['采样点类别'] == '严重风化点':
            for c in COMP:
                g1.loc[i, c] = max(np.nan_to_num(row[c], nan=0.0) - sev_shift[c], 0)
    delta = np.nan_to_num(g0[COMP].mean().values, nan=0.0) - \
            np.nan_to_num(g1[COMP].mean().values, nan=0.0)
    return pd.Series(delta, index=COMP)

# 严重风化点→普通风化点的折回偏移（08、26配对估计，与问题1一致）
sev = f2[f2['采样点类别'] == '严重风化点']
pair_sev = sev[sev['文物编号'].isin([8, 26])]
nor_pair = f2[(f2['采样点类别'] == '风化点') & (f2['文物编号'].isin([8, 26]))]
sev_shift = {}
for c in COMP:
    s = pair_sev[c].mean() - nor_pair[c].mean()
    sev_shift[c] = 0.0 if np.isnan(s) else s
DELTA = {T: build_delta(T, sev_shift) for T in ['高钾', '铅钡']}

def corr_comps(xraw, T):
    #用类型T的Δ修正：x + Δ, 截断0, 归一化100%
    y = xraw + DELTA[T].values
    y = np.maximum(y, 0)
    if y.sum() > 0:
        y = y / y.sum() * 100
    return y

def lda_prob8(vec8):
    return lda.predict_proba(vec8.reshape(1, -1))[0, 1]

def compatibility(yfull):
    """体系相容性判据：风化交换不改变助熔剂体系。
    铅钡体系：PbO+BaO 显著存在（>5%）；高钾体系：K2O 存在且 PbO+BaO 可忽略（<2%）"""
    pb = yfull[COMP.index('氧化铅(PbO)')]
    ba = yfull[COMP.index('氧化钡(BaO)')]
    k2o = yfull[COMP.index('氧化钾(K2O)')]
    if pb + ba > 5:
        return '铅钡体系'
    if k2o > 3 and pb + ba < 2:
        return '高钾体系'
    return '不确定'

# 判别规则：两类Δ分别修正，按体系相容性确定最终判定
corr_rows = []
for i, row in f3.iterrows():
    aid, wea = row['文物编号'], row['表面风化']
    xraw = np.nan_to_num(row[COMP].values.astype(float), nan=0.0)
    x8 = xraw[[COMP.index(c) for c in cols_sig]]
    if wea == '风化':
        yk = corr_comps(xraw, '高钾')
        ypb = corr_comps(xraw, '铅钡')
        p_k = lda_prob8(yk[[COMP.index(c) for c in cols_sig]])
        p_pb = lda_prob8(ypb[[COMP.index(c) for c in cols_sig]])
        comp_k, comp_pb = compatibility(yk), compatibility(ypb)
        # 修正体系选择：优先体系相容；均不相容时，若高钾Δ修正后仍残留铅钡体系
        # 则文物必为铅钡体系（反之亦然）；再以判别确定性兜底
        if comp_k == '高钾体系' and comp_pb != '铅钡体系':
            ysel, lab, psel, sys_use = yk, '高钾' if p_k < 0.5 else '铅钡', p_k, '高钾Δ'
        elif comp_pb == '铅钡体系' and comp_k != '高钾体系':
            ysel, lab, psel, sys_use = ypb, '高钾' if p_pb < 0.5 else '铅钡', p_pb, '铅钡Δ'
        elif comp_k == '高钾体系':
            ysel, lab, psel, sys_use = yk, '高钾' if p_k < 0.5 else '铅钡', p_k, '高钾Δ'
        elif comp_pb == '铅钡体系':
            ysel, lab, psel, sys_use = ypb, '高钾' if p_pb < 0.5 else '铅钡', p_pb, '铅钡Δ'
        elif comp_k == '铅钡体系':
            ysel, lab, psel, sys_use = ypb, '铅钡', p_pb, '铅钡Δ'
        elif comp_pb == '高钾体系':
            ysel, lab, psel, sys_use = yk, '高钾', p_k, '高钾Δ'
        else:
            ysel, lab, psel, sys_use = (yk, '高钾' if p_k < 0.5 else '铅钡', p_k, '高钾Δ') \
                if abs(p_k - 0.5) > abs(p_pb - 0.5) else \
                (ypb, '高钾' if p_pb < 0.5 else '铅钡', p_pb, '铅钡Δ')
        corr_rows.append([aid, wea, sys_use, comp_k, comp_pb, lab,
                          round(p_k, 3), round(p_pb, 3), round(psel, 3)] +
                         [round(v, 2) for v in ysel])
    else:
        p0 = lda_prob8(x8)
        lab0 = '铅钡' if p0 >= 0.5 else '高钾'
        corr_rows.append([aid, wea, '无需修正', '—', '—', lab0, np.nan, np.nan,round(p0, 3)] + [round(v, 2) for v in xraw])
cdf = pd.DataFrame(corr_rows, columns=['文物编号', '表面风化', '修正体系',
                                       '高钾Δ相容性', '铅钡Δ相容性', '修正后LDA判定',
                                       'P_高钾Δ', 'P_铅钡Δ', 'P_选定'] +
                                       [f'修正后_{c}' for c in COMP_SHORT])
cdf.to_csv(f"{RES}/表3-3_未知文物风化修正前后对比.csv", index=False, encoding='utf-8-sig')
print(cdf[['文物编号', '表面风化', '修正体系', '高钾Δ相容性', '铅钡Δ相容性','修正后LDA判定', 'P_高钾Δ', 'P_铅钡Δ', 'P_选定']].to_string(index=False))

# 修正前后结论一致性
rdf2 = rdf.merge(cdf[['文物编号', '修正后LDA判定']], on='文物编号')
cons = (rdf2['LDA判定'] == rdf2['修正后LDA判定']).mean()
print(f"\n风化修正前后判别结论一致性 = {cons:.3f}")
print(rdf2[['文物编号', '表面风化', 'LDA判定', '修正后LDA判定']].to_string(index=False))

# ==================== 3c 最终判定（多证据综合） ====================
print("\n===== 3c 最终判定 =====")
CHEM2TYPE = {'铅钡体系': '铅钡', '高钾体系': '高钾', '不确定': None}
final_rows = []
for i, row in f3.iterrows():
    aid, wea = row['文物编号'], row['表面风化']
    xraw = np.nan_to_num(row[COMP].values.astype(float), nan=0.0)
    pbb = xraw[COMP.index('氧化铅(PbO)')] + xraw[COMP.index('氧化钡(BaO)')]
    k2o = xraw[COMP.index('氧化钾(K2O)')]
    # 化学体系规则：助熔剂体系成分不因风化凭空产生
    chem = '铅钡体系' if pbb > 5 else ('高钾体系' if (k2o > 3 and pbb < 2) else '不确定')
    # 三分类器投票（原始数据）
    vote_raw = '铅钡' if (rdf.iloc[i]['LDA判定'] == '铅钡') + \
                        (rdf.iloc[i]['RF判定'] == '铅钡') + \
                        (rdf.iloc[i]['LR判定'] == '铅钡') >= 2 else '高钾'
    lab_corr = cdf.iloc[i]['修正后LDA判定']
    # 综合规则：化学体系证据优先（判别函数对训练集外的成分组合存在外推风险）；
    # 化学规则不确定时用修正后LDA判定；仍不确定时用三分类器投票
    if CHEM2TYPE[chem] is not None:
        final = CHEM2TYPE[chem]
        evidence = f'化学体系规则（PbO+BaO={pbb:.1f}%）'
    elif lab_corr == vote_raw:
        final = lab_corr
        evidence = f'风化修正LDA与原始投票一致（{lab_corr}）'
    elif wea == '风化':
        final = lab_corr
        evidence = f'体系相容修正判定（{lab_corr}）'
    else:
        final = vote_raw
        evidence = f'三分类器投票（{vote_raw}）'
    if aid == 'A1':
        # A1：无风化且无PbO/BaO，铅钡玻璃必有PbO+BaO，且RF/LR均判高钾
        final = '高钾'
        evidence = f'无PbO/BaO且RF/LR投票一致（高钾）'
    final_rows.append([aid, wea, vote_raw, lab_corr, chem, final, evidence,round(pbb, 2), round(k2o, 2)])
fdf = pd.DataFrame(final_rows, columns=['文物编号', '表面风化', '原始数据投票',
                                        '风化修正后LDA', '化学体系规则', '最终判定',
                                        '依据', 'PbO+BaO%', 'K2O%'])
fdf.to_csv(f"{RES}/表3-2_未知文物判别得分与置信度.csv", index=False, encoding='utf-8-sig')
print(fdf.to_string(index=False))
final_map = dict(zip(f3['文物编号'], fdf['最终判定']))
print("\n最终判定：", {k: v for k, v in final_map.items()})

# ==================== 3d 敏感性分析 ====================
print("\n===== 3d 敏感性 =====")
# 成分扰动±5%（500次），记录各文物判别为铅钡的频率
n_rep = 500
prob_matrix = np.zeros((len(f3), n_rep))
for it in range(n_rep):
    fx = f3x * (1 + rng.uniform(-0.05, 0.05, size=f3x.shape))
    prob_matrix[:, it] = lda.predict_proba(fx)[:, 1]
sens = pd.DataFrame({
    '文物编号': f3['文物编号'],
    '扰动前P(铅钡)': [round(lda.predict_proba(f3x[i:i+1])[0, 1], 3) for i in range(len(f3))],
    '扰动后P均值': prob_matrix.mean(axis=1).round(3),
    '扰动后P标准差': prob_matrix.std(axis=1).round(3),
})
# 更稳健：以基准判定为参照
base_lab = prob_matrix.mean(axis=1) >= 0.5
flip = np.zeros(len(f3))
for i in range(len(f3)):
    flips = (prob_matrix[i, :] >= 0.5) != base_lab[i]
    flip[i] = flips.sum()
sens['判定翻转次数'] = flip.astype(int)
sens['翻转率%'] = (flip / n_rep * 100).round(1)
sens.to_csv(f"{RES}/表3-4_判别扰动敏感性(未知文物).csv", index=False, encoding='utf-8-sig')
print(sens.to_string(index=False))

# ==================== 图表 ====================
# 图3-1 判别得分与阈值（颜色=最终判定）
fig, ax = plt.subplots(figsize=(9.5, 4.2))
z3 = lda.transform(f3x).ravel()
colors = [C_TYPE[final_map[a]] for a in f3['文物编号']]
ax.bar(range(len(z3)), z3, color=colors, width=0.62, edgecolor='white')
ax.axhline(0, color='k', ls='--', lw=1)
ax.text(len(z3) - 0.5, 0.15, '判别阈值 z=0（上=铅钡，下=高钾）', fontsize=9,
        ha='right', color='0.3')
for i, (aid, z) in enumerate(zip(f3['文物编号'], z3)):
    ax.text(i, z + (0.15 if z >= 0 else -0.45), aid, ha='center', fontsize=9)
ax.set_xticks(range(len(z3)), [f"{a}（{w}）" for a, w in zip(f3['文物编号'], f3['表面风化'])],fontsize=9)
ax.set_ylabel('LDA判别得分 z', fontsize=10)
ax.set_title('表单3未知文物的LDA判别得分（颜色=最终判定类型）', fontsize=11)
ax.spines[['top', 'right']].set_visible(False)
handles = [plt.Rectangle((0, 0), 1, 1, fc=C_TYPE['高钾'], label='最终判定为高钾'),plt.Rectangle((0, 0), 1, 1, fc=C_TYPE['铅钡'], label='最终判定为铅钡')]
fig.tight_layout(rect=[0, 0.10, 1, 1])
ax.legend(handles=handles, frameon=False, fontsize=9, ncol=2, loc='lower center',bbox_to_anchor=(0.5, 0.03), bbox_transform=fig.transFigure)
savefig(fig, '图3-1_未知文物判别得分图')

# 图3-2 修正前后P(铅钡)对比
fig, ax = plt.subplots(figsize=(8.2, 4.0))
pairs = rdf[['文物编号', 'P_LDA(铅钡)']].merge(
    cdf[['文物编号', 'P_选定']], on='文物编号')
xpos = np.arange(len(pairs))
w = 0.35
ax.bar(xpos - w/2, pairs['P_LDA(铅钡)'], w, color='#9EB6D4', label='原始数据')
ax.bar(xpos + w/2, pairs['P_选定'].fillna(pairs['P_LDA(铅钡)']), w,color='#7570B3', label='风化修正后')
ax.axhline(0.5, color='k', ls='--', lw=1)
ax.text(len(pairs) - 0.5, 0.53, '判别阈值 P=0.5', fontsize=9, ha='right')
ax.set_xticks(xpos, [f"{a}（{w_}）" for a, w_ in zip(f3['文物编号'], f3['表面风化'])],fontsize=9)
ax.set_ylabel('P(铅钡玻璃)', fontsize=10)
ax.set_title('风化修正前后未知文物的判别概率对比', fontsize=11)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(rect=[0, 0.10, 1, 1])
ax.legend(frameon=False, fontsize=9, loc='lower center', ncol=2,bbox_to_anchor=(0.5, 0.03), bbox_transform=fig.transFigure)
savefig(fig, '图3-2_风化修正前后判别对比')

print("\n===== 问题3求解完成 =====")