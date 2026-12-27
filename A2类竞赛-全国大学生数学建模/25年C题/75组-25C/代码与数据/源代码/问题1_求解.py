import sys, os, re, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
ROOT = os.path.dirname(BASE)
FIG = os.path.join(ROOT, '图表'); RES = os.path.join(ROOT, '结果表格')
os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)

DATA = os.path.join(os.path.dirname(ROOT), '附件.xlsx')  # 与NIPT_solution同级的附件
if not os.path.exists(DATA):  # 沙箱备选路径
    DATA = '/sessions/wizardly-hopeful-newton/mnt/25年C题/附件.xlsx'

# ---------- 引擎选择 ----------
try:
    from scipy import stats as st
    import statsmodels.api as sm
    ENGINE = 'scipy'
except ImportError:
    import stats_lib as st
    ENGINE = 'numpy'
print('统计引擎:', ENGINE)

import matplotlib.pyplot as plt

def parse_week(s):
    m = re.match(r'(\d+)[wW](?:\+(\d+))?', str(s))
    return int(m.group(1)) + (int(m.group(2)) if m.group(2) else 0) / 7 if m else None

# ---------- 数据 ----------
df = pd.read_excel(DATA, sheet_name='男胎检测数据')
df['孕周'] = df['检测孕周'].apply(parse_week)
df['达标'] = (df['Y染色体浓度'] >= 0.04).astype(int)

first = df.sort_values('检测抽血次数').groupby('孕妇代码').first().reset_index()
first['孕周'] = first['检测孕周'].apply(parse_week)

# ---------- 1. 相关特性（孕妇级独立观测） ----------
vars_list = [('孕周', '孕周'), ('孕妇BMI', 'BMI'), ('年龄', '年龄'),
             ('身高', '身高'), ('体重', '体重'), ('X染色体浓度', 'X浓度'),
             ('GC含量', '总GC'), ('原始读段数', '读段数')]
corr_rows = []
for col, cn in vars_list:
    r, p = st.pearsonr(first[col].values, first['Y染色体浓度'].values)
    rs, ps = st.spearmanr(first[col].values, first['Y染色体浓度'].values)
    corr_rows.append(dict(指标=cn, Pearson_r=round(r, 4), Pearson_p=('%.2e' % p),
                          Spearman_r=round(rs, 4), Spearman_p=('%.2e' % ps)))
corr_first = pd.DataFrame(corr_rows)
corr_first.to_csv(os.path.join(RES, '问题1_相关检验_首检样本.csv'), index=False, encoding='utf-8-sig')
print('\n[表1] 首检样本(孕妇级)相关检验:'); print(corr_first.to_string(index=False))

# 全样本口径对照
corr_rows2 = []
for col, cn in vars_list:
    r, p = st.pearsonr(df[col].values, df['Y染色体浓度'].values)
    rs, ps = st.spearmanr(df[col].values, df['Y染色体浓度'].values)
    corr_rows2.append(dict(指标=cn, Pearson_r=round(r, 4), Pearson_p=('%.2e' % p),
                           Spearman_r=round(rs, 4), Spearman_p=('%.2e' % ps)))
corr_all = pd.DataFrame(corr_rows2)
corr_all.to_csv(os.path.join(RES, '问题1_相关检验_全样本.csv'), index=False, encoding='utf-8-sig')
print('\n[表1b] 全样本相关检验:'); print(corr_all.to_string(index=False))

# ---------- 2. 关系模型：多元线性回归（全样本拟合+首检样本拟合，对照） ----------
def ols_fit(X, y, names, label):
    n, p = X.shape
    XX = np.column_stack([np.ones(n), X])
    XtX = XX.T @ XX; beta = np.linalg.solve(XtX, XX.T @ y)
    yhat = XX @ beta; resid = y - yhat
    sse = float(resid @ resid); sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - sse / sst; r2adj = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    sigma2 = sse / (n - p - 1)
    cov = sigma2 * np.linalg.inv(XtX)
    se = np.sqrt(np.diag(cov))
    tvals = beta / se
    pvals = [2 * (1 - st.t.cdf(abs(t), n - p - 1)) for t in tvals]
    F = (sst - sse) / p / (sse / (n - p - 1))
    pF = 1 - st.f.cdf(F, p, n - p - 1)
    rmse = np.sqrt(sigma2)
    print(f'\n[{label}] 回归 n={n}')
    print(f'  R2={r2:.4f} 调整R2={r2adj:.4f}  RMSE={rmse:.4f}  F={F:.2f}  p(F)={pF:.2e}')
    for nm, b, s, t, pv in zip(['截距'] + names, beta, se, tvals, pvals):
        star = '***' if pv < 0.001 else ('**' if pv < 0.01 else ('*' if pv < 0.05 else ''))
        print(f'  {nm:6s} beta={b:9.4f}  se={s:7.4f}  t={t:7.2f}  p={pv:.2e} {star}')
    return dict(beta=beta, se=se, r2=r2, r2adj=r2adj, F=F, pF=pF, rmse=rmse, resid=resid, yhat=yhat, n=n, p=p)

feats = ['孕周', '孕妇BMI', '年龄', '身高', '体重']
Xf = first[feats].values; yf = first['Y染色体浓度'].values
m1 = ols_fit(Xf, yf, ['孕周', 'BMI', '年龄', '身高', '体重'], '首检样本全模型')
Xa = df[feats].values; ya = df['Y染色体浓度'].values
m2 = ols_fit(Xa, ya, ['孕周', 'BMI', '年龄', '身高', '体重'], '全样本全模型')

# 共线性诊断：相关系数（身高-BMI）
print('\n身高与BMI的Pearson相关: %.3f' % st.pearsonr(first['身高'].values, first['孕妇BMI'].values)[0])

# 精简模型：去掉身高（与BMI共线），保留孕周/BMI/年龄/体重
feats2 = ['孕周', '孕妇BMI', '年龄', '体重']
m3 = ols_fit(first[feats2].values, yf, feats2, '首检样本精简模型')
m4 = ols_fit(df[feats2].values, ya, feats2, '全样本精简模型')

# 非线性检验：加入BMI^2、孕周^2
Xq = np.column_stack([first[feats2].values, first['孕妇BMI'].values**2, first['孕周'].values**2])
m5 = ols_fit(Xq, yf, feats2 + ['BMI^2', '孕周^2'], '首检样本含二次项')
Finc = ((m3['r2'] - m5['r2']) / 2) / ((1 - m5['r2']) / (m5['n'] - m5['p'] - 1))
pinc = 1 - st.f.cdf(Finc, 2, m5['n'] - m5['p'] - 1)
print(f'\n二次项增量F检验: F={Finc:.2f}, p={pinc:.3f} (p>0.05则线性足够)')

# ---------- 3. BMI分组显著性（经验分组） ----------
bins = [20, 28, 32, 36, 40, 100]
labels = ['[20,28)', '[28,32)', '[32,36)', '[36,40)', '≥40']
first['BMI组'] = pd.cut(first['孕妇BMI'], bins=bins, labels=labels, right=False)
groups = [first.loc[first['BMI组'] == g, 'Y染色体浓度'].values for g in labels]
groups = [g for g in groups if len(g) > 0]
Fv, pFv = st.f_oneway(*groups)
H, pH = st.kruskal(*groups)
print(f'\n[表2] BMI经验分组 ANOVA: F={Fv:.2f}, p={pFv:.2e};  Kruskal-Wallis: H={H:.2f}, p={pH:.2e}')
gsum = first.groupby('BMI组', observed=True).agg(
    n=('Y染色体浓度', 'size'), 均值=('Y染色体浓度', 'mean'), 标准差=('Y染色体浓度', 'std'))
print(gsum.round(4))

# ---------- 4. 图 ----------
# 图1: Y浓度 vs 孕周 / BMI 散点 + 平滑趋势（分组着色）
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9))
ax = axes[0]
bmi_cut = pd.cut(first['孕妇BMI'], bins=bins, labels=labels, right=False)
for i, g in enumerate(labels):
    sub = first[first['BMI组'] == g]
    ax.scatter(sub['孕周'], sub['Y染色体浓度'] * 100, s=12, alpha=0.55,
               color=GROUP_CMAP[i], label=f'{g} (n={len(sub)})')
wks = np.sort(first['孕周'].unique())
tmeans = [first.loc[first['孕周'].between(w - 0.7, w + 0.7), 'Y染色体浓度'].mean() * 100 for w in wks]
ax.plot(wks, tmeans, 'k-', lw=1.4, label='孕周趋势均值')
ax.axhline(4, color='#d62728', ls='--', lw=1, label='4%阈值')
ax.set_xlabel('孕周（周）'); ax.set_ylabel('Y染色体浓度（%）')
ax.set_title('(a) Y染色体浓度随孕周变化（按BMI分组）', fontsize=10.5)
ax.legend(fontsize=7.5, frameon=False)
ax = axes[1]
ax.scatter(first['孕妇BMI'], first['Y染色体浓度'] * 100, s=12, alpha=0.5, color=COLORS['red'])
bb = np.linspace(first['孕妇BMI'].min(), first['孕妇BMI'].max(), 12)
bmeans = [first.loc[first['孕妇BMI'].between(b - 1.5, b + 1.5), 'Y染色体浓度'].mean() * 100 for b in bb]
ax.plot(bb, bmeans, 'k-', lw=1.4, label='BMI趋势均值')
ax.axhline(4, color='#d62728', ls='--', lw=1)
ax.set_xlabel('孕妇BMI（kg/m²）'); ax.set_ylabel('Y染色体浓度（%）')
ax.set_title('(b) Y染色体浓度随BMI变化', fontsize=10.5)
ax.legend(fontsize=8, frameon=False)
fig.tight_layout()
save_fig(fig, os.path.join(FIG, '图1_Y浓度与孕周BMI关系'))

# 图2: 相关矩阵热图（全样本）
fig, ax = plt.subplots(figsize=(5.6, 4.6))
corr_cols = ['Y染色体浓度', '孕周', '孕妇BMI', '年龄', '身高', '体重', 'X染色体浓度']
cm = df[corr_cols].corr()
im = ax.imshow(cm.values, cmap='RdBu_r', vmin=-1, vmax=1)
ax.set_xticks(range(len(corr_cols))); ax.set_yticks(range(len(corr_cols)))
ax.set_xticklabels(['Y浓度', '孕周', 'BMI', '年龄', '身高', '体重', 'X浓度'], rotation=38, ha='right', fontsize=9)
ax.set_yticklabels(['Y浓度', '孕周', 'BMI', '年龄', '身高', '体重', 'X浓度'], fontsize=9)
for i in range(len(corr_cols)):
    for j in range(len(corr_cols)):
        ax.text(j, i, f'{cm.values[i, j]:.2f}', ha='center', va='center',
                fontsize=8, color='white' if abs(cm.values[i, j]) > 0.55 else 'black')
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax.set_title('Y染色体浓度与各指标Pearson相关（全样本）', fontsize=10.5)
fig.tight_layout()
save_fig(fig, os.path.join(FIG, '图2_相关矩阵热图'))

# 图3: 残差诊断（首检样本精简模型）
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9))
ax = axes[0]
ax.scatter(m3['yhat'] * 100, m3['resid'] * 100, s=12, alpha=0.5, color='#2c7fb8')
ax.axhline(0, color='k', lw=0.8)
ax.set_xlabel('拟合值（%）'); ax.set_ylabel('残差（%）')
ax.set_title('(a) 残差-拟合值图', fontsize=10.5)
ax = axes[1]
zres = m3['resid'] / m3['rmse']
q_theo = np.quantile(np.random.RandomState(0).randn(10000), np.linspace(0.01, 0.99, len(zres)))
ax.scatter(np.sort(q_theo), np.sort(zres), s=12, alpha=0.5, color='#2c7fb8')
ax.plot([-3, 3], [-3, 3], 'k--', lw=0.8)
ax.set_xlabel('理论分位数'); ax.set_ylabel('样本分位数')
ax.set_title('(b) 标准化残差Q-Q图', fontsize=10.5)
fig.tight_layout()
save_fig(fig, os.path.join(FIG, '图3_残差诊断'))

# 回归结果表
reg_rows = []
for m, label in [(m1, '首检全模型'), (m3, '首检精简模型'), (m2, '全样本全模型'), (m4, '全样本精简模型')]:
    reg_rows.append(dict(模型=label, n=m['n'], R2=round(m['r2'], 4), 调整R2=round(m['r2adj'], 4),
                         RMSE=round(m['rmse'], 4), F=round(m['F'], 2), p_F=('%.2e' % m['pF'])))
pd.DataFrame(reg_rows).to_csv(os.path.join(RES, '问题1_回归模型汇总.csv'), index=False, encoding='utf-8-sig')
print('\n[表3] 回归模型汇总:'); print(pd.DataFrame(reg_rows).to_string(index=False))
print('\n问题1求解完成。图表与结果已输出。')
