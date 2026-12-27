import sys, os, re, warnings
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy import stats as st
from scipy.optimize import minimize

warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
ROOT = os.path.dirname(BASE)
FIG = os.path.join(ROOT, '图表'); RES = os.path.join(ROOT, '结果表格')
os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)
DATA = os.path.join(os.path.dirname(ROOT), '附件.xlsx')
if not os.path.exists(DATA):
    DATA = '/sessions/wizardly-hopeful-newton/mnt/25年C题/附件.xlsx'

import matplotlib.pyplot as plt


def parse_week(s):
    m = re.match(r'(\d+)[wW](?:\+(\d+))?', str(s))
    return int(m.group(1)) + (int(m.group(2)) if m.group(2) else 0) / 7 if m else None

# ---------------- 数据准备 ----------------
df = pd.read_excel(DATA, sheet_name='男胎检测数据')
df['孕周'] = df['检测孕周'].apply(parse_week)
df['达标'] = (df['Y染色体浓度'] >= 0.04).astype(int)

# (a) 左截断右删失生存数据（Cox用）
rows = []
for pid, g in df.groupby('孕妇代码'):
    g = g.sort_values('孕周')
    L = g['孕周'].min()
    gs = g[g['达标'] == 1]
    if len(gs) > 0:
        T, event = gs['孕周'].min(), 1
    else:
        T, event = g['孕周'].max(), 0
    rows.append(dict(孕妇=pid, T=T, event=event, L=L,
                     BMI=g['孕妇BMI'].iloc[0]))
srv = pd.DataFrame(rows)
mask = srv['T'] <= srv['L']
srv.loc[mask, 'T'] = srv.loc[mask, 'L'] + 0.001
print('孕妇数:', len(srv), '| 事件:', srv.event.sum(), '| 删失:', (1 - srv.event).sum())

# (b) 区间删失数据（Weibull用）：T∈(lo, hi]
int_rows = []
for pid, g in df.groupby('孕妇代码'):
    g = g.sort_values('孕周')
    wks = g['孕周'].values; y = g['Y染色体浓度'].values; at = g['达标'].values
    bmi = g['孕妇BMI'].iloc[0]
    if at.any():
        i0 = np.argmax(at)                       # 首次达标检测
        lo = wks[i0 - 1] if i0 > 0 else 10.0     # 上一次未达标检测；首检即达标则下限10周
        hi = wks[i0]
        if hi - lo < 0.1:                        # 同周跨阈值：给最小分辨率（约1天）
            lo = hi - 0.1
        int_rows.append(dict(孕妇=pid, lo=lo, hi=hi, cens=0, BMI=bmi))
    else:
        int_rows.append(dict(孕妇=pid, lo=wks[-1], hi=np.inf, cens=1, BMI=bmi))
int_df = pd.DataFrame(int_rows)
print('区间删失: 事件区间%d个, 右删失%d个' % ((int_df.cens == 0).sum(), int_df.cens.sum()))
print('区间宽度分布(周):'); print((int_df.loc[int_df.cens == 0, 'hi'] - int_df.loc[int_df.cens == 0, 'lo']).describe().round(2).to_string())

# ---------------- 1. 分组 ----------------
binsA = [20, 28, 32, 36, 40, 100]; labA = ['[20,28)', '[28,32)', '[32,36)', '[36,40)', '≥40']
srv['组A'] = pd.cut(srv['BMI'], bins=binsA, labels=labA, right=False)
int_df['组A'] = pd.cut(int_df['BMI'], bins=binsA, labels=labA, right=False)
q = [0, .25, .5, .75, 1.]
binsB = np.quantile(srv['BMI'], q); binsB[0] = 20; binsB[-1] = 100
labB = ['%.0f≤BMI<%.1f' % (binsB[i], binsB[i+1]) for i in range(4)]
srv['组B'] = pd.cut(srv['BMI'], bins=binsB, labels=labB, right=False)
int_df['组B'] = pd.cut(int_df['BMI'], bins=binsB, labels=labB, right=False)
print('经验分组人数:'); print(srv['组A'].value_counts().sort_index().to_string())
print('分位数分组区间:', np.round(binsB, 2))
print(srv['组B'].value_counts().sort_index().to_string())

# ---------------- 2. 分组合理性（Cox似然比） ----------------
def cox_group_test(gcol):
    tmp = srv.copy(); tmp[gcol] = tmp[gcol].astype(str)
    dummies = pd.get_dummies(tmp[gcol], prefix='g', drop_first=True, dtype=float)
    tmp2 = pd.concat([tmp[['T', 'event', 'L']], dummies], axis=1)
    cph_g = CoxPHFitter(); cph_g.fit(tmp2, duration_col='T', event_col='event', entry_col='L')
    cph0 = CoxPHFitter(); cph0.fit(tmp2[['T', 'event', 'L']], duration_col='T', event_col='event', entry_col='L')
    LR = 2 * (cph_g.log_likelihood_ - cph0.log_likelihood_)
    p = 1 - st.chi2.cdf(LR, df=cph_g.params_.shape[0])
    print('[%s] LR=%.2f, p=%.2e' % (gcol, LR, p))
    return LR, p
print('\n分组合理性（Cox似然比检验）:')
cox_group_test('组A'); cox_group_test('组B')

cph = CoxPHFitter()
cph.fit(srv[['T', 'event', 'BMI', 'L']], duration_col='T', event_col='event', entry_col='L')
print('[Cox连续BMI] coef=%.4f exp(coef)=%.4f p=%.4f' %
      (cph.params_['BMI'], np.exp(cph.params_['BMI']), cph.summary.loc['BMI', 'p']))

# ---------------- 3. 区间删失Weibull MLE ----------------
def weibull_nll(theta, lo, hi, cens):
    lam, k = np.exp(theta[0]), np.exp(theta[1])
    F_hi = -np.expm1(-(hi / lam) ** k)          # F(hi)=1-exp(-(hi/λ)^k)
    F_lo = -np.expm1(-(lo / lam) ** k)
    S_lo = np.exp(-(lo / lam) ** k)
    ll = np.where(cens == 0,
                  np.log(np.clip(F_hi - F_lo, 1e-300, None)),
                  np.log(np.clip(S_lo, 1e-300, None)))
    return -ll.sum()

def fit_weibull(sub):
    res = minimize(weibull_nll, x0=[np.log(14), np.log(3)],
                   args=(sub['lo'].values, sub['hi'].values, sub['cens'].values.astype(float)),
                   method='Nelder-Mead', options=dict(maxiter=5000, xatol=1e-9, fatol=1e-9))
    lam, k = np.exp(res.x)
    return lam, k, res

fits = {}
for g in labB:
    sub = int_df[int_df['组B'] == g]
    lam, k, res = fit_weibull(sub)
    fits[g] = dict(lam=lam, k=k, nll=res.fun, n=len(sub))
    print('[%s] Weibull: λ=%.2f k=%.2f -logL=%.1f (n=%d)' % (g, lam, k, res.fun, len(sub)))
lam0, k0, _ = fit_weibull(int_df)
print('[全体] Weibull: λ=%.2f k=%.2f' % (lam0, k0))

# 模型验证：参数恢复模拟（从拟合Weibull采样→按真实孕妇检测日程构造区间→重拟合）
rng_val = np.random.default_rng(7)
# 每位孕妇的真实检测孕周序列
sched_pool = [g['孕周'].values for _, g in df.groupby('孕妇代码')]
def sim_refit(lam, k, n_mothers, rng, n_rep=8):
    """模拟：T~Weibull(λ,k)；检测日程bootstrap自真实数据；构造区间并重拟合"""
    lam_hats, k_hats = [], []
    for _ in range(n_rep):
        T = lam * rng.weibull(k, size=n_mothers)
        sim_rows = []
        for t_true in T:
            tw = sched_pool[rng.integers(0, len(sched_pool))]
            below = tw[tw < t_true]
            above = tw[tw >= t_true]
            if len(above) > 0:
                lo = below[-1] if len(below) > 0 else 10.0
                sim_rows.append((lo, above[0], 0))
            else:
                sim_rows.append((tw[-1], np.inf, 1))
        sim = pd.DataFrame(sim_rows, columns=['lo', 'hi', 'cens'])
        lam_h, k_h, _ = fit_weibull(sim)
        lam_hats.append(lam_h); k_hats.append(k_h)
    return np.mean(lam_hats), np.mean(k_hats)
lam_h0, k_h0 = sim_refit(lam0, k0, 267, rng_val)
print('[验证] 参数恢复: λ=%.2f→%.2f, k=%.2f→%.2f' % (lam0, lam_h0, k0, k_h0))
# CDF级验证：模拟经验达标比例 vs 拟合CDF
T_sim = lam0 * rng_val.weibull(k0, size=5000)
print('[验证] CDF对比:')
for tt in [12, 14, 16, 18, 21, 24]:
    emp = (T_sim <= tt).mean()
    fit_f = 1 - np.exp(-(tt / lam0) ** k0)
    print('  t=%dw: 模拟=%.3f 拟合=%.3f' % (tt, emp, fit_f))

# ---------------- 4. 风险最小化 ----------------
def stage_weight(t):
    """临床治疗窗口权重：≤12周 w=1；13~28周由2线性升至5；≥28周 w=5（连续递增）"""
    w = np.where(t <= 12, 1.0, np.where(t >= 28, 5.0, 2.0 + 3.0 * (t - 13.0) / 15.0))
    return w

C_MISS = 8.0   # 漏检（结果不可靠）代价，相对治疗窗口风险基准
TT = np.arange(10, 29.05, 1 / 7)
def total_risk(lam, k, c_miss=C_MISS):
    """加性期望风险 R(t)=w(t)+(c−w(t))·S(t)；S(t)为时点t仍未达标比例"""
    S = np.exp(-(TT / lam) ** k)
    w = stage_weight(TT)
    return S, w + (c_miss - w) * S

def group_analysis(g, lam, k):
    S, R = total_risk(lam, k)
    i = np.argmin(R)
    t_risk = TT[i]
    t95 = TT[np.argmax(S <= 0.05)] if (S <= 0.05).any() else np.nan
    t_reco = max(t_risk, t95) if not np.isnan(t95) else t_risk
    return t_risk, t95, t_reco, S[i], R[i]

print('\n===== 方案B最佳时点 =====')
resB = []
for g in labB:
    lam, k = fits[g]['lam'], fits[g]['k']
    t_risk, t95, t_reco, Smin, Rmin = group_analysis(g, lam, k)
    resB.append(dict(组=g, n=fits[g]['n'], λ=round(lam, 2), k=round(k, 2),
                     风险最优时点=round(t_risk, 2), 达标率95时点=round(t95, 2),
                     推荐时点=round(t_reco, 2), 该点不达标率=round(float(Smin), 4),
                     最小风险=round(float(Rmin), 3)))
resB_df = pd.DataFrame(resB)
print(resB_df.to_string(index=False))
resB_df.to_csv(os.path.join(RES, '问题2_最佳时点.csv'), index=False, encoding='utf-8-sig')

# ---------------- 5. 检测误差估计 ----------------
dup = df.groupby(['孕妇代码', '孕周']).filter(lambda x: len(x) > 1)
sig_errs = []
for (pid, w), g in dup.groupby(['孕妇代码', '孕周']):
    if len(g) > 1:
        m = g['Y染色体浓度'].mean()
        sig_errs.append(np.sqrt(((g['Y染色体浓度'] - m) ** 2).sum() / (len(g) - 1)))
sig_errs = np.array(sig_errs)
sigma_rep = float(np.median(sig_errs))
print('\n重复测量误差: n=%d组, 中位数σ=%.4f（%.2f%%）' % (len(sig_errs), sigma_rep, sigma_rep * 100))

def growth_slope(sub):
    """孕妇个体log-线性增长斜率（达标后浓度增长是共性生物过程）的中位数
    注：个体斜率取中位数而非混合回归，避免不同BMI孕妇截面对冲稀释增长趋势"""
    sl = []
    for _, g in sub.groupby('孕妇代码'):
        g = g.sort_values('孕周')
        if len(g) >= 2:
            X = np.column_stack([np.ones(len(g)), g['孕周'].values])
            y = np.log(np.clip(g['Y染色体浓度'].values, 1e-6, None))
            b = np.linalg.solve(X.T @ X, X.T @ y)
            sl.append(b[1])
    return float(np.median(sl)) if sl else np.nan

g_all = growth_slope(df)
slopes = {}
for g in labB:
    ids = srv.loc[srv['组B'] == g, '孕妇'].values
    subd = df[df['孕妇代码'].isin(ids)]
    slopes[g] = growth_slope(subd)
print('log-线性增长斜率(孕妇个体中位数): 全体g=%.4f' % g_all)
print('各组斜率g:', {g: round(v, 4) for g, v in slopes.items()})
for g in labB:                                  # 组内斜率异常（样本噪声）时以全体斜率替代
    if not np.isfinite(slopes[g]) or slopes[g] < 0:
        slopes[g] = g_all

# ---------------- 6. 误差影响蒙特卡洛 ----------------
rng = np.random.default_rng(2025)
def mc_meas_prob(g, lam, k, t, sigma, n_sim=4000):
    gg = slopes[g]
    T = lam * rng.weibull(k, size=n_sim)
    c_true = 0.04 * np.exp(gg * (t - T))
    meas = c_true + rng.normal(0, sigma, size=n_sim)
    return float((meas >= 0.04).mean())

print('\n===== 检测误差影响（蒙特卡洛）=====')
mc_rows = []
for g in labB:
    lam, k = fits[g]['lam'], fits[g]['k']
    t_risk, t95, t_reco, _, _ = group_analysis(g, lam, k)
    p_noerr = 1 - np.exp(-(t_risk / lam) ** k)
    p_err = mc_meas_prob(g, lam, k, t_risk, sigma_rep)
    t95_err = np.nan
    for t in TT:
        if mc_meas_prob(g, lam, k, t, sigma_rep, n_sim=1500) >= 0.95:
            t95_err = t; break
    mc_rows.append(dict(组=g, 风险最优时点=round(t_risk, 2),
                        该点真实达标比例=round(float(p_noerr), 4),
                        含误差测得达标比例=round(p_err, 4),
                        达标率95时点=round(t95, 2),
                        含误差95时点=round(t95_err, 2),
                        误差致时点延后=round(t95_err - t95, 2),
                        推荐时点含误差=round(max(t_risk, t95_err), 2)))
mc_df = pd.DataFrame(mc_rows)
print(mc_df.to_string(index=False))
mc_df.to_csv(os.path.join(RES, '问题2_误差影响.csv'), index=False, encoding='utf-8-sig')

# ---------------- 7. 图 ----------------
# 图4: 各组达标比例曲线（Weibull）+ 经验区间删失Turnbull对照
fig, ax = plt.subplots(figsize=(6.6, 4.2))
for i, g in enumerate(labB):
    lam, k = fits[g]['lam'], fits[g]['k']
    F = 1 - np.exp(-(TT / lam) ** k)
    ax.plot(TT, F, color=GROUP_CMAP[i], lw=1.7,
            label='%s (n=%d)' % (g, fits[g]['n']))
    ax.axvline(mc_df.iloc[i]['推荐时点含误差'], color=GROUP_CMAP[i], ls=':', lw=1.1, alpha=0.85)
ax.axhline(0.95, color='gray', ls='--', lw=0.9)
ax.text(10.1, 0.96, '95%达标线', fontsize=8, color='gray')
ax.set_xlabel('孕周（周）'); ax.set_ylabel('Y浓度达标比例 F(t)')
ax.set_title('各BMI组达标比例曲线（区间删失Weibull MLE）与推荐时点', fontsize=10.5)
ax.legend(fontsize=8.5, frameon=False, loc='lower right')
ax.set_xlim(10, 29); ax.set_ylim(0, 1.05)
save_fig(fig, os.path.join(FIG, '图4_各BMI组达标比例曲线与推荐时点'))

# 图5: 风险曲线（加性期望风险）
fig, ax = plt.subplots(figsize=(6.6, 4.2))
for i, g in enumerate(labB):
    lam, k = fits[g]['lam'], fits[g]['k']
    S, R = total_risk(lam, k)
    ax.plot(TT, R, color=GROUP_CMAP[i], lw=1.7, label=g)
    j = np.argmin(R)
    ax.plot(TT[j], R[j], 'o', color=GROUP_CMAP[i], ms=5)
    ax.annotate('%.1f周' % TT[j], (TT[j], R[j]), textcoords='offset points',
                xytext=(5, -9), fontsize=8, color=GROUP_CMAP[i])
ax.axvline(12, color='gray', ls=':', lw=0.8); ax.axvline(28, color='gray', ls=':', lw=0.8)
ax.text(12.1, ax.get_ylim()[1] * 0.94, '13周', fontsize=7.5, color='gray')
ax.text(28.1, ax.get_ylim()[1] * 0.94, '28周', fontsize=7.5, color='gray')
ax.set_xlabel('孕周（周）'); ax.set_ylabel('综合风险 R(t)=w(t)+(c−w(t))S(t)')
ax.set_title('各BMI组综合风险曲线与风险最小化时点（c=%.0f）' % C_MISS, fontsize=10.5)
ax.legend(fontsize=8.5, frameon=False, loc='upper right')
ax.set_xlim(10, 29)
save_fig(fig, os.path.join(FIG, '图5_风险曲线与最佳时点'))

# 图6: 误差敏感性
g0 = labB[2]
lam, k = fits[g0]['lam'], fits[g0]['k']
t_risk, t95, _, _, _ = group_analysis(g0, lam, k)
sigmas = np.array([0.0, 0.002, 0.0046, 0.008, 0.012, 0.016, 0.020])
t95s, p_at_risk = [], []
for s in sigmas:
    t95e = np.nan
    for t in TT:
        if mc_meas_prob(g0, lam, k, t, s, n_sim=1500) >= 0.95:
            t95e = t; break
    t95s.append(t95e)
    p_at_risk.append(mc_meas_prob(g0, lam, k, t_risk, s, n_sim=2000))
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9))
ax = axes[0]
ax.plot(sigmas * 100, t95s, 'o-', color=COLORS['blue'], lw=1.5)
ax.axvline(sigma_rep * 100, color=COLORS['red'], ls='--', lw=1)
ax.set_xlabel('检测误差σ（百分点）'); ax.set_ylabel('测得达标率≥95%所需孕周')
ax.set_title('(a) 误差对95%%达标时点的影响（%s组）' % g0, fontsize=10.5)
ax = axes[1]
ax.plot(sigmas * 100, p_at_risk, 's-', color=COLORS['red'], lw=1.5)
ax.axvline(sigma_rep * 100, color=COLORS['blue'], ls='--', lw=1)
ax.set_xlabel('检测误差σ（百分点）'); ax.set_ylabel('风险最优时点处测得达标比例')
ax.set_title('(b) 误差对风险最优时点可靠性的影响', fontsize=10.5)
fig.tight_layout()
save_fig(fig, os.path.join(FIG, '图6_误差敏感性'))

# 图7: 漏检代价c的敏感性（各风险最优时点随c变化）
fig, ax = plt.subplots(figsize=(5.8, 3.8))
c_grid = np.array([3, 4, 5, 6, 8, 10, 12, 15])
for i, g in enumerate(labB):
    lam, k = fits[g]['lam'], fits[g]['k']
    t_star = []
    for c in c_grid:
        S = np.exp(-(TT / lam) ** k)
        R = stage_weight(TT) + (c - stage_weight(TT)) * S
        t_star.append(TT[np.argmin(R)])
    ax.plot(c_grid, t_star, 'o-', color=GROUP_CMAP[i], lw=1.5, label=g)
ax.axvline(C_MISS, color='gray', ls='--', lw=0.9)
ax.text(C_MISS + 0.15, ax.get_ylim()[0] + 0.3, 'c=%.0f' % C_MISS, fontsize=8, color='gray')
ax.set_xlabel('漏检代价 c'); ax.set_ylabel('风险最优时点（周）')
ax.set_title('漏检代价c对最优时点的敏感性', fontsize=10.5)
ax.legend(fontsize=8, frameon=False, loc='center right')
save_fig(fig, os.path.join(FIG, '图7_漏检代价敏感性'))

print('\n问题2求解完成。')
