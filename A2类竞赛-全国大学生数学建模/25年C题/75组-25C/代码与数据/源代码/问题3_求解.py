import sys, os, re, warnings
import numpy as np
import pandas as pd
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

# ---------------- 数据准备：区间删失 + 协变量 ----------------
df = pd.read_excel(DATA, sheet_name='男胎检测数据')
df['孕周'] = df['检测孕周'].apply(parse_week)
df['达标'] = (df['Y染色体浓度'] >= 0.04).astype(int)

moth_cols = ['孕妇代码', '孕妇BMI', '年龄', '身高', '体重', 'IVF妊娠', '怀孕次数', '生产次数']
moth = df[moth_cols].drop_duplicates('孕妇代码').set_index('孕妇代码')
moth['怀孕次数'] = moth['怀孕次数'].replace({'≥3': 3}).astype(float)
moth['辅助生殖'] = (moth['IVF妊娠'] != '自然受孕').astype(float)

int_rows = []
for pid, g in df.groupby('孕妇代码'):
    g = g.sort_values('孕周')
    wks = g['孕周'].values; at = g['达标'].values
    if at.any():
        i0 = np.argmax(at)
        lo = wks[i0 - 1] if i0 > 0 else 10.0
        hi = wks[i0]
        if hi - lo < 0.1:
            lo = hi - 0.1
        int_rows.append(dict(孕妇=pid, lo=lo, hi=hi, cens=0))
    else:
        int_rows.append(dict(孕妇=pid, lo=wks[-1], hi=np.inf, cens=1))
int_df = pd.DataFrame(int_rows).merge(moth, left_on='孕妇', right_index=True)
print('区间删失: 事件%d, 右删失%d' % ((int_df.cens == 0).sum(), int_df.cens.sum()))

# ---------------- 1. 多因素Weibull-AFT（区间删失MLE） ----------------
covs = ['孕妇BMI', '年龄', '辅助生殖', '怀孕次数', '生产次数']
cov_mean = int_df[covs].mean().values
cov_sd = int_df[covs].std().values
cov_sd[cov_sd == 0] = 1
Xs = (int_df[covs].values - cov_mean) / cov_sd      # 标准化协变量
Xfull = np.column_stack([np.ones(len(int_df)), Xs])

def weibull_aft_nll(theta, X, lo, hi, cens):
    a = theta[:-1]; k = np.exp(theta[-1])
    lam = np.exp(X @ a)
    F_hi = -np.expm1(-(hi / lam) ** k)
    F_lo = -np.expm1(-(lo / lam) ** k)
    S_lo = np.exp(-(lo / lam) ** k)
    ll = np.where(cens == 0,
                  np.log(np.clip(F_hi - F_lo, 1e-300, None)),
                  np.log(np.clip(S_lo, 1e-300, None)))
    return -ll.sum()

lo_v, hi_v, cens_v = int_df['lo'].values, int_df['hi'].values, int_df['cens'].values.astype(float)

def fit_aft(X, x0=None):
    p = X.shape[1]
    if x0 is None:
        x0 = np.r_[np.log(13.45), np.zeros(p - 1), np.log(3.97)]  # 以问题2全体拟合为初值
    res = minimize(weibull_aft_nll, x0=x0,
                   args=(X, lo_v, hi_v, cens_v), method='Nelder-Mead',
                   options=dict(maxiter=30000, xatol=1e-10, fatol=1e-10))
    return res

res_full = fit_aft(Xfull)
a_full = res_full.x[:-1]; k_hat = np.exp(res_full.x[-1])
print('\n===== 多因素Weibull-AFT（区间删失MLE，标准化协变量）=====')
print('[全模型] -logL=%.2f  k=%.3f' % (res_full.fun, k_hat))
for c, a, sd in zip(['截距'] + covs, a_full, [1] + list(cov_sd)):
    hr = np.exp(-k_hat * a / sd)
    print('  %s: α=%.4f(每SD) HR(每单位)=%.3f' % (c, a, hr))
lr_rows = []
for j, c in enumerate(covs):
    idx = [0] + [i + 1 for i in range(len(covs)) if i != j]
    res_red = fit_aft(Xfull[:, idx], x0=res_full.x[idx + [len(res_full.x) - 1]])
    LR = 2 * (res_red.fun - res_full.fun)
    p = 1 - st.chi2.cdf(max(LR, 0), 1)
    lr_rows.append(dict(协变量=c, LR=round(max(LR, 0), 2), p值=round(p, 4),
                        显著='是' if p < 0.05 else '否'))
lr_df = pd.DataFrame(lr_rows)
lr_df.to_csv(os.path.join(RES, '问题3_协变量剔除检验.csv'), index=False, encoding='utf-8-sig')
print('\n[协变量逐一剔除似然比检验]'); print(lr_df.to_string(index=False))

# 数值Hessian→Wald标准误与95%CI（HR尺度）
def num_hess(fun, theta, *args, eps=1e-4):
    p = len(theta); H = np.zeros((p, p))
    for i in range(p):
        for j in range(i, p):
            ei = np.zeros(p); ej = np.zeros(p); ei[i] = eps; ej[j] = eps
            fpp = fun(theta + ei + ej, *args)
            fpm = fun(theta + ei - ej, *args)
            fmp = fun(theta - ei + ej, *args)
            fmm = fun(theta - ei - ej, *args)
            H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4 * eps * eps)
    return H

H = num_hess(weibull_aft_nll, res_full.x, Xfull, lo_v, hi_v, cens_v)
try:
    cov_mat = np.linalg.inv(H)
    se_all = np.sqrt(np.diag(cov_mat))
    se_a = se_all[:-1]
    hr_ci = []
    for j, (a, se) in enumerate(zip(a_full, se_a)):
        sd = 1 if j == 0 else cov_sd[j - 1]
        hr = np.exp(-k_hat * a / sd)
        lo_hr = np.exp(-k_hat * (a + 1.96 * se) / sd)
        hi_hr = np.exp(-k_hat * (a - 1.96 * se) / sd)
        hr_ci.append((hr, lo_hr, hi_hr))
    ok = True
except np.linalg.LinAlgError:
    ok = False
if ok:
    print('\n[Wald 95%%CI（HR尺度，每单位）]')
    for c, (hr, lo, hi) in zip(['截距'] + covs, hr_ci):
        print('  %s: HR=%.3f [%.3f, %.3f]' % (c, hr, lo, hi))
else:
    print('Hessian奇异，跳过Wald区间')

# 保存完整协变量表（LR检验+HR与95%CI，供论文引用）
if hr_ci is not None:
    cov_rows = []
    for j, c in enumerate(covs):
        lr_row = lr_df[lr_df['协变量'] == c].iloc[0]
        hr, lo, hi = hr_ci[1 + j]
        cov_rows.append(dict(协变量=c, LR=lr_row['LR'], p值=lr_row['p值'], 显著=lr_row['显著'],
                             HR=round(hr, 3), CI下限=round(lo, 3), CI上限=round(hi, 3)))
    pd.DataFrame(cov_rows).to_csv(os.path.join(RES, '问题3_协变量表.csv'),
                                  index=False, encoding='utf-8-sig')
    print('问题3_协变量表.csv 已保存')

# 身高体重（与BMI共线）单独模型对照
_hw = int_df[['身高', '体重']].values
_hw = (_hw - _hw.mean(axis=0)) / _hw.std(axis=0)
Xhw = np.column_stack([np.ones(len(int_df)), _hw])
res_hw = fit_aft(Xhw)
print('\n[身高体重替代参数化] α身高=%.4f α体重=%.4f (与BMI机制共线)' %
      (res_hw.x[1], res_hw.x[2]))
print('共线性: r(BMI,体重)=%.3f r(BMI,身高)=%.3f r(身高,体重)=%.3f' %
      (st.pearsonr(int_df['孕妇BMI'], int_df['体重'])[0],
       st.pearsonr(int_df['孕妇BMI'], int_df['身高'])[0],
       st.pearsonr(int_df['身高'], int_df['体重'])[0]))

# ---------------- 2. BMI分组（与问题2一致的四分位数） ----------------
q = [0, .25, .5, .75, 1.]
binsB = np.quantile(int_df['孕妇BMI'], q); binsB[0] = 20; binsB[-1] = 100
labB = ['%.0f≤BMI<%.1f' % (binsB[i], binsB[i+1]) for i in range(4)]
int_df['组B'] = pd.cut(int_df['孕妇BMI'], bins=binsB, labels=labB, right=False)
print('\n分组区间:', np.round(binsB, 2))
print(int_df['组B'].value_counts().sort_index().to_string())

# ---------------- 3. 个体化达标分布 ----------------
lam_i = np.exp(Xfull @ a_full)
int_df['lam_i'] = lam_i

TT = np.arange(10, 29.05, 1 / 7)
def group_attainment(g):
    lam_g = int_df.loc[int_df['组B'] == g, 'lam_i'].values
    Fbar = np.zeros_like(TT)
    for j, t in enumerate(TT):
        Fbar[j] = 1 - np.mean(np.exp(-(t / lam_g) ** k_hat))
    return Fbar

print('\n===== 各组达标比例（多因素调整）=====')
def F_at(Fbar, t):
    return Fbar[np.argmin(np.abs(TT - t))]
Fbars = {}
for g in labB:
    Fbars[g] = group_attainment(g)
    t95 = TT[np.argmax(Fbars[g] >= 0.95)] if (Fbars[g] >= 0.95).any() else np.nan
    print('  %s: F(15w)=%.3f F(18w)=%.3f F(21w)=%.3f, 95%%时点=%.2f' %
          (g, F_at(Fbars[g], 15), F_at(Fbars[g], 18), F_at(Fbars[g], 21), t95))

# ---------------- 4. 风险最小化 ----------------
def stage_weight(t):
    return np.where(t <= 12, 1.0, np.where(t >= 28, 5.0, 2.0 + 3.0 * (t - 13.0) / 15.0))

C_MISS = 8.0
def total_risk(Fbar):
    S = 1 - Fbar
    w = stage_weight(TT)
    return w + (C_MISS - w) * S

print('\n===== 最佳时点（多因素调整）=====')
q2_best = pd.read_csv(os.path.join(RES, '问题2_最佳时点.csv'))
q2_err = pd.read_csv(os.path.join(RES, '问题2_误差影响.csv'))
res3 = []
for i, g in enumerate(labB):
    Fbar = Fbars[g]
    R = total_risk(Fbar)
    t_risk = TT[np.argmin(R)]
    t95 = TT[np.argmax(Fbar >= 0.95)] if (Fbar >= 0.95).any() else np.nan
    res3.append(dict(组=g, n=int(int_df['组B'].value_counts()[g]),
                     多因素风险最优时点=round(t_risk, 2), 多因素95达标时点=round(t95, 2),
                     问题2风险最优时点=q2_best.iloc[i]['风险最优时点'],
                     问题2推荐时点=q2_err.iloc[i]['推荐时点含误差']))
res3_df = pd.DataFrame(res3)
print(res3_df.to_string(index=False))

# ---------------- 5. 检测误差蒙特卡洛 ----------------
G_SLOPE = 0.0540           # 达标后浓度个体增长率（问题2估计）
SIGMA = 0.0046             # 检测误差σ（问题2重复测量估计）
rng = np.random.default_rng(2025)

def mc_meas_prob(g, t, sigma, n_rep=200):
    lam_g = int_df.loc[int_df['组B'] == g, 'lam_i'].values
    n_w = len(lam_g)
    T_sim = lam_g[:, None] * rng.weibull(k_hat, size=(n_w, n_rep))
    c_true = 0.04 * np.exp(G_SLOPE * (t - T_sim))
    meas = c_true + rng.normal(0, sigma, size=(n_w, n_rep))
    return float((meas >= 0.04).mean())

print('\n===== 检测误差影响（个体化蒙特卡洛）=====')
mc_rows = []
for i, g in enumerate(labB):
    t_risk = res3_df.iloc[i]['多因素风险最优时点']
    p_err = mc_meas_prob(g, t_risk, SIGMA)
    t95 = res3_df.iloc[i]['多因素95达标时点']
    t95_err = np.nan
    for t in TT:
        if mc_meas_prob(g, t, SIGMA, n_rep=120) >= 0.95:
            t95_err = t; break
    mc_rows.append(dict(组=g, 多因素风险最优时点=t_risk,
                        该点含误差测得达标比例=round(p_err, 4),
                        含误差95时点=round(t95_err, 2),
                        相对问题2时点差=round(t95_err - q2_err.iloc[i]['含误差95时点'], 2),
                        多因素推荐时点=round(max(t_risk, t95_err), 2)))
mc_df = pd.DataFrame(mc_rows)
print(mc_df.to_string(index=False))
mc_df.to_csv(os.path.join(RES, '问题3_误差影响.csv'), index=False, encoding='utf-8-sig')
res3_df['推荐时点'] = mc_df['多因素推荐时点']
res3_df.to_csv(os.path.join(RES, '问题3_最佳时点.csv'), index=False, encoding='utf-8-sig')

# ---------------- 6. 敏感性：p* × σ ----------------
p_stars = [0.90, 0.95, 0.99]
sigmas = [0.5 * SIGMA, SIGMA, 2 * SIGMA]
sens_rows = []
for g in labB:
    row = dict(组=g)
    for ps in p_stars:
        for sig in sigmas:
            t_star = np.nan
            for t in TT:
                if mc_meas_prob(g, t, sig, n_rep=120) >= ps:
                    t_star = t; break
            row['p*=%.2f,σ=%.2f%%' % (ps, sig * 100)] = round(t_star, 2)
    sens_rows.append(row)
sens_df = pd.DataFrame(sens_rows)
sens_df.to_csv(os.path.join(RES, '问题3_敏感性.csv'), index=False, encoding='utf-8-sig')
print('\n[敏感性: 时点矩阵(周)]'); print(sens_df.to_string(index=False))

# ---------------- 7. 图 ----------------
# 图8: 森林图（HR与95%CI，Weibull-AFT）
if hr_ci is not None:
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    plot_covs = ['孕妇BMI', '年龄', '辅助生殖', '怀孕次数', '生产次数']
    hrs = []; cis = []
    for j, c in enumerate(plot_covs):
        hr, lo, hi = hr_ci[1 + j]
        hrs.append(hr); cis.append([lo, hi])
    ypos = np.arange(len(plot_covs))[::-1]
    colors = [COLORS['red'] if (ci[0] > 1 or ci[1] < 1) else COLORS['blue'] for ci in cis]
    ax.errorbar(hrs, ypos, xerr=[[h - ci[0] for h, ci in zip(hrs, cis)],
                                 [ci[1] - h for h, ci in zip(hrs, cis)]],
                fmt='o', ms=5, color=COLORS['blue'], lw=1.4, ecolor=colors, elinewidth=1.4)
    for i, ccol in enumerate(colors):
        if ccol == COLORS['red']:
            ax.plot([hrs[i]], [ypos[i]], 'o', ms=6, color=ccol, zorder=5)
    ax.axvline(1, color='gray', ls='--', lw=1)
    ax.set_yticks(ypos); ax.set_yticklabels(plot_covs, fontsize=9)
    ax.set_xlabel('风险比 HR（相对达标时间，Weibull-AFT）')
    ax.set_title('多因素区间删失Weibull-AFT森林图', fontsize=10.5)
    ax.set_xlim(0.2, 2.2)
    fig.tight_layout()
    save_fig(fig, os.path.join(FIG, '图8_多因素WeibullAFT森林图'))
else:
    print('跳过森林图（Hessian奇异）')

# 图9: 多因素调整达标比例曲线 + 推荐时点
fig, ax = plt.subplots(figsize=(6.6, 4.2))
for i, g in enumerate(labB):
    ax.plot(TT, Fbars[g], color=GROUP_CMAP[i], lw=1.7, label=g)
    ax.axvline(mc_df.iloc[i]['多因素推荐时点'], color=GROUP_CMAP[i], ls=':', lw=1.1)
ax.axhline(0.95, color='gray', ls='--', lw=0.9)
ax.text(10.1, 0.96, '95%达标线', fontsize=8, color='gray')
ax.set_xlabel('孕周（周）'); ax.set_ylabel('多因素调整达标比例 F̄(t)')
ax.set_title('各组达标比例曲线（多因素Weibull-AFT个体化）与推荐时点', fontsize=10.5)
ax.legend(fontsize=8.5, frameon=False, loc='lower right')
ax.set_xlim(10, 29); ax.set_ylim(0, 1.05)
save_fig(fig, os.path.join(FIG, '图9_多因素调整达标比例曲线'))

# 图10: 含误差测得达标概率曲线
fig, ax = plt.subplots(figsize=(6.6, 4.2))
t_grid = np.arange(12, 27.1, 0.5)
for i, g in enumerate(labB):
    lam_g = int_df.loc[int_df['组B'] == g, 'lam_i'].values
    n_w = len(lam_g)
    T_sim = lam_g[:, None] * rng.weibull(k_hat, size=(n_w, 150))
    curve = []
    for t in t_grid:
        c_true = 0.04 * np.exp(G_SLOPE * (t - T_sim))
        meas = c_true + rng.normal(0, SIGMA, size=(n_w, 150))
        curve.append(float((meas >= 0.04).mean()))
    ax.plot(t_grid, curve, color=GROUP_CMAP[i], lw=1.7, label=g)
    ax.axvline(mc_df.iloc[i]['含误差95时点'], color=GROUP_CMAP[i], ls=':', lw=1)
ax.axhline(0.95, color='gray', ls='--', lw=0.9)
ax.set_xlabel('孕周（周）'); ax.set_ylabel('测得Y浓度≥4%的概率 P̃(t)')
ax.set_title('含检测误差的达标概率曲线与95%时点', fontsize=10.5)
ax.legend(fontsize=8.5, frameon=False, loc='lower right')
ax.set_xlim(12, 27); ax.set_ylim(0.3, 1.03)
save_fig(fig, os.path.join(FIG, '图10_含误差达标概率曲线'))

# 图11: 敏感性（p*与σ对时点的影响）
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9))
ax = axes[0]
for i, g in enumerate(labB):
    vals = [sens_df.loc[i, 'p*=%.2f,σ=%.2f%%' % (ps, SIGMA * 100)] for ps in p_stars]
    ax.plot(p_stars, vals, 'o-', color=GROUP_CMAP[i], lw=1.5, label=g)
ax.set_xlabel('达标比例门槛 p*'); ax.set_ylabel('所需孕周（周）')
ax.set_title('(a) 门槛p*的敏感性（σ=σ0）', fontsize=10.5)
ax.legend(fontsize=8, frameon=False)
ax = axes[1]
for i, g in enumerate(labB):
    vals = [sens_df.loc[i, 'p*=0.95,σ=%.2f%%' % (s * 100)] for s in sigmas]
    ax.plot([s * 100 for s in sigmas], vals, 's-', color=GROUP_CMAP[i], lw=1.5, label=g)
ax.set_xlabel('检测误差σ（百分点）'); ax.set_ylabel('所需孕周（周）')
ax.set_title('(b) 误差σ的敏感性（p*=0.95）', fontsize=10.5)
ax.legend(fontsize=8, frameon=False)
fig.tight_layout()
save_fig(fig, os.path.join(FIG, '图11_敏感性分析'))

print('\n问题3求解完成。')
