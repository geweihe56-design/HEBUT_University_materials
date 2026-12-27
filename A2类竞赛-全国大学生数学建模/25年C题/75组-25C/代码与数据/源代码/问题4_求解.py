import sys, os, re, warnings
import numpy as np
import pandas as pd
from scipy import stats as st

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
from matplotlib import colors as mcolors

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (roc_auc_score, f1_score, precision_score, recall_score,
                             confusion_matrix, roc_curve)

def parse_week(s):
    m = re.match(r'(\d+)[wW](?:\+(\d+))?', str(s))
    return int(m.group(1)) + (int(m.group(2)) if m.group(2) else 0) / 7 if m else None

# ---------------- 数据准备 ----------------
f = pd.read_excel(DATA, sheet_name='女胎检测数据')
f['孕周'] = f['检测孕周'].apply(parse_week)
f['异常'] = f['染色体的非整倍体'].notna().astype(int)
f['类型'] = f['染色体的非整倍体'].fillna('正常')
f['Zmax'] = f[['13号染色体的Z值', '18号染色体的Z值', '21号染色体的Z值']].abs().max(axis=1)
print('样本: %d行, %d位孕妇; 异常行%d(%.1f%%); 异常孕妇%d(%.1f%%)' % (
    len(f), f['孕妇代码'].nunique(), f['异常'].sum(), 100 * f['异常'].mean(),
    f.groupby('孕妇代码')['异常'].max().sum(),
    100 * f.groupby('孕妇代码')['异常'].max().mean()))

FEATS = ['X染色体浓度', 'X染色体的Z值', '13号染色体的Z值', '18号染色体的Z值',
         '21号染色体的Z值', 'Zmax', '13号染色体的GC含量', '18号染色体的GC含量',
         '21号染色体的GC含量', 'GC含量', '原始读段数', '在参考基因组上比对的比例',
         '重复读段的比例', '唯一比对的读段数', '被过滤掉读段数的比例', '孕妇BMI', '年龄', '孕周', '检测抽血次数']
X = f[FEATS].fillna(f[FEATS].median()).values
y = f['异常'].values
groups = f['孕妇代码'].values

# ---------------- 1. 基准1：|Z|≥3 单阈值规则 ----------------
z_rule = (f['Zmax'] >= 3).astype(int)
cm0 = confusion_matrix(y, z_rule)
print('\n[基准1] |Z|≥3规则: 灵敏度=%.3f 精确率=%.3f F1=%.3f' %
      (recall_score(y, z_rule, zero_division=0), precision_score(y, z_rule, zero_division=0),
       f1_score(y, z_rule, zero_division=0)))
print('混淆矩阵(行=真实):\n', cm0)

# ---------------- 2. 单特征判别力 ----------------
print('\n[单特征判别力 AUC(反向取1-AUC)]')
uni_rows = []
for c in ['X染色体浓度', 'X染色体的Z值', '13号染色体的Z值', '18号染色体的Z值',
          '21号染色体的Z值', 'Zmax', 'GC含量', '孕妇BMI', '年龄', '检测抽血次数']:
    v = f[c].values.astype(float)
    v = np.where(np.isnan(v), np.nanmedian(v), v)
    auc = roc_auc_score(y, v)
    t, p = st.ttest_ind(v[y == 1], v[y == 0], equal_var=False)
    uni_rows.append(dict(特征=c, AUC=round(auc, 3), 反向AUC=round(1 - auc, 3),
                         异常均值=round(float(v[y == 1].mean()), 3),
                         正常均值=round(float(v[y == 0].mean()), 3), t=round(t, 2), p=round(p, 4)))
uni_df = pd.DataFrame(uni_rows)
uni_df.to_csv(os.path.join(RES, '问题4_单特征判别.csv'), index=False, encoding='utf-8-sig')
print(uni_df.to_string(index=False))

# ---------------- 3. 分组交叉验证辅助 ----------------
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(sgkf.split(X, y, groups))

def fold_metrics(clf, thr='f1', collect_proba=False):
    """分组CV：返回AUC与F1最优阈值下的P/R/F1及混淆矩阵；可收集OOF概率"""
    aucs, f1s, ps, rs = [], [], [], []
    cm_sum = np.zeros((2, 2), dtype=int)
    oof_p = np.zeros(len(y)); oof_p[:] = np.nan
    for tr, te in folds:
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        oof_p[te] = p
        aucs.append(roc_auc_score(y[te], p))
        if thr == 'f1':
            ts = np.linspace(0.05, 0.95, 91)
            fs = [f1_score(y[te], (p >= t).astype(int), zero_division=0) for t in ts]
            t = ts[int(np.argmax(fs))]
        else:
            t = thr
        pr = (p >= t).astype(int)
        f1s.append(f1_score(y[te], pr, zero_division=0))
        ps.append(precision_score(y[te], pr, zero_division=0))
        rs.append(recall_score(y[te], pr, zero_division=0))
        cm_sum += confusion_matrix(y[te], pr)
    out = dict(AUC=float(np.mean(aucs)), AUC_sd=float(np.std(aucs)),
               F1=float(np.mean(f1s)), P=float(np.mean(ps)), R=float(np.mean(rs)), cm=cm_sum)
    if collect_proba:
        out['oof_p'] = oof_p
    return out

# ---------------- 4. 基准2：Logistic回归 ----------------
lr = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=2000))
m_lr = fold_metrics(lr)
print('\n[基准2] Logistic回归: AUC=%.3f F1=%.3f P=%.3f R=%.3f' %
      (m_lr['AUC'], m_lr['F1'], m_lr['P'], m_lr['R']))

# ---------------- 5. 随机森林 ----------------
rf = RandomForestClassifier(n_estimators=500, class_weight='balanced',
                            min_samples_leaf=2, random_state=42, oob_score=True)
m_rf = fold_metrics(rf, collect_proba=True)
oof_p = m_rf['oof_p']
print('\n[模型] 随机森林: AUC=%.3f±%.3f F1=%.3f P=%.3f R=%.3f' %
      (m_rf['AUC'], m_rf['AUC_sd'], m_rf['F1'], m_rf['P'], m_rf['R']))
print('混淆矩阵(行=真实):\n', m_rf['cm'])
# 每类检出率（OOF概率阈值0.5与F1最优阈值）
thr_f1 = np.linspace(0.05, 0.95, 91)[int(np.argmax(
    [f1_score(y, (oof_p >= t).astype(int), zero_division=0) for t in np.linspace(0.05, 0.95, 91)]))]
for tp in ['T18', 'T13T18', 'T13', 'T21']:
    sub = f['类型'] == tp
    det05 = (oof_p[sub.values] >= 0.5).mean()
    detf1 = (oof_p[sub.values] >= thr_f1).mean()
    print('  检出率(%s, n=%d): 阈值0.5: %.0f%%, F1最优阈值: %.0f%%' % (tp, sub.sum(), 100 * det05, 100 * detf1))
# 特征重要性（全数据拟合一次供解释）
rf_full = RandomForestClassifier(n_estimators=500, class_weight='balanced',
                                 min_samples_leaf=2, random_state=42, oob_score=True)
rf_full.fit(X, y)
imp = pd.Series(rf_full.feature_importances_, index=FEATS).sort_values(ascending=False)
print('\nOOB误差=%.3f' % (1 - rf_full.oob_score_))
print('特征重要性Top10:'); print(imp.head(10).round(3).to_string())
imp.to_csv(os.path.join(RES, '问题4_特征重要性.csv'), encoding='utf-8-sig')

perf_df = pd.DataFrame([
    dict(模型='|Z|≥3基准', AUC=float(roc_auc_score(y, z_rule)), F1=round(f1_score(y, z_rule, zero_division=0), 3),
         P=round(precision_score(y, z_rule, zero_division=0), 3), R=round(recall_score(y, z_rule, zero_division=0), 3)),
    dict(模型='Logistic回归', AUC=round(m_lr['AUC'], 3), F1=round(m_lr['F1'], 3), P=round(m_lr['P'], 3), R=round(m_lr['R'], 3)),
    dict(模型='随机森林', AUC=round(m_rf['AUC'], 3), F1=round(m_rf['F1'], 3), P=round(m_rf['P'], 3), R=round(m_rf['R'], 3)),
])
perf_df.to_csv(os.path.join(RES, '问题4_模型性能.csv'), index=False, encoding='utf-8-sig')
print('\n[模型性能汇总]'); print(perf_df.to_string(index=False))

# ---------------- 6. 规则提炼 ----------------
print('\n[规则提炼]')
# (a) 校准Z阈值
print('(a) 校准Z阈值 z*（Zmax≥z* 判异常）:')
z_grid = np.round(np.arange(1.4, 3.01, 0.2), 2)
best_z = dict(F1=-1)
for z in z_grid:
    rule = (f['Zmax'].values >= z).astype(int)
    fs = f1_score(y, rule, zero_division=0)
    if fs > best_z['F1']:
        best_z = dict(F1=fs, z=z, P=precision_score(y, rule, zero_division=0),
                      R=recall_score(y, rule, zero_division=0), cm=confusion_matrix(y, rule))
print('  最优z*=%.1f: F1=%.3f P=%.3f R=%.3f (vs |Z|≥3: F1=%.3f)' %
      (best_z['z'], best_z['F1'], best_z['P'], best_z['R'],
       f1_score(y, z_rule, zero_division=0)))
# (b) 两阶段规则：X浓度<τ → 判可疑(阳性)；否则 Zmax≥z*
print('(b) 两阶段规则（低胎儿分数门+校准Z阈值）:')
tau_grid = np.round(np.arange(-0.03, -0.001, 0.004), 4)
F1mat = np.zeros((len(tau_grid), len(z_grid)))
for i, tau in enumerate(tau_grid):
    for j, z in enumerate(z_grid):
        rule = ((f['X染色体浓度'].values < tau) | (f['Zmax'].values >= z)).astype(int)
        F1mat[i, j] = f1_score(y, rule, zero_division=0)
i0, j0 = np.unravel_index(np.argmax(F1mat), F1mat.shape)
tau_star, z_star = tau_grid[i0], z_grid[j0]
rule2 = ((f['X染色体浓度'].values < tau_star) | (f['Zmax'].values >= z_star)).astype(int)
m2 = dict(F1=f1_score(y, rule2, zero_division=0), P=precision_score(y, rule2, zero_division=0),
          R=recall_score(y, rule2, zero_division=0), cm=confusion_matrix(y, rule2))
print('  最优(τ=%.3f, z*=%.1f): F1=%.3f P=%.3f R=%.3f' % (tau_star, z_star, m2['F1'], m2['P'], m2['R']))
print('  混淆矩阵(行=真实):\n', m2['cm'])
# (c) RF概率阈值规则
print('(c) RF概率阈值规则（OOF概率）:')
for th in [0.3, 0.4, 0.5, 0.6]:
    pr = (oof_p >= th).astype(int)
    print('  P̂≥%.1f: P=%.3f R=%.3f F1=%.3f' % (th, precision_score(y, pr, zero_division=0),
          recall_score(y, pr, zero_division=0), f1_score(y, pr, zero_division=0)))
rules_df = pd.DataFrame([
    dict(规则='|Z|≥3（现行）', 参数='z*=3.0', F1=round(f1_score(y, z_rule, zero_division=0), 3),
         P=round(precision_score(y, z_rule, zero_division=0), 3), R=round(recall_score(y, z_rule, zero_division=0), 3)),
    dict(规则='校准Z阈值', 参数='z*=%.1f' % best_z['z'], F1=round(best_z['F1'], 3),
         P=round(best_z['P'], 3), R=round(best_z['R'], 3)),
    dict(规则='两阶段规则', 参数='τ=%.3f, z*=%.1f' % (tau_star, z_star), F1=round(m2['F1'], 3),
         P=round(m2['P'], 3), R=round(m2['R'], 3)),
    dict(规则='随机森林', 参数='P̂≥0.5', F1=round(f1_score(y, (oof_p >= 0.5).astype(int), zero_division=0), 3),
         P=round(precision_score(y, (oof_p >= 0.5).astype(int), zero_division=0), 3),
         R=round(recall_score(y, (oof_p >= 0.5).astype(int), zero_division=0), 3)),
])
rules_df.to_csv(os.path.join(RES, '问题4_规则提炼.csv'), index=False, encoding='utf-8-sig')
print('\n[规则对比]'); print(rules_df.to_string(index=False))

# ---------------- 7. 孕妇级聚合 ----------------
print('\n[孕妇级聚合判定（任一检测阳性→建议复核）]')
w_rows = []
for name, rule in [('|Z|≥3', z_rule), ('校准Z阈值', (f['Zmax'].values >= best_z['z']).astype(int)),
                   ('两阶段规则', rule2), ('随机森林', (oof_p >= 0.5).astype(int))]:
    tmp = pd.DataFrame(dict(pid=groups, r=rule))
    w = tmp.groupby('pid')['r'].max()
    wy = pd.Series(y).groupby(groups).max()
    w_rows.append(dict(规则=name, 灵敏度=round(recall_score(wy, w), 3),
                       特异度=round(recall_score(1 - wy, 1 - w), 3),
                       F1=round(f1_score(wy, w), 3),
                       判可疑孕妇数=int(w.sum())))
w_df = pd.DataFrame(w_rows)
w_df.to_csv(os.path.join(RES, '问题4_孕妇级判定.csv'), index=False, encoding='utf-8-sig')
print(w_df.to_string(index=False))

# ---------------- 8. 图 ----------------
# 图12: 特征重要性
fig, ax = plt.subplots(figsize=(6.0, 3.8))
top = imp.head(10)[::-1]
ax.barh(np.arange(len(top)), top.values, color=COLORS['blue'], height=0.6)
ax.set_yticks(np.arange(len(top))); ax.set_yticklabels(top.index, fontsize=8.5)
ax.set_xlabel('特征重要性（随机森林）')
ax.set_title('特征重要性Top10', fontsize=10.5)
fig.tight_layout()
save_fig(fig, os.path.join(FIG, '图12_特征重要性'))

# 图13: ROC曲线（5折均值）
fig, ax = plt.subplots(figsize=(5.6, 4.6))
tpr_grid = np.linspace(0, 1, 200)
all_aucs = []
tprs = []
for tr, te in folds:
    clf = RandomForestClassifier(n_estimators=500, class_weight='balanced',
                                 min_samples_leaf=2, random_state=42)
    clf.fit(X[tr], y[tr])
    p = clf.predict_proba(X[te])[:, 1]
    fpr, tpr, _ = roc_curve(y[te], p)
    tprs.append(np.interp(tpr_grid, fpr, tpr)); tprs[-1][0] = 0
    all_aucs.append(roc_auc_score(y[te], p))
tpr_mean = np.mean(tprs, axis=0); tpr_mean[-1] = 1
ax.plot(tpr_grid, tpr_mean, color=COLORS['red'], lw=1.8,
        label='RF均值AUC=%.3f±%.3f' % (np.mean(all_aucs), np.std(all_aucs)))
for t in tprs:
    ax.plot(tpr_grid, t, color=COLORS['red'], lw=0.5, alpha=0.25)
fpr_x, tpr_x, _ = roc_curve(y, -f['X染色体浓度'].values)
ax.plot(fpr_x, tpr_x, color=COLORS['blue'], lw=1.3, ls='--',
        label='X浓度(反向) AUC=%.3f' % (1 - roc_auc_score(y, f['X染色体浓度'].values)))
fpr_z, tpr_z, _ = roc_curve(y, f['Zmax'].values)
ax.plot(fpr_z, tpr_z, color=COLORS['gray'], lw=1.3, ls='--',
        label='Zmax AUC=%.3f' % roc_auc_score(y, f['Zmax'].values))
ax.plot([0, 1], [0, 1], 'k:', lw=0.8)
ax.set_xlabel('假阳性率 FPR'); ax.set_ylabel('真阳性率 TPR')
ax.set_title('异常判定ROC曲线（5折分组交叉验证）', fontsize=10.5)
ax.legend(fontsize=8.5, frameon=False, loc='lower right')
fig.tight_layout()
save_fig(fig, os.path.join(FIG, '图13_ROC曲线'))

# 图14: 混淆矩阵（RF，OOF，F1最优阈值）
fig, ax = plt.subplots(figsize=(5.0, 4.4))
pr = (oof_p >= thr_f1).astype(int)
cm = confusion_matrix(y, pr)
im = ax.imshow(cm, cmap='Blues')
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(['预测正常', '预测异常'], fontsize=10)
ax.set_yticklabels(['实际正常', '实际异常'], fontsize=10)
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=13,
                color='white' if cm[i, j] > cm.max() / 2 else 'black')
ax.set_title('随机森林混淆矩阵（阈值%.2f）' % thr_f1, fontsize=10.5)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
save_fig(fig, os.path.join(FIG, '图14_混淆矩阵'))

# 图15: 两阶段规则网格搜索热图（τ × z*）
fig, ax = plt.subplots(figsize=(5.8, 4.2))
ax.imshow(F1mat, cmap='YlOrRd', aspect='auto',
          extent=[z_grid[0], z_grid[-1], tau_grid[0], tau_grid[-1]], origin='lower')
ax.scatter([z_star], [tau_star], marker='*', s=140, color='black', zorder=5)
ax.annotate('最优(%.3f, %.1f)' % (tau_star, z_star), (z_star, tau_star),
            textcoords='offset points', xytext=(8, 6), fontsize=8.5)
ax.set_xlabel('Z阈值 z*'); ax.set_ylabel('X浓度门槛 τ')
ax.set_title('两阶段规则F1网格搜索', fontsize=10.5)
fig.tight_layout()
save_fig(fig, os.path.join(FIG, '图15_规则网格搜索'))

print('\n问题4求解完成。')
