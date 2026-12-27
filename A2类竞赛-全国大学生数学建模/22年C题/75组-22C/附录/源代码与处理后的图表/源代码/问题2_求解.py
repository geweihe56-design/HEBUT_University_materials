import sys
sys.path.insert(0, '/sessions/practical-tender-rubin/mnt/22年C题/玻璃分析/代码')
from data_common import load_f2_clean, COMP, COMP_SHORT, comp_matrix
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BASE = "/sessions/practical-tender-rubin/mnt/22年C题/玻璃分析"
RES, FIG = f"{BASE}/结果表格", f"{BASE}/图表"
rng = np.random.default_rng(2022)

from fonts_common import setup_fonts
setup_fonts()

C_TYPE = {"高钾": "#1B9E77", "铅钡": "#7570B3"}

def comp_col(name):
    return COMP[COMP_SHORT.index(name)]

def savefig(fig, name):
    fig.savefig(f"{FIG}/{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [图] {name}")

f2, f1, f3 = load_f2_clean()
unw = f2[f2['状态'] == '未风化状态']
wp = f2[f2['状态'] == '风化点']
X = comp_matrix(unw)
y = (unw['类型'] == '铅钡').astype(int).values  # 0=高钾, 1=铅钡
print(f"未风化状态样本：高钾 {(y==0).sum()}，铅钡 {(y==1).sum()}")

# ==================== 2a 特征筛选：两类成分差异检验 ====================
print("\n===== 2a 特征筛选 =====")
rec = []
for j, c in enumerate(COMP):
    a = X[y == 0, j]
    b = X[y == 1, j]
    p = stats.mannwhitneyu(a, b, alternative='two-sided').pvalue
    rec.append([COMP_SHORT[j], round(a.mean(), 2), round(b.mean(), 2),
                round(b.mean() - a.mean(), 2), round(p, 5),
                '显著' if p < 0.05 else '不显著'])
feat = pd.DataFrame(rec, columns=['成分', '高钾均值%', '铅钡均值%','均值差(铅-钾)', 'Mann-Whitney p', '结论'])
feat.to_csv(f"{RES}/表2-1_两类成分差异检验.csv", index=False, encoding='utf-8-sig')
sig = feat[feat['结论'] == '显著']['成分'].tolist()
print(f"显著差异成分（{len(sig)}个）：{sig}")
print(feat.to_string(index=False))

# 图2-1 两类玻璃显著差异成分对比（点图：均值±标准差）
SIG8 = ['SiO2', 'K2O', 'CaO', 'Al2O3', 'Fe2O3', 'PbO', 'BaO', 'SrO']
fig, ax = plt.subplots(figsize=(11.6, 4.6))
ypos = np.arange(len(SIG8))[::-1]
for T, (col_, mark) in zip(['高钾', '铅钡'], [(C_TYPE['高钾'], 'o'), (C_TYPE['铅钡'], 's')]):
    d = unw[unw['类型'] == T]
    means, stds = [], []
    for s in SIG8:
        v = d[comp_col(s)].dropna()
        means.append(v.mean())
        stds.append(v.std())
    ax.errorbar(means, ypos + (0.13 if T == '高钾' else -0.13), xerr=stds,
                fmt=mark, color=col_, markersize=7.5, lw=1.6, capsize=3.5,
                capthick=1.4, ecolor=col_, alpha=0.85, label=f"{T}玻璃（均值±标准差）")
ax.set_yticks(ypos, SIG8, fontsize=9.5)
ax.set_xlabel('未风化状态样本平均含量（%）', fontsize=10)
ax.set_xlim(0, 95)
ax.set_title('两类玻璃显著差异成分对比（点图，n=39）', fontsize=11.5)
ax.spines[['top', 'right']].set_visible(False)
ax.grid(axis='x', alpha=0.25, lw=0.6)
fig.tight_layout(rect=[0, 0.11, 1, 1])
ax.legend(frameon=False, fontsize=10, ncol=2, loc='lower center',bbox_to_anchor=(0.5, 0.03), bbox_transform=fig.transFigure)
savefig(fig, '图2-1_两类特征成分对比')

# ==================== 2b LDA判别 + 留一交叉验证 ====================
print("\n===== 2b LDA判别 =====")
cols_sig = [COMP[COMP_SHORT.index(s)] for s in sig]
Xs = np.nan_to_num(unw[cols_sig].values.astype(float), nan=0.0)
lda = LinearDiscriminantAnalysis()
lda.fit(Xs, y)
coef = pd.DataFrame({'成分': sig, '判别系数w': lda.coef_[0].round(3)})
coef.to_csv(f"{RES}/表2-2_判别函数系数.csv", index=False, encoding='utf-8-sig')
print("判别函数系数：")
print(coef.to_string(index=False))

loo = LeaveOneOut()
pred = np.zeros(len(y))
for tr, te in loo.split(Xs):
    lda.fit(Xs[tr], y[tr])
    pred[te] = lda.predict(Xs[te])
acc = (pred == y).mean()
cm = confusion_matrix(y, pred)
cmdf = pd.DataFrame(cm, index=['真实:高钾', '真实:铅钡'],
                    columns=['预测:高钾', '预测:铅钡'])
cmdf['合计'] = cmdf.sum(axis=1)
cmdf.to_csv(f"{RES}/表2-3_LDA留一交叉验证混淆矩阵.csv", encoding='utf-8-sig')
print(f"LDA留一交叉验证准确率 = {acc:.3f}（{len(y)}个样本，"
      f"高钾 {cm[0].sum()} 铅钡 {cm[1].sum()}）")
print(cmdf.to_string())

# 判别得分分布
z = lda.transform(Xs).ravel()
print(f"判别得分范围：高钾 [{z[y==0].min():.2f},{z[y==0].max():.2f}]，"
      f"铅钡 [{z[y==1].min():.2f},{z[y==1].max():.2f}]")

# 图2-2 判别得分分布
fig, ax = plt.subplots(figsize=(6.4, 3.8))
bins = np.linspace(z.min() - 0.5, z.max() + 0.5, 20)
ax.hist(z[y == 0], bins=bins, color=C_TYPE['高钾'], alpha=0.75, label='高钾玻璃')
ax.hist(z[y == 1], bins=bins, color=C_TYPE['铅钡'], alpha=0.75, label='铅钡玻璃')
ax.axvline(0, color='k', ls='--', lw=1)
ax.set_xlabel('LDA判别得分 z', fontsize=10)
ax.set_ylabel('样本数', fontsize=10)
ax.set_title('未风化状态样本的LDA判别得分分布', fontsize=11)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(rect=[0, 0.12, 1, 1])
ax.legend(frameon=False, fontsize=9, ncol=2, loc='lower center',bbox_to_anchor=(0.5, 0.03), bbox_transform=fig.transFigure)
savefig(fig, '图2-2_LDA判别得分分布')

# 风化点样本判别表现（模型稳健性）
Xwp = np.nan_to_num(wp[cols_sig].values.astype(float), nan=0.0)
ywt = (wp['类型'] == '铅钡').astype(int).values
ywt_pred = lda.predict(Xwp)
acc_wp = (ywt_pred == ywt).mean()
cm_wp = confusion_matrix(ywt, ywt_pred)
cmw = pd.DataFrame(cm_wp, index=['真实:高钾', '真实:铅钡'], columns=['预测:高钾', '预测:铅钡'])
cmw['合计'] = cmw.sum(axis=1)
cmw.to_csv(f"{RES}/表2-4_风化点样本判别表现.csv", encoding='utf-8-sig')
print(f"\n风化点样本判别准确率 = {acc_wp:.3f}（{len(ywt)}个，"
      f"高钾 {cm_wp[0].sum()} 铅钡 {cm_wp[1].sum()}）")
print(cmw.to_string())

# 图2-5 混淆矩阵热力图（LDA判别表现）
cm1 = pd.read_csv(f"{RES}/表2-3_LDA留一交叉验证混淆矩阵.csv", index_col=0).iloc[:, :2]
cm2 = pd.read_csv(f"{RES}/表2-4_风化点样本判别表现.csv", index_col=0).iloc[:, :2]
cm1.index = ['真实:高钾', '真实:铅钡']
cm1.columns = ['预测:高钾', '预测:铅钡']
cm2.index = ['真实:高钾', '真实:铅钡']
cm2.columns = ['预测:高钾', '预测:铅钡']
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.1))
for ax, cm_, title in zip(axes, [cm1, cm2],['(a) 留一交叉验证（39个未风化状态样本）','(b) 风化点样本（28个，未经风化修正）']):
    M = cm_.values.astype(float)
    im = ax.imshow(M, cmap='Blues', vmin=0, vmax=M.max())
    ax.set_xticks([0, 1], cm_.columns, fontsize=9.5)
    ax.set_yticks([0, 1], cm_.index, fontsize=9.5)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{int(M[i, j])}", ha='center', va='center',
                    fontsize=15, fontweight='bold',
                    color='white' if M[i, j] > M.max() * 0.55 else '#1a3a5c')
    ax.set_title(title, fontsize=10)
    ax.spines[:].set_visible(False)
    for _, sp in ax.spines.items():
        sp.set_visible(False)
fig.suptitle('LDA判别混淆矩阵（颜色深浅=样本数）', fontsize=11.5, y=1.0)
fig.tight_layout()
savefig(fig, '图2-5_混淆矩阵热力图')

# 分类器对比（LDA / 随机森林 / 逻辑回归），留一交叉验证
print("\n===== 分类器对比 =====")
cmp = []
for name, clf in [('LDA', LinearDiscriminantAnalysis()),
                  ('逻辑回归', LogisticRegression(max_iter=1000)),
                  ('随机森林', RandomForestClassifier(n_estimators=200, random_state=2022))]:
    preds = np.zeros(len(y))
    for tr, te in loo.split(Xs):
        clf.fit(Xs[tr], y[tr])
        preds[te] = clf.predict(Xs[te])
    a = (preds == y).mean()
    cmp.append([name, round(a, 3)])
    print(f"  {name} 留一准确率 = {a:.3f}")
pd.DataFrame(cmp, columns=['分类器', '留一交叉验证准确率']).to_csv(
    f"{RES}/表2-5_分类器对比.csv", index=False, encoding='utf-8-sig')

# 图2-6 三分类器ROC曲线对比（留一交叉验证，铅钡为正类）
from sklearn.metrics import roc_curve, auc
CLFS = {'LDA': LinearDiscriminantAnalysis(),
        'RF': RandomForestClassifier(n_estimators=300, random_state=2022),
        'LR': LogisticRegression(max_iter=1000)}
probs, truth = {k: [] for k in CLFS}, []
for tr, te in loo.split(Xs):
    truth.extend(y[te])
    for k, clf in CLFS.items():
        clf.fit(Xs[tr], y[tr])
        probs[k].extend(clf.predict_proba(Xs[te])[:, 1])
fig, ax = plt.subplots(figsize=(6.2, 5.2))
cc = {'LDA': '#2C7FB8', 'RF': '#D95F02', 'LR': '#1B9E77'}
ls = {'LDA': '-', 'RF': '--', 'LR': '-.'}
for k in ['LDA', 'RF', 'LR']:
    fpr, tpr, _ = roc_curve(truth, probs[k])
    a = auc(fpr, tpr)
    ax.plot(fpr, tpr, ls[k], color=cc[k], lw=2.0, label=f"{k}（AUC={a:.3f}）")
ax.plot([0, 1], [0, 1], 'k:', lw=1.0, alpha=0.55, label='随机分类')
ax.set_xlabel('假阳性率 FPR', fontsize=10.5)
ax.set_ylabel('真阳性率 TPR', fontsize=10.5)
ax.set_title('三分类器留一交叉验证 ROC 曲线（铅钡为正类）', fontsize=11)
ax.spines[['top', 'right']].set_visible(False)
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-0.02, 1.02)
fig.tight_layout(rect=[0, 0.12, 1, 1])
ax.legend(frameon=False, fontsize=10, ncol=2, loc='lower center',bbox_to_anchor=(0.5, 0.03), bbox_transform=fig.transFigure)
savefig(fig, '图2-6_ROC曲线对比')

# ==================== 2c K-means 亚类划分 ====================
print("\n===== 2c 亚类划分 =====")

def subcluster(T):
    """K选择复合准则：K上限由样本量决定(高钾12个→K≤3，铅钡27个→K≤4)；
    排除含单样本簇的K后取轮廓系数最大者"""
    d = unw[unw['类型'] == T]
    Xd = comp_matrix(d)
    # 仅用非全零列
    use = [j for j in range(len(COMP)) if Xd[:, j].std() > 1e-9]
    Xd = Xd[:, use]
    Xs2 = StandardScaler().fit_transform(Xd)
    sil = {}
    km = {}
    kmax = 3 if len(d) <= 15 else 4   # 样本量约束：每簇期望≥4
    for k in range(2, kmax + 1):
        m = KMeans(n_clusters=k, n_init=30, random_state=2022).fit(Xs2)
        km[k] = m
        sil[k] = silhouette_score(Xs2, m.labels_)
    valid = [k for k in sorted(sil)
             if (pd.Series(km[k].labels_).value_counts().values >= 2).all()]
    kbest = max(valid, key=lambda k: sil[k])
    return d, Xd, use, km, sil, kbest

sil_rows = []
sub_res = {}
for T in ['高钾', '铅钡']:
    d, Xd, use, km, sil, kbest = subcluster(T)
    sub_res[T] = dict(d=d, Xd=Xd, use=use, km=km, sil=sil, kbest=kbest)
    for k, s in sil.items():
        sizes = pd.Series(km[k].labels_).value_counts().sort_index().values
        sil_rows.append([T, k, round(s, 3), sizes.tolist(),'最优' if k == kbest else ''])
    lab = km[kbest].labels_
    d = d.copy()
    d['亚类'] = [f"{T}{kbest}-{chr(65 + i)}" for i in lab]
    keep = ['文物采样点', '文物编号', '亚类'] + [COMP[j] for j in use]
    out = d[keep].sort_values(['亚类', '文物采样点'])
    out.to_csv(f"{RES}/表2-{'6' if T == '高钾' else '7'}_{T}亚类划分结果.csv",index=False, encoding='utf-8-sig')
    print(f"{T}: K={kbest} 轮廓系数={sil[kbest]:.3f}，各亚类样本数：")
    for a in sorted(set(lab)):
        ids = d[d['亚类'] == f"{T}{kbest}-{chr(65 + a)}"]['文物采样点'].tolist()
        print(f"   亚类{a}: n={sum(lab == a)}，{ids}")
pd.DataFrame(sil_rows, columns=['类型', 'K', '轮廓系数', '各簇样本数', '备注']).to_csv(
    f"{RES}/表2-8_亚类轮廓系数选K.csv", index=False, encoding='utf-8-sig')
print("\n轮廓系数明细：")
print(pd.DataFrame(sil_rows).to_string(index=False))

# 亚类成分差异检验（Kruskal-Wallis，任意簇数）
print("\n亚类间显著差异成分：")
sub_test_rows = []
for T in ['高钾', '铅钡']:
    R = sub_res[T]
    lab = R['km'][R['kbest']].labels_
    K = len(set(lab))
    for j in range(R['Xd'].shape[1]):
        groups = [R['Xd'][lab == i, j] for i in range(K)]
        H, p = stats.kruskal(*groups)
        if p < 0.1:
            sub_test_rows.append([T, COMP_SHORT[R['use'][j]],'/'.join(f"{v.mean():.2f}" for v in groups),round(p, 4)])
pd.DataFrame(sub_test_rows, columns=['类型', '成分', '各亚类均值%', 'Kruskal p']).to_csv(
    f"{RES}/表2-9_亚类成分差异检验.csv", index=False, encoding='utf-8-sig')
print(pd.DataFrame(sub_test_rows).to_string(index=False))

# 图2-3 亚类划分散点图（PCA投影前2维）
from sklearn.decomposition import PCA
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
sub_colors = ['#2C7FB8', '#D95F02', '#1B9E77', '#9467BD']
for ax, T in zip(axes, ['高钾', '铅钡']):
    R = sub_res[T]
    Xs2 = StandardScaler().fit_transform(R['Xd'])
    pca = PCA(n_components=2).fit(Xs2)
    pts = pca.transform(Xs2)
    lab = R['km'][R['kbest']].labels_
    for a in sorted(set(lab)):
        ax.scatter(pts[lab == a, 0], pts[lab == a, 1],s=60, color=sub_colors[a], edgecolor='white', lw=0.8,label=f"亚类{a}（n={sum(lab == a)}）")
    ax.set_title(f"{T}玻璃  K={R['kbest']}  轮廓系数={R['sil'][R['kbest']]:.3f}",fontsize=10.5)
    ax.set_xlabel('PC1', fontsize=9)
    ax.set_ylabel('PC2', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
fig.suptitle('K-means亚类划分结果（标准化成分PCA投影）', fontsize=11, y=1.02)
fig.tight_layout(rect=[0, 0.10, 1, 1])
# 合并图例：两个面板亚类数一致（K=3），用高钾面板的亚类标签
K0 = len(set(sub_res['高钾']['km'][sub_res['高钾']['kbest']].labels_))
lab0 = sub_res['高钾']['km'][sub_res['高钾']['kbest']].labels_
fig.legend(handles=[plt.Line2D([0], [0], marker='o', lw=0, color=sub_colors[a],label=f"亚类{a}（n={int(sum(lab0 == a))}）") for a in range(K0)],frameon=False, fontsize=8.5, ncol=K0, loc='lower center',bbox_to_anchor=(0.5, 0.03))
savefig(fig, '图2-3_亚类划分散点图')

# 图2-7 亚类成分中心雷达图（8个显著成分，相对归一）
from math import pi
RADAR_COMP = ['SiO2', 'K2O', 'CaO', 'Al2O3', 'Fe2O3', 'PbO', 'BaO', 'P2O5']
fig, axes = plt.subplots(1, 2, subplot_kw=dict(projection='polar'), figsize=(11.6, 4.15))
handles_all, labels_all = [], []
for ax, T, csvname, colors in zip(
        axes,
        ['高钾', '铅钡'],
        ['表2-6_高钾亚类划分结果.csv', '表2-7_铅钡亚类划分结果.csv'],
        [['#0E7A5F', '#1B9E77', '#66C2A5'], ['#4A437C', '#7570B3', '#A99FD1']]):
    sub = pd.read_csv(f"{RES}/{csvname}")
    ang = [n / len(RADAR_COMP) * 2 * pi for n in range(len(RADAR_COMP))]
    ang += ang[:1]
    # 各亚类成分中心（8成分），按全局最大归一化
    centers = sub.groupby('亚类')[[comp_col(s) for s in RADAR_COMP]].mean()
    vmax = centers.max().max()
    for k, (lab, row) in enumerate(centers.iterrows()):
        vals = [max(row[comp_col(s)], 0) / vmax for s in RADAR_COMP]
        vals += vals[:1]
        ax.plot(ang, vals, color=colors[k], lw=1.7)
        ax.fill(ang, vals, color=colors[k], alpha=0.13)
        handles_all.append(plt.Line2D([0], [0], color=colors[k], lw=2.4))
        labels_all.append(f"{lab}（n={int((sub['亚类']==lab).sum())}）")
    ax.set_xticks(ang[:-1], RADAR_COMP, fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0], ['0.25', '0.5', '0.75', '1.0'], fontsize=7)
    ax.set_title(f"{T}玻璃亚类成分中心（相对最大亚类均值归一）", fontsize=10.5, pad=16)
fig.suptitle('两类玻璃各亚类显著成分中心轮廓（雷达图）', fontsize=12, y=1.0)
fig.tight_layout(rect=[0, 0.10, 1, 1])
# 单一合并图例：两个面板的亚类条目合并为一行，避免重复叠印
fig.legend(handles=handles_all, labels=labels_all, frameon=False, fontsize=8.8,ncol=6, loc='lower center', bbox_to_anchor=(0.5, 0.02),handlelength=1.3, columnspacing=1.0)
savefig(fig, '图2-7_亚类雷达图')

# ==================== 2d 敏感性分析 ====================
print("\n===== 2d 敏感性分析 =====")
# (1) 判别敏感性：成分矩阵扰动±5%（200次），重做留一，记录准确率分布
accs = []
for it in range(200):
    Xn = Xs * (1 + rng.uniform(-0.05, 0.05, size=Xs.shape))
    pr = np.zeros(len(y))
    for tr, te in loo.split(Xn):
        lda.fit(Xn[tr], y[tr])
        pr[te] = lda.predict(Xn[te])
    accs.append((pr == y).mean())
accs = np.array(accs)
disc_sens = pd.DataFrame({
    '指标': ['扰动前准确率', '扰动后平均准确率', '扰动后最差准确率','扰动后最好准确率', '准确率标准差'],
    '数值': [round(acc, 3), round(accs.mean(), 3), round(accs.min(), 3),round(accs.max(), 3), round(accs.std(), 3)]})
disc_sens.to_csv(f"{RES}/表2-10_判别敏感性扰动.csv", index=False, encoding='utf-8-sig')
print("判别敏感性（±5%扰动200次）：")
print(disc_sens.to_string(index=False))

# (2) 聚类敏感性：扰动后重聚类，与基准的ARI
ari_rows = []
for T in ['高钾', '铅钡']:
    R = sub_res[T]
    Xs2 = StandardScaler().fit_transform(R['Xd'])
    base_lab = R['km'][R['kbest']].labels_
    kbest = R['kbest']
    aris = []
    for it in range(100):
        Xn = Xs2 * (1 + rng.uniform(-0.05, 0.05, size=Xs2.shape))
        km2 = KMeans(n_clusters=kbest, n_init=10, random_state=it).fit(Xn)
        aris.append(adjusted_rand_score(base_lab, km2.labels_))
    aris = np.array(aris)
    ari_rows.append([T, round(aris.mean(), 3), round(aris.std(), 3),round(aris.min(), 3)])
    print(f"{T} 聚类敏感性：ARI均值={aris.mean():.3f}±{aris.std():.3f}，最差{aris.min():.3f}")
pd.DataFrame(ari_rows, columns=['类型', 'ARI均值', 'ARI标准差', 'ARI最差']).to_csv(
    f"{RES}/表2-11_聚类敏感性ARI.csv", index=False, encoding='utf-8-sig')

# 图2-4 单成分±5%测试扰动敏感性龙卷风图
# 口径：留一验证中仅对测试样本施加±5%扰动（模拟新样本的检测误差），训练集不变
perf = {}
for s in SIG8:
    accs_s = []
    for dir_ in [-0.05, 0.05]:
        err = []
        for tr, te in loo.split(Xs):
            clf = LinearDiscriminantAnalysis().fit(Xs[tr], y[tr])
            Xte = Xs[te].copy()
            Xte[:, SIG8.index(s)] *= (1 + dir_)
            err.append(clf.predict(Xte)[0] != y[te])
        accs_s.append(1 - np.mean(err))
    perf[s] = accs_s
err0 = []
for tr, te in loo.split(Xs):
    clf = LinearDiscriminantAnalysis().fit(Xs[tr], y[tr])
    err0.append(clf.predict(Xs[te])[0] != y[te])
acc0 = 1 - np.mean(err0)
order = sorted(SIG8, key=lambda s: max(abs(perf[s][0]-acc0), abs(perf[s][1]-acc0)),reverse=True)
fig, ax = plt.subplots(figsize=(9.8, 4.6))
ypos = np.arange(len(order))[::-1]
for y_, s in zip(ypos, order):
    a_m, a_p = perf[s]
    ax.barh(y_, a_p - acc0, left=acc0, height=0.34, color='#D95F02', alpha=0.85,
            edgecolor='white', label='+5%扰动' if y_ == ypos[0] else None)
    ax.barh(y_, a_m - acc0, left=acc0, height=0.34, color='#2C7FB8', alpha=0.85,
            edgecolor='white', label='−5%扰动' if y_ == ypos[0] else None)
    ax.text(a_m - 0.0022, y_, f"{a_m:.3f}", va='center', ha='right', fontsize=8.2)
    ax.text(a_p + 0.0022, y_, f"{a_p:.3f}", va='center', ha='left', fontsize=8.2)
ax.axvline(acc0, color='k', lw=1.0)
ax.legend(handles=[Patch(fc='#D95F02', alpha=0.85, label='+5%扰动'),
                   Patch(fc='#2C7FB8', alpha=0.85, label='−5%扰动'),
                   plt.Line2D([0], [0], color='k', lw=1.0, label=f'基准准确率 {acc0:.3f}')],
          frameon=False, fontsize=9.5, ncol=3, loc='lower center',
          bbox_to_anchor=(0.5, 0.03), bbox_transform=fig.transFigure)
ax.set_yticks(ypos, order, fontsize=9.5)
ax.set_xlabel('留一交叉验证准确率', fontsize=10)
ax.set_title('单成分±5%扰动下判别准确率变化（仅测试样本扰动，按影响排序）', fontsize=11)
ax.spines[['top', 'right']].set_visible(False)
ax.set_xlim(acc0 - 0.04, acc0 + 0.04)
fig.tight_layout(rect=[0, 0.12, 1, 1])
savefig(fig, '图2-4_判别与聚类敏感性')

print("\n===== 问题2求解完成 =====")