from pathlib import Path
from io import StringIO
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, cut_tree, dendrogram
from sklearn.metrics import silhouette_score, adjusted_rand_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DATA_CSV = """省份,国内生产,居民消费,固定资产,职工工资,货物周转,消费价格,商品零售,工业产值
北京,1394.89,2505,519.0,8144,373.9,117.3,112.6,843.43
天津,920.11,2720,345.46,6501,342.8,115.2,110.6,582.51
河北,2849.52,1258,704.87,4839,2033.3,115.2,115.8,1234.85
山西,1092.48,1250,290.9,4721,717.3,116.9,115.6,697.25
内蒙古,832.88,1387,250.23,4134,781.7,117.5,116.8,419.39
辽宁,2793.37,2397,387.99,4911,1371.7,116.1,114,1840.55
吉林,1129.2,1872,320.45,4430,497.4,115.2,114.2,762.47
黑龙江,2014.53,2334,435.73,4145,824.8,116.1,114.3,1240.37
上海,2462.57,5343,996.48,9279,207.4,118.7,113,1642.95
江苏,5155.25,1926,1434.95,5943,1025.5,115.8,114.3,2026.64
浙江,3524.79,2249,1006.39,6619,754.4,116.6,113.5,916.59
安徽,2003.58,1254,474,4609,908.3,114.8,112.7,824.14
福建,2160.52,2320,553.97,5857,609.3,115.2,114.4,433.67
江西,1205.11,1182,282.84,4211,411.7,116.9,115.9,571.84
山东,5002.34,1527,1229.55,5145,1196.6,117.6,114.2,2207.69
河南,3002.74,1034,670.35,4344,1574.4,116.5,114.9,1367.92
湖北,2391.42,1527,571.68,4685,849,120,116.6,1220.72
湖南,2195.7,1408,422.61,4797,1011.8,119,115.5,843.83
广东,5381.72,2699,1639.83,8250,656.5,114,111.6,1396.35
广西,1606.15,1314,382.59,5105,556,118.4,116.4,554.97
海南,364.17,1814,198.35,5340,232.1,113.5,111.3,64.33
四川,3534,1261,822.54,4645,902.3,118.5,117,1431.81
贵州,630.67,942,150.84,4475,301.1,121.4,117.2,324.72
云南,1206.68,1261,334,5149,310.4,121.3,118.1,716.65
西藏,55.98,1110,17.87,7382,4.2,117.3,114.9,5.57
陕西,1000.03,1208,300.27,4396,500.9,119,117,600.98
甘肃,553.35,1007,114.81,5493,507,119.8,116.5,468.79
青海,165.31,1445,47.76,5753,61.6,118,116.3,105.8
宁夏,169.75,1355,61.98,5079,121.8,117.1,115.3,114.4
新疆,834.57,1469,376.96,5348,339,119.7,116.7,428.76"""

def load_data():
    df = pd.read_csv(StringIO(DATA_CSV), index_col=0)
    x = df.to_numpy(dtype=float)
    assert x.shape == (30, 8) and np.isfinite(x).all()
    assert df.index.is_unique and (x.std(axis=0, ddof=1) > 0).all()
    z = (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)
    return df, z

METRICS = {"euclidean": "欧氏距离", "cityblock": "绝对值距离","chebyshev": "切比雪夫距离", "mahalanobis": "马氏距离"}

def main():
    out = ROOT / "results" / "q4"
    out.mkdir(parents=True, exist_ok=True)
    df, z = load_data()
    covariance = np.cov(z, rowvar=False)
    assert np.linalg.matrix_rank(covariance) == z.shape[1]
    inverse = np.linalg.inv(covariance)
    assignments, records, summaries = pd.DataFrame(index=df.index), [], {}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (metric, name) in zip(axes.flat, METRICS.items()):
        condensed = pdist(z, metric, **({"VI": inverse} if metric == "mahalanobis" else {}))
        distances = squareform(condensed)
        assert np.isfinite(distances).all() and (distances >= 0).all()
        assert np.allclose(distances, distances.T) and np.allclose(np.diag(distances), 0)
        if metric == "mahalanobis":
            eig, vec = np.linalg.eigh(covariance)
            whitened = z @ vec / np.sqrt(eig)
            assert np.allclose(condensed, pdist(whitened), atol=1e-10)
        tree = linkage(condensed, method="average", optimal_ordering=True)
        labels_by_k = {k: cut_tree(tree, n_clusters=k).ravel()+1 for k in range(2, 7)}
        scores = {k: float(silhouette_score(distances, labels, metric="precomputed"))for k, labels in labels_by_k.items()}
        best = max(scores, key=scores.get)
        for k, value in scores.items():
            records.append({"metric": metric, "k": k, "silhouette": value})
        assignments[metric + "_k3"] = labels_by_k[3]
        assignments[metric + "_best"] = labels_by_k[best]
        summaries[metric] = {"name": name, "best_k": best, "best_silhouette": scores[best],
            "k3_silhouette": scores[3], "k3_groups": {
                str(c): df.index[labels_by_k[3] == c].tolist() for c in range(1, 4)}}
        dendrogram(tree, labels=df.index.tolist(), leaf_rotation=90, leaf_font_size=7,color_threshold=0, above_threshold_color="#396c9e", ax=ax)
        ax.set(title=name + "（平均连接）", ylabel="合并距离")
    agreement = pd.DataFrame([[adjusted_rand_score(assignments[a+"_k3"], assignments[b+"_k3"])for b in METRICS] for a in METRICS], index=METRICS, columns=METRICS)

    evaluation = pd.DataFrame(records).pivot(index="metric", columns="k", values="silhouette").reindex(METRICS)
    evaluation.columns = [f"k={k}轮廓系数" for k in evaluation.columns]
    evaluation["最优k"] = [summaries[m]["best_k"] for m in METRICS]
    profiles = pd.concat({name: df.assign(簇编号=assignments[metric+"_k3"]).groupby("簇编号").mean()for metric, name in METRICS.items()}, names=["距离", "簇编号"])
    column_names = {metric + suffix: name + label for metric, name in METRICS.items()
                    for suffix, label in [("_k3", "_k3"), ("_best", "_最优k")]}
    with pd.ExcelWriter(out / "q4_results.xlsx", engine="openpyxl") as writer:
        evaluation.rename(index=METRICS).to_excel(writer, sheet_name="聚类评价", index_label="距离")
        assignments.rename(columns=column_names).to_excel(writer, sheet_name="省区分组")
        agreement.rename(index=METRICS, columns=METRICS).to_excel(
            writer, sheet_name="分组一致性ARI", index_label="距离（k=3）")
        profiles.reset_index().to_excel(writer, sheet_name="各簇指标均值_k3", index=False)
        for sheet in writer.sheets.values():
            sheet.freeze_panes = "B2"
            sheet.sheet_format.defaultColWidth = 24
    fig.tight_layout()
    fig.savefig(out / "dendrograms.png", dpi=180)
    plt.close(fig)
    for item in summaries.values():
        print(f"{item['name']}：k=3轮廓系数={item['k3_silhouette']:.6f}；最佳k={item['best_k']}")
        print(item["k3_groups"])

if __name__ == "__main__":
    main()