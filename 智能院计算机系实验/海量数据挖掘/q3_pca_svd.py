from pathlib import Path
from io import StringIO
import numpy as np
import pandas as pd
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

def main():
    out = ROOT / "results" / "q3"
    out.mkdir(parents=True, exist_ok=True)
    df, z = load_data()
    correlation = z.T @ z / (len(z) - 1)
    eigenvalues, vectors = np.linalg.eigh(correlation)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, vectors = eigenvalues[order], vectors[:, order]
    u, singular, vt = np.linalg.svd(z, full_matrices=False)
    # 将每列绝对值最大系数设为正，消除特征向量任意符号的影响。
    signs = np.sign(vectors[np.argmax(abs(vectors), axis=0), np.arange(8)])
    vectors *= signs
    alignment = np.where(np.sum(vectors * vt.T, axis=0) < 0, -1, 1)
    vt *= alignment[:, None]
    u *= alignment
    scores = z @ vectors
    ratio = eigenvalues / eigenvalues.sum()
    cumulative = ratio.cumsum()
    k = int(np.searchsorted(cumulative, .85) + 1)
    reconstructed = scores[:, :k] @ vectors[:, :k].T
    relative_error = float(np.linalg.norm(z-reconstructed) / np.linalg.norm(z))
    eigen_error = float(abs(eigenvalues - singular**2 / (len(z)-1)).max())
    score_error = float(abs(scores-u*singular).max())
    assert eigen_error < 1e-10 and score_error < 1e-10
    assert np.allclose((u*singular) @ vt, z, atol=1e-10)
    assert np.isclose(relative_error**2, 1-cumulative[k-1])
    pcs = [f"PC{i+1}" for i in range(8)]
    variance = pd.DataFrame({"eigenvalue": eigenvalues, "explained_ratio": ratio,
                            "cumulative_ratio": cumulative, "singular_value": singular}, index=pcs)
    # 全部成分的贡献率用于选择维数，系数、载荷和得分只导出保留的成分。
    with pd.ExcelWriter(out / "q3_results.xlsx", engine="openpyxl") as writer:
        variance.rename(columns={"eigenvalue": "特征值", "explained_ratio": "方差贡献率","cumulative_ratio": "累计贡献率", "singular_value": "奇异值"}).to_excel(
            writer, sheet_name="方差贡献", index_label="主成分")
        pd.DataFrame(scores[:, :k], index=df.index, columns=pcs[:k]).to_excel(
            writer, sheet_name="主成分得分")
        pd.DataFrame(vectors[:, :k], index=df.columns, columns=pcs[:k]).to_excel(
            writer, sheet_name="主成分系数", index_label="指标")
        pd.DataFrame((vectors*np.sqrt(eigenvalues))[:, :k], index=df.columns,columns=pcs[:k]).to_excel(writer, sheet_name="主成分载荷", index_label="指标")
        pd.DataFrame(correlation, index=df.columns, columns=df.columns).to_excel(
            writer, sheet_name="指标相关矩阵", index_label="指标")
        for sheet in writer.sheets.values():
            sheet.freeze_panes = "B2"
            sheet.sheet_format.defaultColWidth = 22
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(range(1, 9), ratio, label="单项贡献率")
    axes[0].plot(range(1, 9), cumulative, "o-", color="#b86c36", label="累计贡献率")
    axes[0].axhline(.85, ls="--", color="gray")
    axes[0].legend(fontsize=8)
    axes[0].set(xlabel="主成分", ylabel="解释方差比例", title="PCA 方差贡献")
    axes[1].scatter(scores[:, 0], scores[:, 1], s=15)
    for name, x, y in zip(df.index, scores[:, 0], scores[:, 1]):
        if name in {"上海", "广东", "江苏", "山东", "北京", "天津", "河北", "西藏", "贵州"}:
            axes[1].annotate(name, (x, y), fontsize=8, xytext=(2, 2), textcoords="offset points")
    axes[1].set(xlabel="PC1", ylabel="PC2", title="省区主成分得分")
    fig.tight_layout()
    fig.savefig(out / "pca.png", dpi=180)
    plt.close(fig)
    print(variance.to_string())
    print(f"保留成分重构的相对误差={relative_error:.6f}")
    print(f"保留{k}个成分；累计贡献率={cumulative[k-1]:.6%}")
    print(f"PCA/SVD特征值最大差={eigen_error:.3e}，得分最大差={score_error:.3e}")

if __name__ == "__main__":
    main()