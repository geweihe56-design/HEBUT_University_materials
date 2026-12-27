from pathlib import Path
import numpy as np
import pandas as pd
from itertools import combinations
from math import comb, ceil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

def main():
    n, d = 20, 5
    out = ROOT / "results" / "q2"
    out.mkdir(parents=True, exist_ok=True)
    # 平均度为5且总节点数为40，因此边数为100，两侧度数和均为100。
    # 离散凸性：sum_v C(deg(v),t) >= n*C(d,t)。
    bounds = [{"t": t, "star_count_lower": n * comb(d, t),"subsets": comb(n, t), "guaranteed_s": ceil(n * comb(d, t) / comb(n, t))}for t in range(1, d + 1)]
    candidates = [(b["t"], b["guaranteed_s"]) for b in bounds if b["t"] <= b["guaranteed_s"]]
    maximal = [(t, s) for t, s in candidates if not any(
        a >= t and b >= s and (a, b) != (t, s) for a, b in candidates)]
    # 搜索5正则循环图：L_i连接R_(i+offset) mod20。
    for rest in combinations(range(1, n), d - 1):
        offsets = (0,) + rest
        a = np.zeros((n, n), dtype=int)
        for i in range(n):
            a[i, [(i + offset) % n for offset in offsets]] = 1
        left, right = a @ a.T, a.T @ a
        np.fill_diagonal(left, 0)
        np.fill_diagonal(right, 0)
        if max(left.max(), right.max()) <= 2:
            break
    else:
        raise RuntimeError("未找到用于证明极大性的反例")
    assert a.sum() == n*d and (a.sum(0) == d).all() and (a.sum(1) == d).all()
    assert maximal == [(1, 5), (2, 2)]
    with pd.ExcelWriter(out / "q2_results.xlsx", engine="openpyxl") as writer:
        pd.DataFrame(bounds).rename(columns={
            "star_count_lower": "星形结构数量下界", "subsets": "t元子集数",
            "guaranteed_s": "保证的共同邻居数s",
        }).to_excel(writer, sheet_name="保证下界", index=False)
        pd.DataFrame(a, index=[f"L{i}" for i in range(n)],columns=[f"R{i}" for i in range(n)]).to_excel(
            writer, sheet_name="反例邻接矩阵", index_label="左侧/右侧")
        for sheet in writer.sheets.values():
            sheet.freeze_panes = "B2"
            sheet.sheet_format.defaultColWidth = 24 if sheet.title == "保证下界" else 10
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(a, cmap="Blues", interpolation="nearest", vmin=0, vmax=1)
    ax.set(title="5正则二分图反例的邻接矩阵", xlabel="右侧节点", ylabel="左侧节点")
    ax.set_xticks(range(0, n, 2))
    ax.set_yticks(range(0, n, 2))
    fig.tight_layout()
    fig.savefig(out / "counterexample.png", dpi=170)
    plt.close(fig)
    print(f"极大(t,s)对：{maximal}；反例偏移量：{offsets}；最大共同邻居数：{left.max()}")
    print("最大度5排除K1,6；两侧共同邻居最多2排除K2,3及更大候选。")

if __name__ == "__main__":
    main()