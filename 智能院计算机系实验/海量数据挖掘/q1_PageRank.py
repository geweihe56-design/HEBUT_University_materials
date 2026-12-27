from pathlib import Path
import numpy as np
import pandas as pd
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

def pagerank(link_probability, transition, tolerance=1e-13):
    r = np.full(3, 1 / 3)
    errors = []
    for iteration in range(1, 10001):
        nxt = link_probability * transition @ r + (1 - link_probability) / 3
        errors.append(float(np.linalg.norm(nxt - r, 1)))
        r = nxt
        if errors[-1] < tolerance:
            break
    else:
        raise RuntimeError("PageRank 未在限定迭代次数内收敛")
    exact = np.linalg.solve(np.eye(3) - link_probability * transition,
                            np.full(3, (1 - link_probability) / 3))
    assert np.allclose(r, exact, atol=1e-12, rtol=0)
    assert np.isclose(r.sum(), 1) and (r > 0).all()
    return r, exact, iteration, errors

def main(n=75):
    beta = 1 - abs(n - 30) / 100
    if not 0 < beta < 1:
        raise ValueError("本实验要求 0 < beta < 1")
    out = ROOT / "results" / "q1"
    out.mkdir(parents=True, exist_ok=True)
    # 行为起点，列为终点。原图边：aa, ab, ac, ba, bc, cb, cc。
    adjacency = np.array([[1, 1, 1], [1, 0, 1], [0, 1, 1]], dtype=float)
    transition = (adjacency / adjacency.sum(axis=1, keepdims=True)).T
    assert np.allclose(transition.sum(axis=0), 1)
    r, exact, iterations, errors = pagerank(1 - beta, transition)
    alternative, _, _, _ = pagerank(beta, transition)
    table = pd.DataFrame({"node": list("abc"), "pagerank_beta_is_jump": r,"linear_solution": exact, "pagerank_beta_is_link": alternative})
    residual = float(np.linalg.norm(r - ((1 - beta) * transition @ r + beta / 3), 1))
    # 线性解用于校验；逐次迭代误差直接绘图
    with pd.ExcelWriter(out / "q1_results.xlsx", engine="openpyxl") as writer:
        table.drop(columns="linear_solution").rename(columns={
            "node": "节点", "pagerank_beta_is_jump": f"β={beta:.2f}为跳跃概率",
            "pagerank_beta_is_link": f"β={beta:.2f}为链接概率",
        }).to_excel(writer, sheet_name="PageRank", index=False)
        pd.DataFrame(transition, index=list("abc"), columns=list("abc")).to_excel(
            writer, sheet_name="转移概率矩阵", index_label="到达节点/出发节点")
        for sheet in writer.sheets.values():
            sheet.freeze_panes = "B2"
            sheet.sheet_format.defaultColWidth = 24
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].bar(list("abc"), r, color=["#396c9e", "#608fab", "#bd8154"])
    axes[0].set(title=f"PageRank（随机跳跃概率 {beta:.2f}）", ylabel="概率")
    axes[1].semilogy(range(1, iterations + 1), errors, marker=".")
    axes[1].set(title="幂迭代收敛", xlabel="迭代次数", ylabel="相邻迭代 L1 差")
    fig.tight_layout()
    fig.savefig(out / "pagerank.png", dpi=170)
    plt.close(fig)
    print(f"N={n}, beta={beta:.2f}, iterations={iterations}, residual={residual:.3e}")
    print(table.to_string(index=False))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=75)
    main(parser.parse_args().n)