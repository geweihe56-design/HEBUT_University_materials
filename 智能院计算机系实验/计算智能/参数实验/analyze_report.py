# -*- coding: utf-8 -*-
"""
生成复现报告：读取 results/*.csv，汇总结果并输出 Markdown 报告。
"""
import os, csv, glob
import numpy as np


def load_results(outdir="results"):
    data = {}
    for suite in ["cec2010", "cec2013"]:
        path = os.path.join(outdir, f"results_{suite}.csv")
        if not os.path.exists(path):
            continue
        rows = []
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append(r)
        data[suite] = sorted(rows, key=lambda r: int(r["idx"]))
    return data


def fmt(v):
    """格式化科学计数法。"""
    v = float(v)
    if v == 0:
        return "0"
    return f"{v:.6e}"


def build_markdown(data, outpath="REPRODUCTION_REPORT.md"):
    lines = []
    lines.append("# RCI-PSO 复现报告")
    lines.append("")
    lines.append("## 实验设置")
    lines.append("- 算法：RCI-PSO（论文 Algorithm 1，公式(3)(4)(6)）")
    lines.append("- 参数：NP=900, φ=0.3, TS_min=2, TS_max=25")
    lines.append("- 预算：FES_max = 3000×D = 3,000,000 (D=1000)")
    lines.append("- 测试套件：CEC2010（20个）+ CEC2013（15个）1000-D LSGO")
    lines.append("  - CEC2010：opfunu 库（官方 data_2010 数据）")
    lines.append("  - CEC2013：官方 cec2013lsgo 包")
    lines.append("- 运行次数：每个函数 1 次独立运行")
    lines.append("")
    for suite in ["cec2010", "cec2013"]:
        rows = data.get(suite)
        if not rows:
            continue
        n = len(rows)
        lines.append(f"## {suite.upper()}（{n} 个函数）")
        lines.append("")
        lines.append("| 函数 | 最优适应度 | 全局最优 f* | 备注 |")
        lines.append("|---|---|---|---|")
        for r in rows:
            idx = r["idx"]
            best = fmt(r["median"])
            fopt = fmt(r["f_opt"])
            # 判断是否接近最优（相对量级）
            try:
                ratio = float(r["median"]) / (float(r["f_opt"]) + 1e-300)
            except Exception:
                ratio = 0
            note = ""
            if float(r["median"]) <= float(r["f_opt"]) + 1e-6:
                note = "达到最优"
            elif float(r["median"]) < 1e-3:
                note = "极接近最优"
            lines.append(f"| F{idx} | {best} | {fopt} | {note} |")
        lines.append("")
        # 汇总统计
        medians = np.array([float(r["median"]) for r in rows])
        lines.append(f"- 平均(几何)适应度：{np.exp(np.mean(np.log(medians+1e-300))):.3e}")
        lines.append("")
    # 对比说明
    lines.append("## 与论文的对比说明")
    lines.append("")
    lines.append("论文 Table I 的统计结论（RCI-PSO 平均排名）：")
    lines.append("- CEC2010-1000：平均排名 **1.75**（12 种方法中最低）")
    lines.append("- CEC2013-1000：平均排名 **2.20**（12 种方法中最低）")
    lines.append("- 论文结论：RCI-PSO 在整体性能上显著优于 11 种对比方法，尤其在复杂（部分可分离、完全不可分离）LSOP 上优势明显。")
    lines.append("")
    lines.append("> 注：论文 Table II/III 的逐函数数值以图像形式存在，无法可靠 OCR 对齐，故本报告以论文统计结论（Table I）做定性对比，并列出本复现的逐函数数值。")
    lines.append("")
    with open(outpath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"报告已写入: {outpath}")


if __name__ == "__main__":
    data = load_results()
    print("加载结果:", {k: len(v) for k, v in data.items()})
    build_markdown(data)
