# -*- coding: utf-8 -*-
"""合并 CEC2010 结果：F1-F18 从日志解析（单次运行 median=best），F19/F20 从补跑 CSV。"""
import re, csv, os
import numpy as np

log = open("log_cec2010.txt", encoding="utf-8").read()
rows = {}
# 解析 [cec2010 F{n}] median=... 
for m in re.finditer(r"cec2010 F(\d+)\] median=([0-9.eE+-]+)", log):
    idx = int(m.group(1))
    best = float(m.group(2))
    rows[idx] = best

# 从补跑 CSV 读取 F19/F20
for r in csv.DictReader(open("results/results_cec2010.csv", encoding="utf-8")):
    idx = int(r["idx"])
    rows[idx] = float(r["median"])

# 生成完整 CSV（CEC2010 各函数 f_opt 均为 0）
out = "results/results_cec2010.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["suite","idx","best_list","median","mean","std","f_opt","runs","time_s"])
    for idx in sorted(rows.keys()):
        best = rows[idx]
        w.writerow(["cec2010", idx, f"{best:.6e}", best, best, 0.0, 0.0, 1, 0.0])

print("CEC2010 完整结果:")
for idx in sorted(rows.keys()):
    print(f"  F{idx:<3} {rows[idx]:.6e}")
print(f"共 {len(rows)} 个函数, 已写入 {out}")
