import pandas as pd
# 1. 读取数据
file_path = r"bjsj.xlsx"

df = pd.read_excel(file_path)
print("原始数据集信息")
print(f"总样本数: {len(df)}")

# 2. 完全去重

df_dedup = df.drop_duplicates(
    subset=["bjnr", "bjlbmc", "bjlxmc"]
).copy()

print(f"去重后样本数: {len(df_dedup)}")
print(f"删除重复数: {len(df) - len(df_dedup)}")


# 3. 粗类统计

coarse_before = (
    df["bjlbmc"]
    .value_counts()
    .reset_index()
)

coarse_before.columns = ["粗类", "去重前"]

coarse_after = (
    df_dedup["bjlbmc"]
    .value_counts()
    .reset_index()
)

coarse_after.columns = ["粗类", "去重后"]

coarse_compare = pd.merge(
    coarse_before,
    coarse_after,
    on="粗类",
    how="outer"
).fillna(0)

coarse_compare["减少数量"] = (
    coarse_compare["去重前"]
    - coarse_compare["去重后"]
)

coarse_compare = coarse_compare.sort_values(
    "减少数量",
    ascending=False
)

print("\n")

print("粗类变化")


print(coarse_compare)


# 4. 细类统计

fine_before = (
    df["bjlxmc"]
    .value_counts()
    .reset_index()
)

fine_before.columns = ["细类", "去重前"]

fine_after = (
    df_dedup["bjlxmc"]
    .value_counts()
    .reset_index()
)

fine_after.columns = ["细类", "去重后"]

fine_compare = pd.merge(
    fine_before,
    fine_after,
    on="细类",
    how="outer"
).fillna(0)

fine_compare["减少数量"] = (
    fine_compare["去重前"]
    - fine_compare["去重后"]
)

fine_compare = fine_compare.sort_values(
    "减少数量",
    ascending=False
)

print("\n")

print("细类变化(前20)")


print(fine_compare.head(20))


# 5. 去重后仅剩1条的细类

rare_classes = fine_compare[
    fine_compare["去重后"] <= 1
]

print("\n")

print("去重后仅剩1条及以下的细类")

print(rare_classes)


# 6. 重复样本详情

dup_detail = df[
    df.duplicated(
        subset=["bjnr", "bjlbmc", "bjlxmc"],
        keep=False
    )
].sort_values(
    ["bjnr", "bjlbmc", "bjlxmc"]
)

print("\n")

print("涉及重复样本数")


print(len(dup_detail))


# 7. 保存结果

with pd.ExcelWriter(
    "remove_analyze.xlsx",
    engine="openpyxl"
) as writer:

    coarse_compare.to_excel(
        writer,
        sheet_name="粗类变化",
        index=False
    )

    fine_compare.to_excel(
        writer,
        sheet_name="细类变化",
        index=False
    )

    rare_classes.to_excel(
        writer,
        sheet_name="极小样本细类",
        index=False
    )

    dup_detail.to_excel(
        writer,
        sheet_name="重复样本详情",
        index=False
    )


print("remove_again.xlsx")