from __future__ import annotations

import warnings
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from statsmodels.tsa.seasonal import STL

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
OUT_DIR = SCRIPT_DIR / "问题一结果"
FIG_DIR = OUT_DIR / "图表"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

CAT_ORDER = ["花叶类", "花菜类", "水生根茎类", "茄类", "辣椒类", "食用菌"]
CAT_COLORS = {
    "花叶类": "#1F4E79",
    "花菜类": "#5B9BD5",
    "水生根茎类": "#70AD47",
    "茄类": "#A5A5A5",
    "辣椒类": "#ED7D31",
    "食用菌": "#8064A2",
}
WEEKDAY_CN = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]

plt.rcParams.update(
    {
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial Unicode MS"],
        "axes.unicode_minus": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
    }
)

def save_csv(df: pd.DataFrame, name: str, index: bool = True) -> None:
    df.to_csv(OUT_DIR / name, encoding="utf-8-sig", index=index)

def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    info = pd.read_excel(ROOT / "源数据" / "附件1.xlsx")
    trans = pd.read_excel(ROOT / "源数据" / "附件2.xlsx")
    info.columns = ["单品编码", "单品名称", "分类编码", "分类名称"]
    trans.columns = [
        "销售日期",
        "扫码时间",
        "单品编码",
        "销量_kg",
        "销售单价",
        "销售类型",
        "是否打折",
    ]
    trans["销售日期"] = pd.to_datetime(trans["销售日期"])
    trans = trans.merge(info, on="单品编码", how="left", validate="many_to_one")
    trans["销售额"] = trans["销量_kg"] * trans["销售单价"]
    return info, trans

#用 AIC 比较正态、对数正态、Gamma 和 Weibull；K-S D 仅作拟合误差描述。
def fit_positive_distributions(values: np.ndarray) -> pd.DataFrame:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    models = {
        "正态": (stats.norm, {}),
        "对数正态": (stats.lognorm, {"floc": 0}),
        "Gamma": (stats.gamma, {"floc": 0}),
        "Weibull": (stats.weibull_min, {"floc": 0}),
    }
    rows = []
    for name, (dist, kwargs) in models.items():
        try:
            params = dist.fit(x, **kwargs)
            loglik = float(np.sum(dist.logpdf(x, *params)))
            free_k = len(params) - (1 if "floc" in kwargs else 0)
            aic = 2 * free_k - 2 * loglik
            ks_d = float(stats.kstest(x, dist.cdf, args=params).statistic)
            rows.append(
                {
                    "候选分布": name,
                    "AIC": aic,
                    "K-S_D": ks_d,
                }
            )
        except Exception:
            rows.append({"候选分布": name, "AIC": np.inf, "K-S_D": np.nan, "参数": ""})
    return pd.DataFrame(rows).sort_values(["AIC", "K-S_D"]).reset_index(drop=True)

def heatmap(ax, matrix: pd.DataFrame, title: str, vmin: float = -1, vmax: float = 1) -> None:
    cmap = LinearSegmentedColormap.from_list("paper_rdbu", ["#2F5597", "#FFFFFF", "#C00000"])
    im = ax.imshow(matrix.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_yticks(range(len(matrix.index)))
    ax.set_xticklabels(matrix.columns, rotation=35, ha="right", fontsize=8.5)
    ax.set_yticklabels(matrix.index, fontsize=8.5)
    for i in range(len(matrix.index)):
        for j in range(len(matrix.columns)):
            val = matrix.iloc[i, j]
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(val) >= 0.55 else "#222222",
            )
    ax.set_title(title, fontsize=11.5, pad=10)
    ax.grid(False)
    return im

def main() -> None:
    info, trans = load_data()
    dates = pd.date_range(trans["销售日期"].min(), trans["销售日期"].max(), freq="D")
    sales = trans[trans["销售类型"].eq("销售")].copy()
    returns = trans[trans["销售类型"].eq("退货")].copy()

    quality = pd.DataFrame(
        [
            ["原始交易记录", len(trans), "条"],
            ["正向销售记录", len(sales), "条"],
            ["退货记录", len(returns), "条"],
            ["退货记录占比", 100 * len(returns) / len(trans), "%"],
            ["正向销售量", sales["销量_kg"].sum(), "kg"],
            ["退货冲销量", returns["销量_kg"].sum(), "kg"],
            ["净销量", trans["销量_kg"].sum(), "kg"],
            ["交易单品数", trans["单品编码"].nunique(), "个"],
            ["商品信息表单品数", info["单品编码"].nunique(), "个"],
            ["无法匹配品类记录", trans["分类名称"].isna().sum(), "条"],
            ["分析自然日数", len(dates), "天"],
        ],
        columns=["指标", "数值", "单位"],
    )
    # 品类日净销量：描述性总量保留退货冲销；分布建模使用日净销量，避免交易级异常值替换扭曲总量。
    daily_cat = (
        trans.groupby(["销售日期", "分类名称"], observed=True)["销量_kg"]
        .sum()
        .unstack(fill_value=0)
        .reindex(index=dates, columns=CAT_ORDER, fill_value=0)
    )
    store_open = daily_cat.sum(axis=1).gt(0)
    quality.loc[len(quality)] = ["门店非交易日", int((~store_open).sum()), "天"]
    quality.loc[len(quality)] = ["关系分析交易日", int(store_open.sum()), "天"]
    save_csv(quality, "01_数据质量摘要.csv", index=False)
    cat_rows = []
    fit_rows = []
    total_net = daily_cat.sum().sum()
    for cat in CAT_ORDER:
        x = daily_cat[cat].to_numpy(float)
        fits = fit_positive_distributions(x)
        for _, row in fits.iterrows():
            fit_rows.append({"品类": cat, **row.to_dict()})
        best = fits.iloc[0]
        cat_rows.append(
            {
                "品类": cat,
                "净销量_kg": x.sum(),
                "销量占比_%": 100 * x.sum() / total_net,
                "日均销量_kg": x.mean(),
                "日销量中位数_kg": np.median(x),
                "日销量标准差_kg": x.std(ddof=1),
                "变异系数": x.std(ddof=1) / x.mean(),
                "偏度": stats.skew(x, bias=False),
                "正销量天数": int((x > 0).sum()),
                "最佳拟合分布": best["候选分布"],
                "最佳AIC": best["AIC"],
                "K-S_D": best["K-S_D"],
            }
        )
    cat_stats = pd.DataFrame(cat_rows).set_index("品类")
    fit_table = pd.DataFrame(fit_rows)
    save_csv(cat_stats.round(4), "02_品类描述统计与最佳分布.csv")
    save_csv(fit_table.round(6), "03_品类候选分布拟合.csv", index=False)

    # 图1：总量与日销量分布。
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
    totals = cat_stats.loc[CAT_ORDER, "净销量_kg"] / 1000
    axes[0].barh(
        range(len(CAT_ORDER)),
        totals[::-1],
        color=[CAT_COLORS[c] for c in CAT_ORDER[::-1]],
        height=0.66,
    )
    axes[0].set_yticks(range(len(CAT_ORDER)), CAT_ORDER[::-1])
    axes[0].set_xlabel("三年净销量（千 kg）")
    axes[0].set_title("(a) 品类销量规模")
    for i, val in enumerate(totals[::-1]):
        axes[0].text(val + 1.5, i, f"{val:.1f}", va="center", fontsize=8.5)
    data = [daily_cat[c].values for c in CAT_ORDER]
    box = axes[1].boxplot(data, tick_labels=CAT_ORDER, patch_artist=True, showfliers=False, widths=0.62)
    for patch, cat in zip(box["boxes"], CAT_ORDER):
        patch.set_facecolor(CAT_COLORS[cat])
        patch.set_alpha(0.78)
    axes[1].set_ylabel("日净销量（kg）")
    axes[1].set_title("(b) 日销量分布（须线图不显示极端点）")
    axes[1].tick_params(axis="x", rotation=28)
    fig.suptitle("六大蔬菜品类的销量规模与日分布", fontsize=14, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIG_DIR / "图1_品类销量规模与日分布.png")
    plt.close(fig)

    # 图2：各品类日销量分布与最佳拟合密度。
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.5))
    for ax, cat in zip(axes.flat, CAT_ORDER):
        x = daily_cat[cat].values
        ax.hist(x, bins=28, density=True, color=CAT_COLORS[cat], alpha=0.62, edgecolor="white")
        best_name = cat_stats.loc[cat, "最佳拟合分布"]
        dist_map = {
            "正态": (stats.norm, {}),
            "对数正态": (stats.lognorm, {"floc": 0}),
            "Gamma": (stats.gamma, {"floc": 0}),
            "Weibull": (stats.weibull_min, {"floc": 0}),
        }
        dist, kwargs = dist_map[best_name]
        params = dist.fit(x[x > 0], **kwargs)
        grid = np.linspace(max(0.001, np.quantile(x, 0.005)), np.quantile(x, 0.995), 260)
        ax.plot(grid, dist.pdf(grid, *params), color="#7F0000", lw=1.8, label=best_name)
        ax.set_title(cat)
        ax.set_xlabel("日净销量（kg）")
        ax.set_ylabel("概率密度")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("品类日销量经验分布与最佳候选分布拟合", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "图2_品类日销量分布拟合.png")
    plt.close(fig)

    # 周内分布。
    weekday = daily_cat.groupby(daily_cat.index.dayofweek).sum()
    weekday.index = WEEKDAY_CN
    weekday_share = weekday.divide(weekday.sum(axis=0), axis=1) * 100
    save_csv(weekday_share.round(4), "04_各品类星期销量占比.csv")
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for cat in CAT_ORDER:
        ax.plot(
            WEEKDAY_CN,
            weekday_share[cat],
            marker="o",
            ms=4.5,
            lw=1.8,
            color=CAT_COLORS[cat],
            label=cat,
        )
    ax.axvspan(4.5, 6.5, color="#F2F2F2", zorder=0)
    ax.set_ylabel("星期销量占该品类三年总销量的比例（%）")
    ax.set_title("六大品类的周内销量分布")
    ax.legend(ncol=3, frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "图3_周内销量分布.png")
    plt.close(fig)

    # 品类相关：非交易日不作为共同零需求。为保持 STL 等间隔，仅在分解输入中线性插值。
    daily_cat_active = daily_cat.loc[store_open]
    pearson_raw = daily_cat_active.corr(method="pearson")
    spearman_raw = daily_cat_active.corr(method="spearman")
    log_cat = np.log1p(daily_cat.clip(lower=0))
    log_cat_model = log_cat.mask(~store_open).interpolate(method="time").bfill().ffill()
    residuals = pd.DataFrame(index=dates, columns=CAT_ORDER, dtype=float)
    stl_results = {}
    for cat in CAT_ORDER:
        stl = STL(log_cat_model[cat], period=7, seasonal=13, trend=61, robust=True).fit()
        stl_results[cat] = stl
        residuals[cat] = stl.resid
    residuals_active = residuals.loc[store_open]
    residuals_winsor = residuals_active.copy()
    for cat in CAT_ORDER:
        lo, hi = residuals_active[cat].quantile([0.01, 0.99])
        residuals_winsor[cat] = residuals_active[cat].clip(lo, hi)
    pearson_resid = residuals_winsor.corr(method="pearson")
    spearman_resid = residuals_active.corr(method="spearman")
    save_csv(pearson_raw.round(6), "05_品类Pearson原始相关.csv")
    save_csv(spearman_raw.round(6), "06_品类Spearman原始相关.csv")
    save_csv(pearson_resid.round(6), "07_品类Pearson残差相关.csv")
    save_csv(spearman_resid.round(6), "08_品类Spearman残差相关.csv")

    pair_rows = []
    for a, b in combinations(CAT_ORDER, 2):
        pair_rows.append(
            {
                "品类A": a,
                "品类B": b,
                "原始Pearson_r": pearson_raw.loc[a, b],
                "原始Spearman_rho": spearman_raw.loc[a, b],
                "残差缩尾Pearson_r": pearson_resid.loc[a, b],
                "残差Spearman_rho": spearman_resid.loc[a, b],
            }
        )
    pair_df = pd.DataFrame(pair_rows).sort_values("残差Spearman_rho", ascending=False)
    save_csv(pair_df.round(6), "09_品类两两相关汇总.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.7))
    im = heatmap(axes[0], spearman_raw, "(a) 交易日原始销量 Spearman 相关")
    heatmap(axes[1], spearman_resid, "(b) 去趋势、去周周期后的残差 Spearman 相关")
    cax = fig.add_axes([0.92, 0.20, 0.015, 0.60])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("相关系数")
    fig.suptitle("品类相关性：剔除非交易日并分离共同时间规律", fontsize=14, fontweight="bold")
    fig.subplots_adjust(left=0.08, right=0.88, bottom=0.18, top=0.84, wspace=0.3)
    fig.savefig(FIG_DIR / "图4_品类原始与残差相关.png")
    plt.close(fig)

    # 代表品类 STL 分解。
    cat = "花叶类"
    stl = stl_results[cat]
    fig, axes = plt.subplots(4, 1, figsize=(12.2, 7.8), sharex=True)
    series = [log_cat_model[cat], stl.trend, stl.seasonal, stl.resid]
    labels = ["对数销量", "趋势项", "周季节项", "残差项"]
    colors = ["#1F4E79", "#5B9BD5", "#70AD47", "#7F7F7F"]
    for ax, y, label, color in zip(axes, series, labels, colors):
        ax.plot(dates, y, color=color, lw=0.75)
        ax.set_ylabel(label, fontsize=9)
    axes[0].set_title("花叶类日销量的鲁棒 STL 分解（周期 7 天）", fontsize=13)
    axes[-1].set_xlabel("日期")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "图5_花叶类STL分解.png")
    plt.close(fig)

    # 单品：以正向销售记录刻画实际需求发生；退货不作为负需求。
    sold_qty = sales.groupby("单品编码")["销量_kg"].sum().sort_values(ascending=False)
    all_sold_codes = sold_qty.index.tolist()
    top30_codes = all_sold_codes[:30]
    code_to_name = info.set_index("单品编码")["单品名称"].to_dict()
    code_to_cat = info.set_index("单品编码")["分类名称"].to_dict()
    daily_sku_all = (
        sales[sales["单品编码"].isin(all_sold_codes)]
        .groupby(["销售日期", "单品编码"], observed=True)["销量_kg"]
        .sum()
        .unstack(fill_value=0)
        .reindex(index=dates, columns=all_sold_codes, fill_value=0)
    )
    daily_sku = daily_sku_all[top30_codes]

    # 缺少库存/上架记录时，以"首次至末次正向销售日"作为可能在售期代理，并剔除门店非交易日。
    active_window = pd.DataFrame(False, index=dates, columns=all_sold_codes)
    for code in all_sold_codes:
        positive_dates = daily_sku_all.index[daily_sku_all[code].gt(0)]
        if len(positive_dates):
            active_window[code] = (
                (daily_sku_all.index >= positive_dates.min())
                & (daily_sku_all.index <= positive_dates.max())
                & store_open.to_numpy()
            )

    item_rows = []
    item_fit_rows = []
    for code in all_sold_codes:
        window = active_window[code]
        x = daily_sku_all.loc[window, code].to_numpy(float)
        pos = x[x > 0]
        adi = len(x) / len(pos) if len(pos) else np.nan
        cv2 = (pos.std(ddof=1) / pos.mean()) ** 2 if len(pos) > 1 else np.nan
        if adi < 1.32 and cv2 < 0.49:
            demand_type = "平稳型"
        elif adi >= 1.32 and cv2 < 0.49:
            demand_type = "间歇型"
        elif adi < 1.32 and cv2 >= 0.49:
            demand_type = "波动型"
        else:
            demand_type = "零散波动型"
        if len(pos) >= 15:
            fits = fit_positive_distributions(pos)
            best_dist = fits.iloc[0]["候选分布"]
            if code in top30_codes:
                for _, row in fits.iterrows():
                    item_fit_rows.append(
                        {"单品编码": code, "单品名称": code_to_name[code], "品类": code_to_cat[code], **row.to_dict()}
                    )
        else:
            best_dist = "样本不足"
        item_rows.append(
            {
                "单品编码": code,
                "单品名称": code_to_name[code],
                "品类": code_to_cat[code],
                "正向销量_kg": pos.sum(),
                "可能在售期交易日": len(x),
                "有销量天数": len(pos),
                "零销量日占比_%": 100 * (x == 0).mean(),
                "非零日均销量_kg": pos.mean(),
                "ADI": adi,
                "CV2": cv2,
                "需求类型": demand_type,
                "非零销量最佳分布": best_dist,
            }
        )
    all_item_stats = pd.DataFrame(item_rows).sort_values("正向销量_kg", ascending=False)
    item_stats = all_item_stats[all_item_stats["单品编码"].isin(top30_codes)].copy()
    item_stats["_rank"] = item_stats["单品编码"].map({c: i for i, c in enumerate(top30_codes)})
    item_stats = item_stats.sort_values("_rank").drop(columns="_rank")
    save_csv(all_item_stats.round(5), "10_全部246个交易单品需求特征.csv", index=False)
    save_csv(item_stats.round(5), "10_TOP30单品需求特征.csv", index=False)
    save_csv(pd.DataFrame(item_fit_rows).round(6), "11_TOP30单品候选分布拟合.csv", index=False)

    fig, ax = plt.subplots(figsize=(10.6, 5.9))
    type_colors = {"平稳型": "#1F4E79", "间歇型": "#70AD47", "波动型": "#ED7D31", "零散波动型": "#A5A5A5"}
    for dtype, group in item_stats.groupby("需求类型"):
        ax.scatter(group["ADI"], group["CV2"], s=46, alpha=0.82, color=type_colors[dtype], label=dtype)
    ax.axvline(1.32, color="#666666", ls="--", lw=1)
    ax.axhline(0.49, color="#666666", ls="--", lw=1)
    # 每一需求类型只标注少量代表单品，避免在论文缩放后文字互相遮挡。
    label_offsets = {
        "西兰花": (6, -12),
        "泡泡椒(精品)": (-70, 7),
        "黄白菜(2)": (6, 6),
        "娃娃菜": (6, 6),
        "大白菜": (6, -12),
    }
    for _, row in item_stats[item_stats["单品名称"].isin(label_offsets)].iterrows():
        ax.annotate(
            row["单品名称"],
            (row["ADI"], row["CV2"]),
            xytext=label_offsets[row["单品名称"]],
            textcoords="offset points",
            fontsize=7.5,
        )
    ax.set_xlabel("平均需求间隔 ADI")
    ax.set_ylabel("非零日销量变异系数平方 CV²")
    ax.set_title("TOP30 单品的间歇性与波动性分型")
    ax.legend(frameon=False, ncol=2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "图6_TOP30单品需求分型.png")
    plt.close(fig)

    # 单品 Spearman：仅在两单品共同可能在售期内计算，且共同窗口不少于180个交易日。
    sku_corr = pd.DataFrame(np.nan, index=top30_codes, columns=top30_codes)
    for code in top30_codes:
        sku_corr.loc[code, code] = 1.0
    corr_pairs = []
    for a, b in combinations(top30_codes, 2):
        common = active_window[a] & active_window[b]
        n_common = int(common.sum())
        if n_common < 180:
            continue
        rho, p_value = stats.spearmanr(daily_sku.loc[common, a], daily_sku.loc[common, b])
        sku_corr.loc[a, b] = sku_corr.loc[b, a] = rho
        p_display = "<1e-300" if p_value == 0 else f"{p_value:.3e}"
        corr_pairs.append(
            {
                "单品A": code_to_name[a],
                "品类A": code_to_cat[a],
                "单品B": code_to_name[b],
                "品类B": code_to_cat[b],
                "共同可能在售交易日": n_common,
                "Spearman_rho": rho,
                "p值_描述性": p_display,
            }
        )
    corr_pair_df = pd.DataFrame(corr_pairs).sort_values("Spearman_rho", ascending=False)
    save_csv(corr_pair_df.round(6), "12_TOP30单品Spearman两两相关.csv", index=False)

    cat_rank = {cat: i for i, cat in enumerate(CAT_ORDER)}
    ordered_codes = sorted(top30_codes, key=lambda c: (cat_rank[code_to_cat[c]], -sold_qty.loc[c]))
    ordered_corr = sku_corr.loc[ordered_codes, ordered_codes]
    ordered_labels = [code_to_name[c][:6] for c in ordered_codes]
    fig, ax = plt.subplots(figsize=(11.2, 9.4))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#E7E6E6")
    im = ax.imshow(np.ma.masked_invalid(ordered_corr.values), cmap=cmap, vmin=-1, vmax=1, aspect="equal")
    ax.set_xticks(range(len(ordered_labels)), ordered_labels, rotation=90, fontsize=6.4)
    ax.set_yticks(range(len(ordered_labels)), ordered_labels, fontsize=6.4)
    ax.set_title("TOP30 单品共同可能在售期 Spearman 相关（按品类排序）")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.76, pad=0.02, label="Spearman ρ")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "图7_TOP30单品共同在售期相关热力图.png")
    plt.close(fig)

    # 同日共现规则：共同可能在售窗口内计算，并要求前后半窗口均保持 lift>=1.10。
    present = daily_sku.gt(0)
    rule_rows = []
    for a, b in combinations(top30_codes, 2):
        common = active_window[a] & active_window[b]
        common_idx = np.flatnonzero(common.to_numpy())
        n_days = len(common_idx)
        if n_days < 180:
            continue
        n_a = int(present.loc[common, a].sum())
        n_b = int(present.loc[common, b].sum())
        n_ab = int((present.loc[common, a] & present.loc[common, b]).sum())
        if n_a == 0 or n_b == 0 or n_ab < 30:
            continue
        support = n_ab / n_days
        lift = support / ((n_a / n_days) * (n_b / n_days))
        split = n_days // 2
        half_lifts = []
        for idx in (common_idx[:split], common_idx[split:]):
            half = pd.Series(False, index=dates)
            half.iloc[idx] = True
            h_n = len(idx)
            h_a = int(present.loc[half, a].sum())
            h_b = int(present.loc[half, b].sum())
            h_ab = int((present.loc[half, a] & present.loc[half, b]).sum())
            half_lifts.append((h_ab / h_n) / ((h_a / h_n) * (h_b / h_n)) if h_a and h_b else 0.0)
        if support < 0.10 or lift < 1.20 or min(half_lifts) < 1.10:
            continue
        for left, right, n_left in [(a, b, n_a), (b, a, n_b)]:
            confidence = n_ab / n_left
            if confidence >= 0.50:
                rule_rows.append(
                    {
                        "前件单品": code_to_name[left],
                        "前件品类": code_to_cat[left],
                        "后件单品": code_to_name[right],
                        "后件品类": code_to_cat[right],
                        "共同可能在售交易日": n_days,
                        "同现天数": n_ab,
                        "支持度": support,
                        "置信度": confidence,
                        "提升度": lift,
                        "前半窗口提升度": half_lifts[0],
                        "后半窗口提升度": half_lifts[1],
                    }
                )
    rules = pd.DataFrame(rule_rows).sort_values(["提升度", "置信度"], ascending=False).reset_index(drop=True)
    save_csv(rules.round(6), "13_TOP30单品同日共现规则.csv", index=False)

    rules_for_plot = rules.copy()
    rules_for_plot["_无向单品对"] = rules_for_plot.apply(
        lambda r: "|".join(sorted([str(r["前件单品"]), str(r["后件单品"])])), axis=1
    )
    # 同一无向关系仅展示置信度较高的方向，避免 A→B 与 B→A 重复占位。
    # 三个并列面板分别展示“出现频度、方向概率、超出独立基准的强度”，
    unique_rules = rules_for_plot.drop_duplicates("_无向单品对").head(8).copy()
    top_rules = unique_rules.iloc[::-1].reset_index(drop=True)
    labels = [f"{a} → {b}" for a, b in zip(top_rules["前件单品"], top_rules["后件单品"])]
    panels = [
        ("支持度", 100.0, "支持度（%）", "#5B9BD5", 10.0, "{:.1f}"),
        ("置信度", 100.0, "置信度（%）", "#70AD47", 50.0, "{:.1f}"),
        ("提升度", 1.0, "提升度", "#ED7D31", 1.20, "{:.2f}"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 6.1), sharey=True, gridspec_kw={"wspace": 0.18})
    y = np.arange(len(top_rules))
    for ax, (column, scale, title, color, threshold, number_format) in zip(axes, panels):
        values = top_rules[column].to_numpy(dtype=float) * scale
        ax.barh(y, values, color=color, alpha=0.88, height=0.62)
        ax.axvline(threshold, color="#666666", lw=1, ls="--")
        ax.set_title(title, fontsize=11)
        ax.set_ylim(-0.7, len(y) - 0.3)
        right_pad = max(values) * 0.13
        ax.set_xlim(0, max(values) + right_pad)
        for i, value in enumerate(values):
            ax.text(value + right_pad * 0.08, i, number_format.format(value), va="center", fontsize=7.5)
    axes[0].set_yticks(y, labels, fontsize=8)
    axes[1].tick_params(axis="y", labelleft=False)
    axes[2].tick_params(axis="y", labelleft=False)
    fig.suptitle("8组跨时段稳定同日共现规则的指标比较", fontsize=14, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.29, right=0.98, top=0.88, bottom=0.10)
    fig.savefig(FIG_DIR / "图8_稳定同日共现规则指标比较.png")
    plt.close(fig)
    legacy_rule_plot = FIG_DIR / "图8_TOP10单品同日共现规则.png"
    if legacy_rule_plot.exists():
        legacy_rule_plot.unlink()

    print("分析完成。")

if __name__ == "__main__":
    main()