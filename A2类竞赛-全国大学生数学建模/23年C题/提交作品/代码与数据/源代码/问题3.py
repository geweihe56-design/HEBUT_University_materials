from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix
from scipy.stats import norm

warnings.filterwarnings("ignore")
np.random.seed(20230701)

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
Q2_TABLE_DIR = SCRIPT_DIR / "问题二结果" / "表格"
OUT_DIR = SCRIPT_DIR / "问题三结果"
FIG_DIR = OUT_DIR / "图表"
TABLE_DIR = OUT_DIR / "表格"
for directory in (OUT_DIR, FIG_DIR, TABLE_DIR):
    directory.mkdir(parents=True, exist_ok=True)

CATEGORY_ORDER = ["花叶类", "花菜类", "水生根茎类", "茄类", "辣椒类", "食用菌"]
CATEGORY_COLORS = {
    "花叶类": "#0F4D92",
    "花菜类": "#3775BA",
    "水生根茎类": "#42949E",
    "茄类": "#7884B4",
    "辣椒类": "#9A4D8E",
    "食用菌": "#C46B85",
}
REF_START = pd.Timestamp("2023-06-24")
REF_END = pd.Timestamp("2023-06-30")
TARGET_DATE = pd.Timestamp("2023-07-01")
MIN_DISPLAY = 2.5

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["savefig.bbox"] = "tight"

def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    products = pd.read_excel(ROOT / "源数据" / "附件1.xlsx")
    products.columns = ["单品编码", "单品名称", "分类编码", "分类名称"]

    sales = pd.read_excel(ROOT / "源数据" / "附件2.xlsx")
    sales.columns = ["销售日期", "扫码时间", "单品编码", "销量_kg", "销售单价", "销售类型", "是否打折"]
    sales["销售日期"] = pd.to_datetime(sales["销售日期"])

    wholesale = pd.read_excel(ROOT / "源数据" / "附件3.xlsx")
    wholesale.columns = ["日期", "单品编码", "批发价格"]
    wholesale["日期"] = pd.to_datetime(wholesale["日期"])

    losses = pd.read_excel(ROOT / "源数据" / "附件4.xlsx", sheet_name="Sheet1")
    losses.columns = ["单品编码", "单品名称_损耗表", "损耗率_pct"]

    # Check if Problem 2 input file exists
    q2_path = Q2_TABLE_DIR / "07_问题三输入_7月1日品类目标.csv"
    if not q2_path.exists():
        raise FileNotFoundError(f"缺少Problem 2的输出文件: {q2_path}\n请先运行问题2_优化分析.py")

    q2 = pd.read_csv(q2_path, encoding="utf-8-sig")
    q2["日期"] = pd.to_datetime(q2["日期"])
    return products, sales, wholesale, losses, q2

def normalized_share(frame: pd.DataFrame, value_column: str) -> pd.Series:
    result = pd.Series(0.0, index=frame.index)
    for _, group in frame.groupby("分类名称"):
        total = float(group[value_column].clip(lower=0).sum())
        if total > 0:
            result.loc[group.index] = group[value_column].clip(lower=0) / total
    return result

def build_candidates(
    products: pd.DataFrame,
    sales: pd.DataFrame,
    wholesale: pd.DataFrame,
    losses: pd.DataFrame,
    q2: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    positive = sales[
        (sales["销售类型"] == "销售")
        & (sales["销量_kg"] > 0)
        & (sales["销售单价"] > 0)
    ].copy()
    positive = positive.merge(
        products[["单品编码", "单品名称", "分类名称"]],
        on="单品编码",
        how="left",
        validate="many_to_one",
    )
    positive["销售额"] = positive["销量_kg"] * positive["销售单价"]

    quoted = wholesale[wholesale["日期"].between(REF_START, REF_END)].copy()
    quoted_summary = (
        quoted.groupby("单品编码", as_index=False)
        .agg(近期批发价=("批发价格", "mean"), 报价天数=("日期", "nunique"))
    )
    candidates = products.merge(quoted_summary, on="单品编码", how="inner", validate="one_to_one")
    candidates = candidates.merge(
        losses[["单品编码", "损耗率_pct"]], on="单品编码", how="left", validate="one_to_one"
    )
    if candidates["损耗率_pct"].isna().any():
        missing = candidates.loc[candidates["损耗率_pct"].isna(), "单品编码"].tolist()
        raise RuntimeError(f"候选单品缺少损耗率: {missing}")

    windows = {
        "近7日销量": (REF_START, REF_END),
        "近28日销量": (REF_END - pd.Timedelta(days=27), REF_END),
    }
    for column, (start, end) in windows.items():
        aggregate = (
            positive[positive["销售日期"].between(start, end)]
            .groupby("单品编码")["销量_kg"]
            .sum()
        )
        candidates[column] = candidates["单品编码"].map(aggregate).fillna(0.0)

    seasonal = positive[
        positive["销售日期"].dt.month.isin([6, 7])
    ].groupby("单品编码")["销量_kg"].sum()
    candidates["同期季节销量"] = candidates["单品编码"].map(seasonal).fillna(0.0)
    candidates["近7日有销售"] = candidates["近7日销量"] > 0

    candidates["近7日份额"] = normalized_share(candidates, "近7日销量")
    candidates["近28日份额"] = normalized_share(candidates, "近28日销量")
    candidates["同期季节份额"] = normalized_share(candidates, "同期季节销量")
    candidates["份额原始得分"] = (
        0.65 * candidates["近7日份额"]
        + 0.25 * candidates["近28日份额"]
        + 0.10 * candidates["同期季节份额"]
    )
    candidates["平滑需求份额"] = normalized_share(candidates, "份额原始得分")

    regular = positive[positive["是否打折"] == "否"].copy()
    price_sources: list[pd.DataFrame] = []
    for label, start in [
        ("近28日非折扣售价", REF_END - pd.Timedelta(days=27)),
        ("近90日非折扣售价", REF_END - pd.Timedelta(days=89)),
        ("历史非折扣售价", positive["销售日期"].min()),
    ]:
        source = regular[regular["销售日期"].between(start, REF_END)].copy()
        summary = source.groupby("单品编码", as_index=False).agg(
            价格销量=("销量_kg", "sum"),
            价格销售额=("销售额", "sum"),
        )
        summary[label] = summary["价格销售额"] / summary["价格销量"]
        price_sources.append(summary[["单品编码", label]])
    for source in price_sources:
        candidates = candidates.merge(source, on="单品编码", how="left", validate="one_to_one")

    candidates["参考售价"] = candidates["近28日非折扣售价"].combine_first(
        candidates["近90日非折扣售价"]
    ).combine_first(candidates["历史非折扣售价"])
    q2_map = q2.set_index("品类").to_dict(orient="index")
    fallback_price = candidates.apply(
        lambda row: max(
            row["近期批发价"] / max(1 - row["损耗率_pct"] / 100, 1e-6) * 1.05,
            float(q2_map[row["分类名称"]]["最优售价_元每kg"])
            * row["近期批发价"]
            / float(q2_map[row["分类名称"]]["预测批发价_元每kg"]),
        ),
        axis=1,
    )
    candidates["售价估计来源"] = np.where(candidates["参考售价"].notna(), "历史非折扣销售", "成本比例回推")
    candidates["参考售价"] = candidates["参考售价"].fillna(fallback_price)

    recent_sales = positive[positive["销售日期"].between(REF_START, REF_END)]
    recent_category_price = (
        recent_sales.groupby("分类名称")
        .apply(lambda frame: np.average(frame["销售单价"], weights=frame["销量_kg"]), include_groups=False)
        .to_dict()
    )
    recent_cost_weight = candidates["近期批发价"] * candidates["近7日销量"]
    candidates["近期成本加权额"] = recent_cost_weight
    recent_category_cost = (
        candidates.groupby("分类名称")
        .apply(
            lambda frame: (
                frame["近期成本加权额"].sum() / frame["近7日销量"].sum()
                if frame["近7日销量"].sum() > 0
                else frame["近期批发价"].mean()
            ),
            include_groups=False,
        )
        .to_dict()
    )

    candidates["品类目标销售量"] = candidates["分类名称"].map(
        {category: float(q2_map[category]["目标销售量_kg"]) for category in CATEGORY_ORDER}
    )
    candidates["品类目标售价"] = candidates["分类名称"].map(
        {category: float(q2_map[category]["最优售价_元每kg"]) for category in CATEGORY_ORDER}
    )
    candidates["品类预测批发价"] = candidates["分类名称"].map(
        {category: float(q2_map[category]["预测批发价_元每kg"]) for category in CATEGORY_ORDER}
    )
    candidates["品类价格系数"] = candidates["分类名称"].map(
        {category: float(q2_map[category]["需求价格系数"]) for category in CATEGORY_ORDER}
    )
    candidates["品类售价调整因子"] = candidates.apply(
        lambda row: np.clip(
            row["品类目标售价"] / recent_category_price[row["分类名称"]], 0.90, 1.15
        ),
        axis=1,
    )
    candidates["中心售价"] = candidates["参考售价"] * candidates["品类售价调整因子"]
    candidates["成本调整因子"] = candidates.apply(
        lambda row: np.clip(
            row["品类预测批发价"] / recent_category_cost[row["分类名称"]], 0.80, 1.20
        ),
        axis=1,
    )
    candidates["预测批发价"] = candidates["近期批发价"] * candidates["成本调整因子"]
    candidates["损耗率"] = candidates["损耗率_pct"] / 100
    candidates["中心需求量"] = candidates["品类目标销售量"] * candidates["平滑需求份额"]

    summary_rows = []
    for category in CATEGORY_ORDER:
        subset = candidates[candidates["分类名称"] == category]
        summary_rows.append(
            {
                "品类": category,
                "报价候选单品数": int(len(subset)),
                "近7日有销售单品数": int(subset["近7日有销售"].sum()),
                "仅有报价未销售单品数": int((~subset["近7日有销售"]).sum()),
                "问题二目标销售量_kg": float(q2_map[category]["目标销售量_kg"]),
                "问题二目标售价_元每kg": float(q2_map[category]["最优售价_元每kg"]),
                "问题二预测批发价_元每kg": float(q2_map[category]["预测批发价_元每kg"]),
                "问题二价格系数": float(q2_map[category]["需求价格系数"]),
            }
        )
    return candidates.sort_values(["分类名称", "平滑需求份额"], ascending=[True, False]).reset_index(drop=True), pd.DataFrame(summary_rows)

def uncertainty_optimal_order(
    demand: float,
    cost: float,
    loss_rate: float,
    demand_std: float,
    price: float,
    salvage: float = 0.0,
) -> dict:

    unit_cost = cost / max(1.0 - loss_rate, 1e-6)
    cu = price - unit_cost
    co = max(unit_cost - salvage, 1e-9)
    sigma = max(demand_std, 1e-6)

    if cu <= 0 or demand <= 0:
        return {
            "临界比": 0.0,
            "z": 0.0,
            "最优可用量": 0.0,
            "报童订购量": 0.0,
            "预期销量": 0.0,
            "预期缺货": 0.0,
            "预期滞销": 0.0,
            "报童预期利润": -cost * demand / max(1 - loss_rate, 1e-6),
        }

    critical_ratio = cu / (cu + co)
    z = float(norm.ppf(min(max(critical_ratio, 1e-4), 1 - 1e-4)))
    available = max(demand + z * sigma, 0.0)
    order_qty = available / max(1.0 - loss_rate, 1e-6)

    # 标准正态损失函数 L(z) = phi(z) - z(1-Phi(z))
    loss_z = float(norm.pdf(z) - z * (1 - norm.cdf(z)))
    expected_shortage = sigma * loss_z
    expected_sales = demand - expected_shortage
    expected_leftover = max(available - expected_sales, 0.0)
    expected_profit = price * expected_sales + salvage * expected_leftover - cost * order_qty

    return {
        "临界比": critical_ratio,
        "z": z,
        "最优可用量": available,
        "报童订购量": order_qty,
        "预期销量": expected_sales,
        "预期缺货": expected_shortage,
        "预期滞销": expected_leftover,
        "报童预期利润": expected_profit,
    }


def newsvendor_robustness(
    selected: pd.DataFrame,
    demand_std_map: dict[int, float],
    min_display: float = MIN_DISPLAY,
) -> pd.DataFrame:
    #对入选单品计算确定性订购量与报童稳健订购量的对比（需求不确定性敏感性）。
    rows: list[dict] = []
    for _, item in selected.iterrows():
        sku_code = int(float(item["单品编码"]))
        demand = float(item["预计销售量_kg"])
        cost = float(item["预测批发价"])
        loss = float(item["损耗率"])
        price = float(item["候选售价"])
        std = float(demand_std_map.get(sku_code, demand * 0.15))

        det_order = max(min_display, demand / max(1 - loss, 1e-6))
        det_profit = price * demand - cost * det_order

        nv = uncertainty_optimal_order(demand, cost, loss, std, price)
        rows.append({
            "单品编码": sku_code,
            "单品名称": item["单品名称"],
            "分类名称": item["分类名称"],
            "候选售价": round(price, 4),
            "预计销售量_kg": round(demand, 3),
            "需求标准差_kg": round(std, 3),
            "确定性订购量_kg": round(det_order, 3),
            "报童订购量_kg": round(nv["报童订购量"], 3),
            "订购量变化_pct": round((nv["报童订购量"] / det_order - 1) * 100, 1) if det_order else np.nan,
            "最优服务水平": round(nv["临界比"], 4),
            "预期缺货_kg": round(nv["预期缺货"], 3),
            "预期滞销_kg": round(nv["预期滞销"], 3),
            "确定性利润_元": round(det_profit, 2),
            "报童预期利润_元": round(nv["报童预期利润"], 2),
        })
    return pd.DataFrame(rows)

def build_price_options(
    candidates: pd.DataFrame,
    min_display: float = MIN_DISPLAY,
    demand_std_map: dict[int, float] | None = None,
) -> pd.DataFrame:

    rows: list[dict] = []
    variable_index = 0
    for _, item in candidates.iterrows():
        loss = float(item["损耗率"])
        cost = float(item["预测批发价"])
        reference = float(item["参考售价"])
        center = float(item["中心售价"])
        lower = max(reference * 0.85, cost / max(1 - loss, 1e-6) * 1.005)
        upper = max(lower + 0.05, reference * 1.20)
        center = float(np.clip(center, lower, upper))
        candidate_prices = np.clip(center * np.linspace(0.96, 1.04, 9), lower, upper)
        candidate_prices = np.unique(np.round(np.append(candidate_prices, [lower, upper]), 4))
        for option_number, price in enumerate(candidate_prices, 1):
            beta = float(item["品类价格系数"])
            center_demand = float(item["中心需求量"])
            demand = center_demand * (float(price) / center) ** beta if center_demand > 0 else 0.0
            order_quantity = max(min_display, demand / max(1 - loss, 1e-6))
            expected_loss = max(0.0, order_quantity - demand)
            profit = float(price) * demand - cost * order_quantity
            rows.append(
                {
                    "变量序号": variable_index,
                    "单品编码": int(item["单品编码"]),
                    "单品名称": item["单品名称"],
                    "分类名称": item["分类名称"],
                    "价格选项序号": option_number,
                    "价格下界": lower,
                    "价格上界": upper,
                    "中心售价": center,
                    "候选售价": float(price),
                    "预计销售量_kg": demand,
                    "建议订购量_kg": order_quantity,
                    "预计损耗量_kg": expected_loss,
                    "预测批发价": cost,
                    "损耗率": loss,
                    "预期利润_元": profit,
                    "平滑需求份额": float(item["平滑需求份额"]),
                    "近7日有销售": bool(item["近7日有销售"]),
                    "售价估计来源": item["售价估计来源"],
                }
            )
            variable_index += 1
    return pd.DataFrame(rows)

def build_constraints(
    options: pd.DataFrame,
    category_targets: dict[str, float],
    min_items: int,
    max_items: int,
) -> tuple[LinearConstraint, int]:
    option_count = len(options)
    lambda_index = option_count
    sku_groups = list(options.groupby("单品编码").groups.items())
    rows_count = len(sku_groups) + 1 + 2 * len(CATEGORY_ORDER)
    matrix = lil_matrix((rows_count, option_count + 1), dtype=float)
    lower = np.full(rows_count, -np.inf, dtype=float)
    upper = np.full(rows_count, np.inf, dtype=float)
    row_index = 0

    for _, indices in sku_groups:
        matrix[row_index, list(indices)] = 1.0
        upper[row_index] = 1.0
        row_index += 1

    matrix[row_index, :option_count] = 1.0
    lower[row_index] = float(min_items)
    upper[row_index] = float(max_items)
    row_index += 1

    for category in CATEGORY_ORDER:
        indices = options.index[options["分类名称"] == category].to_numpy()
        matrix[row_index, indices] = options.loc[indices, "预计销售量_kg"].to_numpy(dtype=float)
        matrix[row_index, lambda_index] = -float(category_targets[category])
        lower[row_index] = 0.0
        row_index += 1

        matrix[row_index, indices] = options.loc[indices, "预计销售量_kg"].to_numpy(dtype=float)
        upper[row_index] = 1.05 * float(category_targets[category])
        row_index += 1

    return LinearConstraint(matrix.tocsr(), lower, upper), lambda_index

def solve_two_stage(
    options: pd.DataFrame,
    category_targets: dict[str, float],
    min_items: int = 27,
    max_items: int = 33,
) -> dict:
    constraint, lambda_index = build_constraints(options, category_targets, min_items, max_items)
    variable_count = len(options) + 1
    integrality = np.ones(variable_count, dtype=int)
    integrality[lambda_index] = 0
    lower = np.zeros(variable_count, dtype=float)
    upper = np.ones(variable_count, dtype=float)
    bounds = Bounds(lower, upper)

    stage1_objective = np.zeros(variable_count, dtype=float)
    stage1_objective[lambda_index] = -1.0
    stage1 = milp(
        c=stage1_objective,
        integrality=integrality,
        bounds=bounds,
        constraints=constraint,
        options={"time_limit": 300, "mip_rel_gap": 1e-6},
    )
    if not stage1.success:
        raise RuntimeError(f"第一阶段最大最小满足率求解失败: {stage1.message}")
    max_min_fill = float(stage1.x[lambda_index])
    service_floor = max(0.0, min(1.0, max_min_fill - 0.005))

    second_lower = lower.copy()
    second_upper = upper.copy()
    second_lower[lambda_index] = service_floor
    second_upper[lambda_index] = service_floor
    stage2_objective = np.zeros(variable_count, dtype=float)
    stage2_objective[: len(options)] = -options["预期利润_元"].to_numpy(dtype=float)
    stage2 = milp(
        c=stage2_objective,
        integrality=integrality,
        bounds=Bounds(second_lower, second_upper),
        constraints=constraint,
        options={"time_limit": 180, "mip_rel_gap": 1e-8},
    )
    if not stage2.success:
        raise RuntimeError(f"第二阶段利润最大化求解失败: {stage2.message}")

    selected_indices = np.flatnonzero(stage2.x[: len(options)] > 0.5)
    selected = options.iloc[selected_indices].copy().sort_values("预期利润_元", ascending=False)
    category_results = []
    for category in CATEGORY_ORDER:
        target = float(category_targets[category])
        subset = selected[selected["分类名称"] == category]
        sales = float(subset["预计销售量_kg"].sum())
        order = float(subset["建议订购量_kg"].sum())
        category_results.append(
            {
                "品类": category,
                "目标销售量_kg": target,
                "方案预计销售量_kg": sales,
                "需求满足率": sales / target if target > 0 else np.nan,
                "建议订购量_kg": order,
                "预计损耗量_kg": float(subset["预计损耗量_kg"].sum()),
                "入选单品数": int(subset["单品编码"].nunique()),
                "预期利润_元": float(subset["预期利润_元"].sum()),
            }
        )
    category_frame = pd.DataFrame(category_results)
    return {
        "selected": selected,
        "category": category_frame,
        "max_min_fill": max_min_fill,
        "service_floor": service_floor,
        "total_profit": float(selected["预期利润_元"].sum()),
        "selected_count": int(selected["单品编码"].nunique()),
        "stage1_status": stage1.message,
        "stage2_status": stage2.message,
        "mip_gap": float(getattr(stage2, "mip_gap", np.nan)),
    }

def solve_feedback(
    options: pd.DataFrame,
    category_targets: dict[str, float],
    min_items: int = 27,
    max_items: int = 33,
    service_floor: float = 0.995,
    slack: float = 0.001,
) -> tuple[dict, list[str]]:

    baseline = solve_two_stage(options, category_targets, min_items, max_items)
    feedback_cats = baseline["category"].loc[
        baseline["category"]["预期利润_元"] < 0, "品类"
    ].tolist()
    if not feedback_cats:
        return baseline, feedback_cats

    option_count = len(options)
    lambda_index = option_count
    variable_count = option_count + 1
    integrality = np.ones(variable_count, dtype=int)
    integrality[lambda_index] = 0
    lower = np.zeros(variable_count, dtype=float)
    upper = np.ones(variable_count, dtype=float)

    sku_groups = list(options.groupby("单品编码").groups.items())
    rows: list[tuple[np.ndarray, float, float]] = []

    # 每个单品至多一个价格选项
    for _, indices in sku_groups:
        r = np.zeros(variable_count)
        r[list(indices)] = 1.0
        rows.append((r, -np.inf, 1.0))

    # 品项数约束
    r = np.zeros(variable_count)
    r[:option_count] = 1.0
    rows.append((r, float(min_items), float(max_items)))

    # 品类服务/上限/利润约束
    for category in CATEGORY_ORDER:
        indices = options.index[options["分类名称"] == category].to_numpy()
        sales = options.loc[indices, "预计销售量_kg"].to_numpy(dtype=float)
        target = float(category_targets[category])
        if category in feedback_cats:
            # 服务率 ≥ λ_f（λ_f 为反馈品类目标，将被最大化）
            r = np.zeros(variable_count)
            r[indices] = sales
            r[lambda_index] = -target
            rows.append((r, 0.0, np.inf))
            # 供给上限
            r = np.zeros(variable_count)
            r[indices] = sales
            rows.append((r, -np.inf, 1.05 * target))
            # 利润非负约束
            profits = options.loc[indices, "预期利润_元"].to_numpy(dtype=float)
            r = np.zeros(variable_count)
            r[indices] = profits
            rows.append((r, 0.0, np.inf))
        else:
            # 其余品类服务率 ≥ service_floor
            r = np.zeros(variable_count)
            r[indices] = sales
            rows.append((r, service_floor * target, np.inf))
            # 供给上限
            r = np.zeros(variable_count)
            r[indices] = sales
            rows.append((r, -np.inf, 1.05 * target))

    matrix = lil_matrix((len(rows), variable_count), dtype=float)
    cl = np.full(len(rows), -np.inf, dtype=float)
    cu = np.full(len(rows), np.inf, dtype=float)
    for i, (r, lo, hi) in enumerate(rows):
        matrix[i, :] = r
        cl[i] = lo
        cu[i] = hi
    constraint = LinearConstraint(matrix.tocsr(), cl, cu)
    bounds = Bounds(lower, upper)

    # 阶段A：最大化反馈品类的最低服务率 λ_f
    obj_a = np.zeros(variable_count)
    obj_a[lambda_index] = -1.0
    stage_a = milp(
        c=obj_a,
        integrality=integrality,
        bounds=bounds,
        constraints=constraint,
        options={"time_limit": 300, "mip_rel_gap": 1e-6},
    )
    if not stage_a.success:
        raise RuntimeError(f"反馈阶段A（最大化反馈品类服务率）求解失败: {stage_a.message}")
    max_lambda = float(stage_a.x[lambda_index])

    # 阶段B：λ_f 允许 slack 回退，最大化总利润
    lower_b = lower.copy()
    lower_b[lambda_index] = max(0.0, max_lambda - slack)
    upper_b = upper.copy()
    obj_b = np.zeros(variable_count)
    obj_b[:option_count] = -options["预期利润_元"].to_numpy(dtype=float)
    stage_b = milp(
        c=obj_b,
        integrality=integrality,
        bounds=Bounds(lower_b, upper_b),
        constraints=constraint,
        options={"time_limit": 180, "mip_rel_gap": 1e-8},
    )
    if not stage_b.success:
        raise RuntimeError(f"反馈阶段B（最大化总利润）求解失败: {stage_b.message}")

    selected_indices = np.flatnonzero(stage_b.x[:option_count] > 0.5)
    selected = options.iloc[selected_indices].copy().sort_values("预期利润_元", ascending=False)
    category_results = []
    for category in CATEGORY_ORDER:
        target = float(category_targets[category])
        subset = selected[selected["分类名称"] == category]
        sales = float(subset["预计销售量_kg"].sum())
        category_results.append({
            "品类": category,
            "目标销售量_kg": target,
            "方案预计销售量_kg": sales,
            "需求满足率": sales / target if target > 0 else np.nan,
            "建议订购量_kg": float(subset["建议订购量_kg"].sum()),
            "预计损耗量_kg": float(subset["预计损耗量_kg"].sum()),
            "入选单品数": int(subset["单品编码"].nunique()),
            "预期利润_元": float(subset["预期利润_元"].sum()),
        })
    category_frame = pd.DataFrame(category_results)
    return {
        "selected": selected,
        "category": category_frame,
        "max_min_fill": max_lambda,
        "service_floor": max(0.0, max_lambda - slack),
        "total_profit": float(selected["预期利润_元"].sum()),
        "selected_count": int(selected["单品编码"].nunique()),
        "stage1_status": stage_a.message,
        "stage2_status": stage_b.message,
        "mip_gap": float(getattr(stage_b, "mip_gap", np.nan)),
        "feedback_categories": feedback_cats,
        "baseline": baseline,
    }, feedback_cats

def greedy_benchmark(options: pd.DataFrame, selected_count: int, category_targets: dict[str, float]) -> dict:
    best_by_sku = (
        options.sort_values("预期利润_元", ascending=False)
        .drop_duplicates("单品编码", keep="first")
        .reset_index(drop=True)
    )
    selected_codes: set[int] = set()
    for category in CATEGORY_ORDER:
        row = best_by_sku[best_by_sku["分类名称"] == category].iloc[0]
        selected_codes.add(int(row["单品编码"]))
    for _, row in best_by_sku.iterrows():
        if len(selected_codes) >= selected_count:
            break
        selected_codes.add(int(row["单品编码"]))
    selected = best_by_sku[best_by_sku["单品编码"].isin(selected_codes)].copy()
    fills = {}
    for category in CATEGORY_ORDER:
        sales = float(selected.loc[selected["分类名称"] == category, "预计销售量_kg"].sum())
        fills[category] = sales / category_targets[category]
    return {
        "selected": selected,
        "profit": float(selected["预期利润_元"].sum()),
        "min_fill": float(min(fills.values())),
        "weighted_fill": float(
            selected["预计销售量_kg"].sum() / sum(category_targets.values())
        ),
        "fills": fills,
    }

def save_figures(
    candidate_summary: pd.DataFrame,
    solution: dict,
    item_count_sensitivity: pd.DataFrame,
    greedy: dict,
) -> None:
    categories = CATEGORY_ORDER
    summary = candidate_summary.set_index("品类").loc[categories]

    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    x = np.arange(len(categories))
    recent = summary["近7日有销售单品数"].to_numpy()
    quote_only = summary["仅有报价未销售单品数"].to_numpy()
    ax.bar(x, recent, color=[CATEGORY_COLORS[c] for c in categories], label="近7日有销售")
    ax.bar(x, quote_only, bottom=recent, color="#C9CED6", label="仅有批发报价")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylabel("候选单品数")
    ax.set_title("6月24—30日批发报价候选集构成")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    for index, total in enumerate(recent + quote_only):
        ax.text(index, total + 0.25, str(int(total)), ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "图15_候选单品构成.png")
    plt.close(fig)

    category = solution["category"].set_index("品类").loc[categories]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    width = 0.36
    axes[0].bar(x - width / 2, category["目标销售量_kg"], width, color="#A6B1BF", label="问题二目标")
    axes[0].bar(x + width / 2, category["方案预计销售量_kg"], width, color="#0F4D92", label="问题三方案")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(categories, rotation=20, ha="right")
    axes[0].set_ylabel("kg")
    axes[0].set_title("A  品类目标与方案预计销售量")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.25, linestyle="--")

    fills = category["需求满足率"].to_numpy() * 100
    bars = axes[1].bar(x, fills, color=[CATEGORY_COLORS[c] for c in categories])
    axes[1].axhline(solution["service_floor"] * 100, color="#B64342", linestyle="--", label="阶段二满足率下限")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(categories, rotation=20, ha="right")
    axes[1].set_ylabel("需求满足率 (%)")
    axes[1].set_ylim(0, max(108, fills.max() + 8))
    axes[1].set_title("B  六类需求满足率")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", alpha=0.25, linestyle="--")
    for bar, value in zip(bars, fills):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.1f}%", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "图16_品类需求满足情况.png")
    plt.close(fig)

    selected = solution["selected"].sort_values("预期利润_元", ascending=False)
    top = selected.head(15).sort_values("预期利润_元")
    fig, ax = plt.subplots(figsize=(10.5, 7.0))
    colors = [CATEGORY_COLORS[category] for category in top["分类名称"]]
    bars = ax.barh(top["单品名称"], top["预期利润_元"], color=colors)
    ax.set_xlabel("预期日利润 (元)")
    ax.set_title("入选单品TOP15利润贡献")
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    for bar, value in zip(bars, top["预期利润_元"]):
        ax.text(value + max(top["预期利润_元"].max() * 0.01, 0.1), bar.get_y() + bar.get_height() / 2, f"{value:.1f}", va="center", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "图17_TOP15单品利润贡献.png")
    plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(10.5, 5.6))
    ax2 = ax1.twinx()
    ax1.plot(item_count_sensitivity["单品数"], item_count_sensitivity["最小品类满足率"] * 100, color="#0F4D92", marker="o", linewidth=2, label="最小品类满足率")
    ax2.plot(item_count_sensitivity["单品数"], item_count_sensitivity["预期利润_元"], color="#B64342", marker="s", linewidth=2, label="预期利润")
    ax1.set_xlabel("固定入选单品数")
    ax1.set_ylabel("最小品类满足率 (%)", color="#0F4D92")
    ax2.set_ylabel("预期日利润 (元)", color="#B64342")
    ax1.set_xticks(item_count_sensitivity["单品数"])
    ax1.grid(alpha=0.25, linestyle="--")
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [line.get_label() for line in lines], frameon=False, loc="best")
    ax1.set_title("27—33个单品约束下的满足率—利润变化")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "图18_品项数敏感性.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.5, 6.3))
    selected = solution["selected"].copy()
    profit_shift = selected["预期利润_元"] - min(0.0, float(selected["预期利润_元"].min())) + 0.2
    sizes = 50 + 260 * profit_shift / max(float(profit_shift.max()), 1e-9)
    for category in categories:
        subset = selected[selected["分类名称"] == category]
        ax.scatter(
            subset["候选售价"],
            subset["建议订购量_kg"],
            s=sizes[subset.index],
            color=CATEGORY_COLORS[category],
            alpha=0.7,
            edgecolors="white",
            linewidth=0.7,
            label=category,
        )
    ax.axhline(MIN_DISPLAY, color="#B64342", linestyle="--", linewidth=1, label="最低陈列量2.5 kg")
    ax.set_xlabel("建议售价 (元/kg)")
    ax.set_ylabel("建议订购量 (kg)")
    ax.set_title("入选单品的售价、订购量与利润贡献（气泡大小）")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.grid(alpha=0.25, linestyle="--")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "图19_入选单品售价订购量分布.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    labels = ["利润优先贪心", "两阶段MILP"]
    min_fills = [greedy["min_fill"] * 100, solution["category"]["需求满足率"].min() * 100]
    profits = [greedy["profit"], solution["total_profit"]]
    axes[0].bar(labels, min_fills, color=["#A6B1BF", "#0F4D92"])
    axes[0].set_ylabel("最小品类满足率 (%)")
    axes[0].set_title("A  最弱品类服务水平")
    axes[0].grid(axis="y", alpha=0.25, linestyle="--")
    axes[1].bar(labels, profits, color=["#A6B1BF", "#B64342"])
    axes[1].set_ylabel("预期日利润 (元)")
    axes[1].set_title("B  利润代价")
    axes[1].grid(axis="y", alpha=0.25, linestyle="--")
    for axis in axes:
        for bar in axis.patches:
            axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01, f"{bar.get_height():.1f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "图20_两阶段方案与贪心基准对比.png")
    plt.close(fig)

def main() -> None:
    products, sales, wholesale, losses, q2 = load_inputs()
    candidates, candidate_summary = build_candidates(products, sales, wholesale, losses, q2)
    category_targets = dict(zip(q2["品类"], q2["目标销售量_kg"]))
    # Per-SKU demand variability from positive sales history (for newsvendor ordering).
    pos_sales = sales[(sales["销售类型"] == "销售") & (sales["销量_kg"] > 0)]
    demand_std_map = (
        pos_sales.groupby("单品编码")["销量_kg"].std().dropna().to_dict()
    )
    options = build_price_options(candidates, MIN_DISPLAY, demand_std_map=demand_std_map)
    # 先求99.5%高服务基准，再对负利润品类做利润非负反馈求解（问题三反馈闭环）。
    baseline_solution = solve_two_stage(options, category_targets, 27, 33)
    solution, feedback_cats = solve_feedback(options, category_targets, 27, 33)
    if feedback_cats:
        print(f"反馈触发品类（负利润）：{feedback_cats}；已加入利润非负约束重新求解。")
    else:
        print("未出现负利润品类，反馈解等于高服务基准。")

    # 写出反馈信号供问题二读取，实现问题三→问题二的真实反馈闭环
    baseline_negative = baseline_solution["category"].loc[
        baseline_solution["category"]["预期利润_元"] < 0, "品类"
    ].tolist()
    feedback_signal = pd.DataFrame({
        "品类": baseline_negative,
        "来源": "问题三高服务基准(反馈前)",
        "基准利润_元": baseline_solution["category"]
            .set_index("品类")
            .loc[baseline_negative, "预期利润_元"]
            .values if baseline_negative else [],
    })
    feedback_signal.to_csv(TABLE_DIR / "12_反馈负利润品类.csv", index=False, encoding="utf-8-sig")
    if baseline_negative:
        print(f"已将反馈信号写入 {TABLE_DIR / '12_反馈负利润品类.csv'}，问题二将读取并重优化。")
    selected = solution["selected"].copy()
    candidate_lookup = candidates.set_index("单品编码")
    selected["参考售价"] = selected["单品编码"].map(candidate_lookup["参考售价"])
    selected["中心需求量_kg"] = selected["单品编码"].map(candidate_lookup["中心需求量"])
    selected["报价天数"] = selected["单品编码"].map(candidate_lookup["报价天数"])
    selected["单品编码"] = selected["单品编码"].astype("int64").astype(str)

    item_count_rows = []
    for count in range(27, 34):
        result = solve_two_stage(options, category_targets, count, count)
        item_count_rows.append(
            {
                "单品数": count,
                "最大可达最小满足率": result["max_min_fill"],
                "阶段二满足率下限": result["service_floor"],
                "最小品类满足率": float(result["category"]["需求满足率"].min()),
                "总体需求满足率": float(
                    result["category"]["方案预计销售量_kg"].sum()
                    / result["category"]["目标销售量_kg"].sum()
                ),
                "预期利润_元": result["total_profit"],
            }
        )
    item_count_sensitivity = pd.DataFrame(item_count_rows)

    display_rows = []
    for display in [2.0, 2.5, 3.0, 3.5]:
        display_options = build_price_options(candidates, display)
        result = solve_two_stage(display_options, category_targets, solution["selected_count"], solution["selected_count"])
        display_rows.append(
            {
                "最低陈列量_kg": display,
                "最小品类满足率": float(result["category"]["需求满足率"].min()),
                "总体需求满足率": float(
                    result["category"]["方案预计销售量_kg"].sum()
                    / result["category"]["目标销售量_kg"].sum()
                ),
                "预期利润_元": result["total_profit"],
                "入选单品数": result["selected_count"],
            }
        )
    display_sensitivity = pd.DataFrame(display_rows)

    greedy = greedy_benchmark(options, solution["selected_count"], category_targets)

    feasibility = pd.DataFrame(
        [
            ["单品数约束", f"27≤{solution['selected_count']}≤33", 27 <= solution["selected_count"] <= 33],
            ["最低陈列量", f"最小订购量={selected['建议订购量_kg'].min():.3f} kg", bool((selected["建议订购量_kg"] >= MIN_DISPLAY - 1e-8).all())],
            ["价格唯一性", f"{selected['单品编码'].nunique()}个单品对应{len(selected)}个价格选项", selected["单品编码"].nunique() == len(selected)],
            ["品类覆盖", f"覆盖{selected['分类名称'].nunique()}/6个品类", selected["分类名称"].nunique() == 6],
            ["品类上限", f"最大满足率={solution['category']['需求满足率'].max()*100:.2f}%", bool((solution["category"]["需求满足率"] <= 1.05 + 1e-8).all())],
            ["成本可追溯", f"入选单品均有6月24—30日报价", bool((selected["报价天数"] > 0).all())],
            ["损耗率完整", "入选单品均匹配附件4 Sheet1", bool(selected["损耗率"].notna().all())],
            ["求解精度", f"MILP gap={solution['mip_gap']:.2e}", bool(np.isnan(solution["mip_gap"]) or solution["mip_gap"] <= 1e-6)],
        ],
        columns=["检查项目", "检查结果", "是否通过"],
    )

    candidates_export = candidates.copy()
    candidates_export["单品编码"] = candidates_export["单品编码"].astype("int64").astype(str)
    options_export = options.copy()
    options_export["单品编码"] = options_export["单品编码"].astype("int64").astype(str)
    candidate_summary.to_csv(TABLE_DIR / "01_候选单品品类汇总.csv", index=False, encoding="utf-8-sig")
    candidates_export.to_csv(TABLE_DIR / "02_候选单品参数.csv", index=False, encoding="utf-8-sig")
    options_export.to_csv(TABLE_DIR / "03_单品离散价格选项.csv", index=False, encoding="utf-8-sig")
    selected.to_csv(TABLE_DIR / "04_7月1日完整单品策略.csv", index=False, encoding="utf-8-sig")
    # 需求不确定性下的报童稳健订购量（敏感性补充，不替换主结果）
    nv_robust = newsvendor_robustness(selected, demand_std_map)
    nv_robust.to_csv(TABLE_DIR / "10_报童稳健订购量对比.csv", index=False, encoding="utf-8-sig")
    solution["category"].to_csv(TABLE_DIR / "05_品类需求满足情况.csv", index=False, encoding="utf-8-sig")
    # 99.5%高服务基准（反馈前）品类结果，用于反馈前后对比
    if "baseline" in solution:
        solution["baseline"]["category"].to_csv(
            TABLE_DIR / "11_反馈前高服务基准品类结果.csv", index=False, encoding="utf-8-sig"
        )
    feasibility.to_csv(TABLE_DIR / "06_约束可行性检查.csv", index=False, encoding="utf-8-sig")
    item_count_sensitivity.to_csv(TABLE_DIR / "07_品项数敏感性.csv", index=False, encoding="utf-8-sig")
    display_sensitivity.to_csv(TABLE_DIR / "08_最低陈列量敏感性.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(
        [
            {
                "方案": "利润优先贪心",
                "入选单品数": solution["selected_count"],
                "最小品类满足率": greedy["min_fill"],
                "总体需求满足率": greedy["weighted_fill"],
                "预期利润_元": greedy["profit"],
            },
            {
                "方案": "两阶段MILP",
                "入选单品数": solution["selected_count"],
                "最小品类满足率": float(solution["category"]["需求满足率"].min()),
                "总体需求满足率": float(
                    solution["category"]["方案预计销售量_kg"].sum()
                    / solution["category"]["目标销售量_kg"].sum()
                ),
                "预期利润_元": solution["total_profit"],
            },
        ]
    ).to_csv(TABLE_DIR / "09_贪心基准与两阶段MILP对比.csv", index=False, encoding="utf-8-sig")

    save_figures(candidate_summary, solution, item_count_sensitivity, greedy)

    print(solution["category"].round(4).to_string(index=False))
    print("TOP10入选单品:")
    print(
        selected[["单品名称", "分类名称", "候选售价", "建议订购量_kg", "预期利润_元"]]
        .head(10)
        .round(3)
        .to_string(index=False)
    )

if __name__ == "__main__":
    main()