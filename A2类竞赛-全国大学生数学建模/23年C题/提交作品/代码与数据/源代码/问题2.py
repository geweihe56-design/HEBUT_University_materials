from __future__ import annotations

import math
import warnings
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize_scalar
from scipy.stats import norm
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")
np.random.seed(20230701)

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
OUT_DIR = SCRIPT_DIR / "问题二结果"
FIG_DIR = OUT_DIR / "图表"
TABLE_DIR = OUT_DIR / "表格"
OUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)
TABLE_DIR.mkdir(exist_ok=True)

PREDICT_DATES = pd.date_range("2023-07-01", "2023-07-07", freq="D")
CATEGORY_ORDER = ["花叶类", "花菜类", "水生根茎类", "茄类", "辣椒类", "食用菌"]
CATEGORY_COLORS = {
    "花叶类": "#0F4D92",
    "花菜类": "#3775Ba",
    "水生根茎类": "#42949E",
    "茄类": "#7884B4",
    "辣椒类": "#9A4D8E",
    "食用菌": "#C46B85",
}

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["savefig.bbox"] = "tight"

def smape(actual: np.ndarray, predicted: np.ndarray) -> float:
    denominator = np.abs(actual) + np.abs(predicted)
    valid = denominator > 1e-12
    if not np.any(valid):
        return float("nan")
    return float(np.mean(2 * np.abs(predicted[valid] - actual[valid]) / denominator[valid]) * 100)

def metric_dict(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return {
        "MAE": float(np.mean(np.abs(actual - predicted))),
        "RMSE": float(np.sqrt(np.mean((actual - predicted) ** 2))),
        "sMAPE": smape(actual, predicted),
    }

def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    DATA_DIR = ROOT / "源数据"
    products = pd.read_excel(DATA_DIR / "附件1.xlsx")
    products.columns = ["单品编码", "单品名称", "分类编码", "分类名称"]

    sales = pd.read_excel(DATA_DIR / "附件2.xlsx")
    sales.columns = ["销售日期", "扫码时间", "单品编码", "销量_kg", "销售单价", "销售类型", "是否打折"]
    sales["销售日期"] = pd.to_datetime(sales["销售日期"])

    wholesale = pd.read_excel(DATA_DIR / "附件3.xlsx")
    wholesale.columns = ["日期", "单品编码", "批发价格"]
    wholesale["日期"] = pd.to_datetime(wholesale["日期"])

    category_loss = pd.read_excel(DATA_DIR / "附件4.xlsx", sheet_name=0)
    category_loss.columns = ["分类编码", "分类名称", "平均损耗率_pct"]

    sku_loss = pd.read_excel(DATA_DIR / "附件4.xlsx", sheet_name="Sheet1")
    sku_loss.columns = ["单品编码", "单品名称", "损耗率_pct"]
    return products, sales, wholesale, category_loss, sku_loss

def build_daily_category_metrics(
    products: pd.DataFrame, sales: pd.DataFrame, wholesale: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, float]]:
    positive = sales[
        (sales["销售类型"] == "销售")
        & (sales["销量_kg"] > 0)
        & (sales["销售单价"] > 0)
    ].copy()
    positive = positive.merge(
        products[["单品编码", "分类名称"]],
        on="单品编码",
        how="left",
        validate="many_to_one",
    )
    positive["销售额"] = positive["销量_kg"] * positive["销售单价"]
    positive["折扣销量"] = np.where(positive["是否打折"] == "是", positive["销量_kg"], 0.0)

    sku_daily = (
        positive.groupby(["销售日期", "单品编码", "分类名称"], as_index=False)
        .agg(
            销量_kg=("销量_kg", "sum"),
            销售额=("销售额", "sum"),
            折扣销量=("折扣销量", "sum"),
        )
    )

    cost_daily = (
        wholesale.groupby(["日期", "单品编码"], as_index=False)["批发价格"]
        .mean()
        .rename(columns={"日期": "销售日期"})
    )
    sku_daily = sku_daily.merge(cost_daily, on=["销售日期", "单品编码"], how="left")
    exact_cost_coverage = float(
        sku_daily.loc[sku_daily["批发价格"].notna(), "销量_kg"].sum() / sku_daily["销量_kg"].sum()
    )

    sku_cost_median = wholesale.groupby("单品编码")["批发价格"].median()
    missing_cost = sku_daily["批发价格"].isna()
    sku_daily.loc[missing_cost, "批发价格"] = sku_daily.loc[missing_cost, "单品编码"].map(sku_cost_median)
    sku_daily["成本金额"] = sku_daily["销量_kg"] * sku_daily["批发价格"]

    daily = (
        sku_daily.groupby(["销售日期", "分类名称"], as_index=False)
        .agg(
            销量_kg=("销量_kg", "sum"),
            销售额=("销售额", "sum"),
            折扣销量=("折扣销量", "sum"),
            成本金额=("成本金额", "sum"),
        )
    )
    daily["品类成交价"] = daily["销售额"] / daily["销量_kg"]
    daily["品类批发价"] = daily["成本金额"] / daily["销量_kg"]
    daily["折扣销量占比"] = daily["折扣销量"] / daily["销量_kg"]
    daily["成本加成率"] = daily["品类成交价"] / daily["品类批发价"] - 1
    daily = daily.sort_values(["分类名称", "销售日期"]).reset_index(drop=True)
    return daily, {"批发价精确匹配销量覆盖率": exact_cost_coverage}

def build_design(
    dates: pd.DatetimeIndex | pd.Series,
    prices: np.ndarray | pd.Series,
    discount_share: np.ndarray | pd.Series,
    origin: pd.Timestamp,
) -> pd.DataFrame:
    dates = pd.DatetimeIndex(dates)
    price_values = np.asarray(prices, dtype=float)
    discount_values = np.asarray(discount_share, dtype=float)
    design = pd.DataFrame(index=dates)
    design["const"] = 1.0
    design["log_price"] = np.log(price_values)
    design["discount_share"] = discount_values
    trend = (dates - origin).days.to_numpy(dtype=float) / 365.25
    design["trend"] = trend
    design["trend2"] = trend**2
    for weekday in range(1, 7):
        design[f"dow_{weekday}"] = (dates.dayofweek == weekday).astype(float)
    for month in range(2, 13):
        design[f"month_{month}"] = (dates.month == month).astype(float)
    return design

def fit_demand_model(category_data: pd.DataFrame) -> dict:
    data = category_data.sort_values("销售日期").copy()
    data = data[
        (data["销量_kg"] > 0)
        & (data["品类成交价"] > 0)
        & data["折扣销量占比"].notna()
    ].copy()
    origin = pd.Timestamp(data["销售日期"].min())
    dates = pd.DatetimeIndex(data["销售日期"])
    y = np.log(data["销量_kg"].to_numpy(dtype=float))
    x = build_design(dates, data["品类成交价"], data["折扣销量占比"], origin)
    full_model = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
    smearing = float(np.mean(np.exp(full_model.resid)))

    holdout_days = 56
    split_date = data["销售日期"].max() - pd.Timedelta(days=holdout_days - 1)
    train = data[data["销售日期"] < split_date].copy()
    test = data[data["销售日期"] >= split_date].copy()
    x_train = build_design(
        pd.DatetimeIndex(train["销售日期"]),
        train["品类成交价"],
        train["折扣销量占比"],
        origin,
    )
    train_model = sm.OLS(np.log(train["销量_kg"].to_numpy(dtype=float)), x_train).fit()
    train_smearing = float(np.mean(np.exp(train_model.resid)))
    x_test = build_design(
        pd.DatetimeIndex(test["销售日期"]),
        test["品类成交价"],
        test["折扣销量占比"],
        origin,
    )
    beta_train = float(train_model.params["log_price"])
    discount_beta_train = float(train_model.params["discount_share"])
    history = train[["销售日期", "销量_kg", "品类成交价", "折扣销量占比"]].copy()
    model_predictions: list[float] = []
    seasonal_predictions: list[float] = []
    for _, row in test.iterrows():
        same_weekday = history[
            pd.DatetimeIndex(history["销售日期"]).dayofweek == row["销售日期"].dayofweek
        ].tail(8)
        reference = same_weekday if len(same_weekday) else history.tail(28)
        q_ref = float(reference["销量_kg"].median())
        p_ref = float(reference["品类成交价"].median())
        discount_ref = float(reference["折扣销量占比"].median())
        conditional = (
            q_ref
            * (float(row["品类成交价"]) / p_ref) ** beta_train
            * math.exp(discount_beta_train * (float(row["折扣销量占比"]) - discount_ref))
        )
        model_predictions.append(conditional)
        seasonal_predictions.append(q_ref)
        history = pd.concat(
            [history, row[["销售日期", "销量_kg", "品类成交价", "折扣销量占比"]].to_frame().T],
            ignore_index=True,
        )

    actual = test["销量_kg"].to_numpy(dtype=float)
    model_metrics = metric_dict(actual, np.asarray(model_predictions, dtype=float))
    baseline_metrics = metric_dict(actual, np.asarray(seasonal_predictions, dtype=float))

    controls = x.drop(columns=["log_price"])
    residual_y = sm.OLS(y, controls).fit().resid
    residual_price = sm.OLS(x["log_price"], controls).fit().resid

    return {
        "data": data,
        "origin": origin,
        "model": full_model,
        "smearing": smearing,
        "beta": float(full_model.params["log_price"]),
        "ci_low": float(full_model.conf_int().loc["log_price", 0]),
        "ci_high": float(full_model.conf_int().loc["log_price", 1]),
        "p_value": float(full_model.pvalues["log_price"]),
        "r_squared": float(full_model.rsquared),
        "n": int(full_model.nobs),
        "model_metrics": model_metrics,
        "baseline_metrics": baseline_metrics,
        "partial_price": np.asarray(residual_price, dtype=float),
        "partial_qty": np.asarray(residual_y, dtype=float),
    }


def predict_demand(model_result: dict, date: pd.Timestamp, price: float, discount_share: float = 0.0) -> float:
    design = build_design(
        pd.DatetimeIndex([date]),
        np.asarray([price], dtype=float),
        np.asarray([discount_share], dtype=float),
        model_result["origin"],
    )
    prediction = float(np.exp(model_result["model"].predict(design).iloc[0]) * model_result["smearing"])
    return max(prediction, 0.01)

def fit_arima_forecast(series: pd.Series, category: str) -> tuple[dict, pd.DataFrame]:
    full_index = pd.date_range(series.index.min(), series.index.max(), freq="D")
    values = series.reindex(full_index).interpolate(limit_direction="both").ffill().bfill().astype(float)
    validation_days = 28
    train = values.iloc[:-validation_days]
    test = values.iloc[-validation_days:]
    adf_p = float(adfuller(train, autolag="AIC")[1])
    d = 0 if adf_p < 0.05 else 1

    candidates: list[dict] = []
    for p in range(3):
        for q in range(3):
            try:
                fitted = ARIMA(train, order=(p, d, q), enforce_stationarity=False, enforce_invertibility=False).fit()
                forecast = np.asarray(fitted.forecast(steps=validation_days), dtype=float)
                metrics = metric_dict(test.to_numpy(dtype=float), forecast)
                candidates.append(
                    {
                        "order": (p, d, q),
                        "validation_mae": metrics["MAE"],
                        "validation_rmse": metrics["RMSE"],
                        "validation_smape": metrics["sMAPE"],
                        "aic": float(fitted.aic),
                    }
                )
            except Exception:
                continue
    if not candidates:
        raise RuntimeError(f"{category}没有可用的ARIMA候选模型")
    chosen = min(candidates, key=lambda item: (item["validation_mae"], item["aic"]))

    naive_last = np.full(validation_days, train.iloc[-1], dtype=float)
    naive_7 = np.full(validation_days, train.iloc[-7:].mean(), dtype=float)
    naive_last_metrics = metric_dict(test.to_numpy(dtype=float), naive_last)
    naive_7_metrics = metric_dict(test.to_numpy(dtype=float), naive_7)

    final_model = ARIMA(
        values,
        order=chosen["order"],
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit()
    best_baseline_name, best_baseline_metrics = min(
        [("末值基准", naive_last_metrics), ("近7日均值基准", naive_7_metrics)],
        key=lambda item: item[1]["MAE"],
    )
    use_arima = chosen["validation_mae"] <= best_baseline_metrics["MAE"]
    if use_arima:
        future = final_model.get_forecast(steps=7)
        mean = np.maximum(np.asarray(future.predicted_mean, dtype=float), 0.01)
        interval = np.asarray(future.conf_int(alpha=0.05), dtype=float)
        final_method = f"ARIMA{chosen['order']}"
    else:
        if best_baseline_name == "末值基准":
            center = float(values.iloc[-1])
            validation_prediction = naive_last
        else:
            center = float(values.iloc[-7:].mean())
            validation_prediction = naive_7
        mean = np.full(7, center, dtype=float)
        residual_std = float(np.std(test.to_numpy(dtype=float) - validation_prediction, ddof=1))
        interval = np.column_stack(
            [np.maximum(mean - 1.96 * residual_std, 0.01), mean + 1.96 * residual_std]
        )
        final_method = best_baseline_name
    forecast_frame = pd.DataFrame(
        {
            "日期": PREDICT_DATES,
            "品类": category,
            "预测批发价": mean,
            "区间下限": np.maximum(interval[:, 0], 0.01),
            "区间上限": np.maximum(interval[:, 1], 0.01),
        }
    )
    summary = {
        "品类": category,
        "ADF_p值": adf_p,
        "差分阶数d": d,
        "ARIMA阶数": str(chosen["order"]),
        "ARIMA验证MAE": chosen["validation_mae"],
        "ARIMA验证RMSE": chosen["validation_rmse"],
        "ARIMA验证sMAPE_pct": chosen["validation_smape"],
        "末值基准MAE": naive_last_metrics["MAE"],
        "近7日均值基准MAE": naive_7_metrics["MAE"],
        "相对较优基准MAE变化_pct": (chosen["validation_mae"] / min(naive_last_metrics["MAE"], naive_7_metrics["MAE"]) - 1) * 100,
        "最终预测方法": final_method,
        "完整样本AIC": float(final_model.aic),
    }
    summary["history"] = values
    return summary, forecast_frame

def historical_reference(category_data: pd.DataFrame, weekday: int) -> tuple[float, float, float]:
    subset = category_data[
        pd.DatetimeIndex(category_data["销售日期"]).dayofweek == weekday
    ].sort_values("销售日期").tail(8)
    if subset.empty:
        subset = category_data.sort_values("销售日期").tail(28)
    return (
        float(subset["销量_kg"].median()),
        float(subset["品类成交价"].median()),
        float(subset["折扣销量占比"].median()),
    )

def price_bounds(category_data: pd.DataFrame, cost: float, loss: float, reference_price: float) -> tuple[float, float, float, float]:
    recent = category_data.sort_values("销售日期").tail(365).copy()
    valid_markup = recent["成本加成率"].replace([np.inf, -np.inf], np.nan).dropna()
    valid_markup = valid_markup[(valid_markup > -0.2) & (valid_markup < 3.0)]
    if len(valid_markup) < 30:
        markup_low, markup_high = 0.10, 0.80
    else:
        markup_low = max(0.05, float(valid_markup.quantile(0.10)))
        markup_high = min(1.50, float(valid_markup.quantile(0.90)))
    break_even = cost / max(1 - loss, 1e-6)
    lower = max(cost * (1 + markup_low), reference_price * 0.85, break_even * 1.005)
    upper = min(cost * (1 + markup_high), reference_price * 1.15)
    if upper <= lower + 0.02:
        lower = max(cost * 1.05, break_even * 1.005)
        upper = max(lower + 0.05, min(cost * 2.5, reference_price * 1.20))
    return float(lower), float(upper), float(markup_low), float(markup_high)

def optimize_day(
    category: str,
    date: pd.Timestamp,
    cost: float,
    loss: float,
    category_data: pd.DataFrame,
    demand_model: dict,
    demand_std: float | None = None,
) -> dict:
    raw_reference_demand, reference_price, reference_discount_share = historical_reference(
        category_data, date.dayofweek
    )
    lower, upper, markup_q10, markup_q90 = price_bounds(category_data, cost, loss, reference_price)
    beta = float(demand_model["beta"])
    discount_beta = float(demand_model["model"].params["discount_share"])
    reference_demand = raw_reference_demand * math.exp(
        discount_beta * (0.0 - reference_discount_share)
    )

    def evaluate(price: float) -> tuple[float, float, float, float]:
        demand = reference_demand * (price / reference_price) ** beta
        order_qty = demand / max(1 - loss, 1e-6)
        expected_loss = order_qty - demand
        profit = price * demand - cost * order_qty
        return profit, demand, order_qty, expected_loss

    scalar = minimize_scalar(lambda price: -evaluate(float(price))[0], bounds=(lower, upper), method="bounded")
    grid = np.linspace(lower, upper, 2001)
    grid_profits = np.asarray([evaluate(float(price))[0] for price in grid])
    grid_price = float(grid[int(np.argmax(grid_profits))])
    candidate_prices = [float(scalar.x), grid_price, lower, upper]
    optimal_price = max(candidate_prices, key=lambda price: evaluate(price)[0])

    profit, demand, order_qty, expected_loss = evaluate(optimal_price)

    baseline_price = float(np.clip(reference_price, lower, upper))
    baseline_profit, baseline_demand, baseline_order, _ = evaluate(baseline_price)
    span = max(upper - lower, 1e-9)
    bound_position = (optimal_price - lower) / span
    boundary = "下界" if bound_position <= 0.01 else ("上界" if bound_position >= 0.99 else "区间内部")

    if demand_std is None or demand_std <= 0:
        demand_std = demand * 0.15
    nv = uncertainty_optimal_order(demand, cost, loss, demand_std, optimal_price)
    det_order = demand / max(1 - loss, 1e-6)
    det_profit = optimal_price * demand - cost * det_order

    return {
        "日期": date,
        "品类": category,
        "预测批发价_元每kg": cost,
        "平均损耗率": loss,
        "参考需求量_kg": reference_demand,
        "参考售价_元每kg": reference_price,
        "价格下界_元每kg": lower,
        "价格上界_元每kg": upper,
        "历史加成率P10": markup_q10,
        "历史加成率P90": markup_q90,
        "最优售价_元每kg": optimal_price,
        "最优成本加成率": optimal_price / cost - 1,
        "目标销售量_kg": demand,
        "建议订购量_kg": order_qty,
        "预计损耗量_kg": expected_loss,
        "预期利润_元": profit,
        "基准售价_元每kg": baseline_price,
        "基准目标销售量_kg": baseline_demand,
        "基准建议订购量_kg": baseline_order,
        "基准利润_元": baseline_profit,
        "利润改善率": (profit / baseline_profit - 1) if baseline_profit > 0 else np.nan,
        "最优点位置": boundary,
        "边界相对位置": bound_position,
        "需求标准差_kg": demand_std,
        "确定性订购量_kg": det_order,
        "确定性利润_元": det_profit,
        "报童订购量_kg": nv["报童订购量"],
        "报童预期利润_元": nv["报童预期利润"],
        "报童预期缺货_kg": nv["报童预期缺货"],
        "报童预期滞销_kg": nv["报童预期滞销"],
        "报童临界比": nv["临界比"],
    }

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
            "报童订购量": 0.0,
            "报童预期利润": 0.0,
            "报童预期缺货": 0.0,
            "报童预期滞销": 0.0,
        }

    critical_ratio = cu / (cu + co)
    z = float(norm.ppf(min(max(critical_ratio, 1e-4), 1 - 1e-4)))
    available = max(demand + z * sigma, 0.0)
    order_qty = available / max(1.0 - loss_rate, 1e-6)

    loss_z = float(norm.pdf(z) - z * (1 - norm.cdf(z)))
    expected_shortage = sigma * loss_z
    expected_sales = demand - expected_shortage
    expected_leftover = max(available - expected_sales, 0.0)
    expected_profit = price * expected_sales + salvage * expected_leftover - cost * order_qty

    return {
        "临界比": critical_ratio,
        "z": z,
        "报童订购量": order_qty,
        "报童预期利润": expected_profit,
        "报童预期缺货": expected_shortage,
        "报童预期滞销": expected_leftover,
    }


def build_execution_plan(
    strategy: pd.DataFrame,
    demand_results: dict[str, dict],
) -> pd.DataFrame:
    execution = strategy.copy()
    execution["理论最优售价_元每kg"] = execution["最优售价_元每kg"]
    execution["理论最优利润_元"] = execution["预期利润_元"]
    execution["执行层约束原因"] = "无（通过检验，首轮调价≤5%）"

    for category in CATEGORY_ORDER:
        result = demand_results[category]
        p_value = result["p_value"]
        model_smape = result["model_metrics"]["sMAPE"]
        baseline_smape = result["baseline_metrics"]["sMAPE"]
        beta = result["beta"]

        nonsig = p_value >= 0.05
        poor_valid = model_smape > baseline_smape

        mask = execution["品类"] == category
        for idx in execution[mask].index:
            row = execution.loc[idx]
            optimal = float(row["理论最优售价_元每kg"])
            ref_price = float(row["参考售价_元每kg"])
            ref_demand = float(row["参考需求量_kg"])
            cost = float(row["预测批发价_元每kg"])
            loss = float(row["平均损耗率"])
            lower = float(row["价格下界_元每kg"])
            upper = float(row["价格上界_元每kg"])
            baseline_price = float(row["基准售价_元每kg"])

            if nonsig or poor_valid:
                exec_price = baseline_price
                if nonsig:
                    reason = f"价格系数不显著(p={p_value:.3f})，保持基准价"
                else:
                    reason = f"验证sMAPE({model_smape:.1f}%)劣于基准({baseline_smape:.1f}%)，保持基准价"
            else:
                exec_price = min(optimal, ref_price * 1.05)
                exec_price = float(np.clip(exec_price, lower, upper))
                if abs(exec_price - optimal) < 0.001:
                    reason = "通过检验，理论最优在信赖域内"
                else:
                    reason = f"通过检验，首轮调价上限=参考价×105%"

            if abs(exec_price - optimal) < 0.001 and not (nonsig or poor_valid):
                continue

            demand = ref_demand * (exec_price / ref_price) ** beta
            order_qty = demand / max(1 - loss, 1e-6)
            expected_loss = order_qty - demand
            profit = exec_price * demand - cost * order_qty

            execution.at[idx, "最优售价_元每kg"] = exec_price
            execution.at[idx, "目标销售量_kg"] = demand
            execution.at[idx, "建议订购量_kg"] = order_qty
            execution.at[idx, "预计损耗量_kg"] = expected_loss
            execution.at[idx, "预期利润_元"] = profit
            execution.at[idx, "最优点位置"] = "执行层约束"
            execution.at[idx, "执行层约束原因"] = reason

    return execution

def reoptimize_with_feedback(
    feedback_csv: Path,
    daily: pd.DataFrame,
    demand_results: dict[str, dict],
    cost_forecast: pd.DataFrame,
    loss_map: dict[str, float],
) -> tuple[pd.DataFrame, bool]:
    if not feedback_csv.exists():
        return pd.DataFrame(), False

    try:
        feedback_info = pd.read_csv(feedback_csv, encoding="utf-8-sig")
    except Exception:
        return pd.DataFrame(), False

    if "品类" not in feedback_info.columns:
        return pd.DataFrame(), False

    negative_cats = feedback_info["品类"].astype(str).tolist()
    if not negative_cats:
        return pd.DataFrame(), False

    print(f"反馈闭环触发品类（问题三发现负利润）：{negative_cats}")

    feedback_rows: list[dict] = []
    for category in negative_cats:
        if category not in CATEGORY_ORDER:
            continue
        cat_data = daily[daily["分类名称"] == category].copy()
        forecast = cost_forecast[cost_forecast["品类"] == category].sort_values("日期")
        model = demand_results[category]
        beta = model["beta"]
        loss = loss_map[category]

        for _, fc_row in forecast.iterrows():
            date = pd.Timestamp(fc_row["日期"])
            cost = float(fc_row["预测批发价"])
            ref_demand, ref_price, ref_discount = historical_reference(cat_data, date.dayofweek)
            ref_demand_adj = ref_demand * math.exp(
                float(model["model"].params["discount_share"]) * (0.0 - ref_discount)
            )
            lower, upper, _, _ = price_bounds(cat_data, cost, loss, ref_price)
            break_even = cost / max(1 - loss, 1e-6)
            lower = max(lower, break_even * 1.02)

            def evaluate(price_val: float) -> tuple[float, float, float, float]:
                d = ref_demand_adj * (price_val / ref_price) ** beta
                oq = d / max(1 - loss, 1e-6)
                el = oq - d
                p = price_val * d - cost * oq
                return p, d, oq, el

            scalar = minimize_scalar(lambda p: -evaluate(float(p))[0], bounds=(lower, upper), method="bounded")
            grid = np.linspace(lower, upper, 2001)
            grid_profits = np.asarray([evaluate(float(p))[0] for p in grid])
            grid_price = float(grid[int(np.argmax(grid_profits))])
            candidate_prices = [float(scalar.x), grid_price, lower, upper]
            optimal_price = max(candidate_prices, key=lambda p: evaluate(p)[0])

            profit, demand, order_qty, expected_loss = evaluate(optimal_price)
            baseline_price = float(np.clip(ref_price, lower, upper))
            baseline_profit, _, _, _ = evaluate(baseline_price)

            span = max(upper - lower, 1e-9)
            bound_position = (optimal_price - lower) / span
            boundary = "下界" if bound_position <= 0.01 else ("上界" if bound_position >= 0.99 else "区间内部")

            feedback_rows.append({
                "日期": date,
                "品类": category,
                "预测批发价_元每kg": cost,
                "平均损耗率": loss,
                "参考需求量_kg": ref_demand_adj,
                "参考售价_元每kg": ref_price,
                "价格下界_元每kg": lower,
                "价格上界_元每kg": upper,
                "历史加成率P10": float(np.nan),
                "历史加成率P90": float(np.nan),
                "最优售价_元每kg": optimal_price,
                "最优成本加成率": optimal_price / cost - 1,
                "目标销售量_kg": demand,
                "建议订购量_kg": order_qty,
                "预计损耗量_kg": expected_loss,
                "预期利润_元": profit,
                "基准售价_元每kg": baseline_price,
                "基准目标销售量_kg": float(np.nan),
                "基准建议订购量_kg": float(np.nan),
                "基准利润_元": baseline_profit,
                "利润改善率": (profit / baseline_profit - 1) if baseline_profit > 0 else np.nan,
                "最优点位置": f"反馈重优化-{boundary}",
                "边界相对位置": bound_position,
                "理论最优售价_元每kg": optimal_price,
                "理论最优利润_元": profit,
                "执行层约束原因": "反馈闭环重优化（盈亏平衡约束）",
            })

    if not feedback_rows:
        return pd.DataFrame(), False

    feedback_strategy = pd.DataFrame(feedback_rows).sort_values(["日期", "品类"]).reset_index(drop=True)
    return feedback_strategy, True

def sensitivity_for_july1(
    strategy_row: pd.Series,
    demand_model: dict,
) -> list[dict]:
    date = pd.Timestamp(strategy_row["日期"])
    base_cost = float(strategy_row["预测批发价_元每kg"])
    base_loss = float(strategy_row["平均损耗率"])
    p_ref = float(strategy_row["参考售价_元每kg"])
    lower = float(strategy_row["价格下界_元每kg"])
    upper = float(strategy_row["价格上界_元每kg"])
    base_beta = float(demand_model["beta"])
    base_at_ref = float(strategy_row["参考需求量_kg"])
    scenarios = [
        ("基准", base_cost, base_loss, base_beta),
        ("批发价-10%", base_cost * 0.90, base_loss, base_beta),
        ("批发价+10%", base_cost * 1.10, base_loss, base_beta),
        ("损耗率-20%", base_cost, max(0.0, base_loss * 0.80), base_beta),
        ("损耗率+20%", base_cost, min(0.95, base_loss * 1.20), base_beta),
        ("弹性置信区间下限", base_cost, base_loss, min(float(demand_model["ci_low"]), -0.01)),
        ("弹性置信区间上限", base_cost, base_loss, min(float(demand_model["ci_high"]), -0.01)),
    ]

    rows: list[dict] = []
    for scenario, cost, loss, beta in scenarios:
        def demand(price: float) -> float:
            return base_at_ref * (price / p_ref) ** beta

        def profit(price: float) -> float:
            quantity = demand(price)
            return price * quantity - cost * quantity / max(1 - loss, 1e-6)

        grid = np.linspace(lower, upper, 2001)
        profits = np.asarray([profit(float(price)) for price in grid])
        price = float(grid[int(np.argmax(profits))])
        quantity = demand(price)
        rows.append(
            {
                "品类": strategy_row["品类"],
                "日期": date,
                "情景": scenario,
                "批发价_元每kg": cost,
                "损耗率": loss,
                "弹性系数": beta,
                "最优售价_元每kg": price,
                "目标销售量_kg": quantity,
                "建议订购量_kg": quantity / max(1 - loss, 1e-6),
                "预期利润_元": float(np.max(profits)),
            }
        )
    return rows

def save_figures(
    daily: pd.DataFrame,
    demand_results: dict[str, dict],
    demand_summary: pd.DataFrame,
    cost_summaries: dict[str, dict],
    cost_forecast: pd.DataFrame,
    strategy: pd.DataFrame,
    weekly_summary: pd.DataFrame,
    sensitivity: pd.DataFrame,
) -> None:
    categories = [category for category in CATEGORY_ORDER if category in demand_results]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    y = np.arange(len(categories))
    estimates = demand_summary.set_index("品类").loc[categories]
    beta = estimates["价格系数"].to_numpy()
    low = estimates["95%CI下限"].to_numpy()
    high = estimates["95%CI上限"].to_numpy()
    axes[0].errorbar(
        beta,
        y,
        xerr=np.vstack([beta - low, high - beta]),
        fmt="o",
        color="#0F4D92",
        ecolor="#7B8DA6",
        capsize=4,
    )
    axes[0].axvline(0, color="#B64342", linestyle="--", linewidth=1)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(categories)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("控制时间因素后的价格系数")
    axes[0].set_title("A  需求—价格关系及95%置信区间")
    axes[0].grid(axis="x", alpha=0.25, linestyle="--")

    width = 0.36
    model_smape = estimates["条件模型验证sMAPE_pct"].to_numpy()
    baseline_smape = estimates["周内中位数基准sMAPE_pct"].to_numpy()
    axes[1].bar(y - width / 2, model_smape, width, label="条件需求模型", color="#0F4D92")
    axes[1].bar(y + width / 2, baseline_smape, width, label="同星期中位数基准", color="#9CA9B8")
    axes[1].set_xticks(y)
    axes[1].set_xticklabels(categories, rotation=25, ha="right")
    axes[1].set_ylabel("sMAPE (%)")
    axes[1].set_title("B  最近56日条件预测误差")
    axes[1].legend(frameon=False, fontsize=9)
    axes[1].grid(axis="y", alpha=0.25, linestyle="--")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "图9_需求价格系数与验证.png")
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.8))
    for ax, category in zip(axes.flat, categories):
        result = demand_results[category]
        x = result["partial_price"]
        y_partial = result["partial_qty"]
        if len(x) > 500:
            positions = np.linspace(0, len(x) - 1, 500, dtype=int)
            plot_x = x[positions]
            plot_y = y_partial[positions]
        else:
            plot_x, plot_y = x, y_partial
        ax.scatter(plot_x, plot_y, s=10, alpha=0.28, color=CATEGORY_COLORS[category], edgecolors="none")
        line_x = np.linspace(np.nanpercentile(x, 1), np.nanpercentile(x, 99), 100)
        ax.plot(line_x, result["beta"] * line_x, color="#B64342", linewidth=2)
        ax.axhline(0, color="#BDBDBD", linewidth=0.7)
        ax.axvline(0, color="#BDBDBD", linewidth=0.7)
        ax.set_title(f"{category}  β={result['beta']:.3f}")
        ax.set_xlabel("剔除时间因素后的对数价格")
        ax.set_ylabel("剔除时间因素后的对数销量")
        ax.grid(alpha=0.18, linestyle="--")
    fig.suptitle("控制星期、月份、趋势和折扣占比后的价格—销量关系", fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "图10_控制时间因素后的价格销量关系.png")
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, category in zip(axes.flat, categories):
        history = cost_summaries[category]["history"].tail(120)
        forecast = cost_forecast[cost_forecast["品类"] == category].sort_values("日期")
        ax.plot(history.index, history.values, color=CATEGORY_COLORS[category], linewidth=1.2, label="历史品类批发价")
        ax.plot(forecast["日期"], forecast["预测批发价"], color="#B64342", marker="o", linewidth=1.8, label="7日预测")
        ax.fill_between(
            forecast["日期"],
            forecast["区间下限"],
            forecast["区间上限"],
            color="#B64342",
            alpha=0.15,
            label="95%预测区间",
        )
        ax.set_title(f"{category}  {cost_summaries[category]['最终预测方法']}")
        ax.set_ylabel("元/kg")
        ax.grid(alpha=0.2, linestyle="--")
        ax.tick_params(axis="x", rotation=25)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("六大品类批发价历史走势与未来一周预测", fontsize=14, y=1.01)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(FIG_DIR / "图11_批发价预测与区间.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    for category in categories:
        subset = strategy[strategy["品类"] == category].sort_values("日期")
        axes[0].plot(subset["日期"], subset["建议订购量_kg"], marker="o", linewidth=1.8, label=category, color=CATEGORY_COLORS[category])
        axes[1].plot(subset["日期"], subset["最优售价_元每kg"], marker="o", linewidth=1.8, label=category, color=CATEGORY_COLORS[category])
    axes[0].set_title("A  考虑损耗后的建议订购量")
    axes[0].set_ylabel("kg/天")
    axes[1].set_title("B  建议售价")
    axes[1].set_ylabel("元/kg")
    for ax in axes:
        ax.tick_params(axis="x", rotation=25)
        ax.grid(alpha=0.25, linestyle="--")
    axes[1].legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle("2023年7月1—7日品类补货与定价策略", fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "图12_未来七日补货与定价策略.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    summary = weekly_summary.set_index("品类").loc[categories]
    x = np.arange(len(categories))
    width = 0.36
    axes[0].bar(x - width / 2, summary["基准周利润_元"], width, label="参考售价策略", color="#9CA9B8")
    axes[0].bar(x + width / 2, summary["优化周利润_元"], width, label="优化策略", color="#0F4D92")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(categories, rotation=25, ha="right")
    axes[0].set_ylabel("元/周")
    axes[0].set_title("A  优化前后预期周利润")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.25, linestyle="--")

    boundary = summary["理论上界天数"].to_numpy()
    bars = axes[1].bar(x, boundary, color=[CATEGORY_COLORS[c] for c in categories])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(categories, rotation=25, ha="right")
    axes[1].set_ylim(0, 7.8)
    axes[1].set_ylabel("7天中理论最优落在价格上界的天数")
    axes[1].set_title("B  价格上界约束的活跃程度")
    for bar, value in zip(bars, boundary):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value + 0.12, f"{int(value)}", ha="center", fontsize=9)
    axes[1].grid(axis="y", alpha=0.25, linestyle="--")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "图13_利润对比与价格边界.png")
    plt.close(fig)

    july1 = sensitivity.copy()
    base = july1[july1["情景"] == "基准"].set_index("品类")
    scenarios = ["批发价-10%", "批发价+10%", "损耗率-20%", "损耗率+20%", "弹性置信区间下限", "弹性置信区间上限"]
    matrix = []
    for category in categories:
        row = []
        base_profit = float(base.loc[category, "预期利润_元"])
        for scenario in scenarios:
            value = float(july1[(july1["品类"] == category) & (july1["情景"] == scenario)]["预期利润_元"].iloc[0])
            row.append((value / base_profit - 1) * 100 if base_profit != 0 else np.nan)
        matrix.append(row)
    matrix_array = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(12, 5.8))
    vmax = max(10.0, float(np.nanpercentile(np.abs(matrix_array), 95)))
    image = ax.imshow(matrix_array, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(scenarios)))
    ax.set_xticklabels(scenarios, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(categories)))
    ax.set_yticklabels(categories)
    for i in range(len(categories)):
        for j in range(len(scenarios)):
            ax.text(j, i, f"{matrix_array[i, j]:+.1f}%", ha="center", va="center", fontsize=8.5)
    cbar = fig.colorbar(image, ax=ax, shrink=0.85)
    cbar.set_label("相对基准利润变化 (%)")
    ax.set_title("7月1日关键参数变化对最优预期利润的影响")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "图14_关键参数敏感性.png")
    plt.close(fig)

def pivot_strategy(strategy: pd.DataFrame, value: str, digits: int = 2) -> pd.DataFrame:
    table = strategy.pivot(index="日期", columns="品类", values=value).reindex(columns=CATEGORY_ORDER)
    table.index = pd.DatetimeIndex(table.index).strftime("%m-%d")
    table.index.name = "日期"
    return table.round(digits).reset_index()

def main() -> None:
    products, sales, wholesale, category_loss, _ = load_inputs()
    daily, quality = build_daily_category_metrics(products, sales, wholesale)
    daily.to_csv(TABLE_DIR / "01_品类日销量价格成本指标.csv", index=False, encoding="utf-8-sig")

    loss_map = dict(zip(category_loss["分类名称"], category_loss["平均损耗率_pct"] / 100))
    demand_results: dict[str, dict] = {}
    demand_rows: list[dict] = []
    for category in CATEGORY_ORDER:
        category_data = daily[daily["分类名称"] == category].copy()
        result = fit_demand_model(category_data)
        demand_results[category] = result
        demand_rows.append(
            {
                "品类": category,
                "样本量": result["n"],
                "价格系数": result["beta"],
                "95%CI下限": result["ci_low"],
                "95%CI上限": result["ci_high"],
                "HAC_p值": result["p_value"],
                "模型R2": result["r_squared"],
                "条件模型验证MAE_kg": result["model_metrics"]["MAE"],
                "条件模型验证RMSE_kg": result["model_metrics"]["RMSE"],
                "条件模型验证sMAPE_pct": result["model_metrics"]["sMAPE"],
                "周内中位数基准MAE_kg": result["baseline_metrics"]["MAE"],
                "周内中位数基准sMAPE_pct": result["baseline_metrics"]["sMAPE"],
            }
        )
    demand_summary = pd.DataFrame(demand_rows)
    demand_summary.to_csv(TABLE_DIR / "02_需求价格模型估计与验证.csv", index=False, encoding="utf-8-sig")

    cost_summary_rows: list[dict] = []
    cost_forecasts: list[pd.DataFrame] = []
    cost_summaries: dict[str, dict] = {}
    for category in CATEGORY_ORDER:
        series = daily[daily["分类名称"] == category].set_index("销售日期")["品类批发价"].sort_index()
        summary, forecast = fit_arima_forecast(series, category)
        cost_summaries[category] = summary
        cost_summary_rows.append({key: value for key, value in summary.items() if key != "history"})
        cost_forecasts.append(forecast)
    cost_summary = pd.DataFrame(cost_summary_rows)
    cost_forecast = pd.concat(cost_forecasts, ignore_index=True)
    cost_summary.to_csv(TABLE_DIR / "03_ARIMA批发价预测验证.csv", index=False, encoding="utf-8-sig")
    cost_forecast.to_csv(TABLE_DIR / "04_未来七日批发价预测.csv", index=False, encoding="utf-8-sig")

    strategy_rows: list[dict] = []
    for category in CATEGORY_ORDER:
        category_data = daily[daily["分类名称"] == category].copy()
        forecast = cost_forecast[cost_forecast["品类"] == category].sort_values("日期")
        demand_std = demand_results[category]["model_metrics"]["RMSE"]
        for _, forecast_row in forecast.iterrows():
            strategy_rows.append(
                optimize_day(
                    category=category,
                    date=pd.Timestamp(forecast_row["日期"]),
                    cost=float(forecast_row["预测批发价"]),
                    loss=float(loss_map[category]),
                    category_data=category_data,
                    demand_model=demand_results[category],
                    demand_std=demand_std,
                )
            )
    strategy = pd.DataFrame(strategy_rows).sort_values(["日期", "品类"]).reset_index(drop=True)
    strategy.to_csv(TABLE_DIR / "05_理论最优策略_全边界解.csv", index=False, encoding="utf-8-sig")

    execution_strategy = build_execution_plan(strategy, demand_results)
    constrained_cats = execution_strategy["执行层约束原因"].unique().tolist()
    constrained_cats = [c for c in constrained_cats if "无" not in str(c)]
    if constrained_cats:
        print(f"执行层约束触发品类：{constrained_cats}")
    execution_strategy.to_csv(TABLE_DIR / "05_未来七日补货定价完整策略.csv", index=False, encoding="utf-8-sig")

    nv_compare = strategy[["日期", "品类", "目标销售量_kg", "建议订购量_kg", "预期利润_元",
                           "需求标准差_kg", "确定性订购量_kg", "确定性利润_元",
                           "报童订购量_kg", "报童预期利润_元", "报童预期缺货_kg",
                           "报童预期滞销_kg", "报童临界比"]].copy()
    nv_compare.to_csv(TABLE_DIR / "09_报童稳健订购量对比.csv", index=False, encoding="utf-8-sig")

    weekly_summary = (
        execution_strategy.groupby("品类", as_index=False)
        .agg(
            平均弹性使用值=("品类", lambda series: np.nan),
            日均目标销售量_kg=("目标销售量_kg", "mean"),
            日均建议订购量_kg=("建议订购量_kg", "mean"),
            日均售价_元每kg=("最优售价_元每kg", "mean"),
            日均加成率=("最优成本加成率", "mean"),
            优化周利润_元=("预期利润_元", "sum"),
            基准周利润_元=("基准利润_元", "sum"),
            上界天数=("最优点位置", lambda values: int((values == "上界").sum())),
        )
    )
    weekly_summary["平均弹性使用值"] = weekly_summary["品类"].map({c: demand_results[c]["beta"] for c in CATEGORY_ORDER})
    weekly_summary["周利润改善率"] = weekly_summary["优化周利润_元"] / weekly_summary["基准周利润_元"] - 1

    # 增加理论上界天数统计，用于绘图
    theory_upper_days = strategy.groupby("品类")["最优点位置"].apply(lambda values: int((values == "上界").sum())).reset_index()
    theory_upper_days.columns = ["品类", "理论上界天数"]
    weekly_summary = weekly_summary.merge(theory_upper_days, on="品类", how="left")

    weekly_summary.to_csv(TABLE_DIR / "06_品类策略周汇总.csv", index=False, encoding="utf-8-sig")

    theory_weekly = (
        strategy.groupby("品类", as_index=False)
        .agg(
            理论周利润_元=("预期利润_元", "sum"),
            理论上界天数=("最优点位置", lambda values: int((values == "上界").sum())),
        )
    )
    exec_vs_theory = weekly_summary[["品类", "优化周利润_元", "理论上界天数"]].merge(
        theory_weekly, on="品类"
    )
    exec_vs_theory["利润差异_元"] = exec_vs_theory["优化周利润_元"] - exec_vs_theory["理论周利润_元"]
    exec_vs_theory["利润差异率"] = exec_vs_theory["利润差异_元"] / exec_vs_theory["理论周利润_元"]
    exec_vs_theory.to_csv(TABLE_DIR / "10_执行方案vs理论最优对比.csv", index=False, encoding="utf-8-sig")

    july1_handoff = execution_strategy[execution_strategy["日期"] == pd.Timestamp("2023-07-01")].copy()
    july1_handoff["需求价格系数"] = july1_handoff["品类"].map({c: demand_results[c]["beta"] for c in CATEGORY_ORDER})
    july1_handoff["价格系数95%CI下限"] = july1_handoff["品类"].map({c: demand_results[c]["ci_low"] for c in CATEGORY_ORDER})
    july1_handoff["价格系数95%CI上限"] = july1_handoff["品类"].map({c: demand_results[c]["ci_high"] for c in CATEGORY_ORDER})
    handoff_columns = [
        "日期",
        "品类",
        "目标销售量_kg",
        "建议订购量_kg",
        "最优售价_元每kg",
        "预测批发价_元每kg",
        "平均损耗率",
        "需求价格系数",
        "价格系数95%CI下限",
        "价格系数95%CI上限",
        "价格下界_元每kg",
        "价格上界_元每kg",
        "预期利润_元",
    ]
    july1_handoff[handoff_columns].to_csv(
        TABLE_DIR / "07_问题三输入_7月1日品类目标.csv", index=False, encoding="utf-8-sig"
    )

    sensitivity_rows: list[dict] = []
    for _, row in july1_handoff.iterrows():
        sensitivity_rows.extend(sensitivity_for_july1(row, demand_results[row["品类"]]))
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity.to_csv(TABLE_DIR / "08_7月1日关键参数敏感性.csv", index=False, encoding="utf-8-sig")

    pivot_strategy(cost_forecast.rename(columns={"预测批发价": "预测批发价_元每kg"}), "预测批发价_元每kg").to_csv(
        TABLE_DIR / "论文表7_未来七日批发价.csv", index=False, encoding="utf-8-sig"
    )
    pivot_strategy(execution_strategy, "建议订购量_kg", digits=1).to_csv(
        TABLE_DIR / "论文表8_未来七日建议订购量.csv", index=False, encoding="utf-8-sig"
    )
    pivot_strategy(execution_strategy, "最优售价_元每kg", digits=2).to_csv(
        TABLE_DIR / "论文表9_未来七日建议售价.csv", index=False, encoding="utf-8-sig"
    )
    pivot_strategy(execution_strategy, "最优成本加成率", digits=4).to_csv(
        TABLE_DIR / "论文表10_未来七日建议加成率.csv", index=False, encoding="utf-8-sig"
    )
    pivot_strategy(execution_strategy, "报童订购量_kg", digits=1).to_csv(
        TABLE_DIR / "论文表11_未来七日报童订购量.csv", index=False, encoding="utf-8-sig"
    )

    save_figures(
        daily=daily,
        demand_results=demand_results,
        demand_summary=demand_summary,
        cost_summaries=cost_summaries,
        cost_forecast=cost_forecast,
        strategy=execution_strategy,
        weekly_summary=weekly_summary,
        sensitivity=sensitivity,
    )

    feedback_csv = SCRIPT_DIR / "问题三结果" / "表格" / "12_反馈负利润品类.csv"
    feedback_strategy, feedback_applied = reoptimize_with_feedback(
        feedback_csv, daily, demand_results, cost_forecast, loss_map
    )
    if feedback_applied:
        feedback_strategy.to_csv(TABLE_DIR / "12_反馈重优化策略.csv", index=False, encoding="utf-8-sig")
        fb_july1 = feedback_strategy[feedback_strategy["日期"] == pd.Timestamp("2023-07-01")].copy()
        if not fb_july1.empty:
            fb_july1["需求价格系数"] = fb_july1["品类"].map({c: demand_results[c]["beta"] for c in CATEGORY_ORDER})
            fb_july1["价格系数95%CI下限"] = fb_july1["品类"].map({c: demand_results[c]["ci_low"] for c in CATEGORY_ORDER})
            fb_july1["价格系数95%CI上限"] = fb_july1["品类"].map({c: demand_results[c]["ci_high"] for c in CATEGORY_ORDER})
            fb_cols = [c for c in handoff_columns if c in fb_july1.columns]
            updated_handoff = july1_handoff.copy()
            for _, fb_row in fb_july1.iterrows():
                mask = updated_handoff["品类"] == fb_row["品类"]
                for col in fb_cols:
                    if col in fb_row.index:
                        updated_handoff.loc[mask, col] = fb_row[col]
            updated_handoff[handoff_columns].to_csv(
                TABLE_DIR / "07_问题三输入_7月1日品类目标.csv", index=False, encoding="utf-8-sig"
            )
            fb_compare_rows = []
            for _, fb_row in fb_july1.iterrows():
                cat = fb_row["品类"]
                orig = july1_handoff[july1_handoff["品类"] == cat]
                if orig.empty:
                    continue
                orig_row = orig.iloc[0]
                fb_compare_rows.append({
                    "品类": cat,
                    "反馈前售价_元每kg": float(orig_row["最优售价_元每kg"]),
                    "反馈后售价_元每kg": float(fb_row["最优售价_元每kg"]),
                    "反馈前利润_元": float(orig_row["预期利润_元"]),
                    "反馈后利润_元": float(fb_row["预期利润_元"]),
                    "反馈前目标销量_kg": float(orig_row["目标销售量_kg"]),
                    "反馈后目标销量_kg": float(fb_row["目标销售量_kg"]),
                    "反馈前订购量_kg": float(orig_row["建议订购量_kg"]),
                    "反馈后订购量_kg": float(fb_row["建议订购量_kg"]),
                })
            fb_compare_df = pd.DataFrame(fb_compare_rows)
            fb_compare_df.to_csv(TABLE_DIR / "13_反馈前后对比.csv", index=False, encoding="utf-8-sig")
            print("反馈前后对比：")
            print(fb_compare_df.to_string(index=False))
    else:
        print("未检测到问题三反馈信号（无负利润品类或反馈文件不存在）。")

    theory_total_profit = float(strategy["预期利润_元"].sum())
    theory_baseline_profit = float(strategy["基准利润_元"].sum())
    exec_total_profit = float(execution_strategy["预期利润_元"].sum())
    exec_baseline_profit = float(execution_strategy["基准利润_元"].sum())
    nv_total_profit = float(strategy["报童预期利润_元"].sum())

    print(f"理论最优总利润: {theory_total_profit:.2f} 元（{int((strategy['最优点位置']=='上界').sum())}/{len(strategy)} 上界解）")
    print(f"执行方案总利润: {exec_total_profit:.2f} 元")
    print(f"报童稳健总利润: {nv_total_profit:.2f} 元")
    print("问题三输入:")
    print(july1_handoff[handoff_columns].round(3).to_string(index=False))

if __name__ == "__main__":
    main()