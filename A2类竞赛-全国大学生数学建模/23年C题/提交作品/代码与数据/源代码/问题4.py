from __future__ import annotations

import hashlib
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
Q2_DIR = BASE_DIR / "问题二结果"
Q3_DIR = BASE_DIR / "问题三结果"
OUT_DIR = BASE_DIR / "问题四结果"
TABLE_DIR = OUT_DIR / "表格"
FIG_DIR = OUT_DIR / "图表"

for directory in (TABLE_DIR, FIG_DIR):
    directory.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["savefig.bbox"] = "tight"

COLORS = {
    "navy": "#1F4E79",
    "blue": "#5B9BD5",
    "teal": "#2F8F9D",
    "green": "#70AD47",
    "gold": "#FFC000",
    "orange": "#ED7D31",
    "red": "#C0504D",
    "gray": "#7F7F7F",
    "light": "#EAF2F8",
}

INPUTS = {
    "q2_model": Q2_DIR / "表格" / "02_需求价格模型估计与验证.csv",
    "q2_cost_validation": Q2_DIR / "表格" / "03_ARIMA批发价预测验证.csv",
    "q2_strategy": Q2_DIR / "表格" / "05_未来七日补货定价完整策略.csv",
    "q2_to_q3": Q2_DIR / "表格" / "07_问题三输入_7月1日品类目标.csv",
    "q2_sensitivity": Q2_DIR / "表格" / "08_7月1日关键参数敏感性.csv",
    "q3_candidates": Q3_DIR / "表格" / "01_候选单品品类汇总.csv",
    "q3_strategy": Q3_DIR / "表格" / "04_7月1日完整单品策略.csv",
    "q3_service": Q3_DIR / "表格" / "05_品类需求满足情况.csv",
    "q3_feasibility": Q3_DIR / "表格" / "06_约束可行性检查.csv",
    "q3_comparison": Q3_DIR / "表格" / "09_贪心基准与两阶段MILP对比.csv",
}

def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"缺少问题二/三实际输出：{path}")

def read_csv(key: str, required: list[str]) -> pd.DataFrame:
    path = INPUTS[key]
    require_file(path)
    frame = pd.read_csv(path, encoding="utf-8-sig")
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{path.name} 缺少字段：{missing}")
    return frame

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def save_csv(frame: pd.DataFrame, filename: str) -> None:
    frame.to_csv(TABLE_DIR / filename, index=False, encoding="utf-8-sig")

q2_model = read_csv(
    "q2_model",
    ["品类", "价格系数", "95%CI下限", "95%CI上限", "HAC_p值", "模型R2", "条件模型验证sMAPE_pct"],
)
q2_cost = read_csv(
    "q2_cost_validation",
    ["品类", "ARIMA验证sMAPE_pct", "最终预测方法", "相对较优基准MAE变化_pct"],
)
q2_strategy = read_csv(
    "q2_strategy",
    ["日期", "品类", "最优点位置", "目标销售量_kg", "建议订购量_kg", "预计损耗量_kg", "预期利润_元"],
)
q2_to_q3 = read_csv(
    "q2_to_q3",
    ["品类", "目标销售量_kg", "建议订购量_kg", "最优售价_元每kg", "预测批发价_元每kg", "需求价格系数"],
)
q2_sensitivity = read_csv(
    "q2_sensitivity",
    ["品类", "情景", "批发价_元每kg", "损耗率", "弹性系数", "预期利润_元"],
)
q3_candidates = read_csv(
    "q3_candidates",
    ["品类", "报价候选单品数", "近7日有销售单品数", "仅有报价未销售单品数"],
)
q3_strategy = read_csv(
    "q3_strategy",
    ["单品编码", "单品名称", "分类名称", "预计销售量_kg", "建议订购量_kg", "预计损耗量_kg", "预期利润_元"],
)
q3_service = read_csv(
    "q3_service",
    ["品类", "目标销售量_kg", "方案预计销售量_kg", "需求满足率", "预计损耗量_kg", "入选单品数", "预期利润_元"],
)
q3_feasibility = read_csv("q3_feasibility", ["检查项目", "检查结果", "是否通过"])
q3_comparison = read_csv(
    "q3_comparison",
    ["方案", "入选单品数", "最小品类满足率", "总体需求满足率", "预期利润_元"],
)


# 问题四不重新估计需求或优化模型，而是从问题二、三的实际输出提取可核验缺口。
q2_mean_smape = float(q2_model["条件模型验证sMAPE_pct"].mean())
q2_max_idx = q2_model["条件模型验证sMAPE_pct"].idxmax()
q2_max_smape = float(q2_model.loc[q2_max_idx, "条件模型验证sMAPE_pct"])
q2_max_smape_cat = str(q2_model.loc[q2_max_idx, "品类"])
q2_nonsignificant = int((q2_model["HAC_p值"] >= 0.05).sum())
q2_boundary_count = int(q2_strategy["最优点位置"].astype(str).eq("上界").sum())
q2_decision_count = int(len(q2_strategy))
q2_cost_mean_smape = float(q2_cost["ARIMA验证sMAPE_pct"].mean())
q2_baseline_cost_count = int(q2_cost["最终预测方法"].astype(str).str.contains("基准").sum())
q2_profit_improvement = float(q2_strategy["利润改善率"].mean())

q3_candidate_count = int(q3_candidates["报价候选单品数"].sum())
q3_quote_only_count = int(q3_candidates["仅有报价未销售单品数"].sum())
q3_selected_count = int(len(q3_strategy))
q3_total_loss = float(q3_service["预计损耗量_kg"].sum())
q3_min_service = float(q3_service["需求满足率"].min())
q3_overall_service = float(q3_service["方案预计销售量_kg"].sum() / q3_service["目标销售量_kg"].sum())
q3_total_profit = float(q3_strategy["预期利润_元"].sum())
q3_negative_profit_cats = q3_service.loc[q3_service["预期利润_元"] < 0, "品类"].astype(str).tolist()
q3_constraint_pass_rate = float(q3_feasibility["是否通过"].astype(str).str.lower().isin(["true", "1"]).mean())

greedy_row = q3_comparison[q3_comparison["方案"].astype(str).str.contains("贪心")].iloc[0]
milp_row = q3_comparison[q3_comparison["方案"].astype(str).str.contains("MILP")].iloc[0]
greedy_min_service = float(greedy_row["最小品类满足率"])
milp_min_service = float(milp_row["最小品类满足率"])
greedy_profit = float(greedy_row["预期利润_元"])
milp_profit = float(milp_row["预期利润_元"])

gap_rows = [
    {
        "缺口ID": "G01",
        "模型缺口": "销量无法区分真实需求与缺货截断",
        "观测证据": f"条件需求模型平均sMAPE为{q2_mean_smape:.2f}%，最高为{q2_max_smape_cat}{q2_max_smape:.2f}%；当前输出没有库存与缺货状态。",
        "来源文件": "问题二结果/表格/02_需求价格模型估计与验证.csv",
        "影响环节": "需求预测、补货量、安全库存",
    },
    {
        "缺口ID": "G02",
        "模型缺口": "价格效应受促销与供给状态混杂",
        "观测证据": f"{q2_decision_count}个定价决策中有{q2_boundary_count}个落在价格上界；{q2_nonsignificant}个品类价格系数在5%水平不显著。",
        "来源文件": "问题二结果/表格/05_未来七日补货定价完整策略.csv；02_需求价格模型估计与验证.csv",
        "影响环节": "价格弹性、价格边界、利润提升",
    },
    {
        "缺口ID": "G03",
        "模型缺口": "时间与外部因素仍形成预测残差",
        "观测证据": f"需求验证sMAPE均值{q2_mean_smape:.2f}%、最高{q2_max_smape:.2f}%；批发价验证sMAPE均值{q2_cost_mean_smape:.2f}%，{q2_baseline_cost_count}个品类最终采用基准而非ARIMA。",
        "来源文件": "问题二结果/表格/02_需求价格模型估计与验证.csv；03_ARIMA批发价预测验证.csv",
        "影响环节": "需求与成本滚动预测",
    },
    {
        "缺口ID": "G04",
        "模型缺口": "采购报价尚未闭环到实际订单与到货",
        "观测证据": f"问题三以{q3_candidate_count}个有报价单品为候选，其中{q3_quote_only_count}个近7日未销售；模型没有实际下单量、到货量、到货时刻和结算成本。",
        "来源文件": "问题三结果/表格/01_候选单品品类汇总.csv",
        "影响环节": "候选可售性、成本、供应约束",
    },
    {
        "缺口ID": "G05",
        "模型缺口": "静态损耗率不能解释批次品质变化",
        "观测证据": f"问题三方案预计损耗{q3_total_loss:.2f} kg，但没有实际批次损耗、报损原因、品质等级与折价去向用于回标。",
        "来源文件": "问题三结果/表格/05_品类需求满足情况.csv",
        "影响环节": "订购量换算、实际可售量、利润",
    },
    {
        "缺口ID": "G06",
        "模型缺口": "品项上限未对应真实货架与冷藏容量",
        "观测证据": f"最终入选{q3_selected_count}个单品，达到题目33个上限；现有约束只有品项数和最低陈列量，没有体积、陈列面与冷藏容量。",
        "来源文件": "问题三结果/表格/04_7月1日完整单品策略.csv；06_约束可行性检查.csv",
        "影响环节": "选品、陈列、空间可行性",
    },
    {
        "缺口ID": "G07",
        "模型缺口": "服务水平与利润权衡缺少业务标定",
        "观测证据": f"贪心方案最小满足率{greedy_min_service:.2%}、利润{greedy_profit:.2f}元；两阶段MILP为{milp_min_service:.2%}、{milp_profit:.2f}元，服务约束的价值需要实际缺货损失标定。",
        "来源文件": "问题三结果/表格/09_贪心基准与两阶段MILP对比.csv",
        "影响环节": "服务约束、缺货惩罚、利润目标",
    },
    {
        "缺口ID": "G08",
        "模型缺口": "缺少订单级标识，无法识别顾客组合购买",
        "观测证据": "现有策略输出仅到日期—品类或日期—单品层级，不能把同日共现解释为同一订单或同一顾客行为。",
        "来源文件": "问题二结果/表格/05_未来七日补货定价完整策略.csv；问题三结果/表格/04_7月1日完整单品策略.csv",
        "影响环节": "组合陈列、关联促销、客流分层",
    },
]
gap_df = pd.DataFrame(gap_rows)
save_csv(gap_df, "01_问题二三模型缺口摘要.csv")

# 评分是预先定义规则的排序，不是统计估计，也不冒充置信度或因果效应。
scoring_rules = [
    ("决策影响", 1, "仅改善描述，不改变模型决策"),
    ("决策影响", 2, "影响次要报表或局部解释"),
    ("决策影响", 3, "改善一个预测参数或细分策略"),
    ("决策影响", 4, "直接改变重要预测、成本或利润参数"),
    ("决策影响", 5, "决定目标函数、真实需求或硬约束可行性"),
    ("不确定性降低", 1, "信息与现有字段高度重复"),
    ("不确定性降低", 2, "只能减少较小的解释误差"),
    ("不确定性降低", 3, "可解释一部分残差或异质性"),
    ("不确定性降低", 4, "可校准一个关键假设或参数"),
    ("不确定性降低", 5, "可识别当前不可观测、截断或混杂状态"),
    ("采集可行性", 1, "高成本、高隐私风险或长期难以持续"),
    ("采集可行性", 2, "依赖外部采购或大量人工采集"),
    ("采集可行性", 3, "需要系统集成或小规模试点"),
    ("采集可行性", 4, "内部已有来源，需调整流程或接口"),
    ("采集可行性", 5, "现有系统可自动记录或低成本接入"),
]
rule_df = pd.DataFrame(scoring_rules, columns=["评分维度", "分值", "判定规则"])
rule_df["综合分公式"] = "0.45×决策影响+0.35×不确定性降低+0.20×采集可行性"
rule_df["方法声明"] = "规则排序，不是统计估计"
save_csv(rule_df, "00_优先级评分规则.csv")

data_fields = [
    ("D01", "实时库存与盘点调整", "库存盘点", "单品—时点库存kg、盘盈盘亏量及原因", "SKU×15分钟；日终盘点", "ERP、电子秤、盘点系统", 5, 5, 4, ["G01", "G07"]),
    ("D02", "缺货与未满足需求", "缺货记录", "缺货开始/结束、缺货时长、货架空缺和估计流失量", "SKU×事件", "货架巡检、电子价签、视觉识别", 5, 5, 4, ["G01", "G07"]),
    ("D03", "采购订单与实际到货", "采购到货", "下单量、到货量、到货价、到货时间、批次号及拒收量", "SKU×采购批次", "采购/收货系统", 5, 5, 5, ["G04", "G05", "G07"]),
    ("D04", "供应商可供量、MOQ与提前期", "供应约束", "可供上限、最小起订量、箱规、承诺/实际提前期及履约率", "供应商×SKU×日", "供应商协同平台", 5, 4, 4, ["G04", "G07"]),
    ("D05", "批次损耗、品质与折价去向", "损耗品质", "到货品质等级、运输损耗、在架报损、折价销售和丢弃重量", "SKU×批次×日", "验收、盘点、报损系统", 5, 5, 3, ["G05", "G07"]),
    ("D06", "货架与冷藏空间", "空间容量", "陈列面、可用体积、承重、冷藏容量和品类占位规则", "货架/冷柜×日", "门店设施台账", 5, 4, 3, ["G06"]),
    ("D07", "单品上架、下架与陈列状态", "在售状态", "实际上架区间、临时下架、陈列位置、排面数和补架时间", "SKU×时段", "商品主数据、理货记录", 4, 5, 4, ["G01", "G06"]),
    ("D08", "促销与节假日日历", "促销日历", "活动类型、起止时间、折扣/满减、陈列支持及节假日标签", "活动×门店×日", "营销系统、运营日历", 4, 4, 5, ["G02", "G03"]),
    ("D09", "天气与外部日历", "天气日历", "温度、降水、极端天气、法定假期及大型活动", "门店区域×小时/日", "气象接口、公开日历", 3, 3, 5, ["G03"]),
    ("D10", "真实客流", "客流", "进店人数、分时客流和收银转化率；不以扫码行数替代", "门店×小时", "客流计、收银系统", 3, 4, 3, ["G02", "G03", "G07"]),
    ("D11", "小票/订单ID与匿名顾客ID", "订单ID", "订单号、交易开始结束时间、匿名会员标识和退货关联订单", "订单×明细行", "POS、会员系统", 3, 5, 4, ["G08", "G02"]),
    ("D12", "供应来源、产地与品质等级", "来源品质", "结构化供应商、产地、等级、认证和批次属性", "SKU×批次", "供应商及验收主数据", 4, 4, 4, ["G04", "G05"]),
    ("D13", "竞争对手价格", "竞品价格", "可比单品、规格、常规/促销价格和采集时间", "竞品×门店×周", "市场调研或合规第三方数据", 3, 3, 2, ["G02"]),
]

field_columns = [
    "字段ID",
    "建议采集数据",
    "图中简称",
    "核心字段定义",
    "建议粒度与频率",
    "建议数据源",
    "决策影响_1至5",
    "不确定性降低_1至5",
    "采集可行性_1至5",
    "关联缺口ID列表",
]
priority_df = pd.DataFrame(data_fields, columns=field_columns)
priority_df["关联缺口ID"] = priority_df["关联缺口ID列表"].map(lambda values: "、".join(values))
priority_df["综合优先级得分"] = (
    0.45 * priority_df["决策影响_1至5"]
    + 0.35 * priority_df["不确定性降低_1至5"]
    + 0.20 * priority_df["采集可行性_1至5"]
)

def tier(score: float) -> str:
    if score >= 4.50:
        return "A 立即启动"
    if score >= 4.00:
        return "B 近期建设"
    if score >= 3.30:
        return "C 中期补充"
    return "D 储备观察"

priority_df["优先级"] = priority_df["综合优先级得分"].map(tier)
priority_df["核心价值_1至5"] = (
    0.45 * priority_df["决策影响_1至5"] + 0.35 * priority_df["不确定性降低_1至5"]
) / 0.80
priority_df["排序性质"] = "基于明确定义的1—5分规则；不是统计估计"
priority_df = priority_df.sort_values(["综合优先级得分", "字段ID"], ascending=[False, True]).reset_index(drop=True)
priority_df["规则排名"] = np.arange(1, len(priority_df) + 1)

gap_name_map = gap_df.set_index("缺口ID")["模型缺口"].to_dict()
priority_df["关联模型缺口"] = priority_df["关联缺口ID列表"].map(
    lambda values: "；".join(f"{gap_id} {gap_name_map[gap_id]}" for gap_id in values)
)

priority_output_cols = [
    "规则排名",
    "字段ID",
    "建议采集数据",
    "图中简称",
    "核心字段定义",
    "建议粒度与频率",
    "建议数据源",
    "决策影响_1至5",
    "不确定性降低_1至5",
    "采集可行性_1至5",
    "综合优先级得分",
    "优先级",
    "关联缺口ID",
    "关联模型缺口",
    "排序性质",
]
save_csv(priority_df[priority_output_cols], "03_数据字段优先级评分.csv")

link_strength = {
    "G01": {"D01": 2, "D02": 2, "D03": 1, "D07": 2, "D10": 1},
    "G02": {"D01": 1, "D02": 1, "D08": 2, "D10": 1, "D11": 1, "D13": 2},
    "G03": {"D07": 1, "D08": 2, "D09": 2, "D10": 2},
    "G04": {"D03": 2, "D04": 2, "D12": 1},
    "G05": {"D03": 1, "D05": 2, "D09": 1, "D12": 2},
    "G06": {"D01": 1, "D06": 2, "D07": 2},
    "G07": {"D01": 1, "D02": 2, "D03": 1, "D04": 1, "D05": 1, "D10": 1},
    "G08": {"D07": 1, "D11": 2},
}

field_name_map = priority_df.set_index("字段ID")["建议采集数据"].to_dict()
link_rows: list[dict] = []
for gap in gap_rows:
    gap_id = gap["缺口ID"]
    for field_id, strength in link_strength.get(gap_id, {}).items():
        link_rows.append(
            {
                "缺口ID": gap_id,
                "模型缺口": gap["模型缺口"],
                "观测证据": gap["观测证据"],
                "来源文件": gap["来源文件"],
                "字段ID": field_id,
                "建议采集数据": field_name_map[field_id],
                "链接强度": strength,
                "链接含义": "直接识别/进入模型" if strength == 2 else "辅助解释/校验",
            }
        )
link_df = pd.DataFrame(link_rows)
save_csv(link_df, "02_模型缺口_数据链接.csv")

stage_config = {
    "A 立即启动": (0.0, 1.0, "0—1个月", "完成字段字典、接口和首轮基线采集"),
    "B 近期建设": (1.0, 3.0, "1—3个月", "形成门店流程与供应协同闭环"),
    "C 中期补充": (3.0, 6.0, "3—6个月", "小范围试点并检验预测增益"),
    "D 储备观察": (6.0, 9.0, "6—9个月", "先做成本收益评估，再决定常态化"),
}
roadmap_rows = []
for _, row in priority_df.iterrows():
    start, end, window, milestone = stage_config[row["优先级"]]
    roadmap_rows.append(
        {
            "字段ID": row["字段ID"],
            "建议采集数据": row["建议采集数据"],
            "优先级": row["优先级"],
            "综合优先级得分": row["综合优先级得分"],
            "启动月": start,
            "完成月": end,
            "实施窗口": window,
            "阶段里程碑": milestone,
            "验收重点": row["核心字段定义"],
        }
    )
roadmap_df = pd.DataFrame(roadmap_rows).sort_values(["启动月", "综合优先级得分"], ascending=[True, False])
save_csv(roadmap_df, "04_分阶段采集路线图.csv")

demand_smape_target = q2_mean_smape * 0.90
kpi_rows = [
    ("K01", "数据采集", "核心字段完整率", "当前未形成统一基线", ">=99%", "每周", "缺失值/应采记录数", "低于98%时暂停自动决策并补录"),
    ("K02", "数据采集", "库存与交易数据延迟", "当前无实时库存字段", "库存<=15分钟；订单T+0", "每日", "系统时间戳差", "连续2日超标则检查接口"),
    ("K03", "质量校验", "库存平衡差异率", "当前无法核对", "<=2%", "每日", "|期初+到货-销售-报损-期末|/到货", "超标则追查盘点或批次遗漏"),
    ("K04", "模型回测", "需求预测滚动sMAPE", f"问题二均值{q2_mean_smape:.2f}%", f"试点后<={demand_smape_target:.2f}%", "每周", "最近28日滚动回测", "连续4周未改善则回退基准模型"),
    ("K05", "模型回测", "批发价预测sMAPE", f"问题二均值{q2_cost_mean_smape:.2f}%", "不劣于同窗最佳基准", "每周", "ARIMA与末值/近7日均值同窗比较", "若劣于基准则自动切换"),
    ("K06", "策略求解", "约束可行率", f"当前{q3_constraint_pass_rate:.2%}", "100%", "每次求解", "通过检查项/全部检查项", "任何硬约束失败均不下发"),
    ("K07", "执行监控", "实际品类满足率", f"模型预计总体{q3_overall_service:.2%}、最低{q3_min_service:.2%}", ">=95%，并报告各品类", "每日", "实际销售+缺货流失量/需求估计", "低于阈值则提高缺货惩罚"),
    ("K08", "执行监控", "损耗预测误差", f"模型预计{q3_total_loss:.2f} kg，实际值缺失", "绝对误差<=2个百分点", "每日/每批次", "实际损耗率-模型损耗率", "按供应商/品质重估损耗"),
    ("K09", "执行监控", "利润预测误差", f"模型预计{q3_total_profit:.2f}元/日", "绝对百分比误差<=10%", "每日", "|实际利润-预测利润|/|实际利润|", "分解价格、到货、损耗和缺货贡献"),
    ("K10", "复盘更新", "服务—利润前沿漂移", f"贪心/公平方案利润差{greedy_profit-milp_profit:.2f}元", "每月重新标定缺货惩罚", "每月", "不同服务下限的利润前沿", "业务容忍度变化时重算两阶段模型"),
]
kpi_df = pd.DataFrame(
    kpi_rows,
    columns=["KPI_ID", "闭环环节", "KPI", "当前基线", "建议治理阈值", "监控频率", "计算口径", "触发动作"],
)
kpi_df["阈值性质"] = "治理阈值/试点目标，不是统计估计"
save_csv(kpi_df, "05_KPI反馈闭环.csv")

trace_rows = []
for key, path in INPUTS.items():
    require_file(path)
    row_count = "JSON"
    if path.suffix.lower() == ".csv":
        row_count = int(sum(1 for _ in path.open("r", encoding="utf-8-sig")) - 1)
    trace_rows.append(
        {
            "输入键": key,
            "相对路径": str(path.relative_to(BASE_DIR)).replace("\\", "/"),
            "文件类型": path.suffix.lower(),
            "数据行数": row_count,
            "文件字节数": path.stat().st_size,
            "SHA256": sha256(path),
            "用途": "提取问题二/三已验证输出，形成问题四模型缺口、优先级与KPI基线",
        }
    )
trace_df = pd.DataFrame(trace_rows)
save_csv(trace_df, "06_输入文件追溯.csv")

# 图21：模型缺口—数据字段链接矩阵。
gap_order = gap_df["缺口ID"].tolist()
field_order = priority_df.sort_values("规则排名")["字段ID"].tolist()
matrix = pd.DataFrame(0, index=gap_order, columns=field_order, dtype=int)
for _, row in link_df.iterrows():
    matrix.loc[row["缺口ID"], row["字段ID"]] = int(row["链接强度"])

gap_short = {
    "G01": "需求/缺货不可分",
    "G02": "价格效应混杂",
    "G03": "预测残差",
    "G04": "采购到货未闭环",
    "G05": "静态损耗",
    "G06": "空间约束缺失",
    "G07": "服务—利润未标定",
    "G08": "无订单级关系",
}
field_short = priority_df.set_index("字段ID")["图中简称"].to_dict()

fig, ax = plt.subplots(figsize=(14.5, 7.8))
cmap = ListedColormap(["#F7F9FB", "#B8D7EA", COLORS["navy"]])
norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)
ax.imshow(matrix.values, cmap=cmap, norm=norm, aspect="auto")
ax.set_xticks(range(len(field_order)), [field_short[fid] for fid in field_order], rotation=42, ha="right", fontsize=9)
ax.set_yticks(range(len(gap_order)), [f"{gid} {gap_short[gid]}" for gid in gap_order], fontsize=10)
for i in range(len(gap_order)):
    for j in range(len(field_order)):
        value = matrix.iat[i, j]
        if value:
            ax.text(j, i, "●" if value == 2 else "○", ha="center", va="center", color="white" if value == 2 else COLORS["navy"], fontsize=12)
ax.set_title("问题二—三模型缺口与建议采集数据的链接", fontsize=15, fontweight="bold", pad=16)
ax.text(
    0.5,
    1.025,
    "深色实心点表示直接识别或进入模型，浅色空心点表示辅助解释或校验",
    transform=ax.transAxes,
    ha="center",
    fontsize=9.5,
    color=COLORS["gray"],
)
ax.set_xticks(np.arange(-0.5, len(field_order), 1), minor=True)
ax.set_yticks(np.arange(-0.5, len(gap_order), 1), minor=True)
ax.grid(which="minor", color="white", linewidth=1.2)
ax.tick_params(which="minor", bottom=False, left=False)
ax.legend(
    handles=[Patch(facecolor=COLORS["navy"], label="直接链接"), Patch(facecolor="#B8D7EA", label="辅助链接")],
    loc="upper center",
    bbox_to_anchor=(0.5, -0.18),
    ncol=2,
    frameon=False,
)
fig.subplots_adjust(left=0.20, right=0.98, top=0.88, bottom=0.28)
fig.savefig(FIG_DIR / "图21_模型缺口与数据链接.png")
plt.close(fig)

# 图22：规则优先级矩阵。
tier_colors = {
    "A 立即启动": COLORS["red"],
    "B 近期建设": COLORS["orange"],
    "C 中期补充": COLORS["teal"],
    "D 储备观察": COLORS["gray"],
}
fig, ax = plt.subplots(figsize=(12.8, 8.4))
for tier_name, group in priority_df.groupby("优先级", sort=False):
    ax.scatter(
        group["采集可行性_1至5"],
        group["核心价值_1至5"],
        s=(group["综合优先级得分"] ** 3) * 8,
        color=tier_colors[tier_name],
        edgecolor="white",
        linewidth=1.2,
        alpha=0.86,
        label=tier_name,
        zorder=3,
    )

offsets = [(8, 7), (8, -16), (-54, 8), (8, 7), (-52, -18), (8, -18), (8, 9), (-55, 8), (8, 7), (8, -18), (-53, 8), (8, 8), (8, -17)]
for offset, (_, row) in zip(offsets, priority_df.iterrows()):
    ax.annotate(
        f"{row['图中简称']}\n{row['综合优先级得分']:.2f}",
        (row["采集可行性_1至5"], row["核心价值_1至5"]),
        xytext=offset,
        textcoords="offset points",
        fontsize=8.4,
        ha="left" if offset[0] >= 0 else "right",
        va="bottom" if offset[1] >= 0 else "top",
    )
ax.axvline(3.5, color="#A6A6A6", linestyle="--", linewidth=1)
ax.axhline(3.5, color="#A6A6A6", linestyle="--", linewidth=1)
ax.text(4.95, 5.08, "高价值、易采集", ha="right", color=COLORS["red"], fontsize=10)
ax.text(1.05, 5.08, "高价值、需建设", ha="left", color=COLORS["orange"], fontsize=10)
ax.set_xlim(0.8, 5.2)
ax.set_ylim(0.8, 5.25)
ax.set_xlabel("采集可行性（1—5分）", fontsize=11)
ax.set_ylabel("核心价值＝(0.45×决策影响+0.35×不确定性降低)/0.80", fontsize=10.5)
ax.set_title("建议采集数据的规则优先级矩阵", fontsize=15, fontweight="bold", pad=16)
ax.text(
    0.5,
    1.015,
    "气泡大小为综合优先级得分；该排序由明确定义的1—5分规则产生，不是统计估计",
    transform=ax.transAxes,
    ha="center",
    fontsize=9.4,
    color=COLORS["gray"],
)
ax.grid(alpha=0.25, linestyle="--")
ax.legend(frameon=False, loc="lower right", fontsize=9)
fig.tight_layout()
fig.savefig(FIG_DIR / "图22_数据字段优先级矩阵.png")
plt.close(fig)

# 图23：按规则优先级形成分阶段路线图。
plot_roadmap = roadmap_df.iloc[::-1].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(13.5, 8.8))
for i, row in plot_roadmap.iterrows():
    width = row["完成月"] - row["启动月"]
    ax.barh(i, width, left=row["启动月"], height=0.62, color=tier_colors[row["优先级"]], alpha=0.88)
    ax.text(row["完成月"] + 0.08, i, f"{row['综合优先级得分']:.2f}", va="center", fontsize=8.5)
ax.set_yticks(range(len(plot_roadmap)), [f"{row['字段ID']}  {row['建议采集数据']}" for _, row in plot_roadmap.iterrows()], fontsize=9)
ax.set_xticks([0, 1, 3, 6, 9], ["启动", "1个月", "3个月", "6个月", "9个月"])
ax.set_xlim(0, 9.8)
ax.set_xlabel("建议实施时间", fontsize=11)
for x, label in [(0.5, "字段标准与快速接口"), (2.0, "门店/供应流程建设"), (4.5, "试点与增益验证"), (7.5, "成本收益评估")]:
    ax.text(x, len(plot_roadmap) - 0.15, label, ha="center", va="bottom", fontsize=9, color=COLORS["gray"])
for x in [1, 3, 6]:
    ax.axvline(x, color="#BFBFBF", linestyle="--", linewidth=1)
ax.set_title("建议采集数据的分阶段实施路线图", fontsize=15, fontweight="bold", pad=16)
ax.text(0.5, 1.015, "先补齐能闭合库存、采购和损耗的核心字段，再检验外部变量的边际增益", transform=ax.transAxes, ha="center", fontsize=9.5, color=COLORS["gray"])
ax.grid(axis="x", alpha=0.2)
ax.spines[["top", "right", "left"]].set_visible(False)
fig.subplots_adjust(left=0.28, right=0.96, top=0.88, bottom=0.10)
fig.savefig(FIG_DIR / "图23_分阶段数据采集路线图.png")
plt.close(fig)

# 图24：数据—模型—执行KPI反馈闭环。
fig, ax = plt.subplots(figsize=(13.0, 8.8))
ax.set_xlim(0, 10)
ax.set_ylim(0, 7)
ax.axis("off")

nodes = [
    ("① 数据采集", "完整率>=99%\n库存延迟<=15分钟", (4.0, 5.75), COLORS["navy"]),
    ("② 质量校验", "库存平衡差异<=2%\n采购—到货—销售可追溯", (7.25, 4.75), COLORS["blue"]),
    ("③ 滚动回测", f"需求sMAPE基线{q2_mean_smape:.2f}%\n批发价sMAPE基线{q2_cost_mean_smape:.2f}%", (7.25, 1.85), COLORS["teal"]),
    ("④ 策略求解", f"硬约束通过率{q3_constraint_pass_rate:.0%}\n记录服务—利润前沿", (4.0, 0.85), COLORS["green"]),
    ("⑤ 执行记录", f"预计满足率{q3_overall_service:.2%}\n预计损耗{q3_total_loss:.2f}kg", (0.75, 1.85), COLORS["orange"]),
    ("⑥ KPI复盘", "利润/损耗预测误差\n漂移触发重估或回退", (0.75, 4.75), COLORS["red"]),
]
box_w, box_h = 2.05, 1.03
centers = []
for title, body, (x, y), color in nodes:
    box = FancyBboxPatch(
        (x, y),
        box_w,
        box_h,
        boxstyle="round,pad=0.12,rounding_size=0.12",
        facecolor=color,
        edgecolor="white",
        linewidth=1.5,
        alpha=0.94,
    )
    ax.add_patch(box)
    ax.text(x + box_w / 2, y + 0.72, title, ha="center", va="center", color="white", fontsize=11, fontweight="bold")
    ax.text(x + box_w / 2, y + 0.33, body, ha="center", va="center", color="white", fontsize=8.6, linespacing=1.35)
    centers.append((x + box_w / 2, y + box_h / 2))

for idx in range(len(centers)):
    x1, y1 = centers[idx]
    x2, y2 = centers[(idx + 1) % len(centers)]
    arrow = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        connectionstyle="arc3,rad=0.08",
        arrowstyle="-|>",
        mutation_scale=15,
        linewidth=1.8,
        color="#6B6B6B",
        shrinkA=46,
        shrinkB=46,
    )
    ax.add_patch(arrow)

center = FancyBboxPatch((3.75, 3.0), 2.5, 1.0, boxstyle="round,pad=0.15,rounding_size=0.16", facecolor="#F2F2F2", edgecolor="#BFBFBF")
ax.add_patch(center)
ax.text(5.0, 3.52, "数据—模型—执行", ha="center", va="center", fontsize=13, fontweight="bold", color=COLORS["navy"])
ax.text(5.0, 3.22, "可验证反馈闭环", ha="center", va="center", fontsize=11, color=COLORS["gray"])
ax.set_title("补货与定价模型的KPI反馈闭环", fontsize=15, fontweight="bold", pad=12)
ax.text(5.0, 6.73, "先形成真实执行基线，再以滚动回测和触发规则决定是否更新模型", ha="center", fontsize=9.5, color=COLORS["gray"])
fig.tight_layout()
fig.savefig(FIG_DIR / "图24_KPI反馈闭环.png")
plt.close(fig)

def weight_perturbation_analysis(priority_df: pd.DataFrame, n_simulations: int = 20000) -> dict:
    #对综合分权重施加正态扰动，检验最高优先级字段的稳定性（稳健性检验）
    import random

    base_weights = {"决策影响": 0.45, "不确定性降低": 0.35, "采集可行性": 0.20}
    x = priority_df["决策影响_1至5"].to_numpy(dtype=float)
    y = priority_df["不确定性降低_1至5"].to_numpy(dtype=float)
    z = priority_df["采集可行性_1至5"].to_numpy(dtype=float)
    base_scores = (
        base_weights["决策影响"] * x
        + base_weights["不确定性降低"] * y
        + base_weights["采集可行性"] * z
    )
    base_top = int(np.argmax(base_scores))

    successful_count = 0
    for _ in range(n_simulations):
        w = {k: max(0.01, v + random.gauss(0, 0.05)) for k, v in base_weights.items()}
        total = sum(w.values())
        w = {k: v / total for k, v in w.items()}
        scores = w["决策影响"] * x + w["不确定性降低"] * y + w["采集可行性"] * z
        if int(np.argmax(scores)) == base_top:
            successful_count += 1

    success_rate = successful_count / n_simulations
    return {
        "success_rate": success_rate,
        "successful_count": successful_count,
        "total_simulations": n_simulations,
        "base_weights": base_weights,
    }

perturb_result = weight_perturbation_analysis(priority_df, n_simulations=20000)
print(f"权重扰动稳健性：{perturb_result['successful_count']}/{perturb_result['total_simulations']} = {perturb_result['success_rate']:.4f}")

top_priority = priority_df.head(5)[["字段ID", "建议采集数据", "综合优先级得分", "优先级"]].to_dict("records")

print("问题四优化分析完成。")
print(f"读取问题二/三实际输出文件：{len(INPUTS)} 个")
print(f"识别模型缺口：{len(gap_df)} 项；建议数据字段：{len(priority_df)} 项")
print("前五项规则优先级：")
for item in top_priority:
    print(f"  {item['字段ID']} {item['建议采集数据']}：{item['综合优先级得分']:.2f}（{item['优先级']}）")
print(f"结果目录：{OUT_DIR}")