#实验1基础对照：依次执行实验1四个算法代码后，读取已有结果，进行对照。
from pathlib import Path
import math
import pandas as pd
from openpyxl.styles import Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
RESULT = Path(__file__).resolve().parent / 'result'
FIGURES = RESULT / '实验1_基础对照'

def saved(path):
    print(f'已输出：{path}', flush=True)

def excel(path, sheets):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name[:31], index=False)
            ws = writer.sheets[name[:31]]
            ws.freeze_panes = 'A2'
            ws.auto_filter.ref = ws.dimensions
            for row in ws:
                for cell in row:
                    cell.font = Font(name='微软雅黑', size=11, bold=cell.row == 1)
                    cell.alignment = Alignment(vertical='center', wrap_text=True)
                    if isinstance(cell.value, float):
                        cell.number_format = '0.000000E+00' if 0 < abs(cell.value) < 0.0001 else '0.000000'
            for cell in ws[1]:
                cell.border = Border(top=Side(style='medium'), bottom=Side(style='thin'))
            for cell in ws[ws.max_row]:
                cell.border = Border(bottom=Side(style='medium'))
            for column in ws.columns:
                width = max(sum(2 if ord(c)>127 else 1 for c in str(cell.value or '')) for cell in column)
                ws.column_dimensions[get_column_letter(column[0].column)].width = min(60, max(14, width+2))
            for row in ws:
                lines = max(max(1, math.ceil(sum(2 if ord(c)>127 else 1 for c in str(cell.value or '')) /
                    max(1, ws.column_dimensions[get_column_letter(cell.column)].width-2))) for cell in row)
                ws.row_dimensions[row[0].row].height = max(32, 16*lines+10)
    saved(path)

def read_results():
    # 按PSO、ACO、ABC、SA顺序读取，缺文件时不自动运行实验。
    sources = {
        'PSO': RESULT / '实验1_PSO' / 'PSO重复实验.xlsx',
        'PSO核算': RESULT / '实验1_PSO' / '二维核算与检查.xlsx',
        'ACO': RESULT / '实验1_ACO' / 'ACO结果.xlsx',
        'ABC': RESULT / '实验1_ABC' / 'ABC重复实验.xlsx',
        'SA': RESULT / '实验1_SA' / 'SA结果.xlsx',
    }
    missing = [str(p) for p in sources.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError('请先由对应算法代码生成以下结果：\n' + '\n'.join(missing))
    return {name: pd.read_excel(p, sheet_name=None) for name, p in sources.items()}

def sphere_tables(data):
    frames = []
    for method in ['PSO', 'ABC']:
        frame = data[method]['逐次结果'].copy()
        if not frame['方法'].eq(method).all():
            raise ValueError(f'{method}结果的方法名称不一致')
        frame['对照方法'] = (frame['惯性权重'].map(lambda w: f'PSO_w{w:g}') if method == 'PSO' else 'ABC')
        frames.append(frame)
    detail = pd.concat(frames, ignore_index=True)
    order = ['PSO_w0.4', 'PSO_w0.9', 'ABC']
    if set(detail['对照方法']) != set(order):
        raise ValueError('需要PSO两组惯性权重与ABC的结果')
    for method, group in detail.groupby('对照方法', sort=False):
        if len(group) != 5 or set(group['种子']) != set(range(11, 16)):
            raise ValueError(f'{method}需要种子11至15的五次结果')
    if not detail['evaluations'].eq(3000).all():
        raise ValueError('每次Sphere实验的评价预算应为3000')
    if not detail['最终值'].map(lambda v: math.isfinite(v) and v >= 0).all():
        raise ValueError('Sphere最终值必须是有限的非负数')
    stats = detail.groupby('对照方法')['最终值'].agg(['mean', 'std']).reindex(order)
    summary = detail.pivot(index='对照方法', columns='种子', values='最终值').reindex(order)
    summary.columns = [f'种子{int(seed)}' for seed in summary.columns]
    summary['均值'] = stats['mean']
    summary['样本标准差'] = stats['std']
    return detail, summary.reset_index()

def route_table(data):
    # 检查已有路线，不调用算法或重新枚举。
    for sheet in ['点位', '距离矩阵', '枚举基准']:
        if not data['ACO'][sheet].equals(data['SA'][sheet]):
            raise ValueError(f'ACO与SA的{sheet}不同，不能合并')
    reference = data['ACO']['枚举基准'].iloc[0]
    points = data['ACO']['点位'].set_index('点号')
    a, b = map(int, str(reference['禁行边']).split('↔'))
    rows = [{'方法': '枚举', '种子': None, '候选次数': reference['排列数'],'最终路线': reference['合法最优路线'], '长度': reference['合法最优长度'],'与枚举最优值之差': 0.0, '合法': True}]
    for method in ['ACO', 'SA']:
        r = data[method]['路线核对'].iloc[0]
        rows.append({'方法': method, '种子': r['seed'], '候选次数': r['budget'],'最终路线': r['route'], '长度': r['length'],'与枚举最优值之差': r['最优差距'], '合法': r['合法']})
    for row in rows:
        route = [int(v) for v in str(row['最终路线']).split('→')]
        valid = (len(route) == len(points) + 1 and route[0] == route[-1] == 0 and sorted(route[:-1]) == sorted(points.index) and all(edge not in {(a, b), (b, a)} for edge in zip(route, route[1:])))
        if not valid or row['合法'] != True:
            raise ValueError(f"{row['方法']}保存的路线不合法")
        coords = points.loc[route, ['x', 'y']].to_numpy()
        length = sum(math.hypot(*(q - p)) for p, q in zip(coords, coords[1:]))
        if not math.isclose(length, row['长度'], rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"{row['方法']}保存的路线与长度不一致")
        if not math.isclose(length-reference['合法最优长度'], row['与枚举最优值之差'], abs_tol=1e-9):
            raise ValueError(f"{row['方法']}保存的最优差距不一致")
    if rows[1]['候选次数'] != rows[2]['候选次数']:
        raise ValueError('ACO与SA候选预算不同')
    return pd.DataFrame(rows), points, (a, b)

def plot_routes(routes, points, forbidden):
    fig, ax = plt.subplots(figsize=(6, 4))
    # 相同路线只绘制一次。
    for route, group in routes.groupby('最终路线', sort=False):
        coords = points.loc[[int(v) for v in str(route).split('→')], ['x', 'y']]
        ax.plot(coords.x, coords.y, '-o', label='、'.join(group['方法']))
    edge = points.loc[list(forbidden), ['x', 'y']]
    ax.plot(edge.x, edge.y, 'r--', label='双向禁行边')
    for idx, point in points.iterrows():
        ax.text(point.x+.06, point.y+.06, str(idx))
    ax.set_aspect('equal', adjustable='box')
    ax.set_title('ACO、SA与枚举路线对照')
    ax.legend()
    fig.tight_layout()
    path = FIGURES / '03_最短合法路线.png'
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    saved(path)

def sphere_curves(data, summary):
    curves = []
    seed_columns = [f'种子{seed}' for seed in range(11, 16)]
    for method in ['PSO', 'ABC']:
        if '收敛轨迹' not in data[method]:
            raise ValueError(f'{method}缺少收敛轨迹，请先运行对应算法代码')
        source = data[method]['收敛轨迹'].copy()
        source['对照方法'] = (source['惯性权重'].map(lambda w: f'PSO_w{w:g}') if method == 'PSO' else 'ABC')
        for label, curve in source.groupby('对照方法', sort=False):
            curve = curve.sort_values('评价次数')
            if curve['评价次数'].tolist() != list(range(20, 3001)):
                raise ValueError(f'{label}的评价次数不完整')
            values = curve[seed_columns]
            if not values.map(lambda v: math.isfinite(v) and v >= 0).all().all():
                raise ValueError(f'{label}轨迹含无效目标值')
            if (values.diff().iloc[1:] > 0).any().any():
                raise ValueError(f'{label}历史最优值出现上升')
            mean = values.mean(axis=1)
            if not all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-30) for a, b in zip(mean, curve['均值'])):
                raise ValueError(f'{label}曲线均值不一致')
            expected = summary.set_index('对照方法').loc[label]
            for col in seed_columns:
                if not math.isclose(values[col].iloc[-1], expected[col], rel_tol=1e-12, abs_tol=1e-30):
                    raise ValueError(f'{label}曲线终点与逐次结果不一致')
            if not math.isclose(mean.iloc[-1], expected['均值'], rel_tol=1e-12, abs_tol=1e-30):
                raise ValueError(f'{label}曲线终点与统计均值不一致')
            curves.append((label, curve['评价次数'], mean))
    if [label for label, _, _ in curves] != ['PSO_w0.4', 'PSO_w0.9', 'ABC']:
        raise ValueError('收敛曲线应包含两组PSO和ABC')
    return curves

def plot_sphere(curves):
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, evaluations, mean in curves:
        ax.semilogy(evaluations, mean.clip(lower=1e-30), label=label)
    ax.set_xlabel('函数评价次数（含初始化）')
    ax.set_ylabel('五次运行平均最优值')
    ax.set_title('Sphere收敛曲线')
    ax.legend()
    fig.tight_layout()
    path = FIGURES / '01_Sphere收敛曲线.png'
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    saved(path)

def basic():
    data = read_results()
    detail, summary = sphere_tables(data)
    routes, points, forbidden = route_table(data)
    curves = sphere_curves(data, summary)
    # 数据读取和核对完毕后，仅输出基础对照文件。
    excel(FIGURES / 'Sphere重复实验.xlsx', {
        '逐次结果': detail, '重复实验与统计': summary,
    })
    excel(FIGURES / '基础核算与约束检查.xlsx', {
        'PSO二维核算': data['PSO核算']['记录'],
        'ACO路线检查': data['ACO']['路线核对'],
        'Sphere预算触边与侦察': detail.drop(columns=['最终值']),
        'SA路线检查': data['SA']['路线核对'],
        'SA接受较差解核算': data['SA']['接受较差解核算'],
    })
    excel(FIGURES / '路线核对.xlsx', {
        '路线核对': routes, '点位': data['ACO']['点位'],
        '距离矩阵': data['ACO']['距离矩阵'], '枚举基准': data['ACO']['枚举基准'],
    })
    plot_routes(routes, points, forbidden)
    plot_sphere(curves)
    print('基础对照汇总完成；数据来自已有结果，未重新运行实验。', flush=True)

if __name__ == '__main__':
    basic()