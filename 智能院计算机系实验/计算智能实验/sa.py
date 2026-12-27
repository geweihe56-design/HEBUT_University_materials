#模拟退火：与ACO使用相同点位、距离和禁行边。
import numpy as np
import itertools
from pathlib import Path
import math
import pandas as pd
from openpyxl.styles import Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

RESULT = Path(__file__).resolve().parent / 'result'

# 独立定义路径问题；与ACO采用相同点位和约束。
POINTS=np.array([[0,0],[2,0],[3,1],[2,3],[0,3],[-1,1]],float)
DISTANCES=np.linalg.norm(POINTS[:,None]-POINTS[None,:],axis=2)
FORBIDDEN={(1,2),(2,1)}

def legal(route):
    return (len(route)==7 and route[0]==route[-1]==0
        and sorted(route[:-1])==list(range(6))
        and all((a,b) not in FORBIDDEN for a,b in zip(route,route[1:])))

def length(route):
    return float(sum(DISTANCES[a,b] for a,b in zip(route,route[1:])))

def all_routes():
    return ([0, *order, 0] for order in itertools.permutations(range(1, 6)))

def enumerate_routes():
    tours=list(all_routes())
    valid=[r for r in tours if legal(r)]
    return tours,valid,min(valid,key=length),min(tours,key=length)
def solve_sa(seed=42):
    valid=[route for route in all_routes() if legal(route)]
    rng=np.random.default_rng(seed)
    route=valid[int(rng.integers(len(valid)))].copy()
    value=length(route);best=route.copy();best_length=value;temperature=2.;invalid=0
    for step in range(499):
        i,j=rng.choice(np.arange(1,6),2,replace=False)
        candidate=route.copy();candidate[i],candidate[j]=candidate[j],candidate[i]
        if not legal(candidate):invalid+=1
        else:
            candidate_value=length(candidate);delta=candidate_value-value
            if delta<=0 or rng.random()<np.exp(-delta/temperature):
                route=candidate;value=candidate_value
            if value<best_length:best=route.copy();best_length=value
        temperature*=.99
    assert legal(best)
    return dict(route=best,length=best_length,invalid=invalid,budget=500,seed=seed)

def folder(name):
    path = RESULT / name
    path.mkdir(parents=True, exist_ok=True)
    return path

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

def save_result(result):
    name = 'SA'
    tours, valid, exact, uncon = enumerate_routes()
    row = {**result, 'route': '→'.join(map(str, result['route'])),'枚举最短长度': length(exact), '最优差距': result['length']-length(exact), '合法': legal(result['route'])}
    sheets = {'路线核对': pd.DataFrame([row]),'点位': pd.DataFrame(POINTS, columns=['x','y']).rename_axis('点号').reset_index(),'距离矩阵': pd.DataFrame(DISTANCES).rename_axis('点号').reset_index(),'枚举基准': pd.DataFrame([{'排列数':len(tours),'合法数':len(valid),'禁行边':'1↔2','合法最优路线':'→'.join(map(str,exact)), '合法最优长度':length(exact),'无约束最短长度':length(uncon)}])}
    if name == 'SA':
        import numpy as np
        sheets['接受较差解核算'] = pd.DataFrame([{'长度差':.8,'温度':1.2,'接受概率':float(np.exp(-.8/1.2)),'随机数':.4,'接受':True}])
    excel(folder('实验1_ACO' if name == 'ACO' else '实验1_SA') / f'{name}结果.xlsx', sheets)

if __name__ == '__main__':
    save_result(solve_sa())