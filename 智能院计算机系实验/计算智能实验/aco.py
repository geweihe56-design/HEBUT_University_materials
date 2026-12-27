#蚁群算法：自行构造路径、检查约束及更新信息素
import numpy as np
import itertools
from pathlib import Path
import math
import pandas as pd
from openpyxl.styles import Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

RESULT = Path(__file__).resolve().parent / 'result'

# 定义路径问题；与SA算法采用相同点位和约束。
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
dist = DISTANCES
ban = FORBIDDEN

def solve_aco(seed=41):
    rng=np.random.default_rng(seed);tau=np.ones((6,6))
    best=None;best_length=float('inf');invalid=0;evaluations=0
    for iteration in range(50):
        solutions=[]
        for ant in range(10):
            route=[0];left=set(range(1,6))
            while left:
                choices=[j for j in sorted(left) if (route[-1],j) not in ban
                    and (len(left)>1 or (j,0) not in ban)]
                if not choices:break
                weights=np.array([tau[route[-1],j]*dist[route[-1],j]**-2 for j in choices])
                nxt=int(rng.choice(choices,p=weights/weights.sum()))
                route.append(nxt);left.remove(nxt)
            route.append(0);evaluations+=1
            if not legal(route):invalid+=1;continue
            value=length(route);solutions.append((route,value))
            if value<best_length:best=route.copy();best_length=value
        tau*=.8
        for route,value in solutions:
            for a,b in zip(route,route[1:]):tau[a,b]+=1/value;tau[b,a]+=1/value
    assert legal(best) and evaluations==500
    return dict(route=best,length=best_length,invalid=invalid,budget=evaluations,seed=seed)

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
    name = 'ACO'
    tours, valid, exact, uncon = enumerate_routes()
    row = {**result, 'route': '→'.join(map(str, result['route'])),'枚举最短长度': length(exact), '最优差距': result['length']-length(exact), '合法': legal(result['route'])}
    sheets = {'路线核对': pd.DataFrame([row]),'点位': pd.DataFrame(POINTS, columns=['x','y']).rename_axis('点号').reset_index(),'距离矩阵': pd.DataFrame(DISTANCES).rename_axis('点号').reset_index(),'枚举基准': pd.DataFrame([{'排列数':len(tours),'合法数':len(valid),'禁行边':'1↔2','合法最优路线':'→'.join(map(str,exact)), '合法最优长度':length(exact),'无约束最短长度':length(uncon)}])}
    if name == 'SA':
        import numpy as np
        sheets['接受较差解核算'] = pd.DataFrame([{'长度差':.8,'温度':1.2,'接受概率':float(np.exp(-.8/1.2)),'随机数':.4,'接受':True}])
    excel(folder('实验1_ACO' if name == 'ACO' else '实验1_SA') / f'{name}结果.xlsx', sheets)

if __name__ == '__main__':
    save_result(solve_aco())