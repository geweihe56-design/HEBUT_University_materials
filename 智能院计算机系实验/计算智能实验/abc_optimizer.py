#ABC算法（Sphere实验）
import numpy as np
from pathlib import Path
import math
import pandas as pd
from openpyxl.styles import Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

RESULT = Path(__file__).resolve().parent / 'result'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def abc(fun,d,lo,hi,budget,seed,n=12,coordinates=1,limit=20):
    rng=np.random.default_rng(seed); x=rng.uniform(lo,hi,(n,d)); f=np.array([fun(t) for t in x]); used=n; trial=np.zeros(n,int); j=f.argmin(); best=x[j].copy(); bf=float(f[j]); hist=[(used,bf)]; scouts=0
    def attempt(i):
        nonlocal used,best,bf
        k=int(rng.choice(np.delete(np.arange(n),i))); js=rng.choice(d,min(coordinates,d),replace=False)
        z=x[i].copy(); z[js]+=rng.uniform(-1,1,len(js))*(x[i,js]-x[k,js]); z=np.clip(z,lo,hi)
        fz=fun(z); used+=1
        if fz<f[i]: x[i]=z; f[i]=fz; trial[i]=0
        else: trial[i]+=1
        if fz<bf: best=z.copy(); bf=float(fz)
        hist.append((used,bf))
    while used<budget:
        for i in range(n):
            if used>=budget: break
            attempt(i)
        for _ in range(n):
            if used>=budget: break
            fitness=1/(1+f); probs=fitness/fitness.sum(); attempt(int(rng.choice(n,p=probs)))
        for i in range(n):
            if used>=budget: break
            if trial[i]>=limit:
                x[i]=rng.uniform(lo,hi,d); f[i]=fun(x[i]); used+=1; trial[i]=0; scouts+=1
                if f[i]<bf: best=x[i].copy(); bf=float(f[i])
                hist.append((used,bf))
    return best,bf,hist,{'evaluations':used,'scouts':scouts}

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

def run_sphere(optimizer,name,weights=None):
    all_rows=[];curve_frames=[]
    for weight in (weights if weights is not None else [None]):
        results=[];histories=[]
        for seed in range(11,16):
            settings={'w':weight} if weight is not None else {'limit':100}
            x,value,history,stats=optimizer(lambda x:float(x@x),10,-5.12,5.12,3000,seed,n=20,**settings)
            assert stats['evaluations']==3000
            results.append(value);histories.append(history)
            all_rows.append({'方法':name,'惯性权重':weight,'种子':seed,'最终值':value,**stats})
        label=f'{name} w={weight}' if weight is not None else name

        h=np.array(histories)
        curve=pd.DataFrame(h[:,:,1].T,columns=[f'种子{seed}' for seed in range(11,16)])
        curve.insert(0,'评价次数',h[0,:,0].astype(int))
        curve.insert(0,'惯性权重',weight)
        curve.insert(0,'方法',name)
        curve['均值']=h[:,:,1].mean(0)
        curve_frames.append(curve)
        plt.semilogy(h[0,:,0],np.maximum(h[:,:,1].mean(0),1e-30),label=label)
    plt.xlabel('Function evaluations');plt.ylabel('Mean best Sphere value');plt.legend();plt.tight_layout()
    out=folder('实验1_PSO' if name=='PSO' else '实验1_ABC')
    path=out/f'{name}_独立运行收敛曲线.png'
    plt.savefig(path,dpi=180);plt.close();saved(path)
    df=pd.DataFrame(all_rows)
    summary=df.groupby(['方法','惯性权重'],dropna=False)['最终值'].agg(['mean','std']).reset_index()
    excel(out/f'{name}重复实验.xlsx',{'逐次结果':df,'均值与样本标准差':summary,'收敛轨迹':pd.concat(curve_frames,ignore_index=True)})

if __name__ == '__main__':
    run_sphere(abc, 'ABC')