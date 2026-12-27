#PSO算法（Sphere实验）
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

def pso(fun,d,lo,hi,budget,seed,w=.7,n=12):
    rng=np.random.default_rng(seed); x=rng.uniform(lo,hi,(n,d)); v=np.zeros_like(x)
    f=np.array([fun(t) for t in x]); used=n; p=x.copy(); pf=f.copy(); j=pf.argmin(); g=p[j].copy(); gf=float(pf[j]); hist=[(used,gf)]; hits=0
    while used<budget:
        for i in range(n):
            if used>=budget:
                break
            v[i]=w*v[i]+1.5*rng.random(d)*(p[i]-x[i])+1.5*rng.random(d)*(g-x[i])
            raw=x[i]+v[i]; bad=(raw<lo)|(raw>hi); hits+=int(bad.sum()); x[i]=np.clip(raw,lo,hi); v[i,bad]=0
            f[i]=fun(x[i]); used+=1
            if f[i]<pf[i]: p[i]=x[i].copy(); pf[i]=f[i]
            if pf[i]<gf: g=p[i].copy(); gf=float(pf[i])
            hist.append((used,gf))
    return g,gf,hist,{'evaluations':used,'boundary_hits':hits}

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

def records(path, value):
    rows = []
    def visit(key, obj):
        if isinstance(obj, dict):
            for k, v in obj.items(): visit(f'{key}.{k}' if key else str(k), v)
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj): visit(f'{key}[{i}]', v)
        else:
            rows.append({'项目': key, '值': obj})
    visit('', value)
    excel(path, {'记录': pd.DataFrame(rows)})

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
    x=np.array([1.,-2.]);v=np.array([.2,-.1]);p=np.array([.5,-1.5]);g=np.zeros(2)
    vn=.7*v+1.5*np.array([.4,.6])*(p-x)+1.5*np.array([.3,.8])*(g-x)
    assert np.allclose(vn,[-.61,2.78]) and np.allclose(x+vn,[.39,.78])
    raw=np.array([5.4,-5.5]);velocity=np.ones(2)
    bad=(raw < -5.12)|(raw > 5.12);bounded=np.clip(raw,-5.12,5.12);velocity[bad]=0
    assert np.allclose(bounded,[5.12,-5.12]) and np.all(velocity==0)
    archive=p.copy();p[0]=99;assert archive[0]==.5
    records(folder('实验1_PSO')/'二维核算与检查.xlsx', {'速度':vn.tolist(),'位置':(x+vn).tolist(),'边界处理后位置':bounded.tolist(),'边界处理后速度':velocity.tolist(),'档案副本检查':True})
    run_sphere(pso, 'PSO', weights=[0.4, 0.9])