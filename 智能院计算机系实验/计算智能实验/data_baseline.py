#第一步：数据处理与全特征基线；同时提供共用的配置
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from pathlib import Path
import math
import pandas as pd
from openpyxl.styles import Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

RESULT = Path(__file__).resolve().parent / 'result'
import time
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
warnings.filterwarnings('ignore', category=ConvergenceWarning)

OUT=Path(__file__).resolve().parent
FIGURES=RESULT/'实验2_数据与基线'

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

def save_records(path, value):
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

def save_table(name, title, headers, rows, widths=None, directory=FIGURES):
    excel(directory/Path(name).with_suffix('.xlsx'), {title[:31]:pd.DataFrame(rows,columns=headers)})

FIELDS=['radius','texture','perimeter','area','smoothness','compactness','concavity','concave_points','symmetry','fractal_dimension']
NAMES=[f'{f}_{s}' for s in ['mean','se','worst'] for f in FIELDS]

def metrics(y,p):
    h=(p>=.5).astype(int)
    return dict(accuracy=accuracy_score(y,h),balanced_accuracy=balanced_accuracy_score(y,h),f1=f1_score(y,h),auc=roc_auc_score(y,p),confusion=confusion_matrix(y,h).tolist())

import pickle

SEEDS = [101, 202, 303]
BUDGET = 120
METHODS = ['Full', 'Random', 'PSO', 'ABC', 'ABC5']
LABELS = {'Full':'全特征','Random':'随机搜索','PSO':'PSO','ABC':'ABC','ABC5':'改进ABC'}
STATE_DIR = OUT / '中间状态' / '实验2'
STATE_FILE = STATE_DIR / 'state.pkl'

def load_state():
    with STATE_FILE.open('rb') as handle:
        return pickle.load(handle)

def save_state(state):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state.pop('stage', None)
    state.pop('fingerprint', None)
    temp = STATE_FILE.with_suffix('.tmp')
    try:
        with temp.open('wb') as handle:
            pickle.dump(state, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temp, STATE_FILE)
    finally:
        if temp.exists():temp.unlink()
    print(f'中间状态已保存：{STATE_FILE}', flush=True)

def ordered_records(state):
    return sorted(state['records'], key=lambda r:(METHODS.index(r['method']),SEEDS.index(r['seed'])))

def train(data, mask, seed):
    # 全部方法共用同一固定网络；只访问训练集和验证集。
    Xs, y, tr, va = (data[k] for k in ['Xs','y','tr','va'])
    m=MLPClassifier(hidden_layer_sizes=(12,),activation='tanh',solver='lbfgs',alpha=.01,max_iter=150,tol=1e-4,random_state=seed)
    m.fit(Xs[tr][:,mask],y[tr]);p=m.predict_proba(Xs[va][:,mask])[:,1];met=metrics(y[va],p)
    return m,met,1-met['balanced_accuracy']+.02*mask.sum()/30

def validation_sheets(state, methods):
    # 包含特征和验证混淆矩阵
    rows=[]
    for r in ordered_records(state):
        if r['method'] not in methods:continue
        row={k:r[k] for k in ['method','seed','k','seconds','evaluations','duplicate_evaluations','maxiter_fits','objective']}
        row.update({'val_'+k:v for k,v in r['validation'].items() if k!='confusion'})
        row['features']=', '.join(r['features'])
        confusion=r['validation']['confusion']
        row.update(dict(zip(['val_TN','val_FP','val_FN','val_TP'],[confusion[0][0],confusion[0][1],confusion[1][0],confusion[1][1]])))
        rows.append(row)
    sheets={'逐次验证结果':pd.DataFrame(rows)}
    traces=[{'方法':m,'种子':seed,'拟合次数':count,'历史最优验证目标':loss}
        for m in METHODS if m in methods and m!='Full'
        for seed,trace in zip(SEEDS,state['histories'][m]) for count,loss in trace]
    if traces:sheets['收敛轨迹']=pd.DataFrame(traces)
    return sheets

def remove_obsolete_outputs(directory, names):
    directory=directory.resolve()
    for name in names:
        path=(directory/name).resolve()
        if path.parent != directory:raise ValueError('旧输出路径超出当前目录')
        if path.is_file():
            path.unlink()
            print(f'已清理旧输出：{path}',flush=True)

def main():
    with threadpool_limits(limits=1):
        state={'records':[],'models':{},'histories':{'Full':[]}}
        df=pd.read_csv(OUT/'wdbc.data',header=None,names=['id','diagnosis']+NAMES);X=df[NAMES].to_numpy();y=(df.diagnosis=='M').astype(int).to_numpy();indices=np.arange(len(y))
        tr,rest=train_test_split(indices,test_size=.4,random_state=2026,stratify=y);va,te=train_test_split(rest,test_size=.5,random_state=2026,stratify=y[rest]);scaler=StandardScaler().fit(X[tr]);Xs=scaler.transform(X)
        assert not (set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te));assert np.isfinite(X).all()
        df['split']='';df.loc[tr,'split']='train';df.loc[va,'split']='validation';df.loc[te,'split']='test'
        save_records(FIGURES/'数据质量检查.xlsx',dict(shape=list(X.shape),missing=int(df.isna().sum().sum()),duplicate_ids=int(df.id.duplicated().sum()),duplicate_features=int(df[NAMES].duplicated().sum()),constant_features=int((X.std(0)==0).sum()),class_counts=df.diagnosis.value_counts().to_dict(),splits={k:{'n':len(v),'malignant':int(y[v].sum()),'benign':int((y[v]==0).sum())} for k,v in [('train',tr),('validation',va),('test',te)]}))
        excel(FIGURES/'数据与划分.xlsx',{'样本数据':df})

        state['data']={'df':df,'X':X,'Xs':Xs,'y':y,'tr':tr,'va':va,'te':te,'scaler':scaler}
        for seed in SEEDS:
            start=time.perf_counter()
            mask=np.ones(30,bool)
            m,met,loss=train(state['data'],mask,seed)
            elapsed=time.perf_counter()-start
            state['records'].append(dict(method='Full',seed=seed,k=30,seconds=elapsed,
                evaluations=1,duplicate_evaluations=0,maxiter_fits=int(m.n_iter_>=150),
                objective=loss,validation=met,features=np.array(NAMES)[mask].tolist()))
            state['models'][('Full',seed)]=(m,mask)
            state['histories']['Full'].append([])
            print(f'运行进度：Full，种子{seed}已完成',flush=True)
        excel(FIGURES/'全特征基线.xlsx',validation_sheets(state,['Full']))
        save_state(state)
        remove_obsolete_outputs(FIGURES,['全部运行指标.xlsx'])

if __name__ == '__main__':
    main()