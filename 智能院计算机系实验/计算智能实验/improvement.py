#第四步：仅将ABC邻域扰动由一个坐标改为五个坐标，进行三次配对比较。
from data_baseline import (
    RESULT, SEEDS, pd, excel, validation_sheets, remove_obsolete_outputs,
    BUDGET, ordered_records, threadpool_limits, load_state, save_state,
)
from feature_selection import run_search
from abc_optimizer import abc

OUTPUT = RESULT / '实验2_个人改进'

def paired_comparison(state, directory):
    records = ordered_records(state)
    rows=[]
    for seed in SEEDS:
        a=next(r for r in records if r['method']=='ABC' and r['seed']==seed)
        b=next(r for r in records if r['method']=='ABC5' and r['seed']==seed)
        rows.append([seed,f"{a['duplicate_evaluations']} → {b['duplicate_evaluations']}",
            f"{a['validation']['balanced_accuracy']:.4f} → {b['validation']['balanced_accuracy']:.4f}",f"{a['k']} → {b['k']}"])
    sheets=validation_sheets(state,['ABC5'])
    sheets['验证配对比较']=pd.DataFrame(rows,columns=['种子','重复掩码次数','验证BA','特征数'])
    chosen=next(r for r in records if (r['method'],r['seed'])==state['chosen'])
    sheets['验证阶段选定方案']=pd.DataFrame([{k:chosen[k] for k in ['method','seed','k','objective']}])
    excel(directory/'ABC改进配对比较.xlsx',sheets)

def improved_search(evaluate,seed):
    return abc(evaluate,30,0,1,BUDGET,seed,n=12,coordinates=5,limit=20)

def main():
    with threadpool_limits(limits=1):
        state=load_state()
        run_search(state,'ABC5',improved_search)
        # 在访问测试指标之前确定最终方案；平局顺序保持与原程序一致。
        chosen=min((r for r in ordered_records(state) if r['method']!='Full'),key=lambda r:r['objective'])
        state['chosen']=(chosen['method'],chosen['seed'])
        paired_comparison(state,directory=OUTPUT)
        save_state(state)
        remove_obsolete_outputs(OUTPUT,['全部运行指标.xlsx','分类对照.xlsx','04_特征选择收敛曲线.png'])

if __name__ == '__main__':
    main()