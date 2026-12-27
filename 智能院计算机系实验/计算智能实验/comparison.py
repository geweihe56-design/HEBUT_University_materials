#第三步：随机子集搜索与对照；复用已完成的PSO、ABC和基线。
from data_baseline import (
    RESULT, pd, METHODS, LABELS, excel, saved,
    np, BUDGET, threadpool_limits, load_state, save_state, validation_sheets, ordered_records, remove_obsolete_outputs,
)
from feature_selection import run_search
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

OUTPUT = RESULT / '实验2_方法对照'

def save_figure(name, directory):
    directory.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(directory/name, dpi=180, bbox_inches='tight')
    plt.close()
    saved(directory/name)

def plot_convergence(histories, directory):
    plt.figure(figsize=(7,4))
    for method in METHODS:
        if method=='Full' or method not in histories:continue
        a=np.array(histories[method])
        plt.plot(a[0,:,0],a[:,:,1].mean(0),label=method)
    plt.xlabel('模型拟合次数（含初始化）');plt.ylabel('三次运行平均最优验证目标J')
    plt.title('特征选择收敛曲线');plt.legend()
    save_figure('04_特征选择收敛曲线.png', directory=directory)

def comparison_outputs(state, directory):
    rows=[{'方法':LABELS[r['method']],'验证BA':r['validation']['balanced_accuracy'],'特征数':r['k'],'耗时秒':r['seconds'],'评价次数':r['evaluations']}for r in ordered_records(state) if r['method'] in ['Full','Random','PSO','ABC']]
    summary=pd.DataFrame(rows).groupby('方法',sort=False).agg(['mean','std'])
    summary.columns=[f'{column}_{"均值" if stat=="mean" else "样本标准差"}' for column,stat in summary.columns]
    sheets=validation_sheets(state,['Random'])
    sheets['四方法验证汇总']=summary.reset_index()
    excel(directory/'方法对照.xlsx',sheets)

def random_search(evaluate,seed):
    rng=np.random.default_rng(seed)
    for _ in range(BUDGET):
        k=int(rng.integers(1,19));z=np.zeros(30)
        z[rng.choice(30,k,replace=False)]=1
        evaluate(z)

def main():
    with threadpool_limits(limits=1):
        state=load_state()
        run_search(state,'Random',random_search)
        comparison_outputs(state,directory=OUTPUT)
        save_state(state)
        remove_obsolete_outputs(OUTPUT,['全部运行指标.xlsx','分类对照.xlsx','04_特征选择收敛曲线.png'])

if __name__ == '__main__':
    main()