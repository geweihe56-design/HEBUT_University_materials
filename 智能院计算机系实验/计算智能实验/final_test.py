#第五步：加载前四步已经确定的模型，统一测试并分析三个困难样本，不重新训练。
from data_baseline import (
    np, pd, NAMES, RESULT, metrics, excel, save_records, remove_obsolete_outputs,
    ordered_records, threadpool_limits, load_state, save_state,
)
from comparison import plot_convergence

FIGURES = RESULT / '实验2_最终测试'

def final_test(state):
    records=ordered_records(state)
    models=[state['models'][(r['method'],r['seed'])] for r in records]
    histories={m:state['histories'][m] for m in ['Full','Random','PSO','ABC','ABC5']}
    chosen=next(r for r in records if (r['method'],r['seed'])==state['chosen'])
    df,X,Xs,y,te=(state['data'][k] for k in ['df','X','Xs','y','te'])
    predictions={}
    for r,(m,mask) in zip(records,models):
        prob=m.predict_proba(Xs[te][:,mask])[:,1];r['test']=metrics(y[te],prob);predictions[r['method']+'_'+str(r['seed'])]=prob
    # 测试阶段只保存测试逐次值；训练、验证、特征和预算明细留在各自阶段。
    test_rows=[]
    for r in records:
        row={'方法':r['method'],'种子':r['seed']}
        row.update({k:v for k,v in r['test'].items() if k!='confusion'})
        cm=r['test']['confusion']
        row.update(dict(zip(['TN','FP','FN','TP'],[cm[0][0],cm[0][1],cm[1][0],cm[1][1]])))
        test_rows.append(row)
    summary_rows=[]
    for r in records:
        summary_rows.append({'方法':r['method'],'验证BA':r['validation']['balanced_accuracy'],
            '测试BA':r['test']['balanced_accuracy'],'测试准确率':r['test']['accuracy'],
            '测试F1':r['test']['f1'],'测试AUC':r['test']['auc'],'特征数':r['k'],'耗时秒':r['seconds']})
    summary=pd.DataFrame(summary_rows).groupby('方法',sort=False).agg(['mean','std'])
    summary.columns=[f'{column}_{"均值" if stat=="mean" else "样本标准差"}' for column,stat in summary.columns]
    paired=[]
    for seed in [101,202,303]:
        a=next(r for r in records if r['method']=='ABC' and r['seed']==seed)
        b=next(r for r in records if r['method']=='ABC5' and r['seed']==seed)
        paired.append({'种子':seed,'原ABC测试BA':a['test']['balanced_accuracy'],
            '改进ABC测试BA':b['test']['balanced_accuracy'],
            '测试BA变化':b['test']['balanced_accuracy']-a['test']['balanced_accuracy']})
    selected={'方法':chosen['method'],'种子':chosen['seed']}
    selected.update({k:v for k,v in chosen['test'].items() if k!='confusion'})
    excel(FIGURES/'最终测试结果.xlsx',{'逐次测试结果':pd.DataFrame(test_rows),
        '五方法综合汇总':summary.reset_index(),'改进测试配对':pd.DataFrame(paired),
        '选定方案测试':pd.DataFrame([selected])})
    plot_convergence(histories,directory=FIGURES)

    key=chosen['method']+'_'+str(chosen['seed']);p=predictions[key];base=predictions['Full_'+str(chosen['seed'])];order=sorted(range(len(te)),key=lambda i:((p[i]>=.5)==y[te[i]],(base[i]>=.5)==y[te[i]],abs(p[i]-.5)))
    examples=[]
    for j in order[:3]:
        idx=int(te[j]);examples.append(dict(id=int(df.id.iloc[idx]),row_1based=idx+1,label=int(y[idx]),selected_method=key,probabilities={k:float(v[j]) for k,v in predictions.items()},raw_features={k:float(X[idx,NAMES.index(k)]) for k in ['radius_mean','texture_mean','concave_points_mean','area_worst']},standardized_features={k:float(Xs[idx,NAMES.index(k)]) for k in ['radius_mean','texture_mean','concave_points_mean','area_worst']}))
    save_records(FIGURES/'三个困难样本分析.xlsx',examples)

    save_state(state)
    remove_obsolete_outputs(FIGURES,['全部运行指标.xlsx','分类对照.xlsx','模型与特征完整明细.xlsx','ABC改进配对比较.xlsx'])
    print('五步实验全部完成，正式Excel和图片已全部更新。',flush=True)

def main():
    with threadpool_limits(limits=1):
        final_test(load_state())

if __name__ == '__main__':
    main()