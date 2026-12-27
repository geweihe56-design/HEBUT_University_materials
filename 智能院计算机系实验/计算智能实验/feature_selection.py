#第二步：PSO和ABC特征选择；提供各搜索方法共用的评价与计数过程。
from data_baseline import (
    RESULT,
    np, time, NAMES, SEEDS, BUDGET, train, threadpool_limits,
    load_state, save_state, validation_sheets, excel, remove_obsolete_outputs,
)
from pso import pso
from abc_optimizer import abc

OUTPUT = RESULT / '实验2_特征选择'

def decode(z):
    mask=np.asarray(z)>=.5
    if mask.sum()==0:mask[np.argmax(z)]=True
    if mask.sum()>18:
        mask[:]=False;mask[np.argsort(-np.asarray(z),kind='stable')[:18]]=True
    return mask

def run_search(state, method, optimizer):
    state['records']=[r for r in state['records'] if r['method']!=method]
    state['models']={key:value for key,value in state['models'].items() if key[0]!=method}
    state.pop('chosen',None)
    for record in state['records']:record.pop('test',None)
    state['histories'][method]=[]
    for seed in SEEDS:
        start=time.perf_counter()
        counter={'n':0,'best':float('inf'),'seen':set(),'duplicate':0,'maxiter':0}
        trace=[]
        def evaluate(z):
            mask=decode(z);key=tuple(mask)
            counter['duplicate']+=int(key in counter['seen']);counter['seen'].add(key)
            m,met,loss=train(state['data'],mask,seed)
            counter['n']+=1;counter['maxiter']+=int(m.n_iter_>=150)
            if loss<counter['best']:
                counter.update(best=float(loss),model=m,mask=mask.copy(),val=met)
            trace.append((counter['n'],counter['best']))
            return loss
        optimizer(evaluate,seed)
        assert counter['n']==BUDGET
        mask=counter['mask'];elapsed=time.perf_counter()-start
        state['records'].append(dict(method=method,seed=seed,k=int(mask.sum()),seconds=elapsed,
            evaluations=counter['n'],duplicate_evaluations=counter['duplicate'],maxiter_fits=counter['maxiter'],
            objective=counter['best'],validation=counter['val'],features=np.array(NAMES)[mask].tolist()))
        state['models'][(method,seed)]=(counter['model'],mask)
        state['histories'][method].append(trace)
        print(f'运行进度：{method}，种子{seed}已完成',flush=True)

def pso_search(evaluate,seed):
    return pso(evaluate,30,0,1,BUDGET,seed,n=12,w=.7)

def abc_search(evaluate,seed):
    return abc(evaluate,30,0,1,BUDGET,seed,n=12,coordinates=1,limit=20)

def main():
    with threadpool_limits(limits=1):
        state=load_state()
        run_search(state,'PSO',pso_search)
        run_search(state,'ABC',abc_search)
        excel(OUTPUT/'特征选择结果.xlsx',validation_sheets(state,['PSO','ABC']))
        save_state(state)
        remove_obsolete_outputs(OUTPUT,['全部运行指标.xlsx'])

if __name__ == '__main__':
    main()