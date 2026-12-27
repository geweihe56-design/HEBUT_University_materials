from __future__ import annotations
from pathlib import Path
import sys, time
ROOT=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
from 问题1 import configure,audit_and_prepare,export_result,save_figure,shared_legend,read_case,FOLDERS,COL,INK,SHARED_TRACE_INPUTS,DERIVED_TRACE_FIELDS
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
plt=configure()
_FORECASTS=None
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
DT=1/6; M=5000*DT; ETA=.9; EMIN=1200.; EMAX=10800.; EREF=6000.
DATA=ROOT/'问题一结果/处理后的数据表格'
DATES=pd.date_range('2025-01-01','2025-12-31')
LABELS=[f'{t//6:02d}:{t%6*10:02d}-{(t+1)//6:02d}:{(t+1)%6*10:02d}' for t in range(144)]
SPECIAL=['2025-03-20','2025-06-21','2025-09-23','2025-12-21']

def savecsv(frame,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(path,index=False,encoding='utf-8-sig')

def load_data():
    if not (DATA/'全年实际数据标准化.csv').exists():audit_and_prepare()
    a=pd.read_csv(DATA/'全年实际数据标准化.csv')
    L,V,P=[a[c].to_numpy().reshape(365,144) for c in ['小区负载_kW','光伏实际_kW','电价_元每kWh']]
    F=pd.read_csv(DATA/'光伏预报标准化.csv')['光伏预报_kW'].to_numpy().reshape(365,4,24)
    fixed=pd.read_csv(DATA/'问题一标准化输入.csv')['电价'].to_numpy()
    return L,V,P,F,fixed

def predict_history(hist,kind):
    """hist仅含预测日前已结束的完整日；日期基准固定为2025-01-01。"""
    n=len(hist)
    if n==0: raise ValueError('不得在无历史数据时拟造预测')
    if kind=='前日持续': pred=hist[-1]
    elif kind=='周持续': pred=hist[max(0,n-7)]
    elif kind=='三周同日均值': pred=hist[np.arange(n-7,max(-1,n-22),-7)].mean(axis=0) if n>=7 else hist.mean(axis=0)
    else:
        window=28 if kind=='周历局部趋势' else (7 if kind=='七日局部趋势' else 14)
        ids=np.arange(max(0,n-window),n)
        x=np.c_[np.ones(len(ids)),(ids-n)/window]
        xnew=np.array([1.,0.])
        if kind=='周历局部趋势':
            # 索引模7与星期一一对应；无需事先认定哪些日为低负荷日。
            x=np.c_[x,((ids[:,None]%7)==np.arange(6)).astype(float)]
            xnew=np.r_[xnew,(n%7==np.arange(6)).astype(float)]
        coef=np.linalg.lstsq(x,hist[ids],rcond=None)[0]
        pred=xnew@coef
    return np.maximum(pred,0)

def raw_forecast(vector,release,anchor):
    """整点预报按目标右端点线性细化，仅取发布后到当日24时。"""
    times=np.arange(release+1,145)/6
    xp=np.r_[release/6,release/6+np.arange(1,25)]
    return np.maximum(np.interp(times,xp,np.r_[anchor,vector]),0)

def compute_forecasts(L,V,P,F):
    candidates={'负载':['前日持续','周持续','三周同日均值','周历局部趋势'],
                '光伏':['前日持续','周持续','七日局部趋势','十四日局部趋势'],
                '电价':['前日持续','周持续','三周同日均值','周历局部趋势']}
    selected={}; scores=[]; allpred={}
    for name,a in [('负载',L),('光伏',V),('电价',P)]:
        pool={k:np.array([predict_history(a[:i],k) for i in range(7,365)]) for k in candidates[name]}
        for k,pr in pool.items():
            error=pr[7:24]-a[14:31]
            scores.append({'变量':name,'方法':k,'验证开始':'2025-01-15','验证结束':'2025-01-31',
                           'MAE':float(np.abs(error).mean()),'RMSE':float(np.sqrt((error**2).mean()))})
        selected[name]=min([s for s in scores if s['变量']==name],key=lambda z:z['MAE'])['方法']
        allpred[name]=np.r_[np.full((7,144),np.nan),pool[selected[name]]]
    # 各次发布的预报以过去已验证的同次发布曲线做乘性偏差校正。
    raw=np.full((365,4,144),np.nan)
    for i in range(365):
        for j,r in enumerate([0,36,72,108]):
            anchor=V[i,r-1] if r else (V[i-1,-1] if i else 0.)
            raw[i,j,r:]=raw_forecast(F[i,j],r,anchor)
    corrected=raw.copy(); factors=np.ones((365,4))
    for i in range(7,365):
        for j,r in enumerate([0,36,72,108]):
            h=raw[max(0,i-14):i,j,r:]; truth=V[max(0,i-14):i,r:]
            b=float((h*truth).sum()/max((h*h).sum(),1e-9))
            factors[i,j]=np.clip(b,.7,1.3)
            corrected[i,j,r:]*=factors[i,j]
    blend_scores=[]
    for w in [0.,.25,.5,.75,1.]:
        err=[]
        for j,r in enumerate([0,36,72,108]):
            est=w*corrected[14:31,j,r:]+(1-w)*allpred['光伏'][14:31,r:]
            # 比较实际将执行的下一6小时，避免四次预报重复权重。
            err.extend((est[:,:36]-V[14:31,r:r+36]).ravel())
        blend_scores.append({'预报权重':w,'验证MAE_kW':float(np.abs(err).mean())})
    weight=min(blend_scores,key=lambda z:z['验证MAE_kW'])['预报权重']
    hybrid=corrected.copy()
    for j,r in enumerate([0,36,72,108]):
        hybrid[:,j,r:]=weight*corrected[:,j,r:]+(1-weight)*allpred['光伏'][:,r:]
    return {'load':allpred['负载'],'pv':allpred['光伏'],'price':allpred['电价'],'hybrid':hybrid,'raw':raw,'factors':factors},selected,scores,blend_scores,weight

def prepare_forecasts():
    global _FORECASTS
    L,V,P,F,fixed=load_data()
    cache,selected,scores,blend_scores,weight=compute_forecasts(L,V,P,F)
    _FORECASTS=cache
    base=ROOT/'问题二结果/处理后的数据表格';base.mkdir(parents=True,exist_ok=True)
    savecsv(pd.DataFrame(scores),base/'一月预测模型验证.csv')
    savecsv(pd.DataFrame(blend_scores),ROOT/'问题三结果/处理后的数据表格/一月预报融合验证.csv')
    metrics=[]
    for name,a in [('负载',L),('光伏',V),('电价',P)]:
        for method,pred in [('选定模型',cache[{"负载":"load","光伏":"pv","电价":"price"}[name]]),('前日持续',np.r_[a[:1],a[:-1]]),('周持续',np.r_[a[:7],a[:-7]])]:
            e=pred[31:]-a[31:]
            metrics.append({'变量':name,'方法':method,'MAE':float(np.abs(e).mean()),'RMSE':float(np.sqrt((e**2).mean())),
                            'WAPE':float(np.abs(e).sum()/a[31:].sum())})
    for method,pred in [('附件预报原值',cache['raw'][:,0]),('校正融合00时',cache['hybrid'][:,0])]:
        e=pred[31:]-V[31:]
        metrics.append({'变量':'光伏','方法':method,'MAE':float(np.abs(e).mean()),'RMSE':float(np.sqrt((e**2).mean())),
                        'WAPE':float(np.abs(e).sum()/V[31:].sum())})
    savecsv(pd.DataFrame(metrics),base/'全年样本外预测评价.csv')

    daily=pd.DataFrame({'日期':np.repeat(DATES[7:].strftime('%Y-%m-%d'),144),'时段序号':np.tile(np.arange(1,145),358)})
    for key in ['load','pv','price']:daily[key]=cache[key][7:].ravel()
    savecsv(daily,base/'日前因果预测.csv')
    frames=[]
    for j,r in enumerate([0,36,72,108]):
        frames.append(pd.DataFrame({'日期':np.repeat(DATES[7:].strftime('%Y-%m-%d'),144-r),'发布小时':r//6,'时段序号':np.tile(np.arange(r+1,145),358),'原始预报_kW':cache['raw'][7:,j,r:].ravel(),'融合预报_kW':cache['hybrid'][7:,j,r:].ravel(),'校正系数':np.repeat(cache['factors'][7:,j],144-r)}))
    savecsv(pd.concat(frames,ignore_index=True),base/'光伏分时发布预报.csv')
    print('模型选择仅使用1月15—31日：',selected,'；附件预报权重',weight,flush=True)
    return cache

def get_cache():
    global _FORECASTS
    if _FORECASTS is not None:return _FORECASTS
    base=ROOT/'问题二结果/处理后的数据表格'
    if not (base/'日前因果预测.csv').exists():return prepare_forecasts()
    d=pd.read_csv(base/'日前因果预测.csv');h=pd.read_csv(base/'光伏分时发布预报.csv')
    c={k:np.full((365,144),np.nan) for k in ['load','pv','price']}
    for k in c:c[k][7:]=d[k].to_numpy().reshape(358,144)
    c.update(raw=np.full((365,4,144),np.nan),hybrid=np.full((365,4,144),np.nan),factors=np.ones((365,4)))
    for j,r in enumerate([0,36,72,108]):
        a=h[h['发布小时']==r//6]
        c['raw'][7:,j,r:]=a['原始预报_kW'].to_numpy().reshape(358,144-r)
        c['hybrid'][7:,j,r:]=a['融合预报_kW'].to_numpy().reshape(358,144-r)
        c['factors'][7:,j]=a['校正系数'].to_numpy().reshape(358,144-r)[:,0]
    _FORECASTS=c
    return c


def settle(original,final,urgent,price):
    up=max(final-original,0.);down=max(original-final,0.)
    return final*price,.5*(up+down)*price,5*urgent*price

def optimize_plan(net,price,e0,reference=None):
    n=len(net); nv=8*n+1
    g,c,d,s=np.arange(n),np.arange(n,2*n),np.arange(2*n,3*n),np.arange(3*n,4*n)
    E=np.arange(4*n,5*n+1);z=np.arange(5*n+1,6*n+1);up=np.arange(6*n+1,7*n+1);dn=np.arange(7*n+1,8*n+1)
    f=np.zeros(nv);lo=np.zeros(nv);hi=np.full(nv,np.inf)
    hi[c]=hi[d]=M;lo[E]=EMIN;hi[E]=EMAX;lo[E[0]]=hi[E[0]]=e0;lo[E[-1]]=hi[E[-1]]=EREF;hi[z]=1
    if reference is None:
        f[g]=price;hi[up]=hi[dn]=0
    else:
        f[g]=price;f[up]=.5*price;f[dn]=.5*price
        hi[dn]=reference
    ri=[];ci=[];vv=[];bl=[];bu=[]
    def row(terms,l,u):
        k=len(bl)
        for j,v in terms:ri.append(k);ci.append(int(j));vv.append(v)
        bl.append(l);bu.append(u)
    for t in range(n):
        row([(g[t],1),(c[t],-1),(d[t],1),(s[t],-1)],net[t],net[t])
        row([(E[t+1],1),(E[t],-1),(c[t],-ETA),(d[t],1/ETA)],0,0)
        row([(c[t],1),(z[t],-M)],-np.inf,0)
        row([(d[t],1),(z[t],M)],-np.inf,M)
        if reference is not None: row([(g[t],1),(up[t],-1),(dn[t],1)],reference[t],reference[t])
    a=coo_matrix((vv,(ri,ci)),shape=(len(bl),nv)).tocsc()
    integ=np.zeros(nv);integ[z]=1
    st=time.perf_counter()
    res=milp(f,integrality=integ,bounds=Bounds(lo,hi),constraints=LinearConstraint(a,np.array(bl),np.array(bu)),
             options={'mip_rel_gap':1e-8,'time_limit':60})
    if not res.success:raise RuntimeError(res.message)
    x=res.x
    assert np.max(np.abs(x[E[1:]]-x[E[:-1]]-ETA*x[c]+x[d]/ETA))<1e-5
    assert not ((x[c]>1e-5)&(x[d]>1e-5)).any()
    return np.maximum(x[g],0),x[E],{'状态':int(res.status),'间隙':float(res.mip_gap),'耗时秒':time.perf_counter()-st}

def reserve(history_errors,r,alpha=.8):
    # 小样本采用局部一小时池化，单纯边际分位数，不宣称联合机会约束保证。
    if alpha is None:return np.zeros(144-r)
    if len(history_errors)==0:raise ValueError('备用校准必须有过去预测残差')
    h=np.asarray(history_errors)[-28:]
    return np.array([max(0,float(np.quantile(h[:,max(r,t-3):min(144,t+4)],alpha))) for t in range(r,144)])

def execute_interval(planned,l,v,e,remain=None):
    """10分钟末读本段实际能量并由本地控制器补足缺口。
    允许紧急电保证负载；不允许负荷损失/电池超限/同时充放电。
    """
    net=l-v;gap=planned-net
    if gap>=0: candidate=e+ETA*min(gap,M,(EMAX-e)/ETA)
    else: candidate=e-min(-gap,M,(e-EMIN)*ETA)/ETA
    if remain is not None:
        candidate=float(np.clip(candidate,max(EMIN,EREF-remain*ETA*M),min(EMAX,EREF+remain*M/ETA)))
    c=max(candidate-e,0)/ETA;d=max(e-candidate,0)*ETA
    u=max(0,net+c-d-planned);surplus=max(0,planned+u-net-c+d)
    # 富余供电按先弃光、后未使用购电分解；是核算约定，不影响总费用。
    curtail=min(v,surplus);unused=surplus-curtail
    return candidate,c,d,u,curtail,unused

def episodes(df):
    rows=[]
    for date,a in df.groupby('日期',sort=False):
        u=a['紧急购电_kWh'].to_numpy();t=0
        while t<144:
            if u[t]<=1e-7:t+=1;continue
            end=t+1
            while end<144 and u[end]>1e-7:end+=1
            rows.append({'日期':date,'紧急购电时间段':LABELS[t].split('-')[0]+'-'+LABELS[end-1].split('-')[1],
                         '紧急购电量_kWh':float(u[t:end].sum())})
            t=end
    return pd.DataFrame(rows,columns=['日期','紧急购电时间段','紧急购电量_kWh'])

def run_case(name,folder,variable_price=False,releases=(),alpha=.8,battery=True,store=True,start=31,stop=365,data_override=None,forecast_override=None):
    L,V,P,F,fixed=load_data() if data_override is None else data_override
    cache=get_cache() if forecast_override is None else forecast_override
    lp=cache['load'];pv=cache['pv'];pp=cache['price'];hy=cache['hybrid']
    use_fc=name.startswith('Q3') or name.startswith('Q4-3')
    e=EREF;records=[];decisions=[];logs=[]
    # 过去日真实预测误差，不用当日未来值估计备用。
    for day in range(start,stop):
        price=np.maximum(pp[day],.0001) if variable_price else fixed
        actualprice=P[day] if variable_price else fixed
        e0=e
        vpred=hy[day,0] if use_fc else pv[day]
        oldpv=hy[max(7,day-28):day,0] if use_fc else pv[max(7,day-28):day]
        errs=(L[max(7,day-28):day]-lp[max(7,day-28):day])-(V[max(7,day-28):day]-oldpv)
        buffer=reserve(errs,0,alpha)
        net=(lp[day]-vpred+buffer)*DT
        if battery:g0,eref,meta=optimize_plan(net,price,e)
        else:g0=np.maximum(net,0);eref=np.full(145,e);meta={'状态':0,'间隙':0,'耗时秒':0}
        logs.append({'日期':str(DATES[day].date()),'发布时刻':'00:00',**meta})
        g=g0.copy();effectivepv=vpred.copy();effectiveL=lp[day].copy();effectiveP=price.copy();reservepath=buffer.copy()
        for j,r in enumerate([0,36,72,108]):
            if r and r//6 in releases:
                vl=hy[day,j,r:]
                # 截至本次发布已经观察的最近1小时负载误差，仅用于当日余下负载平移。
                bias=float(np.median(L[day,max(0,r-6):r]-lp[day,max(0,r-6):r]))
                ll=np.maximum(lp[day,r:]+bias,0)
                ph=price[r:].copy()
                if variable_price:
                    pb=float(np.median(P[day,max(0,r-6):r]-pp[day,max(0,r-6):r]))
                    ph=np.maximum(ph+pb,.0001)
                errors=[]
                for hd in range(max(7,day-28),day):
                    hb=float(np.median(L[hd,r-6:r]-lp[hd,r-6:r]))
                    zz=(L[hd]-np.maximum(lp[hd]+hb,0))-(V[hd]-hy[hd,j])
                    errors.append(zz)
                bf=reserve(errors,r,None if alpha is None else .7)
                gg,er,m=optimize_plan((ll-vl+bf)*DT,ph,e,g0[r:])
                # 仅锁定下一发布区块，远端优化变量不计为已执行的调整。
                end=min([h*6 for h in releases if h*6>r]+[144])
                g[r:end]=gg[:end-r]
                effectivepv[r:end]=vl[:end-r];effectiveL[r:end]=ll[:end-r]
                effectiveP[r:end]=ph[:end-r];reservepath[r:end]=bf[:end-r]
                logs.append({'日期':str(DATES[day].date()),'发布时刻':f'{r//6:02d}:00',**m})
            end=r+36
            for t in range(r,end):
                before=e
                if battery:e,c,d,u,curtail,unused=execute_interval(g[t],L[day,t]*DT,V[day,t]*DT,e,143-t if day==stop-1 else None)
                else:
                    c=d=0.;u=max(0,(L[day,t]-V[day,t])*DT-g[t]);sur=max(0,g[t]-(L[day,t]-V[day,t])*DT)
                    curtail=min(sur,V[day,t]*DT);unused=sur-curtail
                up=max(g[t]-g0[t],0);down=max(g0[t]-g[t],0)
                pc,adj,uc=settle(g0[t],g[t],u,actualprice[t])
                records.append([str(DATES[day].date()),t+1,LABELS[t],L[day,t],V[day,t],actualprice[t],
                    lp[day,t],vpred[t],price[t],effectiveL[t],effectivepv[t],effectiveP[t],reservepath[t],
                    g0[t],g[t],up,down,c,d,before,e,u,curtail,unused,pc,adj,uc,pc+adj+uc])
        decisions.append({'日期':str(DATES[day].date()),'期初储电量_kWh':e0,'期末储电量_kWh':e,
                          '历史数据截止':str(DATES[day]),'日内发布规则':str(tuple(releases))})
        if (day-start+1)%60==0:print(name,day-start+1,'days',flush=True)
    cols=['日期','时段序号','时间段','实际负载_kW','实际光伏_kW','实际电价','日前负载预测_kW','日前光伏预测_kW','日前电价预测',
          '执行区块负载预测_kW','执行区块光伏预测_kW','执行区块电价预测','净负荷备用_kW','00计划购电_kWh','最终调整购电_kWh',
          '上调_kWh','下调_kWh','充电_kWh','放电_kWh','期初储电_kWh','期末储电_kWh','紧急购电_kWh','弃光_kWh','购电未使用_kWh',
          '计划费用_元','调整费用_元','紧急费用_元','总费用_元']
    df=pd.DataFrame(records,columns=cols);a=df
    assert np.allclose(a['计划费用_元'],a['最终调整购电_kWh']*a['实际电价'],atol=1e-7)
    assert np.allclose(a['调整费用_元'],.5*(a['上调_kWh']+a['下调_kWh'])*a['实际电价'],atol=1e-7)
    assert np.allclose(a['总费用_元'],(a['00计划购电_kWh']+1.5*a['上调_kWh']-.5*a['下调_kWh']+5*a['紧急购电_kWh'])*a['实际电价'],atol=1e-7)
    residual=a['最终调整购电_kWh']+a['紧急购电_kWh']+(a['实际光伏_kW']-a['实际负载_kW'])*DT-a['充电_kWh']+a['放电_kWh']-a['弃光_kWh']-a['购电未使用_kWh']
    soc=a['期末储电_kWh']-a['期初储电_kWh']-ETA*a['充电_kWh']+a['放电_kWh']/ETA
    checks={'方案':name,'记录数':len(a),'供需残差_kWh':float(residual.abs().max()),'SOC残差_kWh':float(soc.abs().max()),
            '连续状态残差_kWh':float(np.max(np.abs(a['期初储电_kWh'].to_numpy()[1:]-a['期末储电_kWh'].to_numpy()[:-1]))),
            '最小储电量_kWh':float(min(a['期初储电_kWh'].min(),a['期末储电_kWh'].min())),
            '最大储电量_kWh':float(max(a['期初储电_kWh'].max(),a['期末储电_kWh'].max())),
            '最大充放电_kWh':float(a[['充电_kWh','放电_kWh']].max().max()),
            '同时充放电数':int(((a['充电_kWh']>1e-6)&(a['放电_kWh']>1e-6)).sum()),
            '2月1日初值_kWh':float(a['期初储电_kWh'].iloc[0]),'末日终值_kWh':float(a['期末储电_kWh'].iloc[-1]),
            '求解次数':len(logs),'最大MILP间隙':max(z['间隙'] for z in logs)}
    assert checks['供需残差_kWh']<1e-5 and checks['SOC残差_kWh']<1e-5 and checks['连续状态残差_kWh']<1e-5
    assert checks['最小储电量_kWh']>=EMIN-1e-5 and checks['最大储电量_kWh']<=EMAX+1e-5
    assert checks['最大充放电_kWh']<=M+1e-5 and checks['同时充放电数']==0
    if stop==365:assert abs(checks['末日终值_kWh']-EREF)<1e-5
    for c in ['00计划购电_kWh','最终调整购电_kWh','充电_kWh','放电_kWh','紧急购电_kWh','弃光_kWh','购电未使用_kWh']:
        assert a[c].min()>-1e-6
    daily=a.groupby('日期',sort=False)[['00计划购电_kWh','最终调整购电_kWh','紧急购电_kWh','充电_kWh','放电_kWh','弃光_kWh','购电未使用_kWh','计划费用_元','调整费用_元','紧急费用_元','总费用_元','上调_kWh','下调_kWh']].sum().reset_index()
    daily['期初储电_kWh']=a.groupby('日期',sort=False)['期初储电_kWh'].first().to_numpy()
    daily['期末储电_kWh']=a.groupby('日期',sort=False)['期末储电_kWh'].last().to_numpy()
    urgent=episodes(a)
    summary={'方案':name,'天数':stop-start,**{c:float(daily[c].sum()) for c in daily.columns if c not in ['日期','期初储电_kWh','期末储电_kWh']},
             '紧急购电时段数':int((a['紧急购电_kWh']>1e-7).sum()),'紧急购电事件数':len(urgent),
             '紧急购电天数':int((daily['紧急购电_kWh']>1e-7).sum()),'预测备用分位数':alpha,'结算口径':'最终购电基础费+0.5倍电价乘增减量+5倍紧急费'}
    if store:
        out=ROOT/folder;dest=out/'处理后的数据表格';dest.mkdir(parents=True,exist_ok=True)
        outputs=[('每日汇总',daily)]
        if name in FOLDERS:
            outputs.extend([('逐10分钟策略与实绩',a.drop(columns=SHARED_TRACE_INPUTS+DERIVED_TRACE_FIELDS)),('求解日志',pd.DataFrame(logs))])
        # 对照方案保留每日费用与约束核验，可由同一模型重新生成明细。
        for fname,frame in outputs:
            savecsv(frame,dest/(name+'_'+fname+'.csv'))
        if name in FOLDERS:  # 正式结果表导出使用；对照算例不另存重复事件切片。
            savecsv(urgent,dest/(name+'_紧急购电事件.csv'))
        block=[]
        for date,group in a.groupby('日期',sort=False):
            for k in range(6):
                v=group.iloc[k*24:(k+1)*24]
                block.append({'日期':date,'时间段':f'{k*4}:00-{(k+1)*4}:00','充电量_kWh':v['充电_kWh'].sum(),
                  '放电量_kWh':v['放电_kWh'].sum(),'时刻':'0:00' if k==0 else ('24:00' if k==1 else ''),
                  '储电量_kWh':group['期初储电_kWh'].iloc[0] if k==0 else (group['期末储电_kWh'].iloc[-1] if k==1 else None)})
        if name in FOLDERS:
            savecsv(pd.DataFrame(block),dest/(name+'_四小时充放电.csv'))
        savecsv(pd.DataFrame([{**summary,**checks}]),dest/(name+'_费用与约束核验.csv'))
    print(f'{name}: 费用 {summary["总费用_元"]:.6f} 元；紧急购电 {summary["紧急购电_kWh"]:.6f} kWh；下调 {summary["下调_kWh"]:.6f} kWh',flush=True)
    return summary,daily,df

def main():
    prepare_forecasts()
    run_case('Q2','问题二结果')
    baseline=[]
    for name,alpha,battery in [('Q2无备用',None,True),('Q2无储能',.8,False)]:
        s,dd,_=run_case(name,'问题二结果',alpha=alpha,battery=battery)
        baseline.append(s)
    savecsv(pd.DataFrame(baseline),ROOT/'问题二结果/处理后的数据表格/基准策略比较.csv')
    sensitivity=[]
    for alpha in [.6,.7,.8,.9,.95]:
        ss,_,_=run_case('Q2备用'+str(alpha),'问题二结果',alpha=alpha,store=False)
        sensitivity.append(ss)
    savecsv(pd.DataFrame(sensitivity),ROOT/'问题二结果/处理后的数据表格/备用分位数敏感性.csv')
    draw_figures();monthly_statistics()
    if '--no-excel' not in sys.argv:export_result('Q2')

def prediction_density(L,V,cache):
    fig=plt.figure(figsize=(9,4.6));outer=fig.add_gridspec(1,2,wspace=.32);hexes=[];axes=[]
    records=[]
    for i,(truth,pred,label) in enumerate([(L[31:],cache['load'][31:],'负载'),(V[31:],cache['pv'][31:],'光伏')]):
        sub=outer[i].subgridspec(2,2,height_ratios=[1,4],width_ratios=[4,1],hspace=.045,wspace=.045)
        a=fig.add_subplot(sub[1,0]);top=fig.add_subplot(sub[0,0],sharex=a);right=fig.add_subplot(sub[1,1],sharey=a)
        x=truth.ravel();y=pred.ravel();limit=max(x.max(),y.max())*1.04
        h=a.hexbin(x,y,gridsize=48,mincnt=1,cmap='YlGnBu',norm=LogNorm(),extent=(0,limit,0,limit));hexes.append(h);axes.append(a)
        a.plot([0,limit],[0,limit],'--',color='#B04C49',lw=1)
        a.set(xlim=(0,limit),ylim=(0,limit),xlabel='实测功率 / kW',ylabel='预测功率 / kW')
        a.text(.04,.93,f'MAE {np.abs(x-y).mean():.1f} kW\nn = {len(x):,}',transform=a.transAxes,va='top',fontsize=9)
        top.hist(x,bins=45,color=COL[i],alpha=.55);right.hist(y,bins=45,orientation='horizontal',color=COL[i],alpha=.55)
        top.set_title(f'({chr(97+i)}) {label}',loc='left',fontsize=12)
        top.tick_params(left=False,labelleft=False,bottom=False,labelbottom=False);right.tick_params(left=False,labelleft=False,bottom=False,labelbottom=False)
        for sp in top.spines.values():sp.set_visible(False)
        for sp in right.spines.values():sp.set_visible(False)
        records.append([label,len(x),float(np.abs(x-y).mean()),float(np.sqrt(((x-y)**2).mean())),int(h.get_array().sum())])
    maximum=max(float(h.get_array().max()) for h in hexes)
    for h in hexes:h.set_norm(LogNorm(vmin=1,vmax=maximum))
    fig.subplots_adjust(left=.08,right=.98,top=.91,bottom=.36)
    cax=fig.add_axes([.27,.22,.46,.027]);cb=fig.colorbar(hexes[0],cax=cax,orientation='horizontal');cb.set_label('六边形内的十分钟观测数（对数色标）',fontsize=9)
    fig.text(.5,.022,'虚线：预测等于实测；上侧与右侧：实测和预测的边际频数分布\n评价期：2025年2—12月（334天），包含夜间零光伏',ha='center',fontsize=8.5,linespacing=1.7)
    assert all(r[1]==r[4]==48096 for r in records)
    save_figure(fig,8,'预测密度散点与边际分布')
def cumulative_gap():
    base=pd.read_csv(ROOT/'问题二结果/处理后的数据表格/Q2无备用_每日汇总.csv');ours=read_case('Q2')
    dates=pd.to_datetime(ours['日期']);fig,ax=plt.subplots(2,1,figsize=(8.8,4.8),sharex=True);data=pd.DataFrame({'日期':ours['日期']})
    for i,(col,unit) in enumerate([('总费用_元','万元'),('紧急购电_kWh','万kWh')]):
        a=base[col].cumsum().to_numpy()/1e4;b=ours[col].cumsum().to_numpy()/1e4
        ax[i].plot(dates,a,color='#8797A2',lw=1.5,label='无备用');ax[i].plot(dates,b,color=COL[0],lw=1.7,label='分位数备用')
        ax[i].fill_between(dates,a,b,color=COL[2],alpha=.17)
        ax[i].set_ylabel('累计'+('费用' if i==0 else '紧急量')+' / '+unit)
        ax[i].set_title(f'({chr(97+i)}) 期末减少 {a[-1]-b[-1]:.2f} {unit}',loc='left',fontsize=11);ax[i].grid(alpha=.14)
        data[col+'_无备用累计']=a*1e4;data[col+'_备用累计']=b*1e4
    ax[1].set_xlabel('2025年日期')
    import matplotlib.dates as mdates
    ax[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[2,4,6,8,10,12]));ax[1].xaxis.set_major_formatter(mdates.DateFormatter('%m月'))
    ax[1].set_xlim(dates.iloc[0],dates.iloc[-1])
    fig.subplots_adjust(left=.13,right=.98,top=.91,bottom=.17,hspace=.38)
    shared_legend(fig,ax[0].get_legend_handles_labels()[0]+[Patch(facecolor=COL[2],alpha=.17,label='两策略累计差额')],3)
    save_figure(fig,9,'累计费用与紧急量差额填充')
def schedule_panels(name,num):
    df=read_case(name,'逐10分钟策略与实绩');samples=[df[df['日期']==d].copy() for d in SPECIAL];intraday=name in ('Q3','Q4-3')
    for d in samples:assert len(d)==144
    pmax=max(max(d['00计划购电_kWh'].max(),d['最终调整购电_kWh'].max()) for d in samples)*6
    umax=max(d['紧急购电_kWh'].max() for d in samples)*6
    deltas=[(d['最终调整购电_kWh'].to_numpy()-d['00计划购电_kWh'].to_numpy())*6 for d in samples]
    delta_max=max(np.max(np.abs(v)) for v in deltas)
    delta_min=min(0.,min(v.min() for v in deltas))
    fig=plt.figure(figsize=(9.5,6.2 if intraday else 5.5));outer=fig.add_gridspec(2,2,hspace=.45,wspace=.28)
    edges=np.arange(145)/6;centers=(edges[:-1]+edges[1:])/2
    for k,(day,date) in enumerate(zip(samples,SPECIAL)):
        sub=outer[k//2,k%2].subgridspec(3 if intraday else 2,1,height_ratios=[3,1,1] if intraday else [3,1.25],hspace=.09)
        aa=[fig.add_subplot(sub[j,0]) for j in range(3 if intraday else 2)]
        aa[0].stairs(day['00计划购电_kWh']*6,edges,baseline=None,color=COL[0],lw=1.1)
        if intraday:aa[0].stairs(day['最终调整购电_kWh']*6,edges,baseline=None,color=COL[2],lw=1.1,linestyle='--')
        aa[0].set(ylim=(0,pmax*1.12),ylabel='购电 / kW');aa[0].set_title(f'({chr(97+k)}) {date}',loc='left',fontsize=11)
        if intraday:
            dv=deltas[k].copy();dv[np.abs(dv)<1e-6]=0
            aa[1].bar(centers,dv,width=1/6,color=COL[2]);aa[1].set(ylim=(min(-.05*max(delta_max,1),delta_min*1.2),max(delta_max,1)*1.2),ylabel='调整 / kW')
            if not np.any(dv):aa[1].text(.5,.48,'无日内调整',transform=aa[1].transAxes,ha='center',va='center',fontsize=8)
        u=day['紧急购电_kWh'].to_numpy()*6;aa[-1].bar(centers,u,width=1/6,color=COL[3]);aa[-1].set(ylim=(0,max(umax,1)*1.2),ylabel='紧急 / kW',xlabel='时刻 / h')
        if u.sum()<1e-6:aa[-1].text(.5,.4,'当日无紧急购电',transform=aa[-1].transAxes,ha='center',fontsize=8)
        else:aa[-1].text(.03,.67,f'当日紧急购电 {u.sum()/6:.2f} kWh',transform=aa[-1].transAxes,ha='left',fontsize=8,color=COL[3])
        for j,a in enumerate(aa):
            a.set_xlim(0,24);a.set_xticks([0,6,12,18,24]);a.grid(axis='y',alpha=.12);a.tick_params(labelsize=8);a.yaxis.label.set_size(8.5)
            if intraday:
                a.set_ylabel(a.get_ylabel().replace(' / ','\n/ '),rotation=0,ha='right',va='center',labelpad=12)
            else:
                a.set_ylabel(a.get_ylabel(),rotation=90,labelpad=4)
            if j<len(aa)-1:a.tick_params(labelbottom=False)
    handles=[Line2D([0],[0],color=COL[0],label='00时计划')]
    if intraday:handles.extend([Line2D([0],[0],color=COL[2],ls='--',label='最终计划'),Patch(color=COL[2],label='最终减原计划的增量')])
    handles.append(Patch(color=COL[3],label='紧急购电'))
    fig.subplots_adjust(left=.09,right=.985,top=.94,bottom=.15)
    shared_legend(fig,handles,len(handles),y=.035)
    fig.text(.5,.005,'各层纵轴独立；同一方案四个日期的同层共用量程，便于比较',ha='center',fontsize=8.5)
    save_figure(fig,num,name+'指定日期分层购电与偏差')
def error_raincloud():
    import numpy as np
    import pandas as pd
    import json
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    _, V, _, _, _ = load_data()
    pred=get_cache()['pv']
    out=ROOT/'问题二结果/处理后的数据表格'
    # 每日MAE先取绝对值再平均；每个点代表一个完整日，不会抵消正负误差。
    dates=DATES[31:];truth=V[31:];forecast=pred[31:];error=forecast-truth
    absolute=np.abs(error);mae=absolute.mean(axis=1);rmse=np.sqrt((error**2).mean(axis=1))
    diagnostics=pd.DataFrame({'日期':dates.strftime('%Y-%m-%d'),'月份':dates.month,'时段数':144,'日MAE_kW':mae,'日RMSE_kW':rmse,'日平均有符号偏差_kW':error.mean(axis=1),'日最大绝对误差_kW':absolute.max(axis=1)})
    diagnostics.to_csv(out/'逐日光伏预测误差.csv',index=False,encoding='utf-8-sig')
    worst=int(np.argmax(mae));x=np.arange(1,145)/6
    assert len(diagnostics)==334 and absolute.shape==(334,144)
    blue='#28658A';orange='#D38438';dark='#304553'
    fig=plt.figure(figsize=(8.5,6.2))
    gs=fig.add_gridspec(2,2,height_ratios=[1,1.14],hspace=.54,wspace=.40)
    a=fig.add_subplot(gs[0,:]);b=fig.add_subplot(gs[1,0]);c=fig.add_subplot(gs[1,1])
    # 半小提琴、四分位箱线与全部日值散点共同展示分布；不隐藏离群观测。
    for pos,m in enumerate(range(2,13),1):
        vals=mae[dates.month==m]
        violin=a.violinplot(vals,positions=[pos],widths=.76,showextrema=False,points=120,bw_method=.4)
        for body in violin['bodies']:
            verts=body.get_paths()[0].vertices;verts[:,0]=np.minimum(verts[:,0],pos-.045)
            body.set(facecolor=blue,edgecolor=blue,alpha=.25,linewidth=.8)
        a.boxplot(vals,positions=[pos-.02],widths=.07,showfliers=False,whis=(0,100),patch_artist=True,manage_ticks=False,boxprops={'facecolor':'white','edgecolor':blue,'linewidth':.9},medianprops={'color':dark,'linewidth':1.4},whiskerprops={'color':blue,'linewidth':.7},capprops={'color':blue,'linewidth':.7})
        # 按数值排序后采用确定性横向排点，横坐标偏移不代表额外变量。
        yy=np.sort(vals);placed=[];xx=[]
        for value in yy:
            offset=0.
            for trial in np.arange(0,.32,.055):
                if all(abs(value-oldy)>14 or abs(trial-oldx)>.052 for oldy,oldx in placed):offset=float(trial);break
            placed.append((float(value),offset));xx.append(pos+.085+offset)
        a.scatter(xx,yy,s=11,color=blue,alpha=.78,edgecolors='white',linewidths=.25,zorder=4)
        a.text(pos,525,str(len(vals)),ha='center',va='center',fontsize=8,color='#62717B')
    a.set(xlim=(.45,11.55),ylim=(0,550),xticks=range(1,12),xticklabels=[f'{m}月' for m in range(2,13)],ylabel='日MAE / kW')
    a.set_title('(a) 各月逐日误差分布',loc='left',fontsize=11,pad=8)
    a.text(.998,1.035,'上方数字为当月样本天数',transform=a.transAxes,ha='right',fontsize=8.5,color='#62717B')
    a.grid(axis='y',alpha=.15);a.tick_params(labelsize=9)

    im=b.imshow(absolute,aspect='auto',origin='upper',extent=[0,24,334,0],cmap='YlOrRd',vmin=0,vmax=float(absolute.max()),interpolation='nearest')
    ticks=[int(np.where(dates.month==m)[0][0])+.5 for m in range(2,13)]
    b.set(xticks=[0,6,12,18,24],yticks=ticks,yticklabels=[f'{m}月' for m in range(2,13)],xlabel='时刻 / h')
    b.set_title('(b) 2—12月各日期与时段的绝对误差',loc='left',fontsize=10.4,pad=8)
    b.tick_params(labelsize=8.5)
    cb=fig.colorbar(im,ax=b,orientation='horizontal',pad=.24,fraction=.055,aspect=27)
    cb.set_label('绝对误差 / kW',fontsize=9,labelpad=2);cb.ax.tick_params(labelsize=8)
    cb.set_ticks([0,600,1200,1800,2400])

    c.plot(x,truth[worst],color=dark,lw=1.3,label='实际光伏')
    c.plot(x,forecast[worst],color=orange,lw=1.3,ls='--',label='日前预测')
    c.fill_between(x,truth[worst],forecast[worst],color=orange,alpha=.22,label='两曲线之间的偏差')
    c.set(xlim=(0,24),xticks=[0,6,12,18,24],xlabel='时刻 / h',ylabel='光伏功率 / kW')
    c.set_title(f'(c) 日MAE最大日  {dates[worst]:%Y-%m-%d}',loc='left',fontsize=10.4,pad=8)
    c.text(.04,.95,f'日MAE = {mae[worst]:.1f} kW',transform=c.transAxes,ha='left',va='top',fontsize=9)
    c.grid(alpha=.15);c.tick_params(labelsize=8.5)
    fig.subplots_adjust(left=.09,right=.98,top=.93,bottom=.14)
    handles=[Line2D([0],[0],color=dark,lw=1.3,label='实际光伏'),Line2D([0],[0],color=orange,lw=1.3,ls='--',label='日前预测'),Patch(facecolor=orange,alpha=.22,label='两曲线之间的偏差')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.005),ncol=3,frameon=False,fontsize=9)
    save_figure(fig,12,'光伏误差雨云热图与最大误差日')
def reserve_original():
    COL=['#245C87','#D88932','#329281','#AF4E58']
    out=ROOT/'问题二结果/处理后的数据表格'
    sens=pd.read_csv(out/'备用分位数敏感性.csv')
    fig,ax=plt.subplots(1,2,figsize=(8,3.1))
    ax[0].plot(sens['预测备用分位数'],sens['总费用_元']/1e4,'o-',color=COL[0]);ax[0].set(xlabel='备用分位数',ylabel='总费用 / 万元')
    ax[1].plot(sens['预测备用分位数'],sens['紧急购电_kWh']/1e4,'s-',color=COL[3]);ax[1].set(xlabel='备用分位数',ylabel='紧急购电量 / 万kWh')
    for a in ax:a.axvline(.8,color='gray',ls='--',lw=1);a.grid(alpha=.18)
    fig.tight_layout();save_figure(fig,11,'备用分位数敏感性')
def monthly_statistics():
    import numpy as np
    import pandas as pd
    _, V, _, _, _ = load_data()
    pred = get_cache()['pv']
    out = ROOT/'问题二结果/处理后的数据表格'
    daily = pd.read_csv(out/'Q2_每日汇总.csv')
    daily['月份'] = pd.to_datetime(daily['日期']).dt.month
    season = {2:'冬季',3:'春季',4:'春季',5:'春季',6:'夏季',7:'夏季',8:'夏季',9:'秋季',10:'秋季',11:'秋季',12:'冬季'}
    daily['季节'] = daily['月份'].map(season)
    rows=[]
    for name in ['春季','夏季','秋季','冬季']:
        d=daily[daily['季节']==name];months=d['月份'].unique();mask=np.isin(DATES.month,months)
        rows.append([name,len(d),np.abs(V[mask]-pred[mask]).mean(),d['紧急购电_kWh'].sum(),d['总费用_元'].sum(),int((d['紧急购电_kWh']>1e-6).sum())])
    pd.DataFrame(rows,columns=['季节','天数','光伏MAE_kW','紧急购电_kWh','总费用_元','紧急购电天数']).to_csv(out/'季节预测与运行评价.csv',index=False,encoding='utf-8-sig')
    assert abs(sum(r[4] for r in rows)-daily['总费用_元'].sum())<1e-6
    assert abs(sum(r[3] for r in rows)-daily['紧急购电_kWh'].sum())<1e-6

def check_causality_and_settlement():
    # Hand-reconciled cancellation, increase and emergency examples at p=1.
    assert sum(settle(100,60,0,1))==80
    assert sum(settle(100,120,0,1))==130
    assert sum(settle(100,60,10,1))==130
    L,V,P,F,fixed=load_data();base=get_cache()
    for day in [78,171,265,354]:
        ll=L.copy();vv=V.copy();pp=P.copy()
        ll[day:]*=1.17;vv[day:]*=.31;pp[day:]*=1.39
        alt,*_=compute_forecasts(ll,vv,pp,F)
        for key in ['load','pv','price']:
            assert np.allclose(base[key][day],alt[key][day],atol=1e-8),f'{key}使用未来实测'
        # The 00-hour attachment forecast may use only the preceding day's final observation.
        assert np.allclose(base['hybrid'][day,0],alt['hybrid'][day,0],atol=1e-8)
        args=dict(start=day,stop=day+1,store=False)
        _,_,a=run_case('Q2核验','问题二结果',**args,forecast_override=base)
        _,_,b=run_case('Q2核验','问题二结果',**args,data_override=(ll,vv,pp,F,fixed),forecast_override=alt)
        assert np.allclose(a['00计划购电_kWh'],b['00计划购电_kWh'],atol=1e-7),'日前计划受当日实际值影响'
    print('因果扰动检验通过：四季四日的未来负载/光伏/电价改变，零时预测及购电计划保持不变。')
    print('结算边界检验通过：100降至60收费80；100增至120收费130；额外紧急10再收费50。')

def draw_figures():
    L,V,P,F,fixed=load_data();cache=get_cache()
    prediction_density(L,V,cache);cumulative_gap();schedule_panels('Q2',10);reserve_original();error_raincloud()

if __name__=='__main__':
    if '--figures-only' in sys.argv or '--figure-only' in sys.argv:draw_figures()
    elif '--export-only' in sys.argv:export_result('Q2')
    elif '--check' in sys.argv:check_causality_and_settlement()
    else:main()
