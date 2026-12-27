import sys
sys.dont_write_bytecode=True
from 问题2 import *
from 问题3 import validate_release_times
from scipy.optimize import linprog

def main():
    selected=validate_release_times(variable_price=True)
    run_case('Q4-2','问题四结果',variable_price=True)
    run_case('Q4-3','问题四结果',variable_price=True,releases=selected)
    run_case('Q4-2无备用','问题四结果',variable_price=True,alpha=None)
    perfect_information_lower_bound();draw_figures()
    if '--no-excel' not in sys.argv:
        export_result('Q4-2');export_result('Q4-3')
def perfect_information_lower_bound():
    L,V,P,F,fixed=load_data();l=L[31:].ravel()*DT;v=V[31:].ravel()*DT;n=len(l)
    g=np.arange(n);c=g+n;d=c+n;s=d+n;E=np.arange(4*n,5*n+1)
    rr=np.r_[g,g,g,g,g+n,g+n,g+n,g+n]
    cc=np.r_[g,c,d,s,E[1:],E[:-1],c,d]
    vv=np.r_[np.ones(n),-np.ones(n),np.ones(n),-np.ones(n),np.ones(n),-np.ones(n),np.full(n,-ETA),np.full(n,1/ETA)]
    a=coo_matrix((vv,(rr,cc)),shape=(2*n,5*n+1)).tocsc();rhs=np.r_[l-v,np.zeros(n)]
    lo=np.zeros(5*n+1);hi=np.full(5*n+1,np.inf);hi[c]=hi[d]=M;hi[s]=v;lo[E]=EMIN;hi[E]=EMAX
    lo[E[[0,-1]]]=hi[E[[0,-1]]]=6000
    rows=[]
    for label,price in [('固定电价',np.tile(fixed,334)),('波动电价',P[31:].ravel())]:
        f=np.zeros(5*n+1);f[g]=price;st=time.perf_counter()
        res=linprog(f,A_eq=a,b_eq=rhs,bounds=np.c_[lo,hi],method='highs',options={'time_limit':300})
        if not res.success:raise RuntimeError(res.message)
        rows.append({'电价口径':label,'完美信息LP下界_元':float(res.fun),'耗时秒':time.perf_counter()-st,
                     '等式残差_kWh':float(np.max(np.abs(a@res.x-rhs))),'连续变量数':5*n+1,
                     '同时充放电时段数':int(((res.x[c]>1e-6)&(res.x[d]>1e-6)).sum())})
        print(rows[-1],flush=True)
    savecsv(pd.DataFrame(rows),ROOT/'问题四结果/处理后的数据表格/全年完美信息松弛下界.csv')
def price_diagnostics(P,cache):
    truth=P[31:];pred=cache['price'][31:];error=pred-truth;dates=DATES[31:]
    fig,ax=plt.subplots(1,2,figsize=(9.4,4.3),gridspec_kw={'width_ratios':[1,1.4]})
    h=ax[0].hexbin(truth.ravel(),pred.ravel(),gridsize=48,mincnt=1,norm=LogNorm(),cmap='YlGnBu')
    hi=max(truth.max(),pred.max())*1.03;ax[0].plot([0,hi],[0,hi],'--',color=COL[3],lw=1)
    ax[0].set(xlim=(0,hi),ylim=(0,hi),xlabel='实测电价 / 元每kWh',ylabel='预测电价 / 元每kWh',title='(a) 全部十分钟价格预测')
    ax[0].text(.04,.94,f'MAE {np.abs(error).mean():.5f}\nn = {error.size:,}',transform=ax[0].transAxes,va='top',fontsize=9)
    values=[error[dates.month==m].ravel() for m in range(2,13)]
    v=ax[1].violinplot(values,positions=range(2,13),widths=.78,showextrema=True,showmedians=True,points=100)
    for body in v['bodies']:body.set(facecolor=COL[0],edgecolor=COL[0],alpha=.32)
    for key in ['cmins','cmaxes','cbars','cmedians']:v[key].set_color(COL[0]);v[key].set_linewidth(.8)
    ax[1].axhline(0,color=COL[3],ls='--',lw=1)
    ax[1].set(xticks=range(2,13),xlabel='月份',ylabel='预测减实测 / 元每kWh',title='(b) 各月有符号预测误差')
    ax[1].grid(axis='y',alpha=.15);ax[1].tick_params(axis='x',labelsize=9)
    fig.subplots_adjust(left=.08,right=.975,top=.88,bottom=.27,wspace=.37)
    cax=fig.add_axes([.09,.12,.30,.027]);cb=fig.colorbar(h,cax=cax,orientation='horizontal');cb.set_label('每格观测数（对数色标）',fontsize=8.5)
    fig.text(.71,.035,'细线：全范围；中线：中位数\n正值表示价格高估，负值表示低估\n评价期：2025年2—12月（334天）',ha='center',fontsize=8.5,linespacing=1.4)
    assert int(h.get_array().sum())==48096
    save_figure(fig,16,'电价预测密度与月度残差小提琴')
def cost_waterfall():
    fig,ax=plt.subplots(1,2,figsize=(9.5,4.7),sharey=True);records=[];levels=[0.]
    labels=['最终计划费\n变化','增减量\n附加费用','紧急费用\n变化','净费用\n变化']
    for a,base,new,title in zip(ax,['Q2','Q4-2'],['Q3','Q4-3'],['(a) 固定电价  Q2 → Q3','(b) 波动电价  Q4-2 → Q4-3']):
        b=read_case(base);n=read_case(new);cols=['计划费用_元','调整费用_元','紧急费用_元']
        delta=np.array([n[c].sum()-b[c].sum() for c in cols])/1e4;net=(n['总费用_元'].sum()-b['总费用_元'].sum())/1e4
        assert abs(delta.sum()-net)<1e-6
        level=0.
        for i,d in enumerate(delta):
            nxt=level+d;color=COL[1] if d>0 else COL[2]
            a.bar(i,abs(d),bottom=min(level,nxt),width=.60,color=color,alpha=.9)
            a.text(i,max(level,nxt)+1.5 if d>0 else min(level,nxt)-1.5,f'{d:+.2f}',ha='center',va='bottom' if d>0 else 'top',fontsize=10)
            if i<2:a.plot([i+.3,i+.7],[nxt,nxt],color='#8C9AA4',lw=.9,ls='--')
            records.append([base,new,cols[i],d]);level=nxt;levels.append(level)
        a.bar(3,abs(net),bottom=min(0,net),color=COL[0],width=.60)
        a.text(3,net-1.5,f'{net:+.2f}',ha='center',va='top',fontsize=10,color=COL[0])
        a.axhline(0,color='#7C8B95',lw=.9);a.set(xticks=range(4),xticklabels=labels)
        a.set_title(title,loc='left',fontsize=11,pad=38);a.grid(axis='y',alpha=.15);a.set_axisbelow(True);a.tick_params(axis='x',labelsize=9)
        a.text(.5,1.025,f'总费用 {b["总费用_元"].sum()/1e4:.2f} → {n["总费用_元"].sum()/1e4:.2f} 万元',transform=a.transAxes,ha='center',fontsize=9)
        records.append([base,new,'净费用变化',net])
    span=max(levels)-min(levels);ax[0].set_ylim(min(levels)-.13*span,max(levels)+.16*span)
    ax[0].set_ylabel('相对基准的费用变化 / 万元')
    fig.subplots_adjust(left=.085,right=.985,top=.79,bottom=.20,wspace=.19)
    shared_legend(fig,[Patch(color=COL[1],label='费用增加'),Patch(color=COL[2],label='费用减少'),Patch(color=COL[0],label='最终净变化')],3)
    fig.text(.5,-.04,'评价期：2025年2—12月（334天）',ha='center',fontsize=8.5)
    save_figure(fig,17,'日内调整费用变化瀑布图')

def draw_figures():
    L,V,P,F,fixed=load_data();cache=get_cache()
    price_diagnostics(P,cache);cost_waterfall();schedule_panels('Q4-2',18);schedule_panels('Q4-3',19)

if __name__=='__main__':
    if '--figures-only' in sys.argv:draw_figures()
    elif '--export-only' in sys.argv:export_result('Q4-2');export_result('Q4-3')
    else:main()
