import sys
sys.dont_write_bytecode=True
from 问题2 import *
from itertools import combinations

def validate_release_times(variable_price=False):
    rows=[];case='Q4-3验证' if variable_price else 'Q3验证'
    for count in range(4):
        for releases in combinations([6,12,18],count):
            ss,_,_=run_case(case,'问题三结果',variable_price=variable_price,releases=releases,store=False,start=14,stop=31)
            rows.append({'方案':case,'启用预报':'00'+''.join(f'+{h:02d}' for h in releases),'总费用_元':ss['总费用_元']})
    folder='问题四结果' if variable_price else '问题三结果'
    savecsv(pd.DataFrame(rows),ROOT/folder/'处理后的数据表格/一月预报时刻验证.csv')
    return tuple(int(x) for x in min(rows,key=lambda z:z['总费用_元'])['启用预报'].split('+')[1:])

def main():
    selected=validate_release_times();summary=[];days=[]
    for count in range(4):
        for releases in combinations([6,12,18],count):
            name='Q3' if releases==selected else 'Q3时刻'+('_'.join(map(str,releases)) if releases else '仅00')
            # Only retain full traces for the selected model; all eight daily comparisons remain useful.
            s,d,a=run_case(name,'问题三结果',releases=releases,store=releases==selected)
            s['启用预报']='00'+''.join(f'+{h:02d}' for h in releases)
            s['主模型']=releases==selected;summary.append(s);d['方案']=s['启用预报'];days.append(d)
    savecsv(pd.DataFrame(summary),ROOT/'问题三结果/处理后的数据表格/预报时刻消融.csv')
    savecsv(pd.concat(days),ROOT/'问题三结果/处理后的数据表格/预报时刻每日费用.csv')
    bootstrap_comparison();draw_figures()
    if '--no-excel' not in sys.argv:export_result('Q3')
def legend(fig,axs,ncol=3):
    hs=[];ls=[]
    for ax in np.ravel(axs):
        h,l=ax.get_legend_handles_labels()
        for a,b in zip(h,l):
            if b not in ls:hs.append(a);ls.append(b)
    if ls:fig.legend(hs,ls,loc='lower center',bbox_to_anchor=(.5,0),ncol=ncol,frameon=False)
def forecast_original():
    COL=['#245C87','#D88932','#329281','#AF4E58']
    L,V,P,F,fixed=load_data();cache=get_cache()
    fig,ax=plt.subplots(2,2,figsize=(8,4.6),sharex=True,sharey=True)
    for a,date in zip(ax.ravel(),SPECIAL):
        i=int(np.where(DATES==pd.Timestamp(date))[0][0]);x=np.arange(1,145)/6
        a.plot(x,V[i],color='#333333',lw=1,label='实际光伏')
        a.plot(x,cache['hybrid'][i,0],color=COL[0],lw=.9,label='00时融合预报')
        a.plot(x[72:],cache['hybrid'][i,2,72:],color=COL[1],lw=.9,label='12时融合预报')
        a.set_title(date);a.grid(alpha=.18);a.set_xticks([0,6,12,18,24])
    for a in ax[-1]:a.set_xlabel('时刻 / h')
    for a in ax[:,0]:a.set_ylabel('光伏功率 / kW')
    fig.subplots_adjust(bottom=.18,hspace=.32,wspace=.12);legend(fig,ax)
    save_figure(fig,13,'指定日期光伏预报')
def release_comparison():
    df=pd.read_csv(ROOT/'问题三结果/处理后的数据表格/预报时刻消融.csv');base=df[df['启用预报']=='00'].iloc[0]
    saving=(base['总费用_元']-df['总费用_元'])/1e4;urgent=df['紧急购电_kWh']/1e4;y=np.arange(len(df))
    fig,ax=plt.subplots(1,3,figsize=(9.6,4.7),sharey=True,gridspec_kw={'width_ratios':[1.1,2,1.8]})
    for i,r in df.iterrows():
        used={int(x) for x in r['启用预报'].split('+')}
        for j,h in enumerate([0,6,12,18]):ax[0].scatter(j,i,s=65,facecolor=COL[0] if h in used else 'white',edgecolor=COL[0] if h in used else '#BCC5CB',lw=1)
    ax[0].set(xticks=range(4),xticklabels=['00','06','12','18'],yticks=y,yticklabels=[f'方案{i+1}' for i in range(8)],xlabel='启用的预报时刻',title='(a) 预报组合')
    ax[0].set_xlim(-.55,3.55);ax[0].spines['bottom'].set_visible(False)
    selected=int(np.flatnonzero(df['主模型'].astype(bool))[0])
    for i in range(len(df)):
        color=COL[2] if i==selected else COL[0]
        ax[1].plot([0,saving.iloc[i]],[i,i],color='#BECAD1',lw=2);ax[1].scatter(saving.iloc[i],i,s=55,color=color,zorder=3)
        ax[1].annotate(f'{saving.iloc[i]:.2f}',(saving.iloc[i],i),xytext=(6 if saving.iloc[i]>=0 else -6,0),textcoords='offset points',ha='left' if saving.iloc[i]>=0 else 'right',va='center',fontsize=9)
        ax[2].barh(i,urgent.iloc[i],height=.42,color=color,alpha=.65)
        ax[2].annotate(f'{urgent.iloc[i]:.3f}',(urgent.iloc[i],i),xytext=(5,0),textcoords='offset points',va='center',fontsize=9)
    ax[1].set(xlim=(min(-1,float(saving.min())*1.25),max(1,float(saving.max())*1.28)),xlabel='相对仅00时节约 / 万元',title='(b) 净费用改善');ax[2].set(xlim=(0,max(urgent)*1.30),xlabel='紧急购电量 / 万kWh',title='(c) 仍需紧急购电')
    ax[0].invert_yaxis();ax[1].axvline(0,color='#9AA7AE',lw=.8)
    for a in ax[1:]:a.grid(axis='x',alpha=.15);a.set_axisbelow(True)
    fig.subplots_adjust(left=.09,right=.97,top=.89,bottom=.20,wspace=.25)
    shared_legend(fig,[Line2D([0],[0],marker='o',color='none',markerfacecolor=COL[0],markeredgecolor=COL[0],label='启用预报'),Line2D([0],[0],marker='o',color='none',markerfacecolor='white',markeredgecolor='#BCC5CB',label='不启用预报'),Patch(color=COL[2],label='1月验证选定的主模型')],3)
    fig.text(.5,-.04,'评价期：2025年2—12月；基准为仅启用00时的同模型；负节约表示费用增加',ha='center',fontsize=8.5)
    save_figure(fig,14,'预报组合矩阵与费用改善')
def bootstrap_comparison():
    a=pd.read_csv(ROOT/'问题三结果/处理后的数据表格/预报时刻每日费用.csv').pivot(index='日期',columns='方案',values='总费用_元')
    rng=np.random.default_rng(20260911);comp=[]
    for base in ['00','00+18']:
        diff=(a[base]-a['00+06+12+18']).to_numpy();N=len(diff);boot=[]
        for _ in range(2000):
            ix=(rng.integers(0,N,size=int(np.ceil(N/7)))[:,None]+np.arange(7))%N
            boot.append(diff[ix.ravel()[:N]].sum())
        comp.append({'对照预报':base,'全时刻节约_元':float(diff.sum()),'周区块重抽样下限_元':float(np.quantile(boot,.025)),
                     '周区块重抽样上限_元':float(np.quantile(boot,.975)),'次数':2000,'区块天数':7,'随机种子':20260911})
    savecsv(pd.DataFrame(comp),ROOT/'问题三结果/处理后的数据表格/预报收益重抽样检验.csv')

def draw_figures():
    forecast_original();release_comparison();schedule_panels('Q3',15)

if __name__=='__main__':
    if '--figures-only' in sys.argv:draw_figures()
    elif '--export-only' in sys.argv:export_result('Q3')
    else:main()
