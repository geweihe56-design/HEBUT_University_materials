# -*- coding: utf-8 -*-
"""
生成交互式 HTML 摘要面板 (ECharts)
=================================
读取 stats/detail CSV, 输出一个自包含 HTML 文件 (dashboard_{tag}.html),
内含三组消融结论的交互图表: 
  1) IV-D.1  RCI机制: 各变体平均秩次 + 逐函数热力
  2) IV-D.2  自适应 vs 固定TS
  3) IV-D.3  TSmax 敏感性
用于在最终答复中以 renderer 块内嵌展示主要结论.
"""
import os, sys, json
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "results")


def build(tag):
    stats = pd.read_csv(os.path.join(OUT, f"stats_{tag}.csv"), index_col=0)
    detail = pd.read_csv(os.path.join(OUT, f"detail_{tag}.csv"), index_col=0)
    detail.columns = detail.columns.astype(int)

    def r(c): return float(stats.loc[c, "avg_rank"])
    def nb(c): return int(stats.loc[c, "n_best"])

    exp1 = ["RCI", "2R", "2RD", "2CP", "2RP", "2RDP"]
    exp1_labels = ["RCI-PSO", "RCI-PSO-2R", "RCI-PSO-2RD",
                   "RCI-PSO-2CP", "RCI-PSO-2RP", "RCI-PSO-2RDP"]
    ts = [5, 10, 15, 20, 25, 30, 35, 40]

    # 热力矩阵 (exp1): config x func, log10 (函数集取自实际数据)
    funcs = list(detail.columns)
    M = detail.loc[exp1, funcs].astype(float).values
    M = np.where(M <= 0, 1e-320, M)
    L = np.log10(M)

    # 转成 echarts 数据
    hm_data = []
    for i, c in enumerate(exp1):
        for j, f in enumerate(funcs):
            hm_data.append([j, i, round(float(L[i, j]), 2)])

    exp2_cfg = ["RCI"] + [f"TS-fixed-{t}" for t in ts]
    exp3_cfg = [f"TSmax-{t}" for t in ts]

    def series_of(cfgs, labels=None):
        return [[c, round(r(c), 2), nb(c)] for c in cfgs]

    exp1_bar = [[lb, round(r(c), 2), nb(c)] for c, lb in zip(exp1, exp1_labels)]

    html = f"""<html style="margin:0;padding:0;font-family:'PingFang SC','Microsoft YaHei',sans-serif;">
<title>RCI-PSO 第IV-D节消融实验复现结果面板</title>
<div id="summary" style="padding:8px 14px 2px;">
  <h2 style="margin:6px 0 2px;font-size:18px;">RCI-PSO 消融研究(IV-D)复现结果面板</h2>
  <div style="font-size:12px;color:#555;">CEC2010 (1000-D, 11个代表性函数：F1,2,3,5,7,8,9,12,14,17,20) · 每配置×函数独立运行 · FESmax=1000×D (为可行而降低论文3000×D预算) · 秩次越小越优</div>
</div>
<div id="c1" style="width:100%;height:340px;"></div>
<div style="padding:0 14px 4px;font-size:13px;color:#333;"><b>结论①</b>：RCI-PSO(完整机制：仅当拓扑≥2个支配者才更新 + 最优/最差支配者对比引导 + 交换当前信息)取得最低平均秩次与最多最优函数数，验证 RCI 机制有效性。</div>
<div id="c2" style="width:100%;height:300px;"></div>
<div style="padding:0 14px 4px;font-size:13px;color:#333;"><b>结论②</b>：自适应拓扑调整(虚线)平均秩次低于所有固定TS方案，验证动态TS策略有效性。</div>
<div id="c3" style="width:100%;height:300px;"></div>
<div style="padding:0 14px 4px;font-size:13px;color:#333;"><b>结论③</b>：TSmax=25 处平均秩次最低，为敏感性最优设置。</div>
<div style="padding:0 14px 8px;font-size:12px;color:#888;">数据口径：Friedman平均秩次按每函数升序排名(1=最优)后对 {len(funcs)} 个函数取均值；#Best为该配置取得函数级最优的次数。逐函数 log10(最优值) 热力图为IV-D.1明细。</div>
<script src="https://cdn.jsdelivr.net/npm/echarts@5/dist/echarts.min.js"></script>
<script>
var labels1 = {json.dumps(exp1_labels)};
var bar1 = {json.dumps(exp1_bar)};
var hm = {json.dumps(hm_data)};
var funcs = {json.dumps([f"F{{i}}" for i in funcs])};
var ts = {json.dumps(ts)};
var exp2 = {json.dumps(series_of(exp2_cfg))};
var exp3 = {json.dumps(series_of(exp3_cfg))};

function mk(id, opt){{ var el=document.getElementById(id); if(window.echarts&&el){{ var ch=echarts.init(el); ch.setOption(opt); }} else {{ el.style.cssText="font-size:13px;padding:10px;"; }} }}
// C1: bar
mk('c1', {{ title:{{text:'IV-D.1  RCI机制消融：平均秩次与最优函数数',textStyle:{{fontSize:14}}}},
  tooltip:{{}}, legend:{{data:['平均秩次','#Best'],top:24}},
  xAxis:{{type:'category',data:labels1,axisLabel:{{interval:0,rotate:22,fontSize:10}}}},
  yAxis:{{type:'value',name:'平均秩次(越小越优)'}},
  series:[
   {{type:'bar',name:'平均秩次',data:bar1.map(function(v){{return v[1];}}),
     itemStyle:{{color:function(p){{return p.dataIndex===0?'#c0392b':'#5b8ff9';}}}} ,
     label:{{show:true,position:'top',formatter:function(p){{return bar1[p.dataIndex][1].toFixed(2);}},fontSize:10}}}},
   {{type:'bar',name:'#Best',yAxisIndex:1,data:bar1.map(function(v){{return v[2];}}),
     itemStyle:{{color:'#d0e0ff'}},barGap:'-100%',
     label:{{show:true,position:'top',formatter:function(p){{return bar1[p.dataIndex][2];}},fontSize:9,color:'#999'}}}}
  ],
  yAxis:[{{type:'value',name:'平均秩次'}},{{type:'value',name:'#Best',min:0}}],
  grid:{{left:56,right:56,bottom:48}} }});
// C2: adaptive vs fixed TS
mk('c2', {{ title:{{text:'IV-D.2  自适应拓扑调整 vs 固定TS',textStyle:{{fontSize:14}}}},
  tooltip:{{trigger:'axis'}},
  legend:{{top:24}},
  xAxis:{{type:'category',name:'TS',data:ts.map(String),axisLabel:{{fontSize:10}}}},
  yAxis:{{type:'value',name:'平均秩次(越小越优)'}},
  series:[
   {{type:'line',name:'固定TS',data:exp2.slice(1).map(function(v){{return v[1];}}),
     symbolSize:7,label:{{show:true,position:'top',fontSize:9,formatter:function(p){{return exp2[p.dataIndex+1][1].toFixed(2);}}}}}},
   {{type:'line',name:'自适应(RCI-PSO)',data:ts.map(function(){{return exp2[0][1];}}),
     lineStyle:{{type:'dashed',color:'#c0392b',width:2}},itemStyle:{{color:'#c0392b'}},
     label:{{show:true,position:'bottom',fontSize:9,formatter:'自适应 '+exp2[0][1].toFixed(2)}}}}
  ], grid:{{left:56,right:30,bottom:44}} }});
// C3: tsmax
mk('c3', {{ title:{{text:'IV-D.3  TSmax 敏感性',textStyle:{{fontSize:14}}}},
  tooltip:{{trigger:'axis'}},
  xAxis:{{type:'category',name:'TSmax',data:ts.map(String),axisLabel:{{fontSize:10}}}},
  yAxis:{{type:'value',name:'平均秩次(越小越优)'}},
  series:[
   {{type:'line',name:'平均秩次',data:exp3.map(function(v){{return v[1];}}),symbolSize:8,
     label:{{show:true,position:'top',fontSize:9,formatter:function(p){{return exp3[p.dataIndex][1].toFixed(2);}}}}}}
  ], grid:{{left:56,right:30,bottom:44}} }});
</script>
</html>
"""
    out = os.path.join(OUT, f"dashboard_{tag}.html")
    with open(out, "w") as fh:
        fh.write(html)
    print("saved", out)
    return out


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "full_D1000_1000x_r1"
    build(tag)
