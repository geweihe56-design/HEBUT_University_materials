from __future__ import annotations
from pathlib import Path
import sys, os, json, hashlib, subprocess
sys.dont_write_bytecode=True
ROOT=BASE=Path(__file__).resolve().parent
PROJECT=ROOT.parent
SOURCE=PROJECT/'题目及原始数据/附件'
PREP=ROOT/'问题一结果/处理后的数据表格'
FIG=ROOT/'问题一结果/图表'
DATA=PREP
SOL=ROOT/'问题一结果/求解结果'
DT_H=1/6
from datetime import datetime, time
from dataclasses import dataclass, asdict, replace
from time import perf_counter
import numpy as np
import pandas as pd
import openpyxl
import scipy
from scipy.optimize import milp, linprog, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
COL=['#28658A','#D38438','#328779','#AA5261'];INK='#304553'
FOLDERS={'Q2':'问题二结果','Q3':'问题三结果','Q4-2':'问题四结果','Q4-3':'问题四结果'}
def configure():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import font_manager, pyplot as plt
    for name in ['msyh.ttc', 'times.ttf']:
        p = Path('C:/Windows/Fonts') / name
        if p.exists():
            font_manager.fontManager.addfont(str(p))
    plt.rcParams.update({'font.family':['Times New Roman','Microsoft YaHei'],
        'axes.unicode_minus':False, 'font.size':11, 'axes.titlesize':12,
        'axes.labelsize':11, 'xtick.labelsize':10, 'ytick.labelsize':10,
        'legend.fontsize':10, 'axes.spines.top':False, 'axes.spines.right':False,
        'savefig.dpi':300, 'figure.facecolor':'white', 'axes.facecolor':'white'})
    return plt

plt=configure()

def figure_folder(num):
    return ROOT/('问题一结果' if num<=7 else '问题二结果' if num<=12 else '问题三结果' if num<=15 else '问题四结果')

def save_figure(fig,num,title):
    import matplotlib.pyplot as plt
    folder=figure_folder(num)/'图表';folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'图{num:02d}_{title}.png'
    fig.savefig(path,dpi=300,bbox_inches='tight',pad_inches=.16)
    plt.close(fig)
    print('已生成',path.name,flush=True)


# 四个年度方案共用的输入仅保存一次；逐段策略按日期和时段关联这些数据。
SHARED_TRACE_INPUTS=['实际负载_kW','实际光伏_kW','实际电价','日前负载预测_kW','日前光伏预测_kW','日前电价预测']
DERIVED_TRACE_FIELDS=['上调_kWh','下调_kWh','计划费用_元','调整费用_元','紧急费用_元','总费用_元']

def read_case(name,suffix='每日汇总'):
    frame=pd.read_csv(ROOT/FOLDERS[name]/'处理后的数据表格'/f'{name}_{suffix}.csv')
    if suffix!='逐10分钟策略与实绩' or '实际负载_kW' in frame:return frame
    keys=['日期','时段序号']
    actual=pd.read_csv(PREP/'全年实际数据标准化.csv')
    actual=actual[keys+['小区负载_kW','光伏实际_kW','电价_元每kWh']].rename(
        columns={'小区负载_kW':'实际负载_kW','光伏实际_kW':'实际光伏_kW','电价_元每kWh':'实际电价'})
    forecast=pd.read_csv(ROOT/'问题二结果/处理后的数据表格/日前因果预测.csv').rename(
        columns={'load':'日前负载预测_kW','pv':'日前光伏预测_kW','price':'日前电价预测'})
    if name in ('Q3','Q4-3'):
        published=pd.read_csv(ROOT/'问题二结果/处理后的数据表格/光伏分时发布预报.csv')
        published=published.loc[published['发布小时']==0,keys+['融合预报_kW']]
        forecast=forecast.drop(columns='日前光伏预测_kW').merge(
            published.rename(columns={'融合预报_kW':'日前光伏预测_kW'}),on=keys,validate='one_to_one')
    frame=frame.merge(actual,on=keys,how='left',validate='one_to_one').merge(
        forecast,on=keys,how='left',validate='one_to_one')
    if name in ('Q2','Q3'):
        fixed=pd.read_csv(PREP/'问题一标准化输入.csv')['电价'].to_numpy()
        frame['实际电价']=fixed[frame['时段序号'].to_numpy(dtype=int)-1]
        frame['日前电价预测']=frame['实际电价']
    else:frame['日前电价预测']=frame['日前电价预测'].clip(lower=.0001)
    assert frame[SHARED_TRACE_INPUTS].notna().all().all()
    if '总费用_元' not in frame:
        frame['上调_kWh']=(frame['最终调整购电_kWh']-frame['00计划购电_kWh']).clip(lower=0)
        frame['下调_kWh']=(frame['00计划购电_kWh']-frame['最终调整购电_kWh']).clip(lower=0)
        frame['计划费用_元']=frame['最终调整购电_kWh']*frame['实际电价']
        frame['调整费用_元']=.5*(frame['上调_kWh']+frame['下调_kWh'])*frame['实际电价']
        frame['紧急费用_元']=5*frame['紧急购电_kWh']*frame['实际电价']
        frame['总费用_元']=frame['计划费用_元']+frame['调整费用_元']+frame['紧急费用_元']
    return frame
def shared_legend(fig,handles,ncol=3,y=.01):
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,y),ncol=ncol,frameon=False,fontsize=9.5)

EXCEL_JS=r"""
import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
const chunks=[];for await(const chunk of process.stdin)chunks.push(chunk);
const d=JSON.parse(Buffer.concat(chunks).toString('utf8'));
const require=createRequire(path.join(d.deps,'node','runtime.mjs'));
const {FileBlob,SpreadsheetFile}=await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const wb=await SpreadsheetFile.importXlsx(await FileBlob.load(d.input));
const previews=[];
if(d.file==='result1.xlsx'){
  const p=wb.worksheets.getItem('计划购电量'),b=wb.worksheets.getItem('充放电量');
  p.getRange('A2:B145').values=d.plan;
  b.getRange('A2:C7').values=d.blocks;
  b.getRange('D2:E3').values=[['0:00',d.initial],['24:00',d.terminal]];
  p.getRange('B2:B145').setNumberFormat('0.000000');
  b.getRange('B2:C7').setNumberFormat('0.000000');b.getRange('E2:E3').setNumberFormat('0.000000');
  previews.push(['计划购电量','A1:B12'],['充放电量','A1:E7']);
}else{
  const date=s=>(Date.parse(s+'T00:00:00Z')-Date.UTC(1899,11,30))/86400000;
  for(const [name,key,cols] of [['计划购电量','plan',147],...(d.adjust?[['调整购电量','adjust',147]]:[]),['充放电量','blocks',6],['紧急购电量','urgent',3]]){
    const sh=wb.worksheets.getItem(name),last=cols===147?'EQ':cols===6?'F':'C';
    const header=cols===147?['日期\\时间',...d.labels,'全天购电量','全天购电费']:cols===6?['日期','时间段','充电量','放电量','时刻','储电量']:['日期','购电时间段','购电量'];
    const body=d[key].map(r=>[date(r[0]),...r.slice(1)]),end=body.length+1;
    sh.getUsedRange().clear({applyTo:'contents'});
    sh.getRange(`A1:${last}${end}`).values=[header,...body];
    if(end>1){sh.getRange(`A2:A${end}`).setNumberFormat('yyyy-mm-dd');
      if(cols===147){sh.getRange(`B2:EQ${end}`).setNumberFormat('0.000000');sh.getRange(`EP2:EP${end}`).formulas=body.map((_,i)=>[`=SUM(B${i+2}:EO${i+2})`]);}
      else if(cols===6){sh.getRange(`C2:D${end}`).setNumberFormat('0.000000');sh.getRange(`F2:F${end}`).setNumberFormat('0.000000');}
      else sh.getRange(`C2:C${end}`).setNumberFormat('0.000000');
    }
    // Only extend the established result-template style to the updated data region.
    sh.getRange(`A1:${last}${end}`).format.font={name:'Microsoft YaHei',size:11};
    sh.getRange(`A1:${last}${end}`).format.rowHeight=24;
    sh.getRange(`A1:${last}${end}`).format.verticalAlignment='center';
    sh.getRange(`A1:A${end}`).format.columnWidth=17;
    sh.getRange(`B1:${last}${end}`).format.columnWidth=cols===3?24:19;
    previews.push([name,cols===147?'A1:E7':cols===6?'A1:F13':'A1:C10']);
  }
}
wb.recalculate();
console.log((await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#NUM!|#SPILL!',options:{useRegex:true,maxResults:10},maxChars:800})).ndjson);
if(d.preview){await fs.mkdir(d.preview,{recursive:true});for(const [name,range] of previews){const b=await wb.render({sheetName:name,range,scale:1.2,format:'png'});await fs.writeFile(path.join(d.preview,d.file+'_'+name+'.png'),new Uint8Array(await b.arrayBuffer()));}}
await(await SpreadsheetFile.exportXlsx(wb)).save(d.output);
await fs.rm(d.output+'.inspect.ndjson',{force:true});
console.log('已保存 '+d.file);
"""

def export_result(name):
    deps=Path(os.environ.get('CODEX_WORKSPACE_DEPENDENCIES',str(Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies')))
    node=deps/'node/bin/node.exe'
    file={'Q1':'result1.xlsx','Q2':'result2.xlsx','Q3':'result3.xlsx','Q4-2':'result4-2.xlsx','Q4-3':'result4-3.xlsx'}[name]
    if name=='Q1':
        a=pd.read_csv(SOL/'完整调度策略.csv');b=pd.read_csv(SOL/'表2四小时充放电量.csv')
        payload={'plan':a[['时间段','购电量_kWh']].values.tolist(),'blocks':b.values.tolist(),'initial':float(a['期初储电量_kWh'].iloc[0]),'terminal':float(a['期末储电量_kWh'].iloc[-1])}
    else:
        a=read_case(name,'逐10分钟策略与实绩');b=read_case(name,'四小时充放电');u=read_case(name,'紧急购电事件')
        plan=[];adjust=[]
        for day,g in a.groupby('日期',sort=False):
            total=float(g['总费用_元'].sum())
            plan.append([day,*g['00计划购电_kWh'].tolist(),float(g['00计划购电_kWh'].sum()),total])
            adjust.append([day,*g['最终调整购电_kWh'].tolist(),float(g['最终调整购电_kWh'].sum()),total])
        payload={'plan':plan,'adjust':adjust if name in ('Q3','Q4-3') else None,'blocks':b.astype(object).where(b.notna(),None).values.tolist(),'urgent':u.values.tolist(),'labels':a[a['日期']==a['日期'].iloc[0]]['时间段'].tolist()}
    payload.update(file=file,deps=str(deps),input=str(ROOT/file if (ROOT/file).exists() else SOURCE/'附件5'/file),output=str(ROOT/file),preview=os.environ.get('MICROGRID_PREVIEW_DIR'))
    if node.exists() and (deps/'node/node_modules/@oai/artifact-tool').exists():
        subprocess.run([str(node),'--input-type=module','-e',EXCEL_JS],input=json.dumps(payload,ensure_ascii=False,allow_nan=False),text=True,encoding='utf-8',check=True,cwd=ROOT)
    else:
        export_result_portable(payload)
def export_result_portable(payload):
    from copy import copy
    from zipfile import ZipFile, ZIP_DEFLATED
    from xml.etree import ElementTree as ET
    wb=openpyxl.load_workbook(payload['input'])
    totals={}
    if payload['file']=='result1.xlsx':
        sh=wb['计划购电量']
        for row,values in enumerate(payload['plan'],2):
            for col,value in enumerate(values,1):sh.cell(row,col,value)
            sh.cell(row,2).number_format='0.000000'
        sh=wb['充放电量']
        for row,values in enumerate(payload['blocks'],2):
            for col,value in enumerate(values,1):sh.cell(row,col,value)
            for col in [2,3]:sh.cell(row,col).number_format='0.000000'
        for row,values in enumerate([['0:00',payload['initial']],['24:00',payload['terminal']]],2):
            for col,value in enumerate(values,4):sh.cell(row,col,value)
            sh.cell(row,5).number_format='0.000000'
    else:
        specs=[('计划购电量','plan',147)]
        if payload['adjust'] is not None:specs.append(('调整购电量','adjust',147))
        specs.extend([('充放电量','blocks',6),('紧急购电量','urgent',3)])
        for name,key,cols in specs:
            sh=wb[name]
            for row in sh:
                for cell in row:cell.value=None
            header=(['日期\\时间',*payload['labels'],'全天购电量','全天购电费'] if cols==147 else
                    ['日期','时间段','充电量','放电量','时刻','储电量'] if cols==6 else ['日期','购电时间段','购电量'])
            for col,value in enumerate(header,1):sh.cell(1,col,value)
            for row,values in enumerate(payload[key],2):
                values=[datetime.strptime(values[0],'%Y-%m-%d'),*values[1:]]
                for col,value in enumerate(values,1):
                    cell=sh.cell(row,col)
                    template=sh.cell(2,col)
                    if row>2 and template.has_style:cell._style=copy(template._style)
                    cell.value=value
                    if col==1:cell.number_format='yyyy-mm-dd'
                    elif (cols==147 or cols==3 and col==3 or cols==6 and col in (3,4,6)):
                        cell.number_format='0.000000'
                if cols==147:
                    sh.cell(row,146,f'=SUM(B{row}:EO{row})')
                    totals.setdefault(wb.sheetnames.index(name)+1,{})[f'EP{row}']=sum(values[1:145])
            sh.freeze_panes='B2'
    wb.save(payload['output']);wb.close()
    # 写入SUM公式的缓存，确保data_only读取与Excel显示均有完整日合计。
    if totals:
        ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
        with ZipFile(payload['output']) as z:parts=[(i,z.read(i.filename)) for i in z.infolist()]
        for i,(info,data) in enumerate(parts):
            for sheet,values in totals.items():
                if info.filename==f'xl/worksheets/sheet{sheet}.xml':
                    xml=ET.fromstring(data)
                    for c in xml.findall('.//s:c',ns):
                        if c.attrib.get('r') in values:
                            v=c.find('s:v',ns)
                            if v is None:v=ET.SubElement(c,'{'+ns['s']+'}v')
                            v.text=repr(float(values[c.attrib['r']]))
                    parts[i]=(info,ET.tostring(xml,encoding='utf-8',xml_declaration=True))
        with ZipFile(payload['output'],'w',ZIP_DEFLATED) as z:
            for info,data in parts:z.writestr(info,data)
    print('已按原模板离线导出',payload['file'],flush=True)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def minute(v):
    if isinstance(v, (time, datetime)):
        return v.hour * 60 + v.minute
    s = str(v).strip()
    day = 1440 if '+1' in s else 0
    h, m = s.replace('+1', '').split(':')[:2]
    return day + int(h) * 60 + int(m)

def hhmm(m):
    return f'{int(m)//60:02d}:{int(m)%60:02d}'

def read_sheet(p, sheet):
    w = openpyxl.load_workbook(p, read_only=True, data_only=False)
    rows = list(w[sheet].values)
    w.close()
    return rows

def numeric_audit(rows, p, sheet, row_start, col_start, issues):
    a = np.full((len(rows)-row_start, len(rows[0])-col_start), np.nan)
    blank = nonnumeric = negative = zero = 0
    for i, row in enumerate(rows[row_start:]):
        for j, v in enumerate(row[col_start:]):
            kind = None
            if v is None or (isinstance(v, str) and not v.strip()):
                blank += 1
                kind = '数值缺失'
            elif isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
                nonnumeric += 1
                kind = '非有限数值或非数值'
            else:
                a[i, j] = float(v)
                negative += v < 0
                zero += v == 0
                if v < 0:
                    kind = '负值待核验'
            if kind:
                issues.append({'文件':p.name, '工作表':sheet,
                    '单元格':f'{openpyxl.utils.get_column_letter(j+col_start+1)}{i+row_start+1}',
                    '类型':kind, '原值':str(v)})
    finite = a[np.isfinite(a)]
    stats = {'文件':p.name, '工作表':sheet, '数值单元格':int(a.size),
             '缺失数':int(blank), '非数值数':int(nonnumeric), '负值数':int(negative),
             '零值数':int(zero), '最小值':float(finite.min()) if finite.size else None,
             '最大值':float(finite.max()) if finite.size else None}
    if finite.size:
        q25, q50, q75 = np.quantile(finite, [.25, .5, .75])
        iqr = q75 - q25
        stats.update({'中位数': float(q50), 'Q1': float(q25), 'Q3': float(q75),
            'IQR围栏外点数_仅标记不删': int(((finite < q25-1.5*iqr) | (finite > q75+1.5*iqr)).sum())})
    return a, stats

def audit_and_prepare():
    PREP.mkdir(parents=True, exist_ok=True)
    if not all((SOURCE/name).is_file() for name in ['附件1.xlsx','附件2.xlsx','附件3.xlsx','附件4.xlsx']):
        q1=pd.read_csv(PREP/'问题一标准化输入.csv')
        merged=pd.read_csv(PREP/'全年实际数据标准化.csv')
        fc=pd.read_csv(PREP/'光伏预报标准化.csv')
        assert len(q1)==144 and len(merged)==365*144 and len(fc)==365*4*24
        assert np.array_equal(q1['结束分钟'].to_numpy(),np.arange(10,1441,10))
        assert not merged.duplicated(['日期','时段序号']).any()
        assert pd.DatetimeIndex(pd.to_datetime(merged['日期'].drop_duplicates())).equals(pd.date_range('2025-01-01','2025-12-31'))
        assert np.array_equal(merged['结束分钟'].to_numpy(),np.tile(np.arange(10,1441,10),365))
        for frame,columns in [(q1,['电价','小区负载','光伏发电预测功率']),
                              (merged,['小区负载_kW','光伏实际_kW','电价_元每kWh']),
                              (fc,['光伏预报_kW'])]:
            values=frame[columns].to_numpy(dtype=float)
            assert np.isfinite(values).all() and (values>=0).all()
        print('使用提交附件内的标准化输入；已核验完整时标、数值和全年覆盖。')
        return q1,merged,fc,{'输入来源':'附件内标准化CSV','原始文件审查':'沿用数值质量统计及时间标签映射'}
    files = [PROJECT/'README.md', PROJECT/'生图优先级.xlsx',
             *sorted((PROJECT/'题目及原始数据').rglob('*'))]
    files = [p for p in files if p.is_file()]
    hashes = {str(p.relative_to(PROJECT)):digest(p) for p in files}
    inventory, summaries, issues, keys, template_notes = [], [], [], [], []
    for p in sorted(SOURCE.rglob('*.xlsx')):
        w = openpyxl.load_workbook(p, read_only=False, data_only=False)
        for s in w:
            data = list(s.values)
            inventory.append({'文件':str(p.relative_to(PROJECT)), '工作表':s.title,
                '行数':s.max_row, '列数':s.max_column,
                '非空单元格':sum(v is not None and v != '' for row in data for v in row),
                '公式数':sum(c.data_type == 'f' for row in s for c in row),
                '错误单元格数':sum(c.data_type == 'e' for row in s for c in row),
                '隐藏':s.sheet_state, '合并区域':str(s.merged_cells)})
            if p.parent.name == '附件5':
                if s.title in ('计划购电量', '调整购电量'):
                    labels = [r[0] for r in data[1:]] if p.name == 'result1.xlsx' else list(data[0][1:145])
                    template_notes.append({'文件':p.name, '工作表':s.title,
                        '位置':'A2:A145' if p.name=='result1.xlsx' else 'B1:EO1',
                        '类型':'时间段整体后移10分钟', '原始首段':str(labels[0]), '原始末段':str(labels[-1]),
                        '建议':'求解以当天00:00至24:00的144段为准；正式输出副本统一标签并保留映射，不改原模板'})
                if s.title in ('充放电量','紧急购电量') and p.name != 'result1.xlsx':
                    literal_examples = [(i+1,str(r[0])) for i,r in enumerate(data) if r[0] not in (None,'')]
                    template_notes.append({'文件':p.name, '工作表':s.title, '位置':f'A2:A{s.max_row}',
                        '类型':'示例布局需扩展', '原始首段':str(literal_examples[:3]), '原始末段':str(literal_examples[-2:]),
                        '建议':'模板空格及省略号为待填输出；按334天和实际紧急购电段扩展，不能计入输入数据缺失'})
        w.close()

    p = SOURCE/'附件1.xlsx'
    rows = read_sheet(p,'Sheet1')
    t = np.array([minute(r[0]) for r in rows[1:]])
    keys.append({'对象':'附件1时间', '记录数':len(t), '重复数':len(t)-len(set(t)),
                 '网格正确':bool(np.array_equal(t, np.arange(10,1441,10)))})
    assert np.array_equal(t,np.arange(10,1441,10)), '附件1必须覆盖144个右端点'
    q1 = pd.DataFrame({'时段序号':np.arange(1,len(t)+1), '原始时间标签':[str(r[0]) for r in rows[1:]],
                       '开始分钟':t-10, '结束分钟':t,
                       '时间段':[hhmm(v-10)+'-'+hhmm(v) for v in t]})
    for j,name in enumerate(['电价','小区负载','光伏发电预测功率'],start=1):
        subset = [[rows[0][j]], *[[r[j]] for r in rows[1:]]]
        a, st = numeric_audit(subset,p,f'Sheet1/{name}',1,0,issues)
        # numeric_audit局部列的定位转换回原工作表列。
        for issue in issues:
            if issue['工作表']==f'Sheet1/{name}':
                issue['单元格']=openpyxl.utils.get_column_letter(j+1)+issue['单元格'][1:]
        summaries.append(st)
        q1[name]=a.ravel()
    q1['净负荷_kW']=q1['小区负载']-q1['光伏发电预测功率']
    q1['负载电量_kWh']=q1['小区负载']*DT_H
    q1['预测光伏电量_kWh']=q1['光伏发电预测功率']*DT_H
    q1['源文件']='附件1.xlsx'
    q1['源Excel行']=np.arange(2,len(q1)+2)
    q1.to_csv(PREP/'问题一标准化输入.csv',index=False,encoding='utf-8-sig')

    annual = []
    annual_arrays = {}
    for file,sheet,name in [('附件2.xlsx','小区负载','小区负载_kW'),
                             ('附件2.xlsx','光伏发电实际功率','光伏实际_kW'),
                             ('附件4.xlsx','Sheet1','电价_元每kWh')]:
        p=SOURCE/file
        rows=read_sheet(p,sheet)
        a,st=numeric_audit(rows,p,sheet,1,1,issues)
        summaries.append(st)
        dates=pd.to_datetime([r[0] for r in rows[1:]])
        tm=np.array([minute(v) for v in rows[0][1:]])
        keys.append({'对象':file+'/'+sheet,'记录数':len(dates),'重复数':int(dates.duplicated().sum()),
            '网格正确':bool(np.array_equal(tm,np.arange(10,1441,10))),
            '日期完整':bool(dates.equals(pd.date_range('2025-01-01','2025-12-31'))),
            '重复全天曲线数':int(pd.DataFrame(a).duplicated().sum())})
        frame=pd.DataFrame({'日期':np.repeat(dates,a.shape[1]), '结束分钟':np.tile(tm,a.shape[0]), name:a.ravel()})
        frame['日期']=frame['日期'].dt.strftime('%Y-%m-%d')
        annual.append(frame)
        annual_arrays[name]=a
    merged=annual[0].merge(annual[1],on=['日期','结束分钟'],validate='one_to_one').merge(annual[2],on=['日期','结束分钟'],validate='one_to_one')
    merged['开始分钟']=merged['结束分钟']-10
    merged['时段序号']=merged['结束分钟']//10
    merged['源Excel行']=np.repeat(np.arange(2,367),144)
    merged['源Excel列']=[openpyxl.utils.get_column_letter(x+1) for x in merged['时段序号']]
    merged.to_csv(PREP/'全年实际数据标准化.csv',index=False,encoding='utf-8-sig')

    p=SOURCE/'附件3.xlsx'
    rows=read_sheet(p,'Sheet1')
    a,st=numeric_audit(rows,p,'Sheet1',1,2,issues)
    summaries.append(st)
    raw_dates=[r[0] for r in rows[1:]]
    d=pd.Series(raw_dates).replace(r'^\s*$','',regex=True).replace('',np.nan).ffill()
    filled=int(sum(v is None or str(v).strip()=='' for v in raw_dates))
    issued=pd.to_datetime(d)+pd.to_timedelta([minute(r[1]) for r in rows[1:]],unit='m')
    expected=pd.date_range('2025-01-01','2025-12-31 18:00',freq='6h')
    exact = bool(pd.DatetimeIndex(issued).equals(expected))
    keys.append({'对象':'附件3发布时间','记录数':len(issued),'重复数':int(issued.duplicated().sum()),
                 '日期和发布时刻完整':exact,'恢复重复省略日期标签数':filled,
                 '预报列正确':list(rows[0][2:])==[f'预报{i}小时' for i in range(1,25)],
                 '重复24小时预报曲线数':int(pd.DataFrame(a).duplicated().sum())})
    if not exact:
        raise ValueError('附件3日期前向恢复后不符合每天四次发布，需人工核查，不能盲目填充。')
    fc=pd.DataFrame({'发布日期时刻':np.repeat(issued.to_numpy(),24),
                     '提前小时':np.tile(np.arange(1,25),len(issued)), '光伏预报_kW':a.ravel(),
                     '源Excel行':np.repeat(np.arange(2,len(issued)+2),24),
                     '源Excel列':np.tile([openpyxl.utils.get_column_letter(i) for i in range(3,27)],len(issued))})
    fc['目标时刻']=fc['发布日期时刻']+pd.to_timedelta(fc['提前小时'],unit='h')
    fc['日期标签已恢复']=np.repeat([v is None or str(v).strip()=='' for v in raw_dates],24)
    outside=int((fc['目标时刻']>pd.Timestamp('2026-01-01 00:00')).sum())
    fc.to_csv(PREP/'光伏预报标准化.csv',index=False,encoding='utf-8-sig')
    for filename,data in [('数值质量统计.csv',summaries)]:
        pd.DataFrame(data).to_csv(PREP/filename,index=False,encoding='utf-8-sig')
    if issues:  # 仅在确有异常时输出明细，正常数据不生成空文件。
        pd.DataFrame(issues,columns=['文件','工作表','单元格','类型','原值']).to_csv(PREP/'数值异常明细.csv',index=False,encoding='utf-8-sig')
    mapping=[]
    for file in sorted((SOURCE/'附件5').glob('*.xlsx')):
        wb=openpyxl.load_workbook(file,read_only=True,data_only=True)
        for sh in wb:
            if sh.title not in ('计划购电量','调整购电量'):continue
            old=[sh.cell(i+2,1).value for i in range(144)] if file.name=='result1.xlsx' else [sh.cell(1,i+2).value for i in range(144)]
            for i,label in enumerate(old):
                mapping.append({'结果文件':file.name,'工作表':sh.title,'模板原标签':label,
                    '正式标签':hhmm(i*10)+'-'+hhmm((i+1)*10),'源数据右端点':hhmm((i+1)*10),
                    '源时段序号':i+1,'修改内容':'仅统一区间标签，不移动原始数值'})
        wb.close()
    pd.DataFrame(mapping).to_csv(PREP/'结果模板时间标签映射.csv',index=False,encoding='utf-8-sig')
    stats={'阶段':'数据审查完成；建模参数见各问代码与运行结果', '时间约定':'将10分钟标签按区间右端点；常值功率乘1/6小时。首个00:10对应00:00—00:10，末段覆盖23:50—24:00。',
        '储能约定':{'额定容量_kWh':12000,'最低_kWh':1200,'最高_kWh':10800,'初值_kWh':6000,
                        '最大功率_kW':5000,'单时段最大母线充放电量_kWh':5000/6,'充电效率':.9,'放电效率':.9,
                        '说明':'双向效率各取90%；往返效率81%；另提供往返90%的敏感性分析。'},
        '工作簿数':len({item['文件'] for item in inventory}),'工作表数':len(inventory),'数值审查':summaries,'键审查':keys,
        '附件3重复日期标签恢复数':filled,'预报超出实测终点的小时值数':outside,
        'q1':{'时段数':len(q1),'负载电量_kWh':float(q1['负载电量_kWh'].sum()),
            '预测光伏电量_kWh':float(q1['预测光伏电量_kWh'].sum()),
            '净缺口电量_kWh':float(q1['净负荷_kW'].clip(lower=0).sum()*DT_H),
            '光伏超过负载电量_kWh':float((-q1['净负荷_kW']).clip(lower=0).sum()*DT_H),
            '光伏超过负载时段数':int((q1['净负荷_kW']<0).sum()),
            '净负荷最小_kW':float(q1['净负荷_kW'].min()),'净负荷最大_kW':float(q1['净负荷_kW'].max()),
            '电价最小':float(q1['电价'].min()),'电价最大':float(q1['电价'].max()),
            '光伏峰值_kW':float(q1['光伏发电预测功率'].max()),
            '负载峰值_kW':float(q1['小区负载'].max())},
        '原始文件SHA256':hashes,'实际数值删除数':0,'实际数值插补数':0}
    after={str(p.relative_to(PROJECT)):digest(p) for p in files}
    assert hashes==after, '原始文件哈希发生变化'
    stats['原始文件哈希未变化']=True
    assert all(x['缺失数']==x['非数值数']==x['负值数']==0 for x in summaries), '原始数值存在异常'
    print('输入数据核验通过：144个右端点、自然日完整覆盖；原始附件未改动。')
    return q1, merged, fc, stats
def figures(q):
    plt = configure()
    import numpy as np
    FIG.mkdir(parents=True,exist_ok=True)
    edges = np.r_[q['开始分钟'].to_numpy()/60,24.0]
    fig,axs = plt.subplots(2,1,figsize=(8.0,5.6),sharex=True)
    lines=[]
    lines.append(axs[0].stairs(q['小区负载'].to_numpy(),edges,baseline=None,color='#2F5680',linewidth=1.7,label='小区负载'))
    lines.append(axs[0].stairs(q['光伏发电预测功率'].to_numpy(),edges,baseline=None,color='#C48728',linewidth=1.7,label='光伏预测'))
    axs[0].set(ylabel='功率（kW）',title='(a) 负载与光伏预测')
    axs[1].stairs(q['电价'].to_numpy(),edges,baseline=None,color='#438477',linewidth=1.7)
    axs[1].set(ylabel='电价（元/kWh）',xlabel='时刻',title='(b) 固定日内电价')
    axs[1].set_xticks(range(0,25,4),[f'{h}:00' for h in range(0,25,4)])
    for ax in axs:
        ax.set_xlim(0,24)
        ax.grid(axis='y',alpha=.2)
    fig.legend(lines,['小区负载','光伏预测'],loc='lower center',bbox_to_anchor=(.5,.015),ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.09,1,1))
    fig.savefig(FIG/'图02_问题一负载光伏与电价.png',dpi=300)
    plt.close(fig)

    net=q['净负荷_kW'].to_numpy()
    fig,ax=plt.subplots(figsize=(8.0,3.8))
    ax.stairs(np.maximum(net,0),edges,baseline=0,fill=True,alpha=.24,color='#2F5680',label='负载超过光伏')
    ax.stairs(np.minimum(net,0),edges,baseline=0,fill=True,alpha=.3,color='#C48728',label='光伏超过负载')
    ax.stairs(net,edges,baseline=None,linewidth=1.5,color='#3B4954')
    ax.axhline(0,color='#555555',linewidth=.8)
    ax.set(xlim=(0,24),ylabel='净负荷（kW）',xlabel='时刻')
    ax.set_xticks(range(0,25,4),[f'{h}:00' for h in range(0,25,4)])
    ax.grid(axis='y',alpha=.2)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.015),ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.13,1,1))
    fig.savefig(FIG/'图03_问题一净负荷与光伏剩余.png',dpi=300)
    plt.close(fig)

@dataclass(frozen=True)
class Battery:
    capacity: float = 12000.0
    power: float = 5000.0
    eta_c: float = 0.9
    eta_d: float = 0.9
    initial: float = 6000.0
    lower: float = 1200.0
    upper: float = 10800.0
    dt: float = 1/6

def build_model(q, b=Battery()):
    n=len(q)
    if n!=144 or not np.array_equal(q['开始分钟'],np.arange(0,1440,10)):
        raise ValueError('输入必须为当天00:00至24:00的144个10分钟时段')
    p=q['电价'].to_numpy(float)
    l=q['小区负载'].to_numpy(float)*b.dt
    v=q['光伏发电预测功率'].to_numpy(float)*b.dt
    if not np.isfinite(np.r_[p,l,v]).all() or (np.r_[p,l,v]<0).any():
        raise ValueError('输入包含缺失、非有限数值或负值')
    idx={'g':np.arange(n), 'c':np.arange(n,2*n), 'd':np.arange(2*n,3*n),
         'r':np.arange(3*n,4*n), 'E':np.arange(4*n,5*n+1), 'z':np.arange(5*n+1,6*n+1)}
    nv=6*n+1
    f=np.zeros(nv);f[idx['g']]=p
    lo=np.zeros(nv);hi=np.full(nv,np.inf)
    m=b.power*b.dt
    hi[idx['g']]=l+m
    hi[idx['c']]=hi[idx['d']]=m
    hi[idx['r']]=v
    lo[idx['E']]=b.lower;hi[idx['E']]=b.upper
    lo[idx['E'][[0,-1]]]=hi[idx['E'][[0,-1]]]=b.initial
    hi[idx['z']]=1
    rr=[];cc=[];vv=[];lbs=[];ubs=[]
    def row(terms,low,high):
        ri=len(lbs)
        for ci,val in terms:rr.append(ri);cc.append(int(ci));vv.append(val)
        lbs.append(low);ubs.append(high)
    for t in range(n):
        row([(idx['g'][t],1),(idx['c'][t],-1),(idx['d'][t],1),(idx['r'][t],-1)],l[t]-v[t],l[t]-v[t])
    for t in range(n):
        row([(idx['E'][t+1],1),(idx['E'][t],-1),(idx['c'][t],-b.eta_c),(idx['d'][t],1/b.eta_d)],0,0)
    for t in range(n):
        row([(idx['c'][t],1),(idx['z'][t],-m)],-np.inf,0)
        row([(idx['d'][t],1),(idx['z'][t],m)],-np.inf,m)
    a=coo_matrix((vv,(rr,cc)),shape=(len(lbs),nv)).tocsc()
    integ=np.zeros(nv,dtype=np.int32);integ[idx['z']]=1
    return dict(f=f,A=a,bl=np.array(lbs),bu=np.array(ubs),lo=lo,hi=hi,integrality=integ,idx=idx)

def dispatch_table(q, x, idx, b):
    df=q[['时段序号','时间段','开始分钟','结束分钟','电价','小区负载','光伏发电预测功率']].copy()
    for var,name in [('g','购电量_kWh'),('c','充电量_kWh'),('d','放电量_kWh'),('r','弃光量_kWh')]:
        df[name]=x[idx[var]]
    df['期初储电量_kWh']=x[idx['E'][:-1]]
    df['期末储电量_kWh']=x[idx['E'][1:]]
    df['购电费用_元']=df['购电量_kWh']*df['电价']
    df['充电功率_kW']=df['充电量_kWh']/b.dt
    df['放电功率_kW']=df['放电量_kWh']/b.dt
    df['购电功率_kW']=df['购电量_kWh']/b.dt
    return df

def validate_dispatch(df,b=Battery(),strict=True):
    g,c,d,r=[df[x].to_numpy() for x in ['购电量_kWh','充电量_kWh','放电量_kWh','弃光量_kWh']]
    e0=df['期初储电量_kWh'].to_numpy();e1=df['期末储电量_kWh'].to_numpy()
    l=df['小区负载'].to_numpy()*b.dt;v=df['光伏发电预测功率'].to_numpy()*b.dt
    pos=lambda x:float(max(0,np.max(x)))
    check={'供需平衡最大残差_kWh':float(np.max(np.abs(g+v-r+d-l-c))),
       '储能递推最大残差_kWh':float(np.max(np.abs(e1-e0-b.eta_c*c+d/b.eta_d))),
       '跨时段储电量衔接残差_kWh':float(np.max(np.abs(e1[:-1]-e0[1:]))),
       '初值残差_kWh':float(abs(e0[0]-b.initial)), '末值残差_kWh':float(abs(e1[-1]-b.initial)),
       '储电量下界违反_kWh':pos(b.lower-np.r_[e0,e1]),'储电量上界违反_kWh':pos(np.r_[e0,e1]-b.upper),
       '充电功率违反_kW':pos(c/b.dt-b.power),'放电功率违反_kW':pos(d/b.dt-b.power),
       '非负约束违反_kWh':pos(-np.r_[g,c,d,r]),'弃光上界违反_kWh':pos(r-v),
       '同时充放电时段数':int(((c>1e-6)&(d>1e-6)).sum()),
       '全天能量平衡残差_kWh':float(abs(g.sum()+v.sum()-r.sum()-l.sum()-((1-b.eta_c)*c.sum()+(1/b.eta_d-1)*d.sum()))) }
    check['检查通过']=all(val<=1e-5 for val in check.values())
    if strict and not check['检查通过']:raise AssertionError(check)
    return check

def summarize(df,b=Battery()):
    c=df['充电量_kWh'].sum();d=df['放电量_kWh'].sum()
    return {'全天购电量_kWh':float(df['购电量_kWh'].sum()),'全天购电费_元':float(df['购电费用_元'].sum()),
      '全天充电量_kWh':float(c),'全天放电量_kWh':float(d),'全天弃光量_kWh':float(df['弃光量_kWh'].sum()),
      '储能损耗_kWh':float((1-b.eta_c)*c+(1/b.eta_d-1)*d),
      '初始储电量_kWh':float(df['期初储电量_kWh'].iloc[0]),'末端储电量_kWh':float(df['期末储电量_kWh'].iloc[-1]),
      '最低储电量_kWh':float(min(df['期初储电量_kWh'].min(),df['期末储电量_kWh'].min())),
      '最高储电量_kWh':float(max(df['期初储电量_kWh'].max(),df['期末储电量_kWh'].max())),
      '最大购电功率_kW':float(df['购电功率_kW'].max()),
      '充电时段数':int((df['充电量_kWh']>1e-6).sum()),'放电时段数':int((df['放电量_kWh']>1e-6).sum())}

def solve(q,b=Battery(),relax=False):
    model=build_model(q,b)
    start=perf_counter()
    if relax:
        a=model['A'];n=len(q)
        res=linprog(model['f'],A_eq=a[:2*n],b_eq=model['bu'][:2*n],
          A_ub=a[2*n:],b_ub=model['bu'][2*n:],bounds=np.c_[model['lo'],model['hi']],method='highs')
    else:
        res=milp(model['f'],integrality=model['integrality'],bounds=Bounds(model['lo'],model['hi']),
          constraints=LinearConstraint(model['A'],model['bl'],model['bu']),
          options={'mip_rel_gap':1e-9,'time_limit':60.0,'presolve':True})
    elapsed=perf_counter()-start
    if not res.success:raise RuntimeError(f'求解未获得最优状态: {res.message}')
    df=dispatch_table(q,res.x,model['idx'],b)
    checks=validate_dispatch(df,b,strict=not relax)
    meta={'求解器':'SciPy '+scipy.__version__+' / HiGHS','状态':int(res.status), '消息':res.message,
          '求解耗时_秒':elapsed,'目标值_元':float(res.fun), '变量总数':len(model['f']),
          '整数变量数':0 if relax else int(model['integrality'].sum()),'线性约束数':len(model['bl']),
          '最优性相对间隙':float(getattr(res,'mip_gap',0.0)),
          '分支节点数':int(getattr(res,'mip_node_count',0)),
          '求解器目标下界_元':float(getattr(res,'mip_dual_bound',res.fun))}
    return df, summarize(df,b),checks,meta

def baselines(q,b=Battery()):
    model=build_model(q,b);ix=model['idx'];n=len(q);m=b.power*b.dt
    load=q['小区负载'].to_numpy()*b.dt;pv=q['光伏发电预测功率'].to_numpy()*b.dt
    x=np.zeros(6*n+1);x[ix['E']]=b.initial
    x[ix['g']]=np.maximum(load-pv,0);x[ix['r']]=np.maximum(pv-load,0)
    no=dispatch_table(q,x,ix,b);validate_dispatch(no,b)
    x=np.zeros(6*n+1);x[ix['E'][0]]=b.initial
    high=float(q['电价'].quantile(.75))
    for t in range(n):
        e=x[ix['E'][t]];net=load[t]-pv[t]
        candidate=e
        if net<0:candidate=e+b.eta_c*min(-net,m,(b.upper-e)/b.eta_c)
        elif q['电价'].iloc[t]>=high:
            candidate=e-min(net,m,(e-b.lower)*b.eta_d)/b.eta_d
        # 以剩余时段可达域保证所有基准与优化模型有相同末端电量。
        remain=n-t-1
        floor=max(b.lower,b.initial-remain*b.eta_c*m)
        ceiling=min(b.upper,b.initial+remain*m/b.eta_d)
        enew=float(np.clip(candidate,floor,ceiling))
        c=max(enew-e,0)/b.eta_c;d=max(e-enew,0)*b.eta_d
        x[ix['c'][t]]=c;x[ix['d'][t]]=d;x[ix['E'][t+1]]=enew
        x[ix['g'][t]]=max(net+c-d,0);x[ix['r'][t]]=max(-net-c+d,0)
    rule=dispatch_table(q,x,ix,b);validate_dispatch(rule,b)
    return no,rule,high

def make_result_tables(df):
    special=df.loc[df['开始分钟'].isin([600,720,840,960,1080,1200]),['时间段','购电量_kWh']].copy()
    block=df.assign(分组=df['开始分钟']//240).groupby('分组')[['充电量_kWh','放电量_kWh']].sum().reset_index()
    block['时间段']=[f'{i*4}:00-{(i+1)*4}:00' for i in block['分组']]
    return special,block[['时间段','充电量_kWh','放电量_kWh']]

def sensitivity(q,base):
    records=[]
    families=[('储能额定容量_kWh',[9600,10800,12000,13200,14400]),
              ('最大充放电功率_kW',[4000,4500,5000,5500,6000]),
              ('单向效率',[.85,.875,.9,.925,.95]), ('光伏预测倍率',[.8,.9,1.0,1.1,1.2])]
    for name,values in families:
        for val in values:
            b=Battery();qq=q.copy()
            if name=='储能额定容量_kWh':b=replace(b,capacity=val,lower=.1*val,upper=.9*val,initial=.5*val)
            if name=='最大充放电功率_kW':b=replace(b,power=val)
            if name=='单向效率':b=replace(b,eta_c=val,eta_d=val)
            if name=='光伏预测倍率':qq['光伏发电预测功率']*=val
            _,s,ck,mt=solve(qq,b)
            records.append({'参数':name,'参数值':val,'全天购电费_元':s['全天购电费_元'],
              '费用变化率':s['全天购电费_元']/base-1,'全天购电量_kWh':s['全天购电量_kWh'],
              '弃光量_kWh':s['全天弃光量_kWh'],'最优性间隙':mt['最优性相对间隙'],'可行':ck['检查通过']})
    return pd.DataFrame(records)

def result_figures(q,df,no,rule,comparison,sens):
    plt=configure();b=Battery();edges=np.r_[q['开始分钟']/60,24.0]
    fig,axs=plt.subplots(2,1,figsize=(8,5.8),sharex=True)
    axs[0].stairs(no['购电功率_kW'],edges,baseline=None,color='#9C9C9C',linewidth=1.3,label='无储能')
    axs[0].stairs(df['购电功率_kW'],edges,baseline=None,color='#2F5680',linewidth=1.7,label='MILP策略')
    axs[0].set(ylabel='购电功率（kW）',title='(a) 最优购电与无储能基准')
    axs[1].step(edges,np.r_[0,df['购电费用_元'].cumsum()],where='post',color='#2F5680',linewidth=1.7)
    axs[1].step(edges,np.r_[0,no['购电费用_元'].cumsum()],where='post',color='#9C9C9C',linewidth=1.3)
    axs[1].set(ylabel='累计购电费（元）',xlabel='时刻',title='(b) 累计购电费用')
    for ax in axs:ax.set_xlim(0,24);ax.grid(axis='y',alpha=.2)
    axs[1].set_xticks(range(0,25,4),[f'{h}:00' for h in range(0,25,4)])
    h,l=axs[0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',bbox_to_anchor=(.5,.015),ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.085,1,1));fig.savefig(FIG/'图04_购电策略与累计费用.png');plt.close(fig)

    fig,axs=plt.subplots(2,1,figsize=(8,5.8),sharex=True)
    centers=q['开始分钟'].to_numpy()/60+b.dt/2
    axs[0].bar(centers,df['充电功率_kW'],width=b.dt,color='#438477',label='充电')
    axs[0].bar(centers,-df['放电功率_kW'],width=b.dt,color='#C48728',label='放电')
    axs[0].axhline(0,color='#777777',linewidth=.6);axs[0].set(ylabel='充放电功率（kW）',title='(a) 储能充放电策略')
    e=np.r_[df['期初储电量_kWh'].iloc[0],df['期末储电量_kWh']]
    axs[1].plot(edges,e,color='#2F5680',linewidth=1.8,label='储电量')
    for y in [b.lower,b.upper]:axs[1].axhline(y,color='#888888',linestyle='--',linewidth=.9)
    axs[1].set(ylabel='储电量（kWh）',xlabel='时刻',ylim=(0,12000),title='(b) 储电量轨迹及运行边界')
    axs[1].set_yticks([1200,6000,10800]);axs[1].set_xticks(range(0,25,4),[f'{h}:00' for h in range(0,25,4)])
    for ax in axs:ax.set_xlim(0,24);ax.grid(axis='y',alpha=.18)
    h,l=axs[0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',bbox_to_anchor=(.5,.015),ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.085,1,1));fig.savefig(FIG/'图05_充放电与储电量轨迹.png');plt.close(fig)

def q1_comparison():
    path=ROOT/'问题一结果/求解结果/策略对比.csv'
    df=pd.read_csv(path).set_index('策略').loc[['无储能','光伏移峰规则','MILP最优']].reset_index()
    cost=100*df['全天购电费_元']/df['全天购电费_元'].iloc[0]
    energy=100*df['全天购电量_kWh']/df['全天购电量_kWh'].iloc[0]
    fig,ax=plt.subplots(figsize=(8.5,3.8));y=np.arange(3)
    ax.hlines(y,np.minimum(cost,energy),np.maximum(cost,energy),color='#B4C1C8',lw=4,zorder=1)
    ax.scatter(cost,y,s=85,color=COL[0],label='购电费用指数',zorder=3)
    ax.scatter(energy,y,s=100,facecolors='none',edgecolors=COL[1],linewidths=1.8,marker='D',label='购电量指数',zorder=4)
    for i in range(3):
        ax.annotate(f'{cost.iloc[i]:.1f}%',(cost.iloc[i],i),xytext=(-2,10),textcoords='offset points',ha='center',color=COL[0],fontsize=10)
        ax.annotate(f'{energy.iloc[i]:.1f}%',(energy.iloc[i],i),xytext=(-2,-18),textcoords='offset points',ha='center',color=COL[1],fontsize=10)
    ax.axvline(100,color='#99A5AD',ls='--',lw=1)
    ax.set(yticks=y,yticklabels=df['策略'],xlim=(68,105),ylim=(-.65,2.65),xlabel='相对无储能基准的比例 / %')
    ax.invert_yaxis();ax.grid(axis='x',alpha=.15)
    ax.set_title('费用下降与购电量下降并不等价',loc='left',fontsize=12,pad=15)
    fig.text(.5,.105,f'无储能基准：费用 {df["全天购电费_元"].iloc[0]/1e4:.4f} 万元；购电量 {df["全天购电量_kWh"].iloc[0]/1e4:.4f} 万kWh',ha='center',fontsize=9)
    fig.subplots_adjust(left=.18,right=.96,bottom=.27,top=.83)
    shared_legend(fig,ax.get_legend_handles_labels()[0],2)
    save_figure(fig,6,'策略费用与购电量哑铃图')
def q1_sensitivity():
    df=pd.read_csv(ROOT/'问题一结果/求解结果/参数敏感性.csv')
    names=df['参数'].drop_duplicates().tolist();labels=['容量','功率上限','单向效率','光伏倍率'];bases=[12000,5000,.9,1]
    fig,ax=plt.subplots(1,2,figsize=(9,4.3),gridspec_kw={'width_ratios':[1.05,1]})
    records=[];ranges=[]
    for name,label,base,color in zip(names,labels,bases,COL):
        d=df[df['参数']==name].copy();x=(d['参数值']/base-1)*100;y=d['费用变化率']*100
        ax[0].plot(x,y,'o-',color=color,lw=1.5,ms=4,label=label)
        for _,r in d.iterrows():records.append([label,r['参数值'],base,(r['参数值']/base-1)*100,r['费用变化率']*100])
        ranges.append((label,float(y.min()),float(y.max()),f'{d["参数值"].min():g}—{d["参数值"].max():g}',color))
    ax[0].axhline(0,color='#A2ACB2',lw=.8);ax[0].axvline(0,color='#A2ACB2',lw=.8)
    ax[0].set(xlabel='参数相对基准变化 / %',ylabel='最优费用变化 / %',title='(a) 已计算场景的响应曲线');ax[0].grid(alpha=.15)
    ranges.sort(key=lambda r:r[2]-r[1],reverse=True)
    for i,(label,lo,hi,span,color) in enumerate(ranges):
        ax[1].barh(i,hi-lo,left=lo,height=.46,color=color,alpha=.65)
        ax[1].scatter([lo,hi],[i,i],color=color,s=25,zorder=3)
    ax[1].set(yticks=range(4),yticklabels=[r[0]+'\n'+r[3] for r in ranges],xlabel='最优费用变化 / %',title='(b) 各参数已测范围的费用变化')
    ax[1].invert_yaxis();ax[1].axvline(0,color=INK,lw=.9);ax[1].grid(axis='x',alpha=.15)
    ax[1].tick_params(axis='y',labelsize=9)
    ax[1].set_xlim(min(r[1] for r in ranges)-1.5,max(r[2] for r in ranges)+1.5)
    fig.subplots_adjust(left=.085,right=.985,top=.88,bottom=.26,wspace=.48)
    shared_legend(fig,ax[0].get_legend_handles_labels()[0],4,y=.05)
    fig.text(.5,.008,'右图为已测参数范围对应的费用区间，不是置信区间；不同参数的测试幅度不同',ha='center',fontsize=8.5)
    save_figure(fig,7,'参数敏感性响应与区间图')
def overview_figures():
    a=pd.read_csv(PREP/'全年实际数据标准化.csv')
    L,V,P=[a[c].to_numpy().reshape(365,144) for c in ['小区负载_kW','光伏实际_kW','电价_元每kWh']]
    DATES=pd.date_range('2025-01-01','2025-12-31')
    fig,ax=plt.subplots(3,1,figsize=(8,4.5),sharex=True)
    for k,(a,label,col) in enumerate([(L,'负载电量 / 万kWh',COL[0]),(V,'光伏电量 / 万kWh',COL[1]),(P,'日均电价 / 元每kWh',COL[2])]):
        y=a.sum(axis=1)/6/1e4 if k<2 else a.mean(axis=1)
        ax[k].plot(DATES,y,color=col,lw=.8);ax[k].set_ylabel(label);ax[k].grid(alpha=.18)
    ax[-1].set_xlabel('2025年日期');fig.tight_layout()
    save_figure(fig,1,'全年输入序列')
def main():
    SOL.mkdir(parents=True,exist_ok=True)
    q,_,_,audit=audit_and_prepare()
    figures(q)
    df,summary,checks,meta=solve(q)
    lp,lps,lpc,lpm=solve(q,relax=True)
    no,rule,threshold=baselines(q)
    comparison=pd.DataFrame([{'策略':name,**summarize(x)} for name,x in [('无储能',no),('光伏移峰规则',rule),('MILP最优',df),('LP松弛下界',lp)]])
    lowergap=summary['全天购电费_元']-lps['全天购电费_元']
    assert lowergap>=-1e-5 and abs(lowergap)<1e-4,(summary,lps)
    for other in [no,rule]:assert summary['全天购电费_元']<=summarize(other)['全天购电费_元']+1e-5
    special,blocks=make_result_tables(df)
    sens=sensitivity(q,summary['全天购电费_元'])
    alt,alts,altc,altm=solve(q,replace(Battery(),eta_c=np.sqrt(.9),eta_d=np.sqrt(.9)))
    result_figures(q,df,no,rule,comparison,sens)
    for name,data in [('完整调度策略.csv',df),('LP松弛策略.csv',lp),('无储能基准.csv',no),('光伏移峰规则基准.csv',rule),
                      ('策略对比.csv',comparison),('表2四小时充放电量.csv',blocks),('参数敏感性.csv',sens)]:
        data.to_csv(SOL/name,index=False,encoding='utf-8-sig')
    pd.DataFrame([{**summary,**checks,**meta,'MILP减LP_元':lowergap}]).to_csv(SOL/'问题一求解与核验.csv',index=False,encoding='utf-8-sig')
    q1_comparison();q1_sensitivity();overview_figures()
    if '--no-excel' not in sys.argv:export_result('Q1')
    print(f'问题一费用 {summary["全天购电费_元"]:.6f} 元，初末储电量均为6000 kWh。')

def draw_figures():
    q=pd.read_csv(DATA/'问题一标准化输入.csv')
    df=pd.read_csv(SOL/'完整调度策略.csv');no=pd.read_csv(SOL/'无储能基准.csv');rule=pd.read_csv(SOL/'光伏移峰规则基准.csv')
    figures(q);result_figures(q,df,no,rule,None,None);q1_comparison();q1_sensitivity();overview_figures()

if __name__=='__main__':
    if '--figures-only' in sys.argv:draw_figures()
    elif '--export-only' in sys.argv:export_result('Q1')
    else:main()
    if '--all' in sys.argv:
        for script in ['问题2.py','问题3.py','问题4.py']:
            subprocess.run([sys.executable,'-B','-X','utf8',str(ROOT/script),*(['--no-excel'] if '--no-excel' in sys.argv else [])],check=True,cwd=ROOT)
