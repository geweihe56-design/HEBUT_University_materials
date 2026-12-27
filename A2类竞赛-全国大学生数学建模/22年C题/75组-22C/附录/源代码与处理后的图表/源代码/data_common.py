import pandas as pd
import numpy as np

DATA = "/sessions/practical-tender-rubin/mnt/22年C题/题目及原始数据/附件.xlsx"
COMP = ['二氧化硅(SiO2)', '氧化钠(Na2O)', '氧化钾(K2O)', '氧化钙(CaO)',
        '氧化镁(MgO)', '氧化铝(Al2O3)', '氧化铁(Fe2O3)', '氧化铜(CuO)',
        '氧化铅(PbO)', '氧化钡(BaO)', '五氧化二磷(P2O5)', '氧化锶(SrO)',
        '氧化锡(SnO2)', '二氧化硫(SO2)']
COMP_SHORT = ['SiO2', 'Na2O', 'K2O', 'CaO', 'MgO', 'Al2O3', 'Fe2O3','CuO', 'PbO', 'BaO', 'P2O5', 'SrO', 'SnO2', 'SO2']

def load_forms():
    f1 = pd.read_excel(DATA, sheet_name="表单1")
    f2 = pd.read_excel(DATA, sheet_name="表单2")
    f3 = pd.read_excel(DATA, sheet_name="表单3")
    return f1, f2, f3

#表单2：映射类型/风化属性、剔除无效数据(总和<85或>105)、状态列
def load_f2_clean():
    f1, f2, f3 = load_forms()
    f2['文物编号'] = f2['文物采样点'].str.extract(r'(\d+)').astype(int)
    info = f1.set_index('文物编号').to_dict('index')
    f2['类型'] = f2['文物编号'].map(lambda i: info[i]['类型'])
    f2['表面风化'] = f2['文物编号'].map(lambda i: info[i]['表面风化'])
    f2['纹饰'] = f2['文物编号'].map(lambda i: info[i]['纹饰'])
    f2['颜色'] = f2['文物编号'].map(lambda i: info[i]['颜色'])

    def kind(s):
        i = int(''.join(ch for ch in s if ch.isdigit()))
        if '严重风化' in s:
            return '严重风化点'
        if '未风化' in s:
            return '未风化点'
        if '部位' in s:
            return '部位点'
        return '风化点' if info[i]['表面风化'] == '风化' else '无风化文物点'

    f2['采样点类别'] = f2['文物采样点'].apply(kind)
    f2['总和'] = f2[COMP].sum(axis=1)
    f2 = f2[(f2['总和'] >= 85) & (f2['总和'] <= 105)].reset_index(drop=True)
    f2['状态'] = np.where(
        f2['采样点类别'].isin(['无风化文物点', '部位点', '未风化点']),
        '未风化状态', '风化点')
    return f2, f1, f3

#成分矩阵（未检出记0）
def comp_matrix(df):
    return df[COMP].apply(lambda s: s.fillna(0.0)).values

if __name__ == '__main__':
    f2, f1, f3 = load_f2_clean()
    print(f"表单2有效记录 {len(f2)}")
    print(f2.groupby(['类型', '状态']).size())
    print(f"表单3 {len(f3)} 条：{f3['文物编号'].tolist()}")