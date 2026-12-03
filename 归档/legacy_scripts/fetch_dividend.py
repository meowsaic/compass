# -*- coding: utf-8 -*-
"""批量获取指数最新股息率（中证官网 index_value_csindex）"""
import akshare as ak
import pandas as pd

INDICES = {
    '000300': '沪深300', '000016': '上证50', '000905': '中证500', '000852': '中证1000',
    '000922': '中证红利', '930955': '红利低波', '000688': '科创50', 'H30184': '全指半导体',
    '000913': '300医药', '399975': '证券公司', '399997': '中证白酒', '399986': '中证银行',
}
rows = []
for code, name in INDICES.items():
    try:
        df = ak.index_value_csindex(symbol=code)
        if df is not None and not df.empty:
            last = df.iloc[-1]
            rows.append({
                '指数': name, '日期': last['日期'],
                'PE1': last.get('市盈率1'), 'PE2': last.get('市盈率2'),
                '股息率1%': last.get('股息率1'), '股息率2%': last.get('股息率2'),
            })
        else:
            rows.append({'指数': name, '日期': None, '备注': 'NO_DATA'})
    except Exception as e:
        rows.append({'指数': name, '日期': None, '备注': f'ERR {str(e)[:60]}'})

out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv(r'E:\onedrive\test\scripts\index_dividend.csv', index=False, encoding='utf-8-sig')
