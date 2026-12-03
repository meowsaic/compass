# -*- coding: utf-8 -*-
"""中证指数官网估值历史（close+PE）→ 计算十年PE百分位"""
import sys
sys.path.insert(0, r'E:\onedrive\文档\Practice\free_market_data')
import pandas as pd
from marketdata.client import smart_get

INDICES = {
    '000300': '沪深300',
    '000016': '上证50',
    '000905': '中证500',
    '000852': '中证1000',
    '000922': '中证红利',
    '930955': '红利低波',
    '000688': '科创50',
    'H30184': '全指半导体',
    '000913': '300医药',
    '399975': '证券公司',
    '399997': '中证白酒',
    '930707': '中证畜牧',
    '930641': '中证钢铁',
}

def fetch(code):
    url = 'https://www.csindex.com.cn/csindex-home/perf/index-perf'
    params = {'indexCode': code, 'startDate': '20140101', 'endDate': '20991231'}
    r = smart_get(url, params=params, timeout=15, retries=2)
    r.encoding = r.apparent_encoding or 'utf-8'
    j = r.json()
    rows = j.get('data') or []
    if not rows:
        return None
    return pd.DataFrame(rows)

def percentile(series, years=10):
    s = pd.to_numeric(series, errors='coerce').dropna()
    if s.empty:
        return None, None, 0
    cutoff = s.index[-1] - pd.Timedelta(days=365 * years)
    s10 = s[s.index >= cutoff]
    cur = s.iloc[-1]
    pct10 = (s10 <= cur).mean() * 100 if len(s10) >= 200 else None
    return cur, pct10, len(s10)

rows_out = []
for code, name in INDICES.items():
    try:
        df = fetch(code)
        if df is None:
            rows_out.append({'指数': name, '状态': 'NO_DATA'})
            continue
        df['tradeDate'] = pd.to_datetime(df['tradeDate'])
        df = df.set_index('tradeDate').sort_index()
        last = df.index[-1].strftime('%Y-%m-%d')
        pe, pe_p, n = percentile(df['peg'])
        close = pd.to_numeric(df['close'], errors='coerce').iloc[-1]
        rows_out.append({
            '指数': name, '状态': 'OK', '数据截至': last,
            '收盘': round(float(close), 2),
            'PE': round(pe, 2) if pe is not None else None,
            'PE十年百分位%': round(pe_p, 1) if pe_p is not None else None,
            '十年样本数': n,
        })
    except Exception as e:
        rows_out.append({'指数': name, '状态': f'ERR {type(e).__name__} {str(e)[:60]}'})

out = pd.DataFrame(rows_out)
print(out.to_string(index=False))
out.to_csv(r'E:\onedrive\test\scripts\index_percentile.csv', index=False, encoding='utf-8-sig')
print('\nsaved -> scripts/index_percentile.csv')
