# -*- coding: utf-8 -*-
"""获取主要宽基指数 PE/PB 及历史百分位（AKShare 免费源）"""
import sys
sys.path.insert(0, r'E:\onedrive\文档\Practice\free_market_data')
import pandas as pd
from marketdata.akshare_safe import safe_call

INDICES = {
    'sh000016': '上证50',
    'sh000300': '沪深300',
    'sh000905': '中证500',
    'sh000852': '中证1000',
    'sh000922': '中证红利',
    'sz399006': '创业板指',
}

def pct(series: pd.Series, window_years=10):
    s = series.dropna()
    if window_years:
        cutoff = s.index[-1] - pd.Timedelta(days=365 * window_years)
        s = s[s.index >= cutoff]
    if len(s) < 100:
        return None, None, len(s)
    cur = s.iloc[-1]
    p = (s <= cur).mean() * 100
    return cur, p, len(s)

results = []
for code, name in INDICES.items():
    try:
        df = safe_call('stock_zh_index_value_csindex', symbol=code)
        if df is None or df.empty:
            results.append({'指数': name, '状态': '无数据'})
            continue
        df = df.copy()
        for c in ['日期', '市盈率1', '市盈率2', '股息率1']:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors='coerce')
        df['日期'] = pd.to_datetime(df['日期'])
        df = df.set_index('日期').sort_index()
        pe_key = '市盈率2' if '市盈率2' in df.columns else '市盈率1'
        pe, pe_pct, n = pct(df.get(pe_key), 10)
        dv, dv_pct, _ = pct(df.get('股息率1'), 10)
        last_date = df.index[-1].strftime('%Y-%m-%d')
        results.append({
            '指数': name,
            '状态': 'OK',
            '数据截至': last_date,
            'PE_TTM': round(pe, 2) if pe is not None else None,
            'PE十年百分位%': round(pe_pct, 1) if pe_pct is not None else None,
            '股息率%': round(dv, 2) if dv is not None else None,
            '股息率十年百分位%': round(dv_pct, 1) if dv_pct is not None else None,
            '样本数': n,
        })
    except Exception as e:
        results.append({'指数': name, '状态': f'ERROR: {type(e).__name__}: {str(e)[:120]}'})

out = pd.DataFrame(results)
print(out.to_string(index=False))
out.to_csv(r'E:\onedrive\test\scripts\index_valuation.csv', index=False, encoding='utf-8-sig')
print('\nsaved -> scripts/index_valuation.csv')
