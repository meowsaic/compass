# -*- coding: utf-8 -*-
import akshare as ak
import pandas as pd

print('=== 搜索 funddb/指数估值 接口 ===')
for kw in ['index_value', 'index_val', '估值', 'funddb']:
    try:
        res = ak.search(kw)
        print(f'-- {kw} --')
        print(res.to_string(index=False) if res is not None and not res.empty else '(empty)')
    except Exception as e:
        print(kw, 'ERR', type(e).__name__, str(e)[:80])

print()
print('=== 国债收益率（bond_zh_us_yield_em）===')
try:
    df = ak.bond_zh_us_yield_em(start_date='20261001')
    if df is not None and not df.empty:
        print(df.tail(3).to_string(index=False))
except Exception as e:
    print('ERR', type(e).__name__, str(e)[:200])
