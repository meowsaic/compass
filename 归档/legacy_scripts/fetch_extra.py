# -*- coding: utf-8 -*-
"""直接调用 akshare 原生接口：韭圈儿估值 + 国债收益率"""
import akshare as ak
import pandas as pd

print('akshare version:', ak.__version__)

print()
print('=== 韭圈儿指数估值（最新一期）===')
try:
    for name in ['沪深300', '中证红利', '中证银行', '中证500', '中证1000', '全指医药', '证券公司']:
        try:
            df = ak.index_value_hist_funddb(symbol=name, indicator='市盈率')
            if df is not None and not df.empty:
                last = df.iloc[-1]
                print(name, '|', last.get('日期'), '| PE', last.get('市盈率'),
                      '| PE分位', last.get('市盈率历史百分位'), '| 股息率', last.get('股息率'))
            else:
                print(name, 'NO_DATA')
        except Exception as e:
            print(name, 'ERR', type(e).__name__, str(e)[:80])
except Exception as e:
    print('funddb整体失败:', type(e).__name__, str(e)[:120])

print()
print('=== 中国10年期国债收益率 ===')
try:
    df = ak.bond_zh_us_rate(start_date='20261001')
    if df is not None and not df.empty:
        print(df.tail(3).to_string(index=False))
except Exception as e:
    print('ERR', type(e).__name__, str(e)[:120])
