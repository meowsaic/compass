# -*- coding: utf-8 -*-
"""获取候选 ETF 实时行情（腾讯源）"""
import sys, json
sys.path.insert(0, r'E:\onedrive\文档\Practice\free_market_data')
from marketdata.quotes import _parse_tencent
from marketdata.client import smart_get

CODES = ['sh510300', 'sh510050', 'sh510500', 'sh512100', 'sh510880', 'sh515080',
         'sz159915', 'sh588000', 'sh511010', 'sh511260', 'sh511990', 'sh518880',
         'sh513100', 'sh513500', 'sh512880', 'sh512480', 'sh512010', 'sh512690',
         'sh515790', 'sh512660', 'sh512200', 'sh516160', 'sh515210']

r = smart_get('https://qt.gtimg.cn/q=' + ','.join(CODES))
r.encoding = 'gbk'
data = _parse_tencent(r.text)
for k, v in data.items():
    print(f"{k} {v['name']:<10} 价{v['price']} 涨跌{v['change_pct']}% PE{v['pe_ttm']} PB{v['pb']} 规模{v['total_mv_yi']}亿")
with open(r'E:\onedrive\test\scripts\etf_quotes.json', 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
