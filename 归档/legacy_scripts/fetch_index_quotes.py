# -*- coding: utf-8 -*-
"""获取主要指数当前估值快照（腾讯源，指数代码需带市场前缀）"""
import sys
sys.path.insert(0, r'E:\onedrive\文档\Practice\free_market_data')
from marketdata.quotes import _parse_tencent
from marketdata.client import smart_get

CODES = ['sh000300', 'sh000016', 'sh000905', 'sh000852', 'sh000922',
         'sz399006', 'sh000688', 'sh000015', 'sh000991', 'sz399986',
         'sh950096', 'sh931071']
# 000300沪深300 000016上证50 000905中证500 000852中证1000 000922中证红利
# 399006创业板指 000688科创50 000015红利指数(上证红利) 000991全指医药? 399986中证银行
# 950096(中证红利低波? 实际是930955 红利低波) 931071(中证红利低波动=H30269?)

r = smart_get('https://qt.gtimg.cn/q=' + ','.join(CODES))
r.encoding = 'gbk'
data = _parse_tencent(r.text)
for k, v in data.items():
    print(f"{k} {v['name']:<8} 点位{v['price']} 涨跌{v['change_pct']}% PE_TTM={v['pe_ttm']} PB={v['pb']} 时间{v['time']}")
