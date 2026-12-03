# -*- coding: utf-8 -*-
import sys
sys.path.insert(0, r'E:\onedrive\文档\Practice\free_market_data')
from marketdata.client import smart_get

url = 'https://www.csindex.com.cn/csindex-home/perf/index-perf'
params = {'indexCode': '000300', 'startDate': '20260101', 'endDate': '20991231'}
r = smart_get(url, params=params, timeout=15)
r.encoding = r.apparent_encoding or 'utf-8'
j = r.json()
print('keys:', list(j.keys()))
data = j.get('data') or []
print('n_rows:', len(data))
if data:
    print('row0 type:', type(data[0]))
    print('row0:', data[0])
    print('row-1:', data[-1])
