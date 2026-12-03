# -*- coding: utf-8 -*-
import akshare as ak

print(ak.interface_info('index_value_csindex'))
print()
try:
    df = ak.index_value_csindex(symbol='000922')  # 中证红利
    print(df.columns.tolist())
    print(df.tail(3).to_string(index=False))
except Exception as e:
    print('ERR', type(e).__name__, str(e)[:300])
