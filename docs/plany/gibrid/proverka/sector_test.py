"""Synthetic checks of the independent sector inventory reader, no archive reads."""
from pathlib import Path
import importlib.util
import hashlib
import pandas as pd
import numpy as np
spec=importlib.util.spec_from_file_location('sector',Path(__file__).with_name('sector_audit.py'));a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
t=pd.date_range('2018-01-02 10:00',periods=10,freq='10min')
p=pd.DataFrame({'begin':t,'end':t+pd.Timedelta(minutes=9),'close':np.arange(1.,11.)})
d=a.daily(p);assert len(d)==1 and d.r.iloc[0]==10 and d.e.iloc[0]==3 and d.n.iloc[0]==10
assert a.sha(d)==hashlib.sha256(f'2018-01-02|10|{float(10).hex()}|{float(3).hex()}\n'.encode()).hexdigest()
assert a.daily(p.iloc[:-1]).empty
extra=pd.DataFrame({'begin':pd.to_datetime(['2018-01-02 09:59','2018-01-02 18:20','2018-01-02 18:29']),'end':pd.to_datetime(['2018-01-02 10:00','2018-01-02 18:30','2018-01-03 00:01']),'close':[100.,200.,300.]})
pd.testing.assert_frame_equal(d,a.daily(pd.concat([p,extra],ignore_index=True)))
for bad in (pd.concat([p,p.iloc[:1]]),p.assign(close=0.),p.assign(end=p.begin-pd.Timedelta(seconds=1))):
 try:a.daily(bad)
 except AssertionError:pass
 else:raise AssertionError('Malformed archive not rejected')
print('PASS synthetic minimum10, exact float.hex SHA, clocks, same-day, duplicate/price/end guards; no archive observations')
