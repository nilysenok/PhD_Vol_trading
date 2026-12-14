"""Synthetic registered RVI grid and hash checks; no archive observations."""
from pathlib import Path
import importlib.util
import hashlib
import pandas as pd
import numpy as np
spec=importlib.util.spec_from_file_location('rvi',Path(__file__).with_name('rvi470_audit.py'));a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
t=pd.date_range('2000-01-03 10:00',periods=51,freq='10min');c=np.r_[1.,np.arange(1.,51.)]
p=pd.DataFrame({'begin':t,'end':t+pd.Timedelta(minutes=9,seconds=59),'close':c});r=a.inspect(p)
assert r['raw_bars']==r['grid_bars']==r['valid_end_bars']==51 and r['full_days']==1 and r['unchanged_pairs']==1 and r['all_pairs']==50
expect='2000-01-03|'+'|'.join(float(v).hex() for v in c)+'\n';assert r['sha256']==hashlib.sha256(expect.encode()).hexdigest()
assert a.inspect(p.iloc[:-1])['full_days']==0
q=p.copy();q.loc[0,'end']=q.loc[0,'begin']+pd.Timedelta(minutes=10);r=a.inspect(q);assert r['grid_bars']==51 and r['valid_end_bars']==50 and r['full_days']==0
q=p.copy();q.loc[0,'begin']+=pd.Timedelta(seconds=1);r=a.inspect(q);assert r['raw_bars']==51 and r['grid_bars']==50
for bad in (pd.concat([p,p.iloc[:1]]),p.assign(close=0.),p.assign(end=p.begin-pd.Timedelta(seconds=1)),p.assign(end=p.end+pd.Timedelta(days=1))):
 try:a.inspect(bad)
 except AssertionError:pass
 else:raise AssertionError('Malformed source accepted')
print('PASS exact51 grid/seconds/strictend/complete-day/50adjacent-pairs/manualSHA; duplicate,date,price,duration guards; synthetic only')
