"""Independent 60-digit control; compares forecasts only, no new loss scores."""
from pathlib import Path
import importlib.util
import subprocess
import numpy as np
import pandas as pd

def load(name):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
a=load('krugi378_380');decimal=load('krug378_precision')
def run():
 path=a.ROOT/'precision378/CONTROL.csv';relative=str(path.relative_to(a.ROOT.parents[2]))
 assert path.read_bytes()==subprocess.check_output(['git','show','4bcd5bca0:'+relative],cwd=a.ROOT.parents[2])
 control=pd.read_csv(path,parse_dates=['date']);keys=['n','period','h','k','ticker','date'];assert len(control)==12 and not control.duplicated(keys).any()
 expected=control.set_index(keys);rows=[];compared=0;maximum=0.;control_maximum=0.
 for n in (378,379,380):
  a.APPROVED.add(n);a.require_gate(n)
  for period in ('full','T2019','extended'):
   for h in (1,5,22):
    p=a.old.old.frozen(period,h);independent,date=a.old.features(p,a.old.history(period,n-3),h)
    source=pd.read_parquet(a.DATA/f'krug_{n-3}/H{n-3}_P22_{period}_h{h}.parquet')
    pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],source[['ticker','date','tp','rv']],check_exact=True)
    np.testing.assert_array_equal(date,source.source_date.to_numpy())
    X=source[['x1','x2','x3']].to_numpy();np.testing.assert_allclose(independent,X,rtol=1e-12,atol=1e-14)
    for k in (5,22,63):
     value=a.reliable(p,X,p,X,k);legacy=pd.read_parquet(a.DATA/f'krug_{n}/H{n}_P{k}_{period}_h{h}.parquet')
     np.testing.assert_array_equal(X,legacy[['x1','x2','x3']].to_numpy())
     for col in ('z','u','vg','vl','vc','B'):np.testing.assert_allclose(value[col],legacy[col],rtol=1e-12,atol=1e-14)
     np.testing.assert_allclose(value['beta'],legacy[['b1','b2','b3']],rtol=1e-12,atol=1e-14)
     old_f=p.C.to_numpy()*(p.M.to_numpy()*(p.w.to_numpy()*p.f_harj.to_numpy()+(1-p.w.to_numpy())*p.L.to_numpy())*np.exp(value['B'])+p.D.to_numpy())
     revised=old_f.copy();selected=(value['vg']+value['vl']>0)&(value['W']<=.01*(value['vg']+value['vl']))
     for index in np.flatnonzero(selected):
      exact=decimal.exact(p,X,index,k);beta=np.array([exact[f'b{j}'] for j in (1,2,3)])
      B=float(np.clip(np.sum(X[index]*beta),-np.log(2),np.log(2)))
      row=p.iloc[index];forecast=float(row.C*(row.M*(row.w*row.f_harj+(1-row.w)*row.L)*np.exp(B)+row.D))
      item=dict(n=n,period=period,h=h,k=k,ticker=row.ticker,date=row.date,u=exact['u'],B=B,b1=beta[0],b2=beta[1],b3=beta[2],forecast=forecast)
      key=tuple(item[col] for col in keys);assert key in expected.index
      cols=['u','b1','b2','b3','B','forecast'];target=expected.loc[key,cols].to_numpy(float);own=np.array([item[col] for col in cols])
      np.testing.assert_allclose(own,target,rtol=1e-12,atol=1e-14);control_maximum=max(control_maximum,float(abs(own-target).max()))
      revised[index]=forecast;rows.append(item)
     stored=legacy[f'H{n}_P{k}'].to_numpy();np.testing.assert_allclose(revised,stored,rtol=1e-12,atol=1e-14)
     maximum=max(maximum,float(abs(revised-stored).max()));compared+=len(stored)
    print('PASS corrected coefficient controls and all legacy forecasts',n,period,h,flush=True)
 assert len(rows)==len(control) and set(tuple(row[c] for c in keys) for row in rows)==set(expected.index)
 pd.DataFrame(rows).to_csv(a.ROOT/'proverka/CONTROL_378_INDEPENDENT.csv',index=False)
 print('PASS',len(rows),'selected controls, maximum coefficient/control difference',control_maximum,flush=True)
 print('PASS',compared,'all forecasts unchanged within original tolerance; max',maximum,flush=True)
 print('No QLIKE, other new scores, model selection or fitted components.',flush=True)
if __name__=='__main__':run()
