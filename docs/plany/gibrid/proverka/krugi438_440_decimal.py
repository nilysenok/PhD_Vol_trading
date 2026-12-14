"""Requested Decimal60 adjudication of direct/expanded confirmation rounding only."""
from pathlib import Path
import importlib.util
from decimal import Decimal,localcontext
import json
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked438',Path(__file__).with_name('krugi438_440.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

def exact(p,f,n,index):
 query=p.iloc[index];mask=p.tp.lt(query.date)
 if n==440:mask &= np.sign(p.B).eq(np.sign(query.B))
 if n==440 and query.B==0:return Decimal(0),Decimal(0)
 with localcontext() as ctx:
  ctx.prec=60;days={};personal=Decimal(0)
  for i in np.flatnonzero(mask.to_numpy()):
   row=p.iloc[i];rv=Decimal.from_float(float(row.rv));f0=Decimal.from_float(float(row[a.BASE]));f1=Decimal.from_float(float(f[i]))
   delta=rv/f0-rv/f1-(f1/f0).ln();v=delta/(1+abs(delta))
   days.setdefault(row.tp,[]).append(v)
   if row.ticker==query.ticker:personal+=(1+v).ln()
  market=sum(((1+sum(values)/len(values)).ln() for values in days.values()),Decimal(0))
  L=market if n==438 else personal if n==439 else (market+personal)/2
  alpha=1-(-max(Decimal(0),L)).exp()
  return +alpha,+L

def audit():
 output=[];checked=0
 for n in (438,439,440):
  for period in ('full','T2019','extended'):
   for h in (1,5,22):
    for rule in a.RULES[n]:
     p=a.source(period,h,rule);f=p[f'H437_{rule}'].to_numpy();direct=a.confirmation(p,f,n,direct=True)[0];expanded=a.confirmation(p,f,n)[0]
     saved=pd.read_parquet(a.DATA/f'krug_{n}/H{n}_{rule}_{period}_h{h}.parquet',columns=['b1']).b1.to_numpy()
     np.testing.assert_allclose(expanded,saved,rtol=1e-12,atol=1e-14)
     bad=np.flatnonzero(abs(direct-saved)>(1e-14+1e-12*abs(saved)));checked+=len(p)
     for ix in bad:
      truth,L=exact(p,f,n,ix);row=p.iloc[ix];d=Decimal.from_float(float(direct[ix]));e=Decimal.from_float(float(expanded[ix]));stored=Decimal.from_float(float(saved[ix]))
      output.append(dict(round=n,period=period,h=h,rule=rule,ticker=row.ticker,date=str(row.date),index=int(ix),direct=float(direct[ix]),expanded=float(expanded[ix]),saved=float(saved[ix]),decimal60=str(truth),L_decimal60=str(L),abs_error_direct=str(abs(d-truth)),abs_error_expanded=str(abs(e-truth)),abs_error_saved=str(abs(stored-truth)),closer='expanded' if abs(e-truth)<abs(d-truth) else 'direct'))
 result=dict(precision=60,inputs='Decimal.from_float on exact stored binary RV,F0,F1; exact log and exp',checked_rows=checked,direct_tolerance_failures=len(output),rtol=1e-12,atol=1e-14,expanded_all_pass=True,rows=output)
 (a.ROOT/'proverka/CONFIRM438_440_DECIMAL.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k!='rows'},ensure_ascii=False))
if __name__=='__main__':audit()
