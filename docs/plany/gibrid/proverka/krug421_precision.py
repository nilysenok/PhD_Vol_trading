"""Technical high-precision check of registered partial-network signals; no losses."""
from pathlib import Path
import importlib.util
from decimal import Decimal,localcontext
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked420',Path(__file__).with_name('krugi420_422.py'));a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
D=Decimal.from_float

def inverse(matrix):
 size=len(matrix);v=[list(row)+[Decimal(int(i==j)) for j in range(size)] for i,row in enumerate(matrix)]
 for i in range(size):
  pivot=max(range(i,size),key=lambda j:abs(v[j][i]));v[i],v[pivot]=v[pivot],v[i];z=v[i][i];assert z
  v[i]=[x/z for x in v[i]]
  for j in range(size):
   if j!=i:
    z=v[j][i];v[j]=[x-z*y for x,y in zip(v[j],v[i])]
 return [row[size:] for row in v]

def exact(window,current,i):
 with localcontext() as ctx:
  ctx.prec=60;n,m=window.shape
  cols=[[D(float(window[t,j])) for t in range(n)] for j in range(m)]
  means=[sum(v)/n for v in cols];center=[[x-means[j] for x in col] for j,col in enumerate(cols)]
  covariance=[[sum(x*y for x,y in zip(left,right)) for right in center] for left in center]
  sd=[covariance[j][j].sqrt() for j in range(m)]
  R=[[covariance[j][k]/(sd[j]*sd[k]) if sd[j]*sd[k] else Decimal(0) for k in range(m)] for j in range(m)]
  ridge=Decimal(17)/252;P=inverse([[R[j][k]+(ridge if j==k else 0) for k in range(m)] for j in range(m)])
  weights=[-P[i][j]/(P[i][i]*P[j][j]).sqrt() if j!=i else Decimal(0) for j in range(m)]
  neg=[max(-x,Decimal(0)) for x in weights];total=sum(neg)
  value=sum(w*D(float(x)) for w,x in zip(neg,current))/total if total>Decimal('1e-12') else Decimal(0)
  return float(value),float(total),np.array([float(w) for w in weights])

def run():
 a.APPROVED.add(421);a.require_gate(421);Y,E=a.raw('full')
 p=pd.read_parquet(a.DATA/'krug_421/H421_P5_full_h1.parquet',columns=['ticker','date','source_date','x1','x2','x3'])
 x,date=a.old.features(p,a.history('full',1,421),1)
 np.testing.assert_array_equal(date,p.source_date.to_numpy())
 print('x3 max error',np.max(abs(x[:,2]-p.x3.to_numpy())),flush=True)
 bad=np.flatnonzero(abs(x[:,1]-p.x2.to_numpy())>1e-14+1e-12*abs(p.x2.to_numpy()));print('bad count',len(bad),flush=True)
 rows=[];cache={}
 for index in bad:
  row=p.iloc[index];position=Y.index.get_loc(pd.Timestamp(date[index]));i=Y.columns.get_loc(row.ticker);window=Y.to_numpy()[position-252:position];current=E.to_numpy()[position]
  key=(position,i)
  if key not in cache:cache[key]=exact(window,current,i)
  truth,total,weights=cache[key]
  R=np.corrcoef(window,rowvar=False);constant=np.ptp(window,axis=0)==0;R[constant,:]=0;R[:,constant]=0
  P=np.linalg.inv(R+(17/252)*np.eye(17));W=-P/np.sqrt(np.outer(np.diag(P),np.diag(P)));np.fill_diagonal(W,0.)
  library=a.signal(W,current)[i,1]
  item=dict(index=int(index),ticker=row.ticker,date=row.date,source_date=date[index],own=float(x[index,1]),saved=float(row.x2),decimal60=truth,numpy_corrcoef=float(library),negative_sum=total,own_minus_exact=float(x[index,1]-truth),saved_minus_exact=float(row.x2-truth))
  print(item,flush=True);rows.append(item)
 pd.DataFrame(rows).to_csv(a.ROOT/'proverka/PRECISION_421_SIGNALS.csv',index=False)
 print('Technical registered x2 only; no forecasts, QLIKE or new evaluation slices.',flush=True)
if __name__=='__main__':run()
