"""Requested Decimal60 adjudication of two registered B453 discrepancies only.
453 ignores the numerical Y: stock bars determine full51-day availability.
No forecasts, extra losses or diagnostic slices are produced.
"""
from pathlib import Path
import importlib.util
from decimal import Decimal,localcontext
import datetime as dt
import hashlib,json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
spec=importlib.util.spec_from_file_location('checked453',Path(__file__).with_name('krugi453_455.py'));a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
D=Decimal;ZERO=D(0);ONE=D(1);QKEYS=[('PHOR',pd.Timestamp('2022-09-21')),('SBER',pd.Timestamp('2024-06-25'))];STOP=max(d for t,d in QKEYS)
MANIFEST=[]

def exact_indices(stop=STOP):
 columns=[]
 for name in a.sector.NAMES:
  raw=pq.read_table(a.sector.ARCHIVE/f'{name}.parquet',columns=['begin','end','close'],filters=[('begin','>=','2014-01-01'),('begin','<',str(stop.date())),('end','<',str(stop.date()))]).to_pandas()
  assert pd.to_datetime(raw.begin).lt(stop).all() and pd.to_datetime(raw.end).lt(stop).all()
  stats=a.sector.daily(raw);values=[(D.from_float(float(r))/D.from_float(float(e))).ln() for r,e in zip(stats.r,stats.e)]
  columns.append(pd.Series(values,index=pd.DatetimeIndex(stats.date),name=name,dtype=object))
  MANIFEST.append(dict(kind=name,rows=len(raw),first=str(stats.date.min()),last=str(stats.date.max()),sha256=hashlib.sha256(pd.util.hash_pandas_object(raw,index=False).to_numpy().tobytes()).hexdigest()))
 return pd.concat(columns,axis=1).dropna().sort_index()

def stock_calendar(ticker,stop=STOP):
 raw=pd.read_parquet(a.source.old.bars.DIR/f'{ticker}.parquet',columns=['timestamp','open','high','low','close'],filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),('timestamp','<',stop)])
 assert raw.timestamp.lt(stop).all() and raw.timestamp.ge('2014-01-01').all() and not raw.timestamp.duplicated().any()
 p=raw.loc[raw.timestamp.dt.time.ge(dt.time(10))&raw.timestamp.dt.time.le(dt.time(18,20))].copy()
 prices=p[['open','high','low','close']].to_numpy();assert np.isfinite(prices).all() and (prices>0).all() and p.high.ge(p.low).all()
 p['date']=p.timestamp.dt.normalize();p['minute']=(p.timestamp-p.date).dt.total_seconds()/60
 counts=p.groupby('date').size();inside=p.minute.isin(np.arange(600,1101,10)).groupby(p.date).all();days=counts.index[(counts==51)&inside]
 MANIFEST.append(dict(kind=ticker,rows=len(raw),first=str(days.min()),last=str(days.max()),sha256=hashlib.sha256(pd.util.hash_pandas_object(p,index=False).to_numpy().tobytes()).hexdigest()))
 return days

def signals(frame):
 X=frame.to_numpy(dtype=object);n=len(X);AA=[ZERO];AX=[[ZERO] for j in range(7)];XX=[[ZERO] for j in range(7)]
 for row in X:
  A=row[7];AA.append(AA[-1]+A*A)
  for j in range(7):AX[j].append(AX[j][-1]+A*row[j]);XX[j].append(XX[j][-1]+row[j]*row[j])
 out=[]
 for i in range(63,n):
  aa=AA[i]-AA[i-63]
  if aa==0:out.append([ZERO]*3);continue
  z=[]
  for j in range(7):
   ax=AX[j][i]-AX[j][i-63];xx=XX[j][i]-XX[j][i-63];beta=ax/aa;energy=xx-ax*ax/aa
   if energy<=0:energy=sum(((X[l,j]-beta*X[l,7])**2 for l in range(i-63,i)),ZERO)
   if energy==0:z=[];break
   z.append((X[i,j]-beta*X[i,7])/(energy/D(63)).sqrt())
  if not z:out.append([ZERO]*3);continue
  mean=sum(z,ZERO)/D(7);strength=sum(map(abs,z),ZERO)/D(7);dispersion=(sum(((v-mean)**2 for v in z),ZERO)/D(7)).sqrt()
  out.append([min(D(3),max(D(-3),v)) for v in [mean,strength,dispersion]])
 return pd.DataFrame(out,index=frame.index[63:],columns=['x1','x2','x3'])

def design(query,indices):
 x=np.full((len(query),3),ZERO,dtype=object)
 for ticker,ix in query.groupby('ticker',sort=False).indices.items():
  common=indices.loc[indices.index.intersection(stock_calendar(ticker))];s=signals(common);values=s.to_numpy(dtype=object);days=s.index
  prefix=np.vstack([np.full((1,3),ZERO,dtype=object),np.cumsum(values,axis=0)])
  for i in ix:
   t=query.date.iloc[i];pos=days.searchsorted(t,side='left')
   if pos>=5 and (t-days[pos-1]).days<=7:x[i]=(prefix[pos]-prefix[pos-5])/D(5)
  print('PASS Decimal60 source and signals',ticker,len(common),len(s),flush=True)
 return x

def solve(H,g):
 A=[[H[i][j] for j in range(3)]+[g[i]] for i in range(3)]
 for j in range(3):
  pivot=max(range(j,3),key=lambda i:abs(A[i][j]));A[j],A[pivot]=A[pivot],A[j];d=A[j][j];assert d!=0
  A[j]=[v/d for v in A[j]]
  for i in range(3):
   if i!=j:
    multiplier=A[i][j];A[i]=[u-multiplier*v for u,v in zip(A[i],A[j])]
 return [A[i][3] for i in range(3)]

def ridge(p,x,ticker,date,k=5):
 H=[[ZERO for j in range(3)] for i in range(3)];g=[ZERO]*3;local=[[ZERO for j in range(3)] for i in range(3)];q=[ZERO]*3
 mask=p.tp.lt(date).to_numpy()
 for row in np.flatnonzero(mask):
  v=x[row];y=min(D(8),max(D(1)/D(8),D.from_float(float(p.rv.iloc[row]))/D.from_float(float(p[a.BASE].iloc[row]))))-ONE
  for i in range(3):
   g[i]+=v[i]*y
   if p.ticker.iloc[row]==ticker:q[i]+=v[i]*y
   for j in range(3):
    term=v[i]*v[j];H[i][j]+=term
    if p.ticker.iloc[row]==ticker:local[i][j]+=term
 common=solve([[H[i][j]+(D(17) if i==j else ZERO) for j in range(3)] for i in range(3)],g)
 beta=solve([[local[i][j]+(D(k) if i==j else ZERO) for j in range(3)] for i in range(3)],[q[i]+D(k)*common[i] for i in range(3)])
 ix=np.flatnonzero(p.ticker.eq(ticker)&p.date.eq(date));assert len(ix)==1;ix=ix[0];B=sum((b*v for b,v in zip(beta,x[ix])),ZERO)
 B=min(D(2).ln(),max(-D(2).ln(),B))
 return ix,beta,B

def audit():
 with localcontext() as ctx:
  ctx.prec=60
  # Only previously opened H152 history, maturity strictly before latest checked query.
  p=pd.read_parquet(a.DATA/f'krug_152/{a.BASE}_full_h5.parquet',columns=['ticker','date','tp','rv',a.BASE],filters=[('date','<=',STOP)]).reset_index(drop=True)
  indices=exact_indices();x=design(p,indices)
  current=pd.read_parquet(a.DATA/'krug_453/H453_P5_full_h5.parquet',columns=['ticker','date','B'])
  initial=pd.read_csv(a.ROOT/'proverka/PRECISION453_FIRST_FAILURE.csv',float_precision='round_trip').set_index(['ticker','date'])
  rows=[]
  for ticker,date in QKEYS:
   ix,beta,B=ridge(p,x,ticker,date);saved=current.loc[current.ticker.eq(ticker)&current.date.eq(date)].B.iloc[0];original=initial.loc[(ticker,str(date))].own_B
   tolerance=D.from_float(1e-14)+D.from_float(1e-12)*abs(B)
   row=dict(ticker=ticker,date=str(date),B_decimal60=str(B),B_saved=float(saved),B_independent_initial=float(original),error_saved=str(abs(D.from_float(float(saved))-B)),error_independent_initial=str(abs(D.from_float(float(original))-B)),tolerance=str(tolerance),saved_pass=bool(abs(D.from_float(float(saved))-B)<=tolerance),independent_pass=bool(abs(D.from_float(float(original))-B)<=tolerance),beta_decimal60=list(map(str,beta)),x_decimal60=list(map(str,x[ix])))
   rows.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
  (a.ROOT/'proverka/PRECISION453_DECIMAL.json').write_text(json.dumps(dict(precision=60,source_stop_exclusive=str(STOP),source='original binary OHLC day grids and index begin/end/close; Decimal logarithms; 453 has no numerical Y dependence',rows=rows),ensure_ascii=False,indent=2)+'\n')
  pd.DataFrame(MANIFEST).to_csv(a.ROOT/'proverka/PRECISION453_DECIMAL_INPUT.csv',index=False)
if __name__=='__main__':audit()
