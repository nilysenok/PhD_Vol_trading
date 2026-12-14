"""Independent R5 exact moments and Decimal70 log caps; no author import."""
from pathlib import Path
import importlib.util
from fractions import Fraction
from decimal import Decimal,localcontext
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('r4_own',Path(__file__).resolve().parent.parent/'r4/independent.py');r4=importlib.util.module_from_spec(spec);spec.loader.exec_module(r4)
r3=r4.r3;QCOL,NAMES,frac,exactsum,clipped=r3.QCOL,r3.NAMES,r3.frac,r3.exactsum,r3.clipped
BASE=['B','D','T','A','ZG']+[f'X{k}' for k in range(1,17)];RULES=[f'{p}_{level}' for level in ['M','C'] for p in BASE]
def assignments(names):
 names=tuple(sorted(names));assert len(names)==17 and len(set(names))==17;return {t:[names[(i+k)%17] for k in range(1,17)] for i,t in enumerate(names)}
def predict(query,history,names):
 assert list(query.columns)==QCOL;assert not query.duplicated(['ticker','date']).any() and not history.duplicated(['ticker','date']).any();assert np.isfinite(query[NAMES]).all().all() and query[NAMES].gt(0).all().all();names=tuple(sorted(names));donors=assignments(names);assert set(query.ticker).issubset(names) and set(history.ticker).issubset(names);out=[]
 with localcontext() as ctx:
  ctx.prec=70
  for quarter,ix in query.groupby(query.date.dt.to_period('Q'),sort=True).indices.items():
   tau=quarter.start_time;t=history.loc[history.date.lt(tau)&history.tp.lt(tau)].reset_index(drop=True);assert np.isfinite(t[['rv']+NAMES]).all().all() and t[['rv']+NAMES].gt(0).all().all();groups={};personal={};widths={x:[] for x in names};allz=[];alld=[]
   for _,row in t.iterrows():
    s=int(row.F>row.G)-int(row.F<row.G);z=frac(row.rv)/frac(row.F);d=r4.geometry(row)[4];groups.setdefault(s,[]).append(z);personal.setdefault((s,row.ticker),[]).append(z);widths[row.ticker].append(d);allz.append(z);alld.append(d)
   moment={s:(len(z),exactsum(z)) for s,z in groups.items()};ownmoment={key:(len(z),exactsum(z)) for key,z in personal.items()};Nall=len(t);c=(exactsum(allz)+17)/(Nall+17);a=sum(alld,Decimal(0))/Nall if Nall else Decimal(0);typical={ticker:(sum(ds,Decimal(0))+17*a)/(len(ds)+17) for ticker,ds in widths.items()};cache={}
   for i in ix:
    row=query.iloc[i];s=int(row.F>row.G)-int(row.F<row.G);key=(s,row.ticker)
    if key not in cache:
     N,S=moment.get(s,(0,Fraction(0)));n,r=ownmoment.get(key,(0,Fraction(0)));market=(S+17)/(N+17);cache[key]=(N,n,(r+17*market)/(n+17))
    N,n,m=cache[key];F=frac(row.F);lo,hi,l,upper,d,_=r4.geometry(row);ti=typical[row.ticker];Z=bool(row.f1<row.f5<row.F and row.g1<row.g5<row.G);r=dict(_i=i,quarter=quarter.quarter,s=s,N=N,n=n,Ni=len(widths[row.ticker]),Nall=Nall,L0=float(lo),U0=float(hi),L1=float(l),d=float(d),a=float(a),t=float(ti),Z=Z,M=float(F*m),C=float(F*c))
    for level,scale in [('M',m),('C',c)]:
     mean=F*scale;md=r4.dec(mean)
     def cap(x):return float(max(r4.dec(lo)*(-x).exp(),min(r4.dec(hi),md)))
     B=float(clipped(mean,lo,hi));T=cap(ti);r.update({f'B_{level}':B,f'D_{level}':float(clipped(mean,l,hi)),f'T_{level}':T,f'A_{level}':cap(a),f'ZG_{level}':T if Z else B})
     for k,name in enumerate(donors[row.ticker],1):r[f'X{k}_{level}']=cap(typical[name])
    out.append(r)
 if not len(query):return query.copy()
 add=pd.DataFrame(out).set_index('_i').reindex(range(len(query)));result=query.copy().reset_index(drop=True)
 for col in add:result[col]=add[col].to_numpy()
 return result
