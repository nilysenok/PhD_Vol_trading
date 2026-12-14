"""Independent R4: rational moments and Decimal70 log geometry; no author import."""
from pathlib import Path
import importlib.util
from fractions import Fraction
from decimal import Decimal,localcontext
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('r3_own',Path(__file__).resolve().parent.parent/'r3/independent.py');r3=importlib.util.module_from_spec(spec);spec.loader.exec_module(r3)
QCOL,NAMES,frac,exactsum,clipped=r3.QCOL,r3.NAMES,r3.frac,r3.exactsum,r3.clipped
RULES=['B','E','M0','D','U','T','W','S','R']
def dec(x):
 return Decimal(x.numerator)/Decimal(x.denominator) if isinstance(x,Fraction) else Decimal.from_float(float(x))
def geometry(row):
 lo,hi=min(frac(row.F),frac(row.G)),max(frac(row.F),frac(row.G));values=[frac(row[k]) for k in NAMES];l,u=min(values),max(values)
 return lo,hi,l,u,(dec(lo)/dec(l)).ln(),(dec(u)/dec(hi)).ln()
def rules(row,m0,dbar,ubar):
 """All comparisons with m0 are exact; actual and mirrored bounds are rational."""
 with localcontext() as ctx:
  ctx.prec=70;lo,hi,l,u,d,up=geometry(row);v0=dbar+ubar;v1=d+up;a0=dbar/v0 if v0 else Decimal('.5');a1=d/v1 if v1 else a0;md=dec(m0)
  def projected(x,y):return float(max(dec(lo)*(-x).exp(),min(dec(hi)*y.exp(),md)))
  out=dict(L0=float(lo),U0=float(hi),L1=float(l),U1=float(u),d=float(d),u=float(up),dbar=float(dbar),ubar=float(ubar),v0=float(v0),v1=float(v1),a0=float(a0),a1=float(a1),down=l<lo,up=u>hi,below=m0<lo,above=m0>hi,inside=lo<=m0<=hi)
  out.update(B=float(clipped(m0,lo,hi)),E=float(clipped(m0,l,u)),M0=float(m0),D=float(clipped(m0,l,hi)),U=float(clipped(m0,lo,u)),T=projected(dbar,ubar),W=projected(v1*a0,v1*(1-a0)),S=projected(v0*a1,v0*(1-a1)),R=float(clipped(m0,lo*hi/u,lo*hi/l)))
  return out

def predict(query,history):
 assert list(query.columns)==QCOL,'target fields forbidden in QUERY';assert not query.duplicated(['ticker','date']).any();assert not history.duplicated(['ticker','date']).any();assert np.isfinite(query[NAMES]).all().all() and query[NAMES].gt(0).all().all();out=[]
 with localcontext() as ctx:
  ctx.prec=70
  for quarter,ix in query.groupby(query.date.dt.to_period('Q'),sort=True).indices.items():
   tau=quarter.start_time;train=history.loc[history.date.lt(tau)&history.tp.lt(tau)].reset_index(drop=True);assert np.isfinite(train[['rv']+NAMES]).all().all() and train[['rv']+NAMES].gt(0).all().all();groups={};personal={};widths={};allwidth=[]
   for _,r in train.iterrows():
    sign=int(r.F>r.G)-int(r.F<r.G);z=frac(r.rv)/frac(r.F);groups.setdefault(sign,[]).append(z);personal.setdefault((sign,r.ticker),[]).append(z);g=geometry(r);pair=(g[4],g[5]);widths.setdefault(r.ticker,[]).append(pair);allwidth.append(pair)
   moment={s:(len(z),exactsum(z)) for s,z in groups.items()};ownmoment={key:(len(z),exactsum(z)) for key,z in personal.items()};global_d=sum((x for x,y in allwidth),Decimal(0))/len(allwidth) if allwidth else Decimal(0);global_u=sum((y for x,y in allwidth),Decimal(0))/len(allwidth) if allwidth else Decimal(0);cache={}
   for i in ix:
    row=query.iloc[i];s=int(row.F>row.G)-int(row.F<row.G);key=(s,row.ticker)
    if key not in cache:
     N,total=moment.get(s,(0,Fraction(0)));n,own=ownmoment.get(key,(0,Fraction(0)));M=(total+17)/(N+17);T=(own+17*M)/(n+17);pairs=widths.get(row.ticker,[]);Ni=len(pairs);db=(sum((d for d,u in pairs),Decimal(0))+17*global_d)/(Ni+17);ub=(sum((u for d,u in pairs),Decimal(0))+17*global_u)/(Ni+17);cache[key]=(N,n,Ni,T,db,ub)
    N,n,Ni,T,db,ub=cache[key];result=rules(row,frac(row.F)*T,db,ub);result.update(_i=i,quarter=quarter.quarter,s=s,N=N,n=n,Ni=Ni);out.append(result)
 if not len(query):return query.copy()
 add=pd.DataFrame(out).set_index('_i').reindex(range(len(query)));result=query.copy().reset_index(drop=True)
 for col in add:result[col]=add[col].to_numpy()
 return result
