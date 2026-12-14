"""Independent R6: eliminate row factors and solve two log-column effects."""
from pathlib import Path
import importlib.util
from decimal import Decimal,localcontext
from fractions import Fraction
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('r5_own',Path(__file__).resolve().parent.parent/'r5/independent.py');r5=importlib.util.module_from_spec(spec);spec.loader.exec_module(r5)
r4,r3,frac,exactsum=r5.r4,r5.r3,r5.frac,r5.exactsum
STATES=(-1,0,1);RULES=['C','S','I','H','B0','BS','BI','BA'];QCOL=['ticker','date','F','G'];PRECISION=110;TOL=Decimal('1e-85')
def dec(x):return Decimal(x.numerator)/Decimal(x.denominator) if isinstance(x,Fraction) else Decimal.from_float(float(x))
def sign(x):return int(x>0)-int(x<0)
def solve(w,h):
 """Independent convex Newton system after analytic elimination of row factors."""
 with localcontext() as ctx:
  ctx.prec=PRECISION;w=[[Decimal(v) for v in row] for row in w];h=[[dec(v) if not isinstance(v,Decimal) else v for v in row] for row in h];R=[sum((x*y for x,y in zip(wi,hi)),Decimal(0)) for wi,hi in zip(w,h)];C=[sum((w[i][s]*h[i][s] for i in range(len(w))),Decimal(0)) for s in range(3)];assert all(x>0 for row in w+h for x in row)
  def evaluate(theta):
   beta=[Decimal(1)]+[t.exp() for t in theta];den=[sum((x*y for x,y in zip(row,beta)),Decimal(0)) for row in w];p=[[x*b/d for x,b in zip(row,beta)] for row,d in zip(w,den)];ba=[[r*b/d for b in beta] for r,d in zip(R,den)];cols=[sum((w[i][s]*ba[i][s] for i in range(len(w))),Decimal(0)) for s in range(3)];error=max(abs(x-y)/y for x,y in zip(cols,C));return error,ba,p,cols
  theta=[Decimal(0),Decimal(0)]
  for iteration in range(10000):
   error,ba,p,cols=evaluate(theta)
   if error<=TOL:
    rows=[sum((x*y for x,y in zip(wi,bi)),Decimal(0)) for wi,bi in zip(w,ba)];res=max(error,max(abs(x-y)/y for x,y in zip(rows,R)));assert res<=TOL;return ba,res,iteration
   g1,g2=cols[1]-C[1],cols[2]-C[2];a=sum((r*pi[1]*(1-pi[1]) for r,pi in zip(R,p)),Decimal(0));b=-sum((r*pi[1]*pi[2] for r,pi in zip(R,p)),Decimal(0));d=sum((r*pi[2]*(1-pi[2]) for r,pi in zip(R,p)),Decimal(0));det=a*d-b*b;assert det>0;step=[(d*g1-b*g2)/det,(a*g2-b*g1)/det];alpha=Decimal(1)
   for _ in range(1000):
    proposed=[x-alpha*y for x,y in zip(theta,step)];candidate=evaluate(proposed)
    if candidate[0]<error:theta=proposed;break
    alpha/=2
   else:raise ArithmeticError('Newton line search')
  raise ArithmeticError('Newton did not converge')

def rectangle(counts,i,s):
 return counts[i][s]>0 and any(j!=i and u!=s and counts[i][u]>0 and counts[j][s]>0 and counts[j][u]>0 for j in range(len(counts)) for u in range(3))
def fit(history,names):
 with localcontext() as ctx:
  ctx.prec=PRECISION;index={t:i for i,t in enumerate(names)};values=[[[] for s in STATES] for t in names];ds=[]
  for row in history.itertuples(index=False):
   values[index[row.ticker]][STATES.index(sign(row.F-row.G))].append(frac(row.rv)/frac(row.F));series=pd.Series(row._asdict());ds.append(r4.geometry(series)[4])
  n=[[len(v) for v in row] for row in values];sums=[[exactsum(v) for v in row] for row in values];total=sum((v for row in sums for v in row),Fraction(0));N=sum(sum(row) for row in n);C=(total+17)/(N+17);S=[(sum((row[s] for row in sums),Fraction(0))+17)/(sum(row[s] for row in n)+17) for s in range(3)];I=[(sum(row,Fraction(0))+17*C)/(sum(n[i])+17) for i,row in enumerate(sums)];H=[[(sums[i][s]+17*S[s])/(n[i][s]+17) for s in range(3)] for i in range(17)];w=[[v+17 for v in row] for row in n];B0=sum((w[i][s]*H[i][s] for i in range(17) for s in range(3)),Fraction(0))/sum(sum(row) for row in w);BS=[sum((w[i][s]*H[i][s] for i in range(17)),Fraction(0))/sum(row[s] for row in w) for s in range(3)];BI=[sum((x*y for x,y in zip(wi,hi)),Fraction(0))/sum(wi) for wi,hi in zip(w,H)];BA,res,it=solve(w,H);a=sum(ds,Decimal(0))/len(ds) if ds else Decimal(0);cells=[]
  cache={}
  def convert(x):
   if isinstance(x,Decimal):return x
   if x not in cache:cache[x]=dec(x)
   return cache[x]
  for i,ticker in enumerate(names):
   for s in range(3):cells.append(dict(ticker=ticker,s=STATES[s],n_is=n[i][s],rectangle=rectangle(n,i,s),w=w[i][s],a=a,C=convert(C),S=convert(S[s]),I=convert(I[i]),H=convert(H[i][s]),B0=convert(B0),BS=convert(BS[s]),BI=convert(BI[i]),BA=BA[i][s]))
  return cells,res,it

def predict(query,history,names,return_cells=False):
 assert list(query.columns)==QCOL;assert len(names)==17 and len(set(names))==17;names=tuple(sorted(names));assert not query.duplicated(['ticker','date']).any() and not history.duplicated(['ticker','date']).any();assert set(query.ticker).issubset(names) and set(history.ticker).issubset(names);assert np.isfinite(query[['F','G']]).all().all() and query[['F','G']].gt(0).all().all();rows=[];allcells=[];checks=[]
 with localcontext() as ctx:
  ctx.prec=PRECISION
  for quarter,ix in query.groupby(query.date.dt.to_period('Q'),sort=True).indices.items():
   tau=quarter.start_time;t=history.loc[history.date.lt(tau)&history.tp.lt(tau)];assert np.isfinite(t[['rv']+r5.NAMES]).all().all() and t[['rv']+r5.NAMES].gt(0).all().all();cells,res,it=fit(t,names);lookup={(r['ticker'],r['s']):r for r in cells};allcells.extend(dict(quarter=quarter.quarter,**r) for r in cells);checks.append(dict(quarter=quarter.quarter,residual=str(res),iterations=it))
   for i in ix:
    q=query.iloc[i];s=sign(q.F-q.G);c=lookup[(q.ticker,s)];F=dec(q.F);L=dec(min(q.F,q.G));U=dec(max(q.F,q.G));lower=L*(-c['a']).exp();r=dict(_i=i,quarter=quarter.quarter,s=s,n_is=c['n_is'],rectangle=c['rectangle'],a=c['a'],lower=lower,upper=U)
    for key in RULES:r['raw_'+key]=F*c[key];r[key]=min(U,max(lower,r['raw_'+key]))
    rows.append(r)
 if not len(query):return query.copy()
 add=pd.DataFrame(rows).set_index('_i').reindex(range(len(query)));out=query.copy().reset_index(drop=True)
 for c in add:out[c]=add[c].to_numpy()
 return (out,pd.DataFrame(allcells),checks) if return_cells else out
