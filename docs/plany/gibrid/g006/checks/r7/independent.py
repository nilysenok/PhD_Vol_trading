"""Independent R7: 17-coordinate regularized pair fit and isolated forecast query."""
from pathlib import Path
import importlib.util
from decimal import Decimal,localcontext
from fractions import Fraction
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('r6_own',Path(__file__).resolve().parent.parent/'r6/independent.py');r6=importlib.util.module_from_spec(spec);spec.loader.exec_module(r6)
r5,r4,r3=r6.r5,r6.r4,r6.r3;frac,exactsum,dec=r6.frac,r6.exactsum,r6.dec
QCOL=['ticker','date','F','G'];RULES=['V','I','N','A','B','C']+[f'X{k:02}' for k in range(1,17)];PREC=120;TOL=Decimal('1e-80');ANCHORS=('K14','K11')
def logistic(x):
 if x>=0:return 1/(1+(-x).exp())
 t=x.exp();return t/(1+t)
def linear(A,b):
 A=[list(row) for row in A];b=list(b);n=len(b)
 for k in range(n):
  pivot=max(range(k,n),key=lambda i:abs(A[i][k]));assert A[pivot][k]!=0
  A[k],A[pivot]=A[pivot],A[k];b[k],b[pivot]=b[pivot],b[k]
  for i in range(k+1,n):
   t=A[i][k]/A[k][k]
   if not t:continue
   for j in range(k,n):A[i][j]-=t*A[k][j]
   b[i]-=t*b[k]
 x=[Decimal(0)]*n
 for i in reversed(range(n)):x[i]=(b[i]-sum((A[i][j]*x[j] for j in range(i+1,n)),Decimal(0)))/A[i][i]
 return x

def gradients(theta,pairs):
 n=len(theta);g=[17*x for x in theta];H=[[Decimal(17) if i==j else Decimal(0) for j in range(n)] for i in range(n)]
 for i,j,m,q in pairs:
  pi=logistic(theta[i]-theta[j]);d=m*(pi-q);h=m*pi*(1-pi);g[i]+=d;g[j]-=d;H[i][i]+=h;H[j][j]+=h;H[i][j]-=h;H[j][i]-=h
 return g,H

def solve(pairs):
 with localcontext() as ctx:
  ctx.prec=PREC;theta=[Decimal(0)]*17
  for step in range(100):
   g,H=gradients(theta,pairs);norm=max(abs(x) for x in g)
   if norm<=TOL:assert abs(sum(theta,Decimal(0)))<=Decimal('1e-62');return theta,norm,step
   direction=linear(H,g);rate=Decimal(1)
   for _ in range(100):
    proposed=[x-rate*d for x,d in zip(theta,direction)];new=gradients(proposed,pairs)[0]
    if max(abs(x) for x in new)<norm:theta=proposed;break
    rate/=2
   else:raise ArithmeticError('Newton line search')
  raise ArithmeticError('Pair fit not converged')

def fit(history,names,anchor):
 with localcontext() as ctx:
  ctx.prec=PREC;forecast='F' if anchor=='K14' else 'G';assert not history.duplicated(['ticker','tp']).any();zs={name:[] for name in names};allz=[];rows=[];ds=[]
  for _,row in history.iterrows():
   z=frac(row.rv)/frac(row[forecast]);zs[row.ticker].append(z);allz.append(z);rows.append((row.ticker,row.tp,dec(z)));ds.append(r4.geometry(row)[4])
  V=(exactsum(allz)+17)/(len(allz)+17);I={name:(exactsum(v)+17*V)/(len(v)+17) for name,v in zs.items()};meanI=exactsum(list(I.values()))/17;b={'V':{name:dec(V) for name in names},'I':{name:dec(I[name]) for name in names},'N':{name:dec(V*I[name]/meanI) for name in names}};a=sum(ds,Decimal(0))/len(ds) if ds else Decimal(0)
  grouped={};coverage=[]
  for ticker,tp,z in rows:grouped.setdefault(tp,{})[ticker]=z
  complete=[]
  for tp,group in sorted(grouped.items()):
   full=set(group)==set(names);coverage.append(dict(tp=tp,n=len(group),complete=full,present='|'.join(sorted(group)),missing='|'.join(t for t in names if t not in group)))
   if full:complete.append([group[t] for t in names])
  T=len(complete);pairs={r:[] for r in ['A','B','C']};stats=[]
  for i in range(17):
   for j in range(i+1,17):
    p=[z[i]/(z[i]+z[j]) for z in complete];w=[(z[i]+z[j])/2 for z in complete];e=[sum((z[k] for k in range(17) if k not in [i,j]),Decimal(0))/15 for z in complete];mass=Decimal(T)/16
    for rule,weights in [('A',[Decimal(1)]*T),('B',w),('C',e)]:
     total=sum(weights,Decimal(0));q=sum((v*x for v,x in zip(weights,p)),Decimal(0))/total if T else Decimal('.5');ess=total*total/sum((v*v for v in weights),Decimal(0)) if T else Decimal(0);pairs[rule].append((i,j,mass,q));stats.append(dict(rule=rule,i=names[i],j=names[j],T=T,mass=mass,q=q,ess=ess))
     if T and rule=='B':
      left=sum((z[i] for z in complete),Decimal(0));right=sum((z[j] for z in complete),Decimal(0));assert abs(q-left/(left+right))<=Decimal('1e-55')*max(1,abs(q))
  cells=[];checks=[]
  for rule in ['A','B','C']:
   theta,error,it=solve(pairs[rule]);exp=[x.exp() for x in theta];mean=sum(exp,Decimal(0))/17;b[rule]={name:dec(V)*x/mean for name,x in zip(names,exp)};assert abs(sum(b[rule].values(),Decimal(0))/17-dec(V))<=Decimal('1e-55')*max(1,abs(dec(V)));checks.append(dict(rule=rule,T=T,residual=str(error),steps=it,sum_theta=str(sum(theta,Decimal(0)))))
   for name,t in zip(names,theta):cells.append(dict(ticker=name,rule=rule,theta=t,b=b[rule][name]))
  for k in range(1,17):b[f'X{k:02}']={name:b['A'][names[(i+k)%17]] for i,name in enumerate(names)}
  for rule in ['V','I','N']+[f'X{k:02}' for k in range(1,17)]:
   for name in names:cells.append(dict(ticker=name,rule=rule,theta=None,b=b[rule][name]))
  return b,a,cells,stats,checks,coverage

def predict(query,history,names,details=False):
 assert list(query.columns)==QCOL and len(names)==17 and len(set(names))==17;names=tuple(sorted(names));assert not query.duplicated(['ticker','date']).any() and not history.duplicated(['ticker','date']).any();assert set(query.ticker).issubset(names) and set(history.ticker).issubset(names);assert np.isfinite(query[['F','G']]).all().all() and query[['F','G']].gt(0).all().all();outputs=[];allcells=[];allstats=[];allchecks=[];allcoverage=[]
 with localcontext() as ctx:
  ctx.prec=PREC
  for quarter,ix in query.groupby(query.date.dt.to_period('Q'),sort=True).indices.items():
   tau=quarter.start_time;t=history.loc[history.date.lt(tau)&history.tp.lt(tau)];assert np.isfinite(t[['rv']+r5.NAMES]).all().all() and t[['rv']+r5.NAMES].gt(0).all().all()
   for anchor in ANCHORS:
    b,a,cells,stats,checks,coverage=fit(t,names,anchor);metadata=dict(quarter=quarter.quarter,anchor=anchor);allcells.extend(dict(**metadata,**r) for r in cells);allstats.extend(dict(**metadata,**r) for r in stats);allchecks.extend(dict(**metadata,**r) for r in checks);allcoverage.extend(dict(**metadata,**r) for r in coverage);factor=(-a).exp()
    for i in ix:
     q=query.iloc[i];F=dec(q.F if anchor=='K14' else q.G);lower=dec(min(q.F,q.G))*factor;upper=dec(max(q.F,q.G));r=dict(ticker=q.ticker,date=q.date,F=q.F,G=q.G,quarter=quarter.quarter,anchor=anchor,a=a,lower=lower,upper=upper)
     for rule in RULES:r['raw_'+rule]=F*b[rule][q.ticker];r['clip_'+rule]=min(upper,max(lower,r['raw_'+rule]))
     outputs.append(r)
 out=pd.DataFrame(outputs)
 return (out,pd.DataFrame(allcells),pd.DataFrame(allstats),allchecks,pd.DataFrame(allcoverage)) if details else out
