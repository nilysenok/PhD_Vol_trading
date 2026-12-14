"""Direct 60-digit dated-impulse audit on independently verified frozen inputs."""
from pathlib import Path
import importlib.util
from decimal import Decimal,localcontext
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked378',Path(__file__).with_name('krugi378_380.py'));a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
D=Decimal.from_float

def solve(A,b):
 c=[list(row)+[value] for row,value in zip(A,b)];n=len(b)
 for i in range(n):
  pivot=max(range(i,n),key=lambda j:abs(c[j][i]));c[i],c[pivot]=c[pivot],c[i];z=c[i][i];assert z
  c[i]=[v/z for v in c[i]]
  for j in range(n):
   if j!=i:
    z=c[j][i];c[j]=[u-z*v for u,v in zip(c[j],c[i])]
 return [row[-1] for row in c]
def dot(x,y):return sum((u*v for u,v in zip(x,y)),Decimal(0))

def exact(p,X,index,k):
 with localcontext() as context:
  context.prec=60;row=p.iloc[index];Q=[D(float(v)) for v in X[index]];ids=np.flatnonzero(p.tp.lt(row.date))
  G=[[Decimal(17 if i==j else 0) for j in range(3)] for i in range(3)];L=[[Decimal(k if i==j else 0) for j in range(3)] for i in range(3)]
  g=[Decimal(0)]*3;v=[Decimal(0)]*3;U={};V={}
  y=np.clip(p.rv.to_numpy()/p[a.BASE].to_numpy(),.125,8)-1
  for ix in ids:
   x=[D(float(z)) for z in X[ix]];yy=D(float(y[ix]));date=p.tp.iloc[ix];own=p.ticker.iloc[ix]==row.ticker
   U.setdefault(date,[Decimal(0)]*3);V.setdefault(date,[Decimal(0)]*3)
   for i in range(3):
    g[i]+=x[i]*yy;U[date][i]+=x[i]*yy
    if own:v[i]+=x[i]*yy;V[date][i]+=x[i]*yy
    for j in range(3):
     G[i][j]+=x[i]*x[j]
     if own:L[i][j]+=x[i]*x[j]
  common=solve(G,g);beta=solve(L,[v[i]+k*common[i] for i in range(3)]);r=solve(L,Q);aa=[k*z for z in solve(G,r)]
  gp=[dot(aa,U[d]) for d in U];lp=[dot(r,V[d]) for d in U]
  vg=dot(gp,gp);vl=dot(lp,lp);vc=2*dot(gp,lp);W=sum(((g+l)**2 for g,l in zip(gp,lp)),Decimal(0));z=dot(Q,beta)
  assert abs(z-sum((g+l for g,l in zip(gp,lp)),Decimal(0)))<Decimal('1e-50')
  u=z*z/(z*z+W) if z*z+W else Decimal(0)
  return {**{f'b{i+1}':float(beta[i]*u) for i in range(3)},'z':float(z),'u':float(u),'vg':float(vg),'vl':float(vl),'vc':float(vc),'W':float(W),'original_b1':float(beta[0]),'past_rows':len(ids),'target_dates':len(U)}

def main():
 a.APPROVED.add(378);a.require_gate(378);p=a.old.old.frozen('T2019',1);x,date=a.old.features(p,a.old.history('T2019',375),1)
 prior=pd.read_parquet(a.DATA/'krug_375/H375_P22_T2019_h1.parquet');frozen=prior[['x1','x2','x3']].to_numpy();assert np.isfinite(frozen).all()
 print('verified375 input reconstruction max',np.max(abs(x-frozen)),flush=True)
 for k in (5,22,63):
  saved=pd.read_parquet(a.DATA/f'krug_378/H378_P{k}_T2019_h1.parquet');sx=saved[['x1','x2','x3']].to_numpy();print('k',k,'new_x equals frozen375',np.array_equal(sx,frozen),flush=True)
  own=a.reliable(p,x,p,x,k);cold=a.reliable(p,sx,p,sx,k)
  delta=own['beta']-saved[['b1','b2','b3']].to_numpy();bad=abs(delta)>(1e-14+1e-12*abs(saved[['b1','b2','b3']].to_numpy()))
  for index,channel in zip(*np.where(bad)):
   print('FAIL_ROW',k,index,channel,p.iloc[index][['ticker','date','tp']].to_dict(),flush=True)
   print('query x',x[index],sx[index],'source_date',date[index],flush=True)
   precise=exact(p,sx,index,k)
   for col in ('b1','b2','b3','z','u','vg','vl','vc','W'):
    original=float(saved[col].iloc[index]) if col in saved else float(sum(saved[c].iloc[index] for c in ('vg','vl','vc')))
    ours=float(own['beta'][index,int(col[1:])-1]) if col.startswith('b') else float(own[col][index])
    fixed=float(cold['beta'][index,int(col[1:])-1]) if col.startswith('b') else float(cold[col][index])
    print(col,'main',repr(original),'independent',repr(ours),'verified_x',repr(fixed),'decimal60',repr(precise[col]),'main_minus_exact',repr(original-precise[col]),flush=True)
   print('direct count',precise['past_rows'],precise['target_dates'],'original_b1',precise['original_b1'],flush=True)
   source=pd.Timestamp(date[index]);raw=a.old.raw('T2019');rr=raw.loc[raw.ticker.eq(p.ticker.iloc[index])&raw.timestamp.dt.normalize().eq(source)].sort_values('timestamp').r.to_numpy(dtype=np.longdouble)
   assert len(rr)==51;block=[]
   for b in (1,4,16):
    A=np.array([rr[i:i+b].sum() for i in range(52-2*b)]);B=np.array([rr[i+b:i+2*b].sum() for i in range(52-2*b)])
    block.append(2*np.sum(A*B)/np.sum(A*A+B*B))
   print('longdouble direct blocks',block,'minus saved',np.array(block)-sx[index].astype(np.longdouble),flush=True)
if __name__=='__main__':main()
