"""Independent R2, explicit quarterly/paper/direction loops; no executor imports."""
from decimal import Decimal,localcontext
import numpy as np
import pandas as pd
D=Decimal.from_float;PRIOR=Decimal(17)

def exact_row(f,g,y):
 f,g,y=(D(float(v)) for v in (f,g,y));z=y/f
 if f==g:return z,Decimal(0),Decimal(0),Decimal(0)
 c=(f/g).ln();one=1-f/g;return z,c,one,z*one+c

def estimate(values,mask,labels,paper,prior):
 selected=[i for i,v in enumerate(mask) if v];global_value=(sum((values[i] for i in selected),Decimal(0))+PRIOR*prior)/(len(selected)+PRIOR)
 own=[i for i in selected if labels[i]==paper]
 if not own:return global_value
 return (sum((values[i] for i in own),Decimal(0))+PRIOR*global_value)/(len(own)+PRIOR)

def predict(query,history):
 assert not query.duplicated(['ticker','date']).any();assert not history.duplicated(['ticker','date']).any();out=query.copy().reset_index(drop=True);n=len(out)
 fields=['z','d','prob','za','zb','da','db','dc','ua','ub','uc','wa','wb','wc'];arrays={c:np.zeros(n) for c in fields};quarter=out.date.dt.to_period('Q');out['quarter']=out.date.dt.quarter
 with localcontext() as context:
  context.prec=60
  for block,ix in out.groupby(quarter,sort=True).indices.items():
   tau=block.start_time;train=history.loc[history.date.lt(tau)&history.tp.lt(tau)].copy();train['s']=np.sign(train.f-train.g).astype(int)
   for sign in (-1,0,1):
    training=train.loc[train.s.eq(sign)];observations=[exact_row(f,g,y) for f,g,y in training[['f','g','rv']].itertuples(index=False,name=None)];labels=training.ticker.to_list();zs=[v[0] for v in observations];ds=[v[3] for v in observations];allmask=[True]*len(training);up=[z>1 for z in zs];down=[not flag for flag in up];ev=[z-1 for z in zs];loss=[1-z for z in zs];ind=[Decimal(int(flag)) for flag in up]
    query_ix=[i for i in ix if int(np.sign(out.f.iloc[i]-out.g.iloc[i]))==sign]
    for paper in sorted(set(out.iloc[query_ix].ticker)):
     za=estimate(zs,allmask,labels,paper,Decimal(1));prob=estimate(ind,allmask,labels,paper,Decimal('.5'));e=estimate(ev,up,labels,paper,Decimal(0));l=estimate(loss,down,labels,paper,Decimal(0));zb=1+prob*e-(1-prob)*l;dc=estimate(ds,allmask,labels,paper,Decimal(0))
     assert za>0 and zb>0 and 0<=prob<=1
     for i in query_ix:
      if out.ticker.iloc[i]!=paper:continue
      z,c,one,d=exact_row(out.f.iloc[i],out.g.iloc[i],out.rv.iloc[i]);da=one*za+c;db=one*zb+c;actions=[int(v>0) for v in (da,db,dc)]
      if not len(training) or sign==0:actions=[0,0,0]
      if sign==0:da=db=dc=Decimal(0);d=Decimal(0)
      for key,value in dict(z=z,d=d,prob=prob,za=za,zb=zb,da=da,db=db,dc=dc,ua=actions[0],ub=actions[1],uc=actions[2]).items():arrays[key][i]=float(value)
      for suffix,u in zip('abc',actions):arrays['w'+suffix][i]=out.g.iloc[i] if u else out.f.iloc[i]
 for c,v in arrays.items():out[c]=v
 return out

def weights(p,names=17):
 count=p.groupby('ticker').ticker.transform('size').to_numpy();assert p.ticker.nunique()==names;return 1/(names*count)

def qlike(y,f):
 y=np.asarray(y,float);f=np.asarray(f,float);log=np.log(y/f);r=np.expm1(log)-log;small=abs(log)<1e-4;t=log[small];r[small]=t*t*(.5+t*(1/6+t*(1/24+t/120)));return r

def aggregates(p,h,names=17):
 rows=[];cal=[]
 for period,g in [('all',p)]+[(str(k),v) for k,v in p.groupby('quarter',sort=True)]:
  w=weights(g,names);lossf=qlike(g.rv,g.f);lossg=qlike(g.rv,g.g);d=g.d.to_numpy();reserve=float(w@np.maximum(d,0));oracle=float(w@np.minimum(lossf,lossg))
  for rule,suffix in [('R2A','a'),('R2B','b'),('R2C','c')]:
   u=g['u'+suffix].to_numpy().astype(bool);false=u&(d<0);miss=(~u)&(d>0);gain=float(w@(u*d));loss=qlike(g.rv,g['w'+suffix]);row=dict(h=h,period=period,rule=rule,n=len(g),K14=float(w@lossf),K11=float(w@lossg),score=float(w@loss),oracle=oracle,gain=gain,reserve=reserve,used=gain/reserve if reserve>0 else np.nan,switch=float(w@u),false_mass=float(w@false),false_cost=float(w@np.where(false,-d,0)),missed_mass=float(w@miss),missed_cost=float(w@np.where(miss,d,0)),dmse=float(w@((g['d'+suffix].to_numpy()-d)**2)),zloss=np.nan,brier=np.nan)
   if suffix in 'ab':row['zloss']=float(w@qlike(g.z,g['z'+suffix]))
   if suffix=='b':row['brier']=float(w@((g.prob-(g.z>1))**2))
   assert reserve<=0 or row['used']<=1+1e-10;assert abs(row['K14']-row['score']-row['gain'])<=1e-10;rows.append(row)
  bins=np.minimum((g.prob.to_numpy()*5).astype(int),4)
  for b in range(5):
   valid=bins==b;mass=float(w@valid);cal.append(dict(h=h,period=period,bin=b,n=int(valid.sum()),mass=mass,expected=float(w[valid]@g.prob.to_numpy()[valid]/mass) if mass else np.nan,actual=float(w[valid]@(g.z.to_numpy()[valid]>1)/mass) if mass else np.nan))
 return pd.DataFrame(rows),pd.DataFrame(cal)
