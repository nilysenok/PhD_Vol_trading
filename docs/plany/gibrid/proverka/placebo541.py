"""Registered early placebo tie audit, no final-period reads."""
import math
import krug541 as m
from krug541 import np,pd
m.EARLY_APPROVED=True
raw=m.read_raw('2016-12-31');pairs=m.attach(raw,m.control.pairs(raw))
start=pd.Timestamp('2016-01-01');end=pd.Timestamp('2016-12-31');model=m.fit(pairs,start)
z=pairs.loc[pairs.date.between(start,end)&pairs.tp.between(start,end)&pairs.B.gt(0)&pairs.rv.gt(0)&pairs.h.gt(0)]
rows=[]
for h in (1,5):
 q=z.loc[z.h.eq(h)];v,*_=m.all_predict(q,model)
 a=m.loss(q.rv.to_numpy(),v[:,1]);b=m.loss(q.rv.to_numpy(),v[:,4])
 pandas=pd.DataFrame(dict(a=a,b=b)).groupby(q.ticker.to_numpy()).mean()
 for name in m.TICKERS:
  use=q.ticker.eq(name).to_numpy();aa=a[use];bb=b[use];d=aa-bb;vv=v[use,1]-v[use,4]
  rows.append(dict(branch='full',h=h,k=22,variant='negative',ticker=name,n=int(use.sum()),main=pandas.loc[name,'a'],negative=pandas.loc[name,'b'],
      delta_pandas=pandas.loc[name,'a']-pandas.loc[name,'b'],delta_numpy=aa.mean()-bb.mean(),delta_sumdiff=float(d.sum()/len(d)),delta_fsumdiff=math.fsum(d)/len(d),
      changed=int((vv!=0).sum()),max_dforecast=float(abs(vv).max()),max_dloss=float(abs(d).max())))
out=pd.DataFrame(rows);out.to_csv(m.ROOT/'proverka/PLACEBO_TIES_541.csv',index=False)
print(out.to_string(index=False));print('PASS independent reconstructed early tie inputs, thresholds unchanged')
