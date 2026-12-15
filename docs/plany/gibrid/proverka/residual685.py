"""Reproduce the training-only system checks, retain numerical summaries."""
from run685 import *
import core685 as c
audit=[];key={}
def record(A,y,label,log):
 sol=old(A,y,label,log)
 if label=='J':audit.append(dict(**key,**log))
 return sol
old=c.inf.solve
c.inf.solve=record
for br,y in [('full',2016),('T2019',2018)]:
 raw=read(y)
 for period in blocks(y)[1:]:
  a=panel(raw[raw.date<period.start_time])
  for h in H:
   key=dict(branch=br,block=str(period),h=h)
   data,ok=train(a,len(a.d),h)
   assert ok
   c.fitted(a,len(a.d),h,data)
df=pd.DataFrame(audit)
assert len(df)==54
df.to_csv(D/'residual685.csv',mode='x',index=False)
print(df.den.min(),df.filter(regex='_rel$').max().max())
print('PASS')
