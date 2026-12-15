from score619 import *
f=load(D/'opened619.csv')
for y in (2016,2018):
 x=read(y);d=x[x.date.dt.year==y]
 dates=np.sort(d.date.unique());counts=d.groupby('ticker').size()
 print(y,len(dates),counts.min(),counts.max())
 assert counts.min()==counts.max()==len(dates)
 for h in H:
  q=f[(f.block==str(y))&(f.h==h)]
  assert (q.opened==len(dates)*h-h*(h+1)//2).all()
print('PASS')
