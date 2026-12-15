from run724 import *
frozen('FREEZE724.txt')
s=load(D/'summary724.csv')
for year in ('2016','2018'):
 for h in H:
  m=s[(s.block==year)&(s.h==h)]
  for ch in CH:
   a=m[m.signal==ch]
   print(year,h,ch,a.requests.sum(),a.ready.sum(),a.positive.sum(),a.stable.sum(),a.opposite.sum(),a.impact.max(),a.stable.min(),a.loc[a.stable==a.stable.min(),'ticker'].tolist(),a.distinct.sum(),a.composition.sum(),a.peer_u.sum(),a.async_u.sum())
   if ch=='A':assert not a.composition.any() and (a.distinct==a.ready).all() and a.opposite.sum()<.11*a.ready.sum() if h==22 else True
   if ch=='S':assert a.opposite.sum()>(a.ready-a.positive).sum()
print(s[(s.h==22)&(s.branch=='full')].groupby('block')[['requests','training','origins','targets']].max())
print(.1*(.05-np.log(1.05)),.1*(np.log(1.05)+1/1.05-1))
print('PASS')
