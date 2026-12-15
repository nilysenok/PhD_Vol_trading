from score656 import *
g=load(D/'groups656.csv')
dates=load(D/'opened656.csv')
cells=load(D/'graph656.csv')
p=load(D/'params656.csv')
print(p.loc[p.capped>0,['branch','block','h','rule','ticker','capped']])
for y in ['2016','2018']:
 b=cells[cells.block==y]
 print(y)
 print('partnership',b.partners.value_counts())
 print('slot distribution',b.positions.describe())
 print('date aggregate',b.groupby('s').positions.sum().describe())
 for h in H:
  u=g[(g.block==y)&(g.h==h)&(g.axis=='month')&(g.n>0)].pivot(index='key',columns='rule',values='dq')
  for l in ['SR','VR','AR','SE','SG']:
   d=(u.XP-u[l])*1e6
   print(h,l,'positive',(d>0).sum(),'top',d.idxmax(),d.max(),'rest',d.sum()-d.max())
