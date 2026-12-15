from run790 import *
seal('FREEZE790.txt')
u=load('summary790.csv')
d=load('detail790.csv')
for br,g in u.groupby('branch'):
 t=g.pivot(index=['block','h'],columns='channel',values='raw')
 print(br,'flip U A',sum(t.U*t.A<0),'A E',sum(t.A*t.E<0))
 print(t)
for year in ['2016','2018']:
 y=u[u.block==year]
 print(y.to_string(index=False))
 for (h,k),g in d[d.block==year].groupby(['h','channel']):
  q={r.ticker:int(r.D) for r in g.itertuples()}
  print(h,k,'omit min',max(q,key=q.get),'omit max',min(q,key=q.get),'n',g.n.min(),'pairs',g.pairs.min(),'ratio',max(q.values())/sum(q.values()))
print(load('gate790.csv').to_string(index=False))
