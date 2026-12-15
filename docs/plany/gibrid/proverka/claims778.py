from run778 import *
seal('FREEZE778.txt')
a=load('profiles778.csv');a['stable']=a.stablepos+a.stableneg
b=load('blocks778.csv');print(b.drop(columns='sha256').to_string(index=False))
for year in ['2016','2018']:
 for k in signals:
  g=a[(a.block==year)&(a.signal==k)].set_index('ticker')
  print(year,k,g.stable.min(),g.stable.idxmin(),g.stable.max(),g.stable.idxmax(),(2*g.stable>g.active).sum())
  print(g[['pos','neg','stablepos','stableneg','stable','half','opposite','absolute','peak']].sum().to_dict())
  print((100*g[['stable','half','opposite']].sum()/g.active.sum()).to_dict())
