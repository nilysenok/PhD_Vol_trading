from run765 import *
a=load(D/'annual765.csv')
a=a[a.branch=='T2019']
g=a.groupby('ticker').sum(numeric_only=True)
for t in ['local','common','complete','weighted','positive','above','below']:
 print(t,g[t].idxmin(),g[t].min(),g[t].idxmax(),g[t].max())
for prefix in ['','a_']:
 for ty in ['common','weighted']:
  den=g.local*U if ty=='common' else g[prefix+'w']
  mul=prefix+('w' if ty=='weighted' else '')
  c=g[mul+'c']/den
  d=g[mul+'d']/den
  print(mul,'C',c.idxmin(),c.min(),c.idxmax(),c.max(),'D',d.idxmin(),d.min(),d.idxmax(),d.max())
  print('d>c',list(c.index[d>c]),'d<c²',list(c.index[d<c*c]))
  score=d-c
  print('extremes',score.idxmin(),score.min(),score.idxmax(),score.max())
print(g[g.ns<300].to_string())
print('Wobs',a['cov'].sum()/a.weighted.sum()/U,'Wnear',a.a_cov.sum()/a.weighted.sum()/U)
