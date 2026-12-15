from score663 import *
def archive(tag):return load(D/(tag+'663.csv'))
def ext(tag):
 t=archive(tag)
 return t[~t.block.str.contains('Q')]
f=archive('freeze').pivot(index=['branch','block','h'],columns='rule',values='sha256')
assert len(f)==54
b=archive('bars')
print(b.groupby('year').agg(dict(n='sum',days='sum',max_error='max')))
print('capped',archive('params').capped.sum())
print('missing',archive('graph').query('ready==0').groupby(['branch','block']).size())
t=archive('ledger')
g=t.pivot(index=['branch','block','h'],columns='rule',values='loss')
for s in 'SVA':
 v=g[s+'R']
 alt=RULES[:5]+[s+k for k in 'LEGUC']
 d=g[alt].min(1)-v
 print(s,'wins',d[d>1.e-10])
print(archive('decision').to_string(index=False))
g=g[~g.index.get_level_values(1).str.contains('Q')]
for s in 'SVA':
 for p in ['XP']+[s+k for k in 'LEGUC']:
  print(s,p,(g[p]-g[s+'R']).values*1e6)
 h=ext('gains')
 for z in h[(h.signal==s+'R')&(h.parent=='XP')&(h.h==22)].itertuples():
  print(s,z.block,z.up,z.false_up,z.cost*1e6,z.best_v*1e6,z.linear*1e6,z.logpart*1e6)
 for y,t in ext('groups').query('h==22').groupby('block'):
  mat=t.pivot(index=['axis','key'],columns='rule',values='dq')
  d=(mat.XP-mat[s+'R'])*1e6
  names=d.loc['ticker'];months=d.loc['month']
  print(y,s,'names',sum(names>0),names.idxmin(),names.min(),names.idxmax(),names.max(),'months',sum(months>0),months.idxmax(),months.max(),months.idxmin(),months.min(),'t',d.loc['t'].to_dict())
print('AR vs SR',1e6*(g.SR-g.AR))
L=ext('ledger')
print(L[(L.h==22)&L.rule.isin(['XP','SR','VR','AR'])][['rmse','mae']]*1.e4)
print((ext('decomposition').query('h==22').set_index(['block','signal'])[['level','sorting','cost','within_date','gain']]*1e6).to_string())
print('PASS')
for y,v in ext("variation").groupby("block"):
 print(y,v[["rule","rows","nonzero","span"]].to_string(index=False))
g=archive('graph')
a=g[g.ready==1]
print(len(a),'ready','n',a.n.mean())
assert np.all(g[g.ready==0].iloc[:,9:].values==0)
for y,t in ext("graph").groupby("block"):
 u=t[t.ready==1]
 print(y,len(t),len(u),u.n.mean(),abs(u.alpha).mean(),abs(u.beta).mean(),abs(u.gamma).mean())
np.testing.assert_allclose(a.alpha,a.X-a.m1,atol=1.e-14)
np.testing.assert_allclose(a.beta,a.Y-a.m2,atol=1.e-14)
np.testing.assert_allclose(a.gamma,a.Z-a.m3,atol=1.e-14)
print('variation minima',archive('variation').nonzero.min(),archive('variation').span.min())
print('PASS')
