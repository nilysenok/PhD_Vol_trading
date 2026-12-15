from score645 import *
print(hashlib.sha256((P/'deep_645/ANALIZ.md').read_bytes()).hexdigest())
def get(tag):return load(D/(tag+'645.csv'))
def external(tag):
 t=get(tag);return t[~t.block.str.contains('Q')]
def check(x,target,d=2):
 print('check',x,target)
 np.testing.assert_array_equal(np.around(np.asarray(x),d),target)
l=get('ledger');assert len(l)==1242 and l.n.sum()==1572786 and l.days.sum()*17==1771230
loss=external('ledger').pivot(index=['block','h'],columns='rule',values='loss')
delta=(loss[['SR','VR','AR']].rsub(loss.XP,axis=0)*1e6)
print(delta)
b=get('groups')
def names(y,h):
 t=b[(b.block==y)&(b.h==h)&(b.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
 return t[['SR','VR','AR']].rsub(t.XP,axis=0)*1e6
g=external('gains')
g=g[(g.h==22)&(g.parent=='XP')]
a=external('ledger');a=a[a.h==22]
c=external('decomposition')
d=get('decision');j=d[d.outer]
assert not d.passed.any() and len(j)==1 and set(zip(j.branch,j.h,j.signal,j.wins,j.names))=={('T2019',1,'A',0,16)}
assert get('support').active.sum()==126
t=loss.xs(22,level='h')*1e6
x=get('xterms');x=x[x.h==22].set_index(['block','rule'])[['level','sorting','cost','gain']]*1e6
for y in ['2016','2018']:
 for channel in 'SVA':
  r=x.loc[(y,channel+'R')]-x.loc[(y,channel+'G')]
  print(y,channel,r.tolist())
check(delta,[[-2018.49,-1385.55,-716.33],[28.03,-1803.42,-78.94],[-6218.59,76.58,53.03],[-164.10,383.74,1233.14],[-1291.44,-598.83,-2961.78],[1038.39,97.92,1137.68]])
q=external('params');q=q[q.h==22]
print(q.groupby(['block','rule'])[['ready','capped']].sum())
q=q[q.rule.str.endswith('R')]
assert not q.capped.any()
check(q.groupby(['block','rule']).ready.sum(),[4284]*3+[4318]*3)
check(c[c.h==22][['level','sorting','cost','gain']]*1e6,[[1039.47,-4659.36,2598.70,-6218.59],[-129.27,229.47,23.61,76.58],[307.5,180.65,435.13,53.03],[832.25,787.89,581.74,1038.39],[599.86,-366.10,135.84,97.92],[-144.73,1521.43,239.02,1137.68]])
z=c.set_index(['block','h','signal'])
check(z.loc[('2016',22,'SR'),'between_date']*1e6,-4582.11)
check(g[g.signal=='SR'].best_v.iloc[1]*1e6,1507.98)
check([(t.SL-t.SR)['2018'],(t.SR-t.SG)['2018']],[.41,5667.34])
assert t.SR['2016']>t.SG['2016']
u=names('2018',22);v=names('2016',22)
check([u.loc['month'].VR['2018-03'],u.loc['t'].VR['0']],[1457.97,-44.76])
assert (u.loc['ticker'].VR>0).sum()==8 and (u.loc['month'].VR>0).sum()==4
assert (v.loc['t'].VR>0).all() and (v.loc['month'].VR>0).sum()==8
check(g[g.signal=='VR'].best_v.iloc[0]*1e6,86.44)
check(t.VE-t.VR,[477.14,-870.66])
assert (u.loc['t'].AR>0).all() and (v.loc['t'].AR>0).all()
assert (v.loc['month'].AR>0).sum()==4 and (u.loc['month'].AR>0).sum()==7 and (u.loc['ticker'].AR>0).sum()==12
check(g[g.signal=='AR'].best_v*1e6,[211.67,330.64])
check(t.AR['2016']-t.AL['2016'],107.61)
check(g[g.signal=='AR'][['up','false_up']].iloc[1],[1895,1316])
check(g[g.signal=='AR'].cost.iloc[1]*1e6,-2320.32)
for h,y in [(22,[1472.29,49.15]),(1,[1196.78,35.41])]:
 check(z.loc[('2018',h,'AR'),['between_date','within_date']]*1e6,y)
assert (z.loc[('2016',1,'AR'),['between_date','within_date']]<0).all()
assert not d[(d.h==1)&(d.signal=='A')].wins.any()
assert (names('2018',5).loc['ticker'].AR>0).sum()==1
check(a[a.rule.isin(['XP','SR','VR','AR'])][['rmse','mae']]*1e4,[[4.833426,3.026214],[4.890641,3.066212],[4.833616,3.027453],[4.830994,3.024590],[7.951576,2.669094],[7.955338,2.696589],[7.954829,2.689490],[7.949235,2.662092]],6)
check(g[g.signal=='SR'][['linear','logpart']].iloc[1]*1e6,[14844.46,-13806.08])
check(g[g.signal=='SR'][['up','false_up']].iloc[1],[2730,1937])
print('PASS')
