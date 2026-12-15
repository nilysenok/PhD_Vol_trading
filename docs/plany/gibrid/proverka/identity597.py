"""K600 audit of decomposition, months, regimes and temporal support on frozen tables."""
from score597 import *
g=load(D/'gains597.csv')
q=load(D/'ledger597.csv')
a=load(D/'groups597.csv')
c=load(D/'counts597.csv')
b=load(D/'params597.csv')
inp=load(D/'inputs597.csv.gz')
assert b.n.min()>=22 and b.norm.max()<=1e-9
defect=b['rank']<b.filter(regex='^b[0-9]').notna().sum(1)
print('support min max',b.n.min(),b.n.max(),'rank deficiencies',sum(defect))
print(b[defect].groupby(['branch','block','ticker','h']).size())
assert (g.false_up<=g.up).all() and (g.cost<=1e-13).all() and (g.neg<=g.cost+1e-13).all()
for kind in ['linear','pos']:
 diff=g.gain-g[kind]-g['logpart' if kind=='linear' else 'neg']
 print(kind,'max error',abs(diff).max())
 assert abs(diff).max()<1e-13
print('raw grids by year')
for y in ('2016','2018'):
 tab=q[q.block==y].pivot(index='rule',columns='h',values='loss')
 x=inp[inp.block==y]
 print(y,len(x),sum(x.x0))
 for h in H:
  use=a[(a.block==y)&(a.h==h)&(a.n>0)]
  base=use.pivot(index=['axis','key'],columns='rule',values='dq')
  for k,o in [('L','W'),('D','W'),('V','A')]:
   value=g[(g.block==y)&(g.h==h)&(g.signal==k)].gain.item()
   for ax in ('month','t','ticker'):
    own=base.loc[ax]
    np.testing.assert_allclose(own.sum(0),tab.loc[own.columns,h]-tab.loc['B',h],atol=1e-13)
    assert abs((own[o]-own[k]).sum()-value)<1e-13
coverage=inp.groupby(['branch','block','ticker']).x0.sum()
for key,d in c.groupby(['branch','block','ticker']):
 assert d.changed.max()<=coverage.loc[key]
print('PASS')
