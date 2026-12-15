from score634 import *
from pathlib import Path
import numpy as np
k=['branch','block','h']
p=load(D/'params634.csv')
assert len(p)==54*17*3*5
print('max error',p.err.max())
assert ((p.mg>=p.mh-1.e-10)&(p.mh>=p.mu-1.e-10)&(p.mu>=0)).all()
assert ((p.pi>=0)&(p.pi<=1)&(p.freq>=0)&(p.freq<=1)).all()
assert p.groupby(k).pi.nunique().eq(1).all()
assert p.groupby(k+['ticker']).freq.nunique().eq(1).all()
assert p.groupby(k+['ticker']).group.nunique().eq(1).all()
assert p.groupby(k+['model','channel','z']).mg.nunique().eq(1).all()
assert p.groupby(k+['model','channel','z','group']).mh.nunique().eq(1).all()
np.testing.assert_array_equal(p.group,p.freq>p.groupby(k)['freq'].transform('median'))
for channel in 'MIB':
 for rule in 'RLE':
  q=p[(p.channel==channel)&(p.model==rule)]
  g=q.groupby(k)
  np.testing.assert_allclose(g.mu.sum(),g.N.max(),atol=1.e-10)
  assert len(q)==(1+(rule!='E'))*54*17
  for c in ('c','d'):
   # Undo smoothing in the most individualized level and recover both broader levels.
   d=q.copy()
   d['value']=d['u'+c]*(22+d.mu)-22*d['h'+c]
   assert d.value.min()>-1.e-11
   agg=d.groupby(k+['z','group']).value.transform('sum')
   np.testing.assert_allclose(d['h'+c],(22*d['g'+c]+agg)/(d.mh+22),rtol=1.e-10,atol=1.e-11)
   agg=d.groupby(k+['z']).value.transform('sum')
   prior=d.pi if c=='d' else 1-d.pi
   np.testing.assert_allclose(d['g'+c],(22*prior+agg)/(d.mg+22),rtol=1.e-10,atol=1.e-11)
print('PASS',len(p))
