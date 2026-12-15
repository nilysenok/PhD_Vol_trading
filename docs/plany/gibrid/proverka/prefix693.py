from run693 import *
from test687 import toy
ds,cal,xp,t=toy()
cut=np.datetime64('2015-04-01')
def profile(d,c,F,T):
 w=inputs(F,T)
 row,v,ok=support(d,c,cut,w)
 axes=[(axis,np.arange(len(axis),dtype=float)%11) for axis in c]
 r=outcomes(axes,v[ok],F[:len(v)][ok])
 return fit(r,w[:len(v)][ok])
z=profile(ds,cal,xp,t)
b=profile(ds[ds<cut],[d[d<cut] for d in cal],xp[ds<cut],t[ds<cut])
xp[ds>=cut]*=7;t[ds>=cut]/=3
u=profile(ds,cal,xp,t)
for k in CODES:
 for i in range(3):
  np.testing.assert_equal(z[k][i],b[k][i])
  np.testing.assert_equal(z[k][i],u[k][i])
print('PASS',len(z))
