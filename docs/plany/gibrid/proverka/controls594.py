"""Numerical identities on frozen independent exports only."""
from score594 import *
p=load(D/'wide594.csv')
m=load(D/'moments594.csv')
for a,b in [('qAQ','qXP'),('vAQ','vA'),('qG','qXP'),('qGG','qXP'),('qGN','qXP'),('vG','vXP'),('vGG','vXP'),('vGN','vXP')]:
 np.testing.assert_array_equal(p[a],p[b])
for alt in ('C','CM','CU','CN'):
 assert (p['used'+alt]==p.usedC).all()
 at=p.usedC.eq(0)
 for k in ('q','v'):np.testing.assert_array_equal(p.loc[at,k+alt],p.loc[at,k+'XP'])
print('unsupported C all four revert to XP',at.sum())
ok=m[(m.grid==1)&(m.n>=2)]
assert len(ok)==1201
for col,v in [('C',ok['cov']),('CN',ok.U+ok.W),('ratio',ok.W/ok.E)]:
 np.testing.assert_allclose(ok[col],v,rtol=1e-10,atol=1e-11)
 print(col,'identity abs max',max(abs(ok[col]-v)))
for k in (0,1):
 use=m[(m.grid==k)&(m.n>=2)]
 assert (use.Q>0).all() and (use.Z>0).all() and (use.E>0).all()
 print('grid',k,'valid',len(use))
xp=load(D/'params592.csv')
keys=['branch','block','ticker']
assert xp[keys].equals(p[keys])
for col in ['G','GG']:
 t=(p.m*xp['eI' if col=='G' else 'eG']+pi*pi/6)/(p.m+1)
 np.testing.assert_array_equal(t,p['e'+col])
 print('target',col,'max residual',max(abs(polygamma(1,p['alpha'+col].values)-t)))
print('PASS')
