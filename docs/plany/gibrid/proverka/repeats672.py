from score672 import *
for path in [D/'freeze672.csv', P/'early_672/ledger.csv']:
 z=load(path).pivot(index=['branch','block','h'],columns='rule',values='sha256')
 assert len(z)==54
 assert all(z[[s+l for s in 'SVA']].nunique(axis=1).eq(1).all() for l in 'LEG')
 print(path,54*3*2,'PASS')
p=load(D/'maps672.csv')
L=p[~p.block.str.contains('Q')]
print(L.groupby('block')[['shrink','rho','tv','variance','gap0','gap1','ell','L']].mean().to_string())
print('bound shifts',p.filter(regex='^a').eq(0).sum())
print('prior',np.var(RATES),'variance',p.variance.min(),p.variance.max())
print(load(D/'ledger672.csv').n.sum())
