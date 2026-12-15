from score673 import *
for path in [D/'freeze673.csv', P/'early_673/ledger.csv']:
 z=load(path).pivot(index=['branch','block','h'],columns='rule',values='sha256')
 assert len(z)==54
 assert all(z[[s+l for s in 'SVA']].nunique(axis=1).eq(1).all() for l in 'LEG')
 print(path,54*3*2,'PASS')
print(load(D/'ledger673.csv').n.sum())
