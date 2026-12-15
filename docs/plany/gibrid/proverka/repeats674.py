from score674 import *
for path in [D/'freeze674.csv', P/'early_674/ledger.csv']:
 z=load(path).pivot(index=['branch','block','h'],columns='rule',values='sha256')
 assert len(z)==54
 assert all(z[[s+l for s in 'SVA']].nunique(axis=1).eq(1).all() for l in 'LEGC')
 prev=load(D/'freeze673.csv' if path.parent==D else P/'early_673/ledger.csv').pivot(index=['branch','block','h'],columns='rule',values='sha256')
 codes=[j+i for i in 'LE' for j in 'SVA']
 assert prev[codes].equals(z[codes])
 print('K676 cross-round',6*54,'PASS')
 print(path,54*4*2,'PASS')
print(load(D/'ledger674.csv').n.sum())
