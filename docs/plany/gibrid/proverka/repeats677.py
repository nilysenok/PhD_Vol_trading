from score677 import *
for path in [D/'freeze677.csv', P/'early_677/ledger.csv']:
 z=load(path).pivot(index=['branch','block','h'],columns='rule',values='sha256')
 assert len(z)==54
 assert all(z[[s+l for s in 'SVA']].nunique(axis=1).eq(1).all() for l in 'LEG')
 prev=load(D/'freeze674.csv' if path.parent==D else P/'early_674/ledger.csv').pivot(index=['branch','block','h'],columns='rule',values='sha256')
 codes=[j+i for i in 'LEG' for j in 'SVA']
 assert prev[codes].equals(z[codes])
 print('K677 cross-round',9*54,'PASS')
 print(path,54*3*2,'PASS')
print(load(D/'ledger677.csv').n.sum())
for path in [D/'freeze677.csv', P/'early_677/ledger.csv']:
 z=load(path).pivot(index=['branch','block','h'],columns='rule',values='sha256')
 prev=load(D/'freeze676.csv' if path.parent==D else P/'early_676/ledger.csv').pivot(index=['branch','block','h'],columns='rule',values='sha256')
 assert prev[codes].equals(z[codes])
 print('K679 cross-round',9*54,'PASS')
