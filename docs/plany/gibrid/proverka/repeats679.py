from score679 import *
for path in [D/'freeze679.csv',P/'early_679/ledger.csv']:
 p=load(path).pivot(index=['branch','block','h'],columns='rule',values='sha256')
 assert len(p)==54 and p.shape[1]==23
 assert all(p[[s+m for s in 'SVA']].nunique(axis=1).eq(1).all() for m in 'EC')
 print(path,54*2*2)
print('PASS')
