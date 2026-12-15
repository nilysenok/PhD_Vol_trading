from score680 import *
for path in [D/'freeze680.csv',P/'early_680/ledger.csv']:
 p=load(path).pivot(index=['branch','block','h'],columns='rule',values='sha256')
 assert len(p)==54 and p.shape[1]==23
 assert p.SE.equals(p.VE) and p.SC.equals(p.VC) and p.SC.equals(p.AC)
 print(path,54*3)
print('PASS')
