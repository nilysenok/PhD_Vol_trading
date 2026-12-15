from score682 import *
for path in [D/'freeze682.csv',P/'early_682/ledger.csv']:
 p=load(path).pivot(index=['branch','block','h'],columns='rule',values='sha256')
 assert len(p)==54 and p.shape[1]==23
 assert p.SG.equals(p.VG) and p.SC.equals(p.VC) and p.AC.equals(p.VR)
 print(path,54*3)
print('PASS')
