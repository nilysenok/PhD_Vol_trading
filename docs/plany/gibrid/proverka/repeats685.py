from score685 import *
for old,new in [(D/'freeze683.csv',D/'freeze685.csv'),(P/'early_683/ledger.csv',P/'early_685/ledger.csv')]:
 def mat(path):return load(path).pivot(index=['branch','block','h'],columns='rule',values='sha256')
 p=mat(new)
 assert len(p)==54 and p.shape[1]==23
 assert p.SE.equals(p.VE) and p.SG.equals(p.VG)
 assert p.SC.equals(p.VC) and p.SC.equals(p.AC) and p.SC.equals(mat(old).AR)
 print(new,54*4,54)
print('PASS')
