from score686 import *
for m in ('mine','author'):
 def mat(k):
  q=D/('freeze%d.csv'%k) if m=='mine' else P/('early_%d'%k)/'ledger.csv'
  return load(q).pivot(index=['branch','block','h'],columns='rule',values='sha256')
 p=mat(686)
 assert len(p)==54 and p.shape[1]==23
 assert p.SE.equals(p.VE) and p.SE.equals(p.AE)
 assert p.SC.equals(p.VC) and p.SC.equals(p.AC)
 assert p.SC.equals(mat(682).AR) and p.SE.equals(mat(683).AR)
 print(m,54*4,54*2)
print('PASS')
