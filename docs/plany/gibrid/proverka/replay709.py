from audit709 import *
for src in [D,P]:
 def table(j):
  path=D/f'freeze{j}.csv' if src==D else P/f'early_{j}/ledger.csv'
  return load(path).pivot(index=['branch','block','h'],columns='rule',values='sha256')
 x=table(709);old=table(705)
 assert x.AE.equals(x.SC)
 for rule in RULES[:5]:assert x[rule].equals(old[rule])
 for rule in RULES[5:]:
  b=x.xs('2015Q1',level=1);assert b[rule].equals(b.XP)
 for col in x.columns:
  q=x.xs('full',level=0)[col]
  common=q[q.index.get_level_values(0).str.startswith('2015')]
  assert common.equals(x.xs('T2019',level=0)[col].loc[common.index])
 print('PASS',src,len(x),len(x)*5,len(common)*23)
