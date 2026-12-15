from core690 import *
from pathlib import Path
with Path('events690.csv').open() as f:
 R=list(csv.DictReader(f))
for branch,y in [('full','2016'),('T2019','2018')]:
 for c in 'SVA':
  t=[r for r in R if r['branch']==branch and r['channel']==c]
  print(branch,c,'total',len(t),sum(int(r['days']) for r in t),'used',sum(r['first'][:4]<y for r in t))
  for r in t:
   if r['first'][:4]<y and any(sign(F(r['signal']))!=sign(F(r[a])) for a in ('low','high')):print('sign change',r)
  for r in t:
   if c=='V' and r['previous'][:4]!=r['release'][:4]:print('cross',r['previous'],r['release'],r['first'])
