"""Complement to terms computed on R. Same exact XP comparator, only external years."""
from score647 import *
assert all('OK' in s for s in subprocess.check_output(['shasum','-a','256','-c','FREEZE647.txt'],cwd=D).decode().splitlines())
frozen=load(D/'freeze647.csv').set_index(rows)
loss=load(D/'ledger647.csv').set_index(rows).loss
out=[]
for meta,dates,block,axes,pack,F in generate():
 if 'Q' in meta['block']:continue
 for h in H:
  key=tuple(meta.values())+(h,)
  y=targets(block,dates,h)
  xp=F[h][:,:,1]
  assert sha(xp)==frozen.loc[key+('XP',),'sha256']
  valid=y>0
  wt=valid/(17*valid.sum(0))
  r=np.where(valid,y/xp,0.)
  for q in RULES[5:]:
   g=F[h][:,:,RULES.index(q)]
   assert sha(g)==frozen.loc[key+(q,),'sha256']
   b=xp/g-1.
   E=lambda v:fsum((v*wt).ravel())
   level=E(1-r)*E(b)
   sorting=E((1-r)*b)-level
   cost=E(b-np.log1p(b))
   gain=level+sorting-cost
   assert abs(gain-loss.loc[key+('XP',)]+loss.loc[key+(q,)])<1.e-11
   out.append(dict(**meta,h=h,rule=q,level=level,sorting=sorting,cost=cost,gain=gain))
write('xterms',out)
print('alternative decomposition',len(out),'PASS')
