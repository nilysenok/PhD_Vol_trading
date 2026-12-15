from core706 import *
import pre705b as past
from pre705b import D,P,repo,pd,subprocess,hashlib,frozen
card='docs/plany/gibrid/kartochki/K709_krug706.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','479c1de61:'+card],cwd=D)
def write(tag,entries):pd.DataFrame(entries).to_csv(D/(tag+'706.csv'),mode='x',index=False)
def main():
 frozen('SYNTH706.txt')
 assert '\nOK\n' in (D/'TEST706_0.txt').read_text()
 frozen('PREFREEZE705.txt')
 past.control()
 past.old.INPUT.clear()
 rows=[];cells=[];mass=[];batches=[]
 for meta,days,ax,cut,snap,xp,x in past.slices():
  t=k.sample(days,ax,cut,snap,xp)
  cv,cp,ms,offers=k.block(meta,t,x)
  assert not offers
  rows.extend(cv);cells.extend(cp);mass.extend(ms);batches.append((cv,cp))
 flags=k.gate(rows)
 for tag,items in [('support',rows),('gate',flags),('cells',cells),('mass',mass)]:
  data=pd.DataFrame(items).to_csv(index=False).encode()
  assert data==(D/(tag+'705.csv')).read_bytes()
  print('K708 exact',tag,len(items),hashlib.sha256(data).hexdigest())
 assert all(r['passed'] for r in flags)
 entries=[];errors=[]
 for cv,cp in batches:
  s,worst=normalize(cv,cp)
  entries.extend(s);errors.append(worst)
 assert len(entries)==918
 write('normalization',entries)
 print('personal max',max(r['error'] for r in entries),'common max',max(errors),'prepared',sum(r['ready'] for r in entries))
 print('PASS')
if __name__=='__main__':main()
