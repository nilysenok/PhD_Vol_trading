from core705 import *
import pre704 as old
from pre704 import D,P,repo,pd,subprocess,hashlib,parts,frozen
card='docs/plany/gibrid/kartochki/K708_krug705.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','1df7a34fa:'+card],cwd=D)
def write(tag,entries):pd.DataFrame(entries).to_csv(D/(tag+'705.csv'),mode='x',index=False)
def slices():
 for branch,y,end,ax,days,xp,snap in old.restore():
  if y==2015:cal=[];xp0=[];sn=[]
  cal.extend(days);xp0.append(xp);sn.append(snap)
  timeline=np.array(cal);data=np.concatenate(xp0)
  feats=tuple(np.concatenate(group) for group in zip(*sn))
  for p in parts(y,end):
   cut=np.datetime64(p.start_time,'D')
   stop=np.datetime64(p.end_time,'D')
   prev=timeline<cut
   phys=[(d[d<cut],v[d<cut]) for d,v in ax]
   shorter=tuple(v[prev] for v in feats)
   here=(timeline>=cut)&(timeline<=stop)
   key=dict(branch=branch,block=str(p))
   for j in np.flatnonzero(here)[[0,-1]]:
    a=timeline[j]
    clip=[(d[d<a],v[d<a]) for d,v in ax]
    probe=observe(clip,[a],data[j:j+1])
    for actual,ref in zip(probe,feats):np.testing.assert_equal(actual[0],ref[j])
   yield key,timeline[prev],phys,cut,shorter,data[prev],feats[2][here]
def control():
 frozen('PREFREEZE704.txt')
 rows=[]
 for meta,days,ax,cut,snap,xp,x in slices():
  t=old.training(days,ax,cut,snap,xp)
  rows.extend(old.support(t,meta,x))
 for tag,items in [('support',rows),('gate',old.gate(rows))]:
  data=pd.read_csv(D/(tag+'704.csv'),keep_default_na=False,dtype={'block':str})
  pd.testing.assert_frame_equal(data,pd.DataFrame(items),check_exact=True)
 assert sum(r['passed'] for r in old.gate(rows))==5
 print('PASS 918+6 K707 STOP',flush=True)
def main():
 frozen('SYNTH705b.txt')
 assert '\nOK\n' in (D/'TEST705_0.txt').read_text()
 control()
 old.INPUT.clear()
 rows=[];cells=[];mass=[]
 for meta,days,ax,cut,snap,xp,x in slices():
  t=sample(days,ax,cut,snap,xp)
  cv,cp,ms,offers=block(meta,t,x)
  assert not offers
  rows.extend(cv);cells.extend(cp);mass.extend(ms)
  print(meta,len(cp),flush=True)
 flags=gate(rows)
 assert len(rows)==918 and len(flags)==6 and len(cells)==23*sum(a['ready'] for a in rows) and len(mass)==306
 for tag,items in [('support',rows),('gate',flags),('cells',cells),('mass',mass)]:write(tag,items)
 for g in flags:print(g)
 print('PASS',len(rows),len(cells),len(mass))
if __name__=='__main__':main()
