from exact749B import *
from run711 import D,P,repo,read,INPUT,subprocess,load,seal,hashlib,pd
card='docs/plany/gibrid/kartochki/K752B_krug749.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','b7875ba68:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}749B.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert buf==f.read_bytes()
 else:
  with f.open('xb') as a:a.write(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
from pre728 import source
def digest(a):return hashlib.sha256(a.astype('<f8',copy=False).tobytes()).hexdigest()
def stream():
 seal('SYNTH749B.txt');seal('FREEZE747.txt')
 assert '\nOK\n' in (D/'TEST749B_0.txt').read_text()
 ref=load(D/'geometry747.csv')
 assert len(ref)==162
 INPUT.clear()
 for br,year in [('full',2016),('T2019',2018)]:
  axis0,seq,raw=source(year,br)
  for b,s,F in seq:
   cut=np.datetime64(pd.Period(b).start_time,'D')
   for h in H:
    q=ref[(ref.branch==br)&(ref.block==b)&(ref.h==h)]
    assert set(q.signal)==set('MVH') and len(q)==3
    yield dict(branch=br,block=b,h=h),s,cut,F[h],q,raw,axis0
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(src),check_exact=True)
def moments(release=False):
 if release:
  seal('PREFREEZE749B.txt')
  assert (D/'AUDIT749B_0.txt').read_text().endswith('PASS\n')
  assert load(D/'gate749B.csv').passed.all()
 for meta,s,cut,F,q,raw,axes in stream():
  h=meta['h'];b=meta['block']
  if b=='2015Q1' and h==1:mem={k:[Bank() for _ in marks] for k in H};counts={k:np.zeros(17,int) for k in H};last={k:None for k in H}
  assert last[h] is None or last[h]<cut
  banks=mem[h]
  proj=[a.project() for a in banks]
  days=banks[0].days
  temp=[]
  for k,(state,details) in zip(marks,proj):
   weak=int(q.loc[q.signal==k,'weak'].item())
   ra,rb,v0=state
   temp.append(dict(**meta,signal=k,days=days,n=counts[h].sum(),names=np.count_nonzero(counts[h]),weak=weak,rank34=ra,rank50=rb,sigma2=float(v0)))
  ready=all(r['weak'] and r['days']>=22 and r['names']==17 and r['rank34']==34 and r['rank50']==50 and r['sigma2']>1.e-16 for r in temp)
  yield temp,ready,meta,s,F,banks,proj,axes,raw
  if 'Q' in b:
   y,v,m=label(raw,s,h)
   counts[h]+=m.sum(0);last[h]=v[m].max()
   for B,XP,mask,yy in zip(F[:,:,0],F[:,:,1],m,y):
    if not mask.any():continue
    rhs=None
    if release:rhs=np.array([one-exact(u)/exact(p) for u,p in zip(yy[mask],XP[mask])])
    accumulate_day(banks,day(B,XP),mask,rhs)
def run():
 supp=[];gate=[];worst=Z
 for temp,ready,meta,s,F,banks,proj,axes,raw in moments():
  y,v,m=label(raw,s,meta['h'])
  p=(y>0).sum(0).min()
  for entry,(_,d) in zip(temp,proj):
   if d is not None:worst=max(worst,d[2])
   supp.append(dict(**entry,personal=p,active=int(ready and p>0)))
  print(meta,flush=True)
 for (br,h),q in pd.DataFrame(supp).groupby(['branch','h']):
  x=q.groupby('block',sort=False).active.min()
  k=x.iloc[:-1].sum()
  out=x.iloc[-1]
  gate.append(dict(branch=br,h=h,wins=k,outer=out,passed=int(k*4>=3*(len(x)-1) and out)))
 a=load(D/'support749.csv')
 b=pd.DataFrame(supp)
 pd.testing.assert_frame_equal(a.drop(columns='sigma2'),b.drop(columns='sigma2'),check_exact=True,check_like=True)
 assert not any(check(a.sigma2,b.sigma2,1.e-9))
 pd.testing.assert_frame_equal(load(D/'gate749.csv'),pd.DataFrame(gate),check_exact=True)
 output('support',supp);output('gate',gate)
 print('Gamma max residual',worst)
 print('PASS' if min(t['passed'] for t in gate) else 'STOP')
if __name__=='__main__':run()
