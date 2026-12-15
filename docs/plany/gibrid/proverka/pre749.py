from core749 import *
from run711 import D,P,repo,read,INPUT,subprocess,load,seal,hashlib,pd
card='docs/plany/gibrid/kartochki/K752_krug749.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','bd90de1b9:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}749.csv'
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
 seal('SYNTH749.txt');seal('FREEZE747.txt')
 assert '\nOK\n' in (D/'TEST749_0.txt').read_text()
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
def run():
 supp=[];gate=[]
 for meta,s,cut,F,q,raw,_ in stream():
  h=meta['h']
  if meta['block']=='2015Q1' and h==1:mem={k:[] for k in H}
  x=(F[:,:,1]-F[:,:,0])/(F[:,:,1]+F[:,:,0])
  maps=design(x);days,names,w,_,models=history(mem[h],cut)
  y,v,m=label(raw,s,h)
  p=(y>0).sum(0).min()
  ready=days>=22 and names==17 and p>0
  temp=[]
  for k,(b,_) in zip(marks,models):
   weak=int(q.loc[q.signal==k,'weak'].item())
   ready=ready and weak and b['rank34']==34 and b['rank50']==50 and b['sigma2']>1.e-16
   temp.append(dict(**meta,signal=k,days=days,n=len(w),names=names,weak=weak,personal=p,**b))
  for entry in temp:supp.append(dict(**entry,active=int(ready)))
  if 'Q' in meta['block']:attach(mem[h],v,m,maps)
 for (br,h),q in pd.DataFrame(supp).groupby(['branch','h']):
  x=q.groupby('block',sort=False).active.min()
  k=x.iloc[:-1].sum()
  out=x.iloc[-1]
  gate.append(dict(branch=br,h=h,wins=k,outer=out,passed=int(k*4>=3*(len(x)-1) and out)))
 output('support',supp);output('gate',gate)
 print('PASS' if min(t['passed'] for t in gate) else 'STOP')
if __name__=='__main__':run()
