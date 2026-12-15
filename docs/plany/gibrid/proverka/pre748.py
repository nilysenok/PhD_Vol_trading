from core748 import *
from run711 import D,P,repo,read,INPUT,subprocess,load,seal,hashlib,pd
card='docs/plany/gibrid/kartochki/K751_krug748.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','44feb2246:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}748.csv'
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
 seal('SYNTH748.txt');seal('FREEZE747.txt')
 assert '\nOK\n' in (D/'TEST748_0.txt').read_text()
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
  y,v,m=label(raw,s,meta['h'])
  p=(y>0).sum(0).min()
  weak=int(q.weak.min())
  supp.append(dict(**meta,weak=weak,personal=p,active=int(weak and p>0)))
 for (br,h),q in pd.DataFrame(supp).groupby(['branch','h']):
  k=q.active.iloc[:-1].sum()
  out=q.active.iloc[-1]
  gate.append(dict(branch=br,h=h,wins=k,outer=out,passed=int(k*4>=3*(len(q)-1) and out)))
 output('support',supp);output('gate',gate)
 print('PASS' if min(t['passed'] for t in gate) else 'STOP')
if __name__=='__main__':run()
