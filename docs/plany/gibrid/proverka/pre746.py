from core746 import *
from run711 import D,P,repo,read,INPUT,subprocess,load,seal,hashlib,pd
card='docs/plany/gibrid/kartochki/K749_krug746.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','1c130a0a4:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}746.csv'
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
 seal('SYNTH746.txt');seal('ISSUED744.txt')
 assert '\nOK\n' in (D/'TEST746_0.txt').read_text()
 ref=load(D/'freeze744.csv').set_index(['branch','block','h','marker','rule'])
 INPUT.clear()
 for br,year in [('full',2016),('T2019',2018)]:
  _,seq,raw=source(year,br)
  cal=[raw.loc[raw.ticker==i,'date'].to_numpy(dtype='datetime64[D]').astype(int) for i in NAMES]
  for b,s,F in seq:
   cut=np.datetime64(pd.Period(b).start_time,'D')
   p=law(cal,s.astype(int),int(cut.astype(int)))[0]
   for h in H:
    m=p[h][:,:,:,4,:]
    for j,k in enumerate(marks):assert digest(m[:,:,j])==ref.at[(br,b,h,k,'H'),'sha256']
    yield dict(branch=br,block=b,h=h),s,cut,F[h],m,raw
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(src),check_exact=True)
def run():
 supp=[];gate=[];seen={}
 for meta,s,cut,F,m,raw in stream():
  y,v,train=label(raw,s,meta['h'])
  key=meta['branch'],meta['h']
  t,i,a=seen.setdefault(key,([],set(),[]))
  p=(y>0).sum(0).min()
  assert not a or max(a)<cut
  supp.append(dict(**meta,days=len(set(t)),n=len(t),names=len(i),last=str(max(a)) if a else '',personal=p,active=int(len(set(t))>=22 and len(i)==17 and p>0)))
  j,k=np.where(train)
  t.extend(s[j]);i.update(k);a.extend(v[train])
 for (br,h),q in pd.DataFrame(supp).groupby(['branch','h']):
  k=q.active.iloc[:-1].sum()
  out=q.active.iloc[-1]
  gate.append(dict(branch=br,h=h,wins=k,outer=out,passed=int(k*4>=3*(len(q)-1) and out)))
 output('support',supp);output('gate',gate)
 print('PASS' if min(t['passed'] for t in gate) else 'STOP')
if __name__=='__main__':run()
