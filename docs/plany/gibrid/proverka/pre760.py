from core760 import *
from run711 import D,P,repo,read,INPUT,subprocess,load,seal,hashlib,pd
card='docs/plany/gibrid/kartochki/K763_krug760.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','d305463d6:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}760.csv'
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
 seal('SYNTH760.txt');seal('FREEZE759.txt')
 assert (D/'TEST760_1.txt').read_text().endswith('OK\n')
 assert (D/'AUDIT759_0.txt').read_text().endswith('PASS\n')
 old=load(D/'gate759.csv')
 assert len(old)==6 and old.passed.all() and old.fpassed.all()
 for path in [D/'support759.csv',P/'early_759/support.csv']:
  assert hashlib.sha256(path.read_bytes()).hexdigest()=='61b736f3ae4e0997962540e9636e8bdc59852cc651066b6fe3c9b393b6a944d5'
 ref=load(D/'support759.csv').set_index(['branch','block','h'])
 INPUT.clear()
 for br,year in [('full',2016),('T2019',2018)]:
  axes,seq,raw=source(year,br)
  for b,s,F0 in seq:
   cut=np.datetime64(pd.Period(b).start_time,'D')
   a=rawdata(axes,s);ok=(a[:,:,:,0]>0).any(2)
   for j in [0,-1]:
    early=[(d[d<s[j]],y[d<s[j]]) for d,y in axes]
    np.testing.assert_equal(rawdata(early,s[[j]]),a[[j]])
   for h in H:
    meta=dict(branch=br,block=b,h=h)
    y,v,m=label(raw,s,h)
    assert (v[m]<=s[-1]).all() and (v[m]>np.broadcast_to(s[:,None],v.shape)[m]).all()
    z=ref.loc[(br,b,h)]
    assert hashlib.sha256(a.tobytes()).hexdigest()==z.raw
    X=panel(a,h)
    assert hashlib.sha256(X.tobytes()).hexdigest()==z.sha256
    x=contrasts(X)
    assert not x[~ok].any()
    yield meta,axes,s,cut,F0[h],z,ok,x,y,v,m,np.sign(X[:,:,2])*np.sign(X[:,:,3])
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(src),check_exact=True)
def ready(r):
 return r['days']>=22 and r['names']==17 and all(r['days'+k]>=22 and r['names'+k]>=9 for k in signals)
def run():
 supp=[];gate=[];seen={}
 for meta,axes,s,cut,F0,z,ok,x,y,v,m,sign in stream():
  t,i,a,days,names=seen.setdefault((meta['branch'],meta['h']),([],set(),[],{},{}))
  assert not a or max(a)<cut
  p=((y>0)&ok).sum(0).min()
  assert (len(set(t)),len(i),p)==(z.days,z.names,z.personal)
  entry=dict(**meta,days=len(set(t)),n=len(t),names=len(i),last=str(max(a)) if a else '',personal=p,active=0,raw=z.raw,sha256=z.sha256)
  for j,k in enumerate(signals):
   entry['days'+k]=len(days.setdefault(k,set()))
   entry['names'+k]=len(names.setdefault(k,set()))
   if 'Q' in meta['block']:
    u,l=np.where(m&ok&(x[:,:,j+3]!=0))
    days[k].update(s[u]);names[k].update(l)
  entry['active']=int(ready(entry) and p>0)
  supp.append(entry)
  if 'Q' in meta['block']:
   u,j=np.where(m&ok);t.extend(s[u]);i.update(j);a.extend(v[m&ok])
 for (br,h),q in pd.DataFrame(supp).groupby(['branch','h']):
  x=q.active.to_numpy()
  gate.append(dict(branch=br,h=h,wins=x[:-1].sum(),outer=x[-1],passed=int(x[-1] and 4*x[:-1].sum()>=3*(len(x)-1))))
 output('support',supp);output('gate',gate)
 print('PASS' if min(t['passed'] for t in gate) else 'STOP')
if __name__=='__main__':run()
