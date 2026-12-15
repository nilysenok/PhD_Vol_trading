from core761 import *
from run711 import D,P,repo,read,INPUT,subprocess,load,seal,hashlib,pd
card='docs/plany/gibrid/kartochki/K764_krug761.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','0806f0cdd:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}761.csv'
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
 seal('SYNTH761.txt');seal('FREEZE759.txt')
 assert (D/'TEST761_0.txt').read_text().endswith('OK\n')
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
    u=past(a);full=(a[:,:,:,0]>0).all(2)
    result=assess(u,full,paths(axes,s,h),h)
    for j in [0,-1]:
     trim=[(d[d<s[j]],rv[d<s[j]]) for d,rv in axes]
     val=assess(u[[j]],full[[j]],paths(trim,s[[j]],h),h)
     np.testing.assert_equal(result[0][j],val[0][0])
     assert val[3][0]==result[3][j]
    yield meta,axes,s,cut,z,u,y,v,m,X[:,:,2]-X[:,:,3],result
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(src),check_exact=True)
def run():
 supp=[];gate=[];seen={}
 for meta,axes,s,cut,z,u,y,v,m,k,result in stream():
  t,i,a=seen.setdefault((meta['branch'],meta['h']),([],set(),[]))
  mature(a,cut)
  mask,least,negative,_=result
  p=((y>0)&mask).sum(0).min()
  supp.append(dict(**meta,days=len(set(t)),n=len(t),names=len(i),last=str(max(a)) if a else '',personal=p,active=int(len(set(t))>=22 and len(i)==17 and p>0),raw=z.raw,sha256=z.sha256,ready=mask.sum(),minimum=least,negative=negative))
  if 'Q' in meta['block']:
   u,j=np.where(m&mask);t.extend(s[u]);i.update(j);a.extend(v[m&mask])
 for (br,h),q in pd.DataFrame(supp).groupby(['branch','h']):
  x=q.active.to_numpy()
  gate.append(dict(branch=br,h=h,wins=x[:-1].sum(),outer=x[-1],passed=int(x[-1] and 4*x[:-1].sum()>=3*(len(x)-1))))
 output('support',supp);output('gate',gate)
 print('PASS' if min(t['passed'] for t in gate) else 'STOP')
if __name__=='__main__':run()
