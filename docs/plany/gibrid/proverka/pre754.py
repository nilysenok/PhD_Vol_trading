from core754 import *
from pre744 import stream,D,repo,P,seal,load,pd,subprocess,hashlib
card='docs/plany/gibrid/kartochki/K757_krug754.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','a70044f11:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}754.csv'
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
 return t
keys=['branch','block','h','phase']
def dates():
 seal('SYNTH754.txt')
 seal('FREEZE753B.txt')
 assert (D/'TEST754_1.txt').read_text().endswith('OK\n')
 ref=load(D/'gate753B.csv')
 assert len(ref)==18 and ref.weak.eq(1).all()
 common={}
 for key,cal,s,cut in stream():
  sha=hashlib.sha256(stamp(s[:,None]+np.arange(1,67)).tobytes()).hexdigest()
  for h,block in build(s,cal,cut).items():
   meta=dict(**key,h=h)
   if key['block'].startswith('2015'):
    sig=hashlib.sha256(block.tobytes()).hexdigest()
    assert common.setdefault((key['block'],h),sig)==sig
   rec,path=calendar(cal,s,cut,h)
   ready=rec.pop('active')
   v=path[:,-1];actual=stamp(v)
   old=np.unique(np.concatenate([t[t<cut][h:] for t in cal]))
   nz=stamp(old).sum(0)
   rows=[]
   for j,phase in enumerate(phases):
    yes=actual[:,j].astype(bool)
    yp=len(np.unique(v[yes]));no=len(np.unique(v[~yes]))
    weak=int(ready and min(yp,no)>0)
    x=block[:,:,j,-1].ravel()
    rows.append(dict(**meta,phase=phase,sha256=sha,**rec,positive=yes.sum(),negative=(~yes).sum(),yesdates=yp,nodates=no,minyes=np.bincount(path[yes,1],minlength=17).min(),oldyes=nz[j],weak=weak,mean=fsum(x)/x.size,square=fsum(x*x)/x.size))
   yield meta,s,block,path,actual,rows
 assert len(common)==12
def verify(x,y,keys):
 a=x.set_index(keys,verify_integrity=True).sort_index()
 b=y.set_index(keys,verify_integrity=True).sort_index()
 assert a.index.equals(b.index)
 for k in a:
  if k in ['mean','square']:
   u=a[k];v=b[k]
   print(k,max(abs(u-v)),max(abs(u-v)/np.minimum(u,v)))
   assert (abs(u-v)<=1.e-11*np.minimum(1,np.minimum(abs(u),abs(v)))).all()
  else:pd.testing.assert_series_equal(a[k],b[k],check_dtype=False,check_exact=True)
 print(len(a),'confirmed')
def run():
 rows=[];gates=[]
 for *_,r in dates():rows+=r
 x=output('support',rows)
 verify(x,load(D/'support753B.csv'),keys)
 for (br,h,p),g in x.groupby(['branch','h','phase']):
  t=g.weak.to_numpy();k=t[:-1].sum()
  gates.append(dict(branch=br,h=h,phase=p,weakwins=k,weakouter=t[-1],weak=int(t[-1] and 4*k>=3*(len(t)-1))))
 y=output('gate',gates)
 verify(y,load(D/'gate753B.csv'),['branch','h','phase'])
 assert y.weak.sum()==18
 print('PASS')
if __name__=='__main__':run()
