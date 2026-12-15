from pre687 import archive,verify,D,repo,P,INPUT,sha,read,pd,subprocess
from core650 import axis,fsum,decode,gains
from core695 import *
card='docs/plany/gibrid/kartochki/K698_krug695.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','13c3f2020:'+card],cwd=D)
def write(tag,entries):pd.DataFrame(entries).to_csv(D/(tag+'695.csv'),mode='x',index=False)
def recover():
 rows=[];stamps=[]
 for key,row,stamp,*_ in archive():rows.append(row);stamps.append(stamp)
 for tag,x in [('support',rows),('signatures',stamps),('source',INPUT)]:
  assert pd.DataFrame(x).to_csv(index=False).encode()==(D/(tag+'687.csv')).read_bytes()
 verify(rows)
 INPUT.clear()
 return stamps
def prepare():
 assert 'OK' in (D/'TEST695_0.txt').read_text() and 'Ran 10 tests' in (D/'TEST695_0.txt').read_text()
 stamps=recover()
 import run592
 history=run592.stream()
 counts=[];signatures=[]
 for branch,block,raw,sub,dates,c in history:
  for name in NAMES:
   ds=sub[sub.ticker==name].sort_values('date')
   use=(ds.rv.to_numpy()>0)&~((ds.date.to_numpy(dtype='datetime64[D]')==BAD)&(name=='IRAO'))
   for h in H:
    n=int(use[h:].sum())
    assert n>0
    counts.append(dict(branch=branch,block=block,ticker=name,h=h,positive=n))
 write('coverage',counts)
 INPUT.clear()
 window=[];coeff=[];records=[];dist=[];repeat={}
 for j,(meta,row,sig,axes,v,ok,F,W) in enumerate(archive()):
  assert sig==stamps[j]
  m=int(ok.sum())
  period=pd.Period(meta['block'])
  part=[(d[d<period.start_time.to_datetime64()],y[d<period.start_time.to_datetime64()]) for d,y in axes]
  r=outcomes(part,v[ok],F[ok])
  np.testing.assert_equal(r,outcomes(axes,v[ok],F[ok]))
  days=np.unique(np.concatenate([d for d,_ in axes]))
  t=days[(days>=np.datetime64("2015-01-01"))&(days<np.datetime64(period.start_time,"D"))][ok]
  sol,history=fit_new(r,W[ok],t,v[ok])
  window.extend(dict(**meta,**d) for d in history)
  for code in CODES:
   b,t,err=sol[code]
   assert repeat.setdefault((sig['s'],code),sha(b))==sha(b)
   records.append(dict(**meta,rule=code,complete=m,residual=err))
   for i,name in enumerate(NAMES):
    for k,h in enumerate(H):
     coeff.append(dict(**meta,rule=code,ticker=name,h=h,**dict(zip('b0 bx bz bu t0 tx tz tu'.split(),[*b[i,k],*t[k]]))))
  if m:
   for d in compare_actions(sol,W[ok]):
    dist.append(dict(**meta,**d))
  print(meta,m,flush=True)
 for tag,x in [("window",window),("coeff",coeff),('fit',records),('dist',dist),('source',INPUT)]:write(tag,x)
 assert len(dist)==384 and len(coeff)==19278
 assert min(min(r["maximum"],r["db"]) for r in dist)>1.e-12
 print('PASS',len(records),min(r["maximum"] for r in dist),max(r['residual'] for r in records))
if __name__=='__main__':prepare()
