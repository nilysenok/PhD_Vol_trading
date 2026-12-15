from pre687 import archive,verify,D,repo,P,INPUT,sha,read,pd,subprocess
from core650 import axis,fsum,decode,gains
from core692 import *
card='docs/plany/gibrid/kartochki/K695_krug692.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','33cef041e:'+card],cwd=D)
def write(tag,entries):pd.DataFrame(entries).to_csv(D/(tag+'692.csv'),mode='x',index=False)
def recover():
 rows=[];stamps=[]
 for key,row,stamp,*_ in archive():rows.append(row);stamps.append(stamp)
 for tag,x in [('support',rows),('signatures',stamps),('source',INPUT)]:
  assert pd.DataFrame(x).to_csv(index=False).encode()==(D/(tag+'687.csv')).read_bytes()
 verify(rows)
 INPUT.clear()
 return stamps
def prepare():
 assert 'OK' in (D/'TEST692_0.txt').read_text() and 'Ran 8 tests' in (D/'TEST692_0.txt').read_text()
 stamps=recover()
 import pre691
 cov=[];hist=[]
 for row,s,*_ in pre691.restore():cov.append(row);hist.append(s)
 for tag,x in [('support',cov),('stamps',hist)]:
  assert pd.DataFrame(x).to_csv(index=False).encode()==(D/(tag+'691.csv')).read_bytes()
 INPUT.clear()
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
 coeff=[];records=[];dist=[];repeat={}
 for j,(meta,row,sig,axes,v,ok,F,W) in enumerate(archive()):
  assert sig==stamps[j]
  m=int(ok.sum())
  period=pd.Period(meta['block'])
  part=[(d[d<period.start_time.to_datetime64()],y[d<period.start_time.to_datetime64()]) for d,y in axes]
  r=outcomes(part,v[ok],F[ok])
  np.testing.assert_equal(r,outcomes(axes,v[ok],F[ok]))
  cut=np.datetime64(period.start_time,'D')
  days=np.unique(np.concatenate([d for d,_ in axes]))
  days=days[(days>=np.datetime64('2015-01-01'))&(days<cut)]
  w=past(days,axes,F,cut,days)
  padded=np.concatenate([days,[cut]])
  ext=np.concatenate([F,np.ones((1,17,3))])
  short=physical(padded,axes,ext,cut,days,w)
  train=take(w,ok);sol=fit(r,train)
  sol2=fit(outcomes(part,v[ok],F[ok]),take(short,ok))
  for k in CODES:same(sol[k],sol2[k])
  one=int((train[2]>=1).sum());two=int((train[2]>=2).sum())
  assert two or not m
  for code in CODES:
   b,t,err=sol[code]
   assert repeat.setdefault((sig['s'],code),sha(b))==sha(b)
   records.append(dict(**meta,rule=code,complete=m,residual=err,one=one,two=two))
   for i,name in enumerate(NAMES):
    for k,h in enumerate(H):
     coeff.append(dict(**meta,rule=code,ticker=name,h=h,**dict(zip('b0 bx bz bu t0 tx tz tu'.split(),[*b[i,k],*t[k]]))))
  if m:
   for d in compare_actions(sol,train):
    dist.append(dict(**meta,**d))
  print(meta,m,flush=True)
 for tag,x in [('coeff',coeff),('fit',records),('dist',dist),('source',INPUT)]:write(tag,x)
 assert len(dist)==384 and len(coeff)==19278
 assert min(min(r["maximum"],r["db"]) for r in dist)>1.e-12
 print('PASS',len(records),min(r["maximum"] for r in dist),max(r['residual'] for r in records))
if __name__=='__main__':prepare()
