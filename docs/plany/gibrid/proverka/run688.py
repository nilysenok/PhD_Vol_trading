from pre687 import archive,verify,D,repo,P,INPUT,sha,read,pd,subprocess
from core650 import axis,fsum,decode,gains
from core688 import *
card='docs/plany/gibrid/kartochki/K691_krug688.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','43a73dd6d:'+card],cwd=D)
def write(tag,entries):pd.DataFrame(entries).to_csv(D/(tag+'688.csv'),mode='x',index=False)
def recover():
 rows=[];stamps=[]
 for key,row,stamp,*_ in archive():rows.append(row);stamps.append(stamp)
 for tag,x in [('support',rows),('signatures',stamps),('source',INPUT)]:
  assert pd.DataFrame(x).to_csv(index=False).encode()==(D/(tag+'687.csv')).read_bytes()
 verify(rows)
 INPUT.clear()
 return stamps
def prepare():
 assert 'OK' in (D/'TEST688_1.txt').read_text() and 'Ran 13 tests' in (D/'TEST688_1.txt').read_text()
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
 coeff=[];records=[];dist=[];repeat={}
 for j,(meta,row,sig,axes,v,ok,F,W) in enumerate(archive()):
  assert sig==stamps[j]
  m=int(ok.sum())
  period=pd.Period(meta['block'])
  part=[(d[d<period.start_time.to_datetime64()],y[d<period.start_time.to_datetime64()]) for d,y in axes]
  r=outcomes(part,v[ok],F[ok])
  np.testing.assert_equal(r,outcomes(axes,v[ok],F[ok]))
  sol=fit(r,W[ok])
  for code in CODES:
   b,t,err=sol[code]
   assert repeat.setdefault((sig['s'],code),sha(b))==sha(b)
   records.append(dict(**meta,rule=code,complete=m,residual=err))
   for i,name in enumerate(NAMES):
    for k,h in enumerate(H):
     coeff.append(dict(**meta,rule=code,ticker=name,h=h,**dict(zip('b0 bx bz bu t0 tx tz tu'.split(),[*b[i,k],*t[k]]))))
  if m:
   for (code,other),d in distinguish(sol).items():
    dist.append(dict(**meta,rule=code,other=other,distance=d))
  print(meta,m,flush=True)
 for tag,x in [('coeff',coeff),('fit',records),('dist',dist),('source',INPUT)]:write(tag,x)
 assert len(dist)==384 and len(coeff)==17442
 assert min(r['distance'] for r in dist)>1.e-12
 print('PASS',len(records),min(r['distance'] for r in dist),max(r['residual'] for r in records))
if __name__=='__main__':prepare()
