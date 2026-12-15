from pre687 import archive,verify,D,repo,P,INPUT,sha,read,pd,subprocess
from core650 import axis,fsum,decode,gains
from coreA694 import *
card='docs/plany/gibrid/kartochki/K697_krug694.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','d67eb7aff:'+card],cwd=D)
def write(tag,entries):
 blob=pd.DataFrame(entries).to_csv(index=False).encode()
 assert blob==(D/(tag+'694.csv')).read_bytes(),tag
 print(tag,'byte-for-byte PASS',len(entries))
def recover():
 rows=[];stamps=[]
 for key,row,stamp,*_ in archive():rows.append(row);stamps.append(stamp)
 for tag,x in [('support',rows),('signatures',stamps),('source',INPUT)]:
  assert pd.DataFrame(x).to_csv(index=False).encode()==(D/(tag+'687.csv')).read_bytes()
 verify(rows)
 INPUT.clear()
 return stamps
def prepare():
 assert 'OK' in (D/'TESTA694_0.txt').read_text() and 'Ran 12 tests' in (D/'TESTA694_0.txt').read_text()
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
 coeff=[];records=[];dist=[];repeat={};gates=[];support=[]
 for j,(meta,row,sig,axes,v,ok,F,W) in enumerate(archive()):
  assert sig==stamps[j]
  m=int(ok.sum())
  period=pd.Period(meta['block'])
  part=[(d[d<period.start_time.to_datetime64()],y[d<period.start_time.to_datetime64()]) for d,y in axes]
  r=outcomes(part,v[ok],F[ok])
  np.testing.assert_equal(r,outcomes(axes,v[ok],F[ok]))
  params=shapes()
  def save(k,h,n,z):
   b,t,err=z
   assert repeat.setdefault((sig['s'],h,k,n),sha(b))==sha(b)
   records.append(dict(**meta,rule=k,h=h,part=n,complete=m,residual=err))
   for i,name in enumerate(NAMES):
    coeff.append(dict(**meta,rule=k,ticker=name,h=h,part=n,**dict(zip('b0 bx bz bu t0 tx tz tu'.split(),[*b[i],*t]))))
  for h,c,sol in collect(r,W[ok]):
   store(params,h,c,sol)
   if c in OLD:
    save(c,h,0,sol);continue
   parts,mass,rho,gl,maps=sol
   for mode,(g,res) in gl.items():
    gates.append(dict(**meta,channel=c,h=h,mode=mode,residual=res,**dict(zip(['g0','g1','g2','g3'],g))))
   for p in (0,1):
    y=mass[p]
    for i,name in enumerate(NAMES):
     support.append(dict(**meta,channel=c,h=h,part=p,ticker=name,npositive=(parts[p,:,i]>0).sum(),ndates=(y>0).sum(),
       peak=y.max()/y.sum() if m else np.nan,effective=y.sum()**2/y.dot(y) if m else np.nan,rho=rho[p]))
    for mode in 'RLEGDC':save(c+mode,h,p,maps[mode][p])
  if m:dist.extend(dict(**meta,**d) for d in compare_actions(params,W[ok]))
  print(meta,m,flush=True)
 for tag,x in [('coeff',coeff),('fit',records),('dist',dist),('gate',gates),('support',support),('source',INPUT)]:write(tag,x)
 assert len(dist)==384 and len(coeff)==18*39*51
 assert min(min(r["maximum"],r["raw"]) for r in dist)>1.e-12
 print('PASS',len(records),min(r["maximum"] for r in dist),max(r['residual'] for r in records),max(r['residual'] for r in gates))
if __name__=='__main__':prepare()
