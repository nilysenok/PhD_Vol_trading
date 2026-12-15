from pre687 import archive,verify,D,repo,P,INPUT,sha,read,pd,subprocess
from core650 import axis,fsum,decode,gains
from core701 import *
card='docs/plany/gibrid/kartochki/K704_krug701.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','98bbe2467:'+card],cwd=D)
def write(tag,entries):pd.DataFrame(entries).to_csv(D/(tag+'701.csv'),mode='x',index=False)
def recover():
 rows=[];stamps=[]
 for key,row,stamp,*_ in archive():rows.append(row);stamps.append(stamp)
 for tag,x in [('support',rows),('signatures',stamps),('source',INPUT)]:
  assert pd.DataFrame(x).to_csv(index=False).encode()==(D/(tag+'687.csv')).read_bytes()
 verify(rows)
 INPUT.clear()
 return stamps
def verified(tag):
 import hashlib
 year='698' if tag=='moments' else '699'
 f=D/(tag+year+'.csv')
 assert hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name in (D/('SHA'+year+'.txt')).read_text()
 return pd.read_csv(f,dtype={'block':str},float_precision='round_trip')
def restore(meta):
 def part(tag):
  df=verified(tag)
  return df[(df.branch==meta['branch'])&(df.block==meta['block'])]
 q=part('moments')
 q=q[q.channel=='S']
 assert list(q.ticker)==list(NAMES)*3 and list(q.h)==list(np.repeat(H,17))
 history=q.g.values.reshape(3,17),q[[f'h{i}' for i in range(17)]].values.reshape(3,17,17)
 a=part('coeff')
 e=part('fit').set_index('rule')
 out={}
 for code in set(REPLAY.values()):
  w=a[a.rule==code]
  assert list(w.h)==list(H)*17 and list(w.ticker)==list(np.repeat(NAMES,3))
  b=w[['b0','bx','bz','bu']].values.reshape(17,3,4)
  theta=w[['t0','tx','tz','tu']].values.reshape(17,3,4)[0]
  out[code]=b,theta,e.loc[code,'residual']
 return out,history
def prepare():
 assert 'OK' in (D/'TEST701_1.txt').read_text() and 'Ran 11 tests' in (D/'TEST701_1.txt').read_text()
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
 assert pd.DataFrame(counts).to_csv(index=False).encode()==(D/'coverage701.csv').read_bytes()
 INPUT.clear()
 profiles=[];edges=[];checks=[];coeff=[];records=[];dist=[];repeat={}
 for j,(meta,row,sig,axes,v,ok,F,W) in enumerate(archive()):
  assert sig==stamps[j]
  m=int(ok.sum())
  period=pd.Period(meta['block'])
  part=[(d[d<period.start_time.to_datetime64()],y[d<period.start_time.to_datetime64()]) for d,y in axes]
  r=outcomes(part,v[ok],F[ok])
  np.testing.assert_equal(r,outcomes(axes,v[ok],F[ok]))
  days=np.unique(np.concatenate([d for d,_ in axes]))
  t=days[(days>=np.datetime64("2015-01-01"))&(days<np.datetime64(period.start_time,"D"))][ok]
  cut=np.datetime64(period.start_time,'D')
  sol,history,net,prof=fit701(r,W[ok],t,v[ok],part,cut,restore(meta))
  if m:
   phys=descriptors(axes,cut)[2]
   assert prof==phys
   profiles.extend(dict(**meta,**p) for p in prof)
   for code,R in net.items():
    for i,k in zip(*IJ):
     edges.append(dict(**meta,rule=code,i=NAMES[i],j=NAMES[k],w=R[i,k]))
  checks.extend(dict(**meta,**it) for it in history)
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
 for tag,x in [("profiles",profiles),("networks",edges),("audit",checks),("coeff",coeff),('fit',records),('dist',dist),('source',INPUT)]:write(tag,x)
 assert len(profiles)==272 and len(edges)==32640 and len(checks)==720 and len(dist)==432 and len(coeff)==19278
 assert min(r["maximum"] for r in dist)>1.e-12 and min(r["db"] for r in dist)>1.e-12
 print('PASS',len(records),min(r["maximum"] for r in dist),max(r['residual'] for r in records))
if __name__=='__main__':prepare()
