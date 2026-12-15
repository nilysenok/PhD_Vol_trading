from release752 import *
A=P/'early_752'
def check(a,b,tol,rel=True):
 d=np.abs(a-b)
 return np.array([int((d>tol).sum()),int((d>tol*abs(a)).sum()) if rel else 0,int((d>tol*abs(b)).sum()) if rel else 0])
seal('FREEZE752.txt')
assert (D/'REPLAY752_0.txt').read_bytes()==(D/'ISSUE752_0.txt').read_bytes()
ledger=load(A/'ledger.csv');own=load(D/'ledger752.csv')
rows=['branch','block','h','rule']
assert ledger[rows].equals(own[rows])
with (D/f'STREAM752_{sys.argv[1]}.txt').open('xb') as log:
 res=subprocess.run(['python3','-W','error','-m','models_v2.gl3v.gibrid.screen752','--check','--release','--stream','--both'],cwd=repo,stdout=subprocess.PIPE,stderr=log)
print('status',res.returncode,len(res.stdout),flush=True)
assert not res.returncode
storage=(A/'storage.txt').read_text().splitlines()
def key(line):
 n,sha=line.split()[-2:]
 return int(n),sha
n,sig=key(storage[0]);nd,dsig=key(storage[1])
assert hashlib.sha256(res.stdout[:n]).hexdigest()==sig and hashlib.sha256(res.stdout[n:]).hexdigest()==dsig and len(res.stdout)==n+nd
print(n,sig,nd,dsig,flush=True)
assert f'PASS {n} {sig}' in (D/'ISSUE752_0.txt').read_text()
assert ledger.sha256.equals(own.sha256)
pos=0
for row in ledger.itertuples():
 end=pos+17*row.days*8
 assert hashlib.sha256(res.stdout[pos:end]).hexdigest()==row.sha256
 pos=end
assert pos==n
print('SHA identical',len(ledger),n//8,flush=True)
total=np.zeros(3,int);worst=peak=diff=0.
if f'DAILY {nd} {dsig}' not in (D/'ISSUE752_0.txt').read_text():
 hsh=hashlib.sha256()
 def daily_from_signed():
  offset=0
  INPUT.clear()
  for br,y in [('full',2016),('T2019',2018)]:
   _,seq,raw=source(y,br)
   for b,s,F in seq:
    for h in H:
     count=len(s)*17*len(rules)
     f=np.frombuffer(res.stdout,dtype='<f8',count=count,offset=offset).reshape(len(rules),len(s),17).transpose(1,2,0)
     offset+=count*8
     y0,v,_=label(raw,s,h)
     keep=y0>0
     w=1/(keep.sum(0)*17)
     z=np.where(keep[:,:,None],y0[:,:,None]/f,1.)
     q=z-1-np.log(z)
     ids=np.unique(v[keep],return_inverse=True)[1]
     daily={r:np.bincount(ids,weights=(q[:,:,j]*w)[keep]) for j,r in enumerate(rules)}
     yield daily,[dict(rule=r,**accounting(daily,r)) for r in rules[5:]]
  assert offset==n
  pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(D/'source636.csv'),check_exact=True)
 for daily,e in daily_from_signed():
  ctl={}
  for j,r in enumerate(rules):
   a=daily[r];hsh.update(a.astype('<f8',copy=False).tobytes())
   b=np.frombuffer(res.stdout,dtype='<f8',count=len(a),offset=pos)
   pos+=b.nbytes
   assert np.isfinite(b).all() and (b>=0).all()
   ctl[r]=b
   total+=check(a,b,1.e-11)
   worst=max(worst,abs(a-b).max())
   peak=max(peak,np.divide(abs(a-b),np.minimum(a,b),out=np.zeros_like(a),where=np.minimum(a,b)>0).max())
  for r in e:
   k,c=r['rule'],r['ref']
   diff=max(diff,abs((daily[c]-daily[k])-(ctl[c]-ctl[k])).max())
 assert pos==n+nd and diff<=1.e-11
 assert f'DAILY {nd} {hsh.hexdigest()}' in (D/'ISSUE752_0.txt').read_text()
print('daily',nd//8,'max',worst,peak,diff,'strict abs, rel each side',total)
for tag,keys in [('support',rows[:3]+['base']),('gate',['branch','h','base']),('ledger',rows),('groups',rows+['axis','key']),('cross',rows[:3]+['base']),('effects',rows),('interaction',rows[:3]+['base','signal']),('decision',['branch','h','signal','law'])]:
 def data(p):return load(p).set_index(keys,verify_integrity=True).sort_index()
 x=data(D/f'{tag}752.csv');y=data(A/f'{tag}.csv')
 assert set(x)==set(y) and x.index.equals(y.index),(tag,set(x)-set(y),set(y)-set(x))
 err=peak=0.;ct=np.zeros(3,int)
 for k in x:
  if x[k].dtype.kind=='f':
   a=x[k].values;b=y[k].values
   assert np.isfinite(a).all() and np.isfinite(b).all()
   rel=tag=='ledger'
   ct+=check(a,b,1.e-11,rel)
   diff=abs(a-b);idx=diff>0
   err=max(err,diff.max())
   if idx.any():
    den=np.minimum(abs(a[idx]),abs(b[idx]))
    peak=max(peak,(diff[idx]/den).max() if den.min()>0 else float('inf'))
    for i in np.flatnonzero(diff>1.e-11*(np.minimum(abs(a),abs(b)) if rel else 1)):print('FAIL',tag,k,x.index[i],a[i],b[i])
  else:np.testing.assert_equal(x[k].values,y[k].values)
 print(tag,len(x),'max',err,peak,'strict abs, rel each side on levels',ct)
 total+=ct
assert not total.any()
print('PASS')
