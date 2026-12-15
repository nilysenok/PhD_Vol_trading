from release757b import *
import sys
A=P/'early_757'
def check(a,b,tol):
 d=np.abs(a-b);return int((d>tol).sum()),int((d>tol*abs(a)).sum()),int((d>tol*abs(b)).sum())
seal('FREEZE757.txt')
assert (D/'REPLAY757_0.txt').read_bytes()==(D/'ISSUE757_0.txt').read_bytes()
ledger=load(A/'ledger.csv');own=load(D/'ledger757.csv')
rows=['branch','block','h','rule']
assert ledger[rows].equals(own[rows])
with (D/f'STREAM757_{sys.argv[1]}.txt').open('xb') as log:
 res=subprocess.run(['python3','-W','error','-m','models_v2.gl3v.gibrid.screen757','--check','--release','--stream'],cwd=repo,stdout=subprocess.PIPE,stderr=log)
n=len(res.stdout);sig=hashlib.sha256(res.stdout).hexdigest()
print('status',res.returncode,n,sig,flush=True)
assert not res.returncode and f'{n} {sig}' in (A/'storage.txt').read_text()
pos=0;worst=0.;peak=0.;j=0;total=np.zeros(3,int)
match=own.sha256.eq(ledger.sha256)
print('identical matrix SHA',match.sum(),flush=True)
if match.all():
 for row in ledger.itertuples():
  end=pos+17*row.days*8
  assert hashlib.sha256(res.stdout[pos:end]).hexdigest()==row.sha256
  pos=end;j+=1
 assert f'PASS {n} {sig}' in (D/'ISSUE757_0.txt').read_text()
else:
 for meta,s,f,*_ in generate():
  for i,r in enumerate(rules):
   a=f[:,:,i]
   assert digest(a)==own.sha256[j] and dict(**meta,rule=r)==ledger.loc[j,rows].to_dict()
   b=np.frombuffer(res.stdout,offset=pos,count=a.size,dtype='<f8').reshape(a.shape)
   assert digest(b)==ledger.sha256[j]
   worst=max(worst,abs(a-b).max());peak=max(peak,(abs(a-b)/np.minimum(abs(a),abs(b))).max())
   total+=check(a,b,1.e-11)
   pos+=a.nbytes;j+=1
assert pos==n and j==648
print('stream',n//8,'max',worst,peak,'strict abs, rel each side',total)
for tag,keys in [('support',rows[:3]),('gate',['branch','h']),('ledger',rows),('groups',rows+['axis','key']),('params',rows[:3]),('effects',rows),('decision',['branch','h','signal'])]:
 def data(p):return load(p).set_index(keys,verify_integrity=True).sort_index()
 x=data(D/f'{tag}757.csv');y=data(A/f'{tag}.csv')
 if tag=='groups':
  extra=x.loc[x.index.difference(y.index)]
  print('K749 empty groups only in independent serialization',len(extra))
  assert len(extra)==96 and (extra.n==0).all() and (extra.dq==0).all() and (x[x.n>0].index.equals(y.index))
  x=x[x.n>0]
 assert set(x)==set(y) and x.index.equals(y.index)
 err=peak=0.;ct=np.zeros(3,int)
 for k in x:
  if k=='sha256' and tag=='ledger':continue
  if x[k].dtype.kind=='f':
   tol=1.e-11
   a=x[k].values;b=y[k].values
   assert np.isfinite(a).all() and np.isfinite(b).all()
   ct+=check(a,b,tol)
   diff=abs(a-b);idx=diff>0
   err=max(err,diff.max())
   if idx.any():
    den=np.minimum(abs(a[idx]),abs(b[idx]))
    peak=max(peak,(diff[idx]/den).max() if den.min()>0 else float('inf'))
    for i in np.flatnonzero(diff>tol*np.minimum(abs(a),abs(b))):print('FAIL',tag,k,x.index[i],a[i],b[i])
  else:pd.testing.assert_series_equal(x[k],y[k],check_exact=True)
 print(tag,len(x),'max',err,peak,'strict abs, rel each side',ct)
 total+=ct
assert not total.any()
print('PASS')
