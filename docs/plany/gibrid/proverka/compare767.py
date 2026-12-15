from release767 import *
import sys
A=P/'early_767'
def check(a,b,tol):
 d=np.abs(a-b);return int((d>tol).sum()),int((d>tol*abs(a)).sum()),int((d>tol*abs(b)).sum())
seal('FREEZE767.txt')
assert (D/'REPLAY767_0.txt').read_bytes()==(D/'ISSUE767_0.txt').read_bytes()
ledger=pd.concat([load(A/(k+'.csv')) for k in ['ledger','prob']],ignore_index=True)
own=pd.concat([load(D/(k+'767.csv')) for k in ['ledger','prob']],ignore_index=True)
rows=['branch','block','h','rule']
assert ledger[rows].equals(own[rows])
with (D/f'STREAM767_{sys.argv[1]}.txt').open('xb') as log:
 res=subprocess.run(['python3','-W','error','-m','models_v2.gl3v.gibrid.screen767','--check','--release','--stream'],cwd=repo,stdout=subprocess.PIPE,stderr=log)
n=len(res.stdout);sig=hashlib.sha256(res.stdout).hexdigest()
print('status',res.returncode,n,sig,flush=True)
assert not res.returncode
pos=0;j=0;total=np.zeros(3,int)
match=own.sha256.eq(ledger.sha256)
print('identical matrix SHA',match.sum(),flush=True)
for row in ledger.itertuples():
 end=pos+17*row.days*8
 assert hashlib.sha256(res.stdout[pos:end]).hexdigest()==row.sha256
 pos=end;j+=1
assert pos==n and j==1026
assert match.all() and f'PASS {n} {sig}' in (D/'ISSUE767_0.txt').read_text()
print('stream',n//8,'PASS')
for tag,keys in [('support',rows[:3]+['signal']),('gate',['branch','h','signal']),('ledger',rows),('groups',rows+['axis','key']),('params',rows[:3]+['signal']),('effects',rows[:3]+['signal']),('prob',rows),('decision',['branch','h','signal'])]:
 def data(p):return load(p).set_index(keys,verify_integrity=True).sort_index()
 x=data(D/f'{tag}767.csv');y=data(A/f'{tag}.csv')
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
