from audit745 import compare,A
from release745 import *
import sys
seal('FREEZE745.txt')
assert (D/'REPLAY745_0.txt').read_bytes()==(D/'ISSUE745_0.txt').read_bytes()
ledger=load(A/'ledger.csv');own=load(D/'ledger745.csv')
base=['branch','block','h','base','rule']
assert ledger[base].equals(own[base])
with (D/f'STREAM745_{sys.argv[1]}.txt').open('xb') as log:
 res=subprocess.run(['python3','-W','error','-m','models_v2.gl3v.gibrid.screen745','--check','--release','--stream'],cwd=repo,stdout=subprocess.PIPE,stderr=log)
n=len(res.stdout);sig=hashlib.sha256(res.stdout).hexdigest()
print('status',res.returncode,n,sig)
assert not res.returncode and f'{n} {sig}' in (A/'storage.txt').read_text()
pos=0
for row in ledger.itertuples():
 end=pos+16*row.requests
 assert hashlib.sha256(res.stdout[pos:end]).hexdigest()==row.sha256
 pos=end
assert pos==n
pos=0;worst=0.
for j,(key,rec,f,*_) in enumerate(generate()):
 assert digest(f)==own.sha256[j] and key==ledger.loc[j,base].to_dict()
 alt=np.frombuffer(res.stdout,offset=pos,count=f.size,dtype='<f8').reshape(f.shape)
 worst=max(worst,abs(f-alt).max())
 np.testing.assert_allclose(f,alt,atol=1.e-11,rtol=1.e-11)
 pos+=f.nbytes
assert pos==n and j==863
print('stream pairs',n//16,'max',worst)
for tag,keys in [('ledger',base),('groups',base+['axis','key']),('decision',['branch','h','signal'])]:
 compare(tag,' '.join(keys))
def params(p):
 return pd.read_csv(p,float_precision='round_trip').set_index('branch block h base signal'.split(),verify_integrity=True).sort_index()
x=params(D/'params745.csv');y=params(A/'params.csv')
assert set(x)==set(y) and x.index.equals(y.index)
for k in x:
 if k in ['dates','discord']: np.testing.assert_array_equal(x[k],y[k])
 else:np.testing.assert_allclose(x[k],y[k],atol=1.e-11,rtol=1.e-11)
print('params',len(x),(x-y).abs().max().max(),'PASS')
