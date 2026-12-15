from release744 import *
import sys
seal('FREEZE744.txt')
assert (D/'REPLAY744_0.txt').read_bytes()==(D/'SCORE744_0.txt').read_bytes()
ledger=load(A/'ledger.csv');own=load(D/'ledger744.csv')
base=['branch','block','h','signal','rule']
assert ledger[base].equals(own[base])
with (D/f'STREAM744_{sys.argv[1]}.txt').open('xb') as log:
 res=subprocess.run(['python3','-W','error','-m','models_v2.gl3v.gibrid.screen744','--check','--release','--stream'],cwd=repo,stdout=subprocess.PIPE,stderr=log)
n=len(res.stdout);sig=hashlib.sha256(res.stdout).hexdigest()
print('status',res.returncode,n,sig)
assert not res.returncode and f'{n} {sig}' in (A/'storage.txt').read_text()
pos=0;ref=load(D/'freeze744.csv')
for j,row in enumerate(ledger.itertuples()):
 end=pos+32*int(ref.requests[j])
 assert hashlib.sha256(res.stdout[pos:end]).hexdigest()==row.sha256
 pos=end
assert pos==n
pos=0;worst=0.
for j,(key,s,f,*_) in enumerate(generate()):
 key['signal']=key.pop('marker')
 assert digest(f)==own.sha256[j] and key==ledger.loc[j,base].to_dict()
 alt=np.frombuffer(res.stdout,offset=pos,count=f.size,dtype='<f8').reshape(f.shape)
 worst=max(worst,abs(f-alt).max())
 np.testing.assert_allclose(f,alt,atol=1.e-11,rtol=1.e-11)
 pos+=f.nbytes
assert pos==n and j==809
print('stream laws',n//32,'max',worst)
for tag,keys in [('ledger',base),('groups',base+['axis','key']),('decision',['branch','h','signal'])]:
 def tab(p):return load(p).set_index(keys,verify_integrity=True).sort_index()
 l,r=tab(D/f'{tag}744.csv'),tab(A/f'{tag}.csv')
 assert set(l)==set(r) and l.index.equals(r.index)
 print(tag,len(l))
 for k in r:
  if k=='sha256':continue
  if k in ['brier','err','flat','wrong','cost','tail']:
   print(k,'max',abs(l[k]-r[k]).max())
   np.testing.assert_allclose(l[k],r[k],rtol=1.e-11,atol=1.e-11,equal_nan=True)
  else:pd.testing.assert_series_equal(l[k],r[k],check_exact=True,check_dtype=False)
 print(tag,'PASS')
print('PASS')
