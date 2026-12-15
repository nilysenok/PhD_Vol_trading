from base649 import *
import sys
assert all("OK" in line for line in subprocess.check_output(['shasum','-a','256','-c','FREEZE649.txt'],cwd=D).decode().splitlines())
mode=sys.argv[2]
assert mode in ('features','probabilities')
feat=mode=='features'
cols,blocks_n=(24,54) if feat else (3,972)
s=(A/'storage.txt').read_text()
ref=load(D/('features649.csv' if feat else 'post649.csv'))
with (D/(sys.argv[1]+'.txt')).open('xb') as log:
 check=subprocess.run(['python3','-W','error','-m','models_v2.gl3v.gibrid.screen649','--check','--'+mode],cwd=repo,stdout=subprocess.PIPE,stderr=log)
digest=hashlib.sha256(check.stdout).hexdigest();length=len(check.stdout)
print('exit',check.returncode,'length',length,'digest',digest,flush=True)
assert not check.returncode
assert length==ref.days.sum()*17*cols*8>0 and str(length) in s and digest in s
summary=load(A/('features.csv' if feat else 'probability.csv'))
ids=['branch','block','h','days' if feat else 'rule']
assert ref[ids].equals(summary[ids])
offset=0
for k,r in enumerate(summary.itertuples()):
 size=int(ref.days[k])*17*8*cols
 chunk=check.stdout[offset:offset+size]
 assert hashlib.sha256(chunk).hexdigest()==r.sha256
 offset+=size
assert offset==length
print(blocks_n,'sha PASS',flush=True)
balance=np.zeros((2,2))
total=0;worst=np.zeros(cols)
for j,X in enumerate(generate(False,feat,not feat)):
 assert X.shape==(ref.days[j],17,cols) and sha(X)==ref.sha256[j]
 x=np.frombuffer(check.stdout,dtype='<f8',count=X.size,offset=8*total).reshape(X.shape)
 for ix,t in enumerate([X,x]):
  den=t[:,:,1,None]
  inp=t[:,:,5:23].reshape(len(t),17,3,6)[:,:,:,[0,2,3,4]].reshape(len(t),17,12)
  raw=inp*den
  delta=abs(raw.sum(1))
  norm=delta/(1+abs(raw).sum(1))
  balance[ix]=np.maximum(balance[ix],[delta.max(),norm.max()])
  assert norm.max()<1.e-10
 total+=X.size
 err=abs(x-X)
 worst=np.maximum(worst,err.max((0,1)))
 if feat:assert np.array_equal(X[:,:,:5],x[:,:,:5])
 else:assert (x>=0).all() and (abs(x.sum(2)-1)<=1.e-12).all()
 print(j,len(X),sha(x),err.max(),flush=True)
 for q in np.argwhere(~np.isclose(X,x,atol=1.e-11,rtol=1.e-10)):
  fail.append((j,tuple(q),X[tuple(q)],x[tuple(q)]));print('DIFF',fail[-1])
print('balance own and primary raw and relative',balance)
print('all',j+1,total,'max',worst)
assert not fail and total*8==length and j+1==blocks_n
print('PASS')
