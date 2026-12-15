from base629 import *
import sys
assert all("OK" in line for line in subprocess.check_output(['shasum','-a','256','-c','FREEZE629.txt'],cwd=D).decode().splitlines())
mode=sys.argv[2]
assert mode=='features'
cols,blocks_n=(7,54) if mode=='features' else (14,54)
s=(A/'storage.txt').read_text()
ref=load(D/(mode+'629.csv'))
with (D/(sys.argv[1]+'.txt')).open('xb') as log:
 check=subprocess.run(['python3','-W','error','-m','models_v2.gl3v.gibrid.screen629','--check','--'+mode],cwd=repo,stdout=subprocess.PIPE,stderr=log)
digest=hashlib.sha256(check.stdout).hexdigest();length=len(check.stdout)
print('exit',check.returncode,'length',length,'digest',digest,flush=True)
assert not check.returncode
assert length==ref.days.sum()*17*cols*8>0 and str(length) in s and digest in s
summary=load(A/(mode+'.csv'))
ids=['branch','block','h','days']
assert ref[ids].equals(summary[ids])
offset=0
for r in summary.itertuples():
 chunk=check.stdout[offset:offset+r.days*17*8*cols]
 assert hashlib.sha256(chunk).hexdigest()==r.sha256
 offset+=len(chunk)
assert offset==length
print(blocks_n,'sha PASS',flush=True)
total=0;worst=np.zeros(cols);ratio=np.zeros(cols)
for j,X in enumerate(generate(False,mode=='features',mode=='pairs')):
 assert X.shape==(ref.days[j],17,cols) and sha(X)==ref.sha256[j]
 x=np.frombuffer(check.stdout,dtype='<f8',count=X.size,offset=8*total).reshape(X.shape)
 total+=X.size
 err=abs(x-X)
 worst=np.maximum(worst,err.max((0,1)));ratio=np.maximum(ratio,(err/(1.e-11+1.e-10*abs(x))).max((0,1)))
 assert np.array_equal(X[:,:,0],x[:,:,0]) and np.max(np.sum(x[:,:,1:].reshape(-1,2)**2,axis=1))<=1.+1.e-13
 print(j,len(X),sha(x),err.max(),flush=True)
 for q in np.argwhere(~np.isclose(X,x,atol=1.e-11,rtol=1.e-10)):
  fail.append((j,tuple(q),X[tuple(q)],x[tuple(q)]));print('DIFF',fail[-1])
print('all',j+1,total,'max',worst,'relative',ratio)
assert not fail and total*8==length and j+1==blocks_n
print('PASS')
