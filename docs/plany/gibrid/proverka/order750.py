import run750 as old
from run750 import D,repo,subprocess,pd,load,np,seal,hashlib
card='docs/plany/gibrid/kartochki/K753_ORDER.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','47d9c94af:'+card],cwd=D)
assert hashlib.sha256((D/'FREEZE750.txt').read_bytes()).hexdigest()=='738117dce77d1d4af8b1154b8e45ea34b0d261fb1e42f9c83fdd91e837720676'
seal('STOP750.txt')
seal('FREEZE750.txt')
old.markets=[];old.sig=[];old.support=[];old.flags0=[]
digest=old.digest
corrected=[]
def serialize(m):
 a=digest(m)
 if m.ndim==3 and m.shape[2]==11:
  order=[0,1,2,3,4,5,6,8,7,9,10]
  b=m[:,:,order]
  assert digest(b[:,:,order])==a
  corrected.append((a,digest(b)))
 return a
old.digest=serialize
old.run()
ref=load(D/'signatures750.csv')
assert len(corrected)==108 and ref.sha256.tolist()==[a for a,b in corrected]
print('all 108 original signatures and four original files identical')
seal('FREEZE750.txt')
ref['sha256']=[b for a,b in corrected]
buf=ref.to_csv(index=False).encode()
file=D/'signatures_order750.csv'
if file.exists():assert file.read_bytes()==buf
else:
 with file.open('xb') as f:f.write(buf)
print('ORDER PASS',hashlib.sha256(buf).hexdigest())
