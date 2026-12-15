from run724 import *
import sys
frozen('FREEZE724.txt')
p=P/'early_724'
fail=0
for tag,keys in [('summary','branch block h signal ticker'),('gate','branch h signal')]:
 def table(path): return load(path).set_index(keys.split(),verify_integrity=True).sort_index()
 a,b=table(D/f'{tag}724.csv'),table(p/f'{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index)
 for col in a:
  diff=~np.isclose(a[col],b[col],atol=1.e-9,rtol=0.,equal_nan=True) if col in ['impact','mean','absolute'] else ~(a[col]==b[col])
  print(tag,len(a),col,abs(a[col]-b[col]).max(),diff.sum(),flush=True)
  if diff.any():
   print(pd.concat([a.loc[diff,col],b.loc[diff,col]],axis=1).head());fail+=1
with (D/f'STREAM724_{sys.argv[1]}.txt').open('xb') as err:
 z=subprocess.run(['python3','-W','error','-m','models_v2.gl3v.gibrid.screen724','--check','--stream'],cwd=repo,stdout=subprocess.PIPE,stderr=err)
assert z.returncode==0
digest=hashlib.sha256(z.stdout).hexdigest()
print('length',len(z.stdout),'digest',digest,flush=True)
assert (p/'storage.txt').read_text().split()==['<f8','C',str(len(z.stdout)),digest]
pos=0
own=load(D/'stream724.csv').set_index('branch')
for br,y in [('full',2016),('T2019',2018)]:
 F,*_=build(br,y,first=False)
 assert hashlib.sha256(F.tobytes()).hexdigest()==own.at[br,'sha256']
 other=np.frombuffer(z.stdout,dtype='<f8',count=F.size,offset=pos).reshape(F.shape)
 pos+=F.nbytes
 for j in range(106):
  x=F[...,j];y=other[...,j];diff=~np.isclose(x,y,atol=0 if j<22 or 66<=j<90 or j==103 else 1.e-9,rtol=0,equal_nan=True)
  print(br,j,x.size,np.nanmax(abs(x-y)),diff.sum())
  if diff.any():
   k=tuple(np.argwhere(diff)[0]);print(k,x[k],y[k]);fail+=1
assert pos==len(z.stdout) and not fail
print('PASS')
