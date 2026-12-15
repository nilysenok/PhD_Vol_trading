from release749b import *
import sys
A=P/'early_749'
seal('FREEZE749b.txt')
assert (D/'REPLAY749_1.txt').read_bytes()==(D/'ISSUE749_1.txt').read_bytes()
ledger=load(A/'ledger.csv');own=load(D/'ledger749.csv')
rows=['branch','block','h','rule']
assert ledger[rows].equals(own[rows])
with (D/f'STREAM749_{sys.argv[1]}.txt').open('xb') as log:
 res=subprocess.run(['python3','-W','error','-m','models_v2.gl3v.gibrid.screen749','--check','--release','--stream'],cwd=repo,stdout=subprocess.PIPE,stderr=log)
n=len(res.stdout);sig=hashlib.sha256(res.stdout).hexdigest()
print('status',res.returncode,n,sig,flush=True)
assert not res.returncode and f'{n} {sig}' in (A/'storage.txt').read_text()
out=[];pos=0;worst=0.;peak=0.;j=0
for meta,s,f,*_ in generate():
 for i,r in enumerate(rules):
  a=f[:,:,i]
  assert digest(a)==own.sha256[j] and dict(**meta,rule=r)==ledger.loc[j,rows].to_dict()
  b=np.frombuffer(res.stdout,offset=pos,count=a.size,dtype='<f8').reshape(a.shape)
  assert digest(b)==ledger.sha256[j]
  for d,t in zip(*np.where(abs(a-b)>1.e-11*abs(b))):
   out.append(dict(**meta,rule=r,s=str(s[d]),ticker=NAMES[t],own=a[d,t],author=b[d,t],rel=abs(a[d,t]-b[d,t])/abs(b[d,t])))
  worst=max(worst,abs(a-b).max());peak=max(peak,abs(a/b-1).max())
  np.testing.assert_allclose(a,b,atol=1.e-11,rtol=1.e-11)
  pos+=a.nbytes;j+=1
assert pos==n and j==918
print('stream',n//8,'max',worst,peak)
print('price abs >1e-11',int(worst>1.e-11),'relative',len(out))
pd.DataFrame(out).to_csv(D/'relative749.csv',index=False,mode='x')
out=[]
for tag,keys in [('support',['branch','block','h','signal']),('ledger',rows),('groups',rows+['axis','key']),('params',rows[:3]+['signal']),('effects',rows),('decision',['branch','h','signal'])]:
 def data(p):return load(p).set_index(keys,verify_integrity=True).sort_index()
 x=data(D/f'{tag}749.csv');y=data(A/f'{tag}.csv')
 if tag=="effects":
  assert (x[["route","logpart"]]==0.).all().all()
  x=x.drop(columns=["route","logpart"])
 assert set(x)==set(y)
 if tag=='groups':
  left=x.loc[x.index.difference(y.index)]
  print('empty',len(left));assert (left.n==0).all() and (left.dq==0).all()
  x=x.loc[x.index.intersection(y.index)]
 assert x.index.equals(y.index)
 err=0.
 for k in x:
  if k=='sha256':continue
  if x[k].dtype.kind=='f':
   err=max(err,abs(x[k]-y[k]).max())
   tol=1.e-9 if tag in ['params','support'] else 1.e-11;np.testing.assert_allclose(x[k],y[k],atol=tol,rtol=tol)
   diff=abs(x[k]-y[k])
   for key in diff[diff>tol*abs(y[k])].index:out.append(dict(tag=tag,k=k,key=str(key),own=x.at[key,k],author=y.at[key,k],absolute=diff[key],relative=diff[key]/abs(y.at[key,k]) if y.at[key,k] else np.inf))
   assert diff.max()<=tol
  else:np.testing.assert_equal(x[k].values,y[k].values)
 print(tag,len(x),err)
print('table abs 0 relative',len(out))
if out:
 d=pd.DataFrame(out);print(d.groupby(['tag','k']).relative.agg(['max','size']))
 d.to_csv(D/'table_relative749.csv',index=False,mode='x')
