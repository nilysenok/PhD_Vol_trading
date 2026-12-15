from audit681 import *
subprocess.run(['shasum','-a','256','-c','FREEZE681.txt'],cwd=D,check=True)
def compare(tag,ids):
 a=load(tag);b=external(tag)
 if tag=='groups':a=a.rename(columns={'key':'id'}).drop(columns=['n','days'])
 if tag=='errors':a=a.rename(columns={'passed':'win'}).drop(columns=['month_total','absent'])
 a=a.set_index(ids).sort_index();b=b.set_index(ids).sort_index()
 assert a.index.equals(b.index) and a.index.is_unique and set(a.columns)==set(b.columns)
 fail=[]
 for field in b:
  x=a[field].to_numpy(dtype=float);y=b[field].to_numpy(dtype=float)
  bad=(abs(x-y)>1e-9*(1+abs(y))) if b[field].dtype.kind=='f' else x!=y
  print(tag,field,len(x),abs(x-y).max(),sum(bad))
  if bad.any():
   i=np.flatnonzero(bad)[0];print('DIFF',a.index[i],x[i],y[i]);fail.append(field)
 assert not fail,fail
key=['branch','block','h','signal']
compare('groups',key+['axis','id'])
compare('errors',key)
compare('decision',['branch','h','signal'])
for data in [load('errors'),external('errors')]:
 rep=data.groupby(['branch','block','h'])[['U','m0']].nunique()
 assert len(rep)==54 and (rep==1).all().all()
 print('identical U and m0',54*2*2)
print('PASS')
