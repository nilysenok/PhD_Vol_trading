from run681 import *
import sys,hashlib
A=P/'early_681'
def external(tag):
 return pd.read_csv(A/(tag+'.csv'),keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
def table(tag,keys,drop=()):
 own=load(tag).drop(columns=list(drop)).set_index(keys).sort_index()
 auth=external(tag).drop(columns=list(drop)).set_index(keys).sort_index()
 assert own.index.is_unique and own.index.equals(auth.index) and set(own)==set(auth),(tag,own.columns,auth.columns)
 fail=[]
 for field in auth:
  a=own[field].to_numpy();b=auth[field].to_numpy()
  if field in ('active','valid','passed','outer'):
   a=a.astype(int);b=b.astype(int)
  if b.dtype.kind=='f':
   err=abs(a-b)
   bad=err>1.e-9*(1+abs(b))
   print(tag,field,len(a),max(err),sum(bad))
  else:
   bad=a!=b
   print(tag,field,len(a),sum(bad))
  if bad.any():
   i=np.flatnonzero(bad)[0];print('DIFF',tag,field,own.index[i],a[i],b[i]);fail.append(field)
 assert not fail,fail
def checkstream(log):
 subprocess.run(['shasum','-a','256','-c','PREFREEZE681.txt'],cwd=D,check=True)
 a=load('ledger');b=external('ledger')
 pd.testing.assert_frame_equal(a.drop(columns='sha256'),b.drop(columns='sha256'))
 with (D/(log+'.txt')).open('xb') as f:
  obj=subprocess.run(['python3','-W','error','-m','models_v2.gl3v.gibrid.screen681','--check','--stream'],cwd=repo,stdout=subprocess.PIPE,stderr=f)
 data=obj.stdout
 print('rc',obj.returncode,'length',len(data),'sha',hashlib.sha256(data).hexdigest(),flush=True)
 assert not obj.returncode and len(data)==a.days.sum()*17*6*8
 offset=0
 for row in b.itertuples():
  end=offset+row.days*17*6*8
  assert hashlib.sha256(data[offset:end]).hexdigest()==row.sha256
  offset=end
 assert offset==len(data)
 print('author ledger SHA before comparison PASS',flush=True)
 peak=np.zeros(6);offset=step=0
 for key,days,F,_,_ in solve(False):
  for j,signal in enumerate('SVA'):
   row=a.iloc[step]
   assert (row.branch,row.block,row.h,row.signal)==(*key.values(),signal)
   f=F[j]
   assert sha(f)==row.sha256
   g=np.frombuffer(data,dtype='<f8',offset=offset,count=f.size).reshape(f.shape)
   assert sha(g)==b.sha256.iloc[step]
   err=abs(f-g)
   peak=np.maximum(peak,err.max((0,1)))
   assert (err<=1.e-9*(1+abs(g))).all(),(key,signal,peak)
   offset+=f.nbytes;step+=1
 print('verified',step,offset//8,'peak',peak)
 assert step==162 and offset==len(data)
if __name__=='__main__':
 keys=['branch','block','h','signal']
 table('support',keys+['ticker'])
 table('dates',['branch','block','s'])
 table('ledger',keys,['sha256'])
 checkstream(sys.argv[1])
 print('PASS')
