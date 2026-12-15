from core659 import *
from run592 import P,D,repo,read,sha,INPUT,pd,subprocess
import run618
card='docs/plany/gibrid/kartochki/K662_krug659.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','07778a054:'+card],cwd=D)
def write(tag,entries):
 pd.DataFrame(entries).to_csv(D/(tag+'659.csv'),mode='x',index=False)
def pair_dates(axis,days):
 Y=np.full((len(days),51),np.nan);v=np.full(Y.shape,np.datetime64('NaT'),dtype='datetime64[D]')
 for i,(ds,y) in enumerate(axis):
  a,b=ds.searchsorted(days[0]),ds.searchsorted(days[-1],side='right')
  for l,h in enumerate(H):
   row=np.arange(a,b-h)
   idx=days.searchsorted(ds[row]);col=l*17+i
   Y[idx,col]=y[row+h];v[idx,col]=ds[row+h]
 return Y,v
def history(meta,days,cache,axes):
 xs=[];ys=[];fs=[];vs=[]
 cut=[(s[s<days[0]],v[s<days[0]]) for s,v in axes]
 for dt,y,v,x,f in cache:
  u,z=pair_dates(cut,dt)
  np.testing.assert_array_equal(y,u)
  np.testing.assert_array_equal(v,z)
  assert (v[np.isfinite(y)]<days[0]).all()
  xs.append(x);ys.append(y);vs.append(v);fs.append(f)
 if not cache:return np.zeros((0,51,19)),np.zeros((0,51)),np.zeros((0,51)),np.empty((0,51),dtype="datetime64[D]")
 return tuple(np.concatenate(a) for a in [xs,ys,fs,vs])
def process(measure=False):
 assert 'Ran 8 tests' in (D/'TEST659_3.txt').read_text() and '\nOK\n' in (D/'TEST659_3.txt').read_text()
 old=pd.read_csv(D/'freeze618.csv',dtype={'block':str}).set_index(['branch','block','h','rule']).sha256.to_dict()
 signs=[];cache=[];br='';matches=0
 for meta,days,block,axes,pack,parent in run618.generate(False):
  if br!=meta['branch']:br=meta['branch'];cache=[];signs=[]
  path=np.concatenate([parent[h][:,:,[0,1,2,3,5]] for h in H],1)
  for j,h in enumerate(H):
   for k,r in enumerate(RULES[:5]):
    assert sha(path[:,17*j:17*(j+1),k])==old[br,meta['block'],h,r];matches+=1
  X=features(path);x,y,f,v=history(meta,days,cache,axes)
  fit=train(x,y,f,v,np.concatenate(signs) if signs else np.zeros((0,51)),measure);isq='Q' in meta['block']
  curr=None
  if isq:
   obs,expire=pair_dates(axes,days)
   curr=(obs>0).sum(0).reshape(3,17).min(1)
   signs.append(np.tile(np.sign(path[:,34:,1]-path[:,:17,1]),(1,3)))
   cache.append((days,obs,expire,X,path[:,:,1]))
  yield meta,days,block,axes,pack,path,X,fit,v,curr
 assert matches==270
def precheck(save=False):
 entries=[];failure=[]
 for meta,days,block,axes,pack,path,X,q,v,curr in process():
  active=q['ok'] and all(z['active'] for z in q['params']) and (curr is None or min(curr)>0)
  row=dict(**meta,N=q['N'],tasks=(q['n']>0).sum(),history=q['ok'])
  for j,h in enumerate(H):row['cur'+str(h)]=int(curr[j]) if curr is not None else -1
  for s in BASE:
   row['rms'+s]=q['size'][s+'R']
   active=active and row['rms'+s]>1.e-12
   for m in [s+k for k in 'EDKLU']+['F0']:
    row['cos'+s+m]=q['cos'][s,m]
    active=active and abs(q['cos'][s,m])<1.-1.e-12
  row['active']=bool(active)
  row['base_t']=q['base_t']
  for m in M:row['rms'+m]=q['size'][m]
  for s in BASE:row['min'+s]=min(z['N'] for z in q['params'] if z['signal']==s)
  entries.append(row)
  print(row['branch'],row['block'],q['N'],max(abs(u) for k,u in row.items() if k.startswith('cos')),row['active'],flush=True)
 for br,g in pd.DataFrame(entries).groupby('branch'):
  a=g.active.to_numpy()
  if sum(a[:-1])<.75*(len(a)-1) or not a[-1]:failure.append(br)
 if save:
  write('support',entries);write('input',INPUT)
 print('failures',failure)
 if failure:raise ValueError('unsupported')
def generate(save=False,features=False,pairs=False):
 assert 'failures []' in (D/'SUPPORT659_2.txt').read_text()
 assert all("OK" in line for line in subprocess.check_output(['shasum','-a','256','-c','PREFREEZE659_2.txt'],cwd=D).decode().splitlines())
 old=pd.read_csv(D/'freeze657.csv',dtype={'block':str}).set_index(['branch','block','h','rule']).sha256.to_dict()
 moments=[];counts=[];feat=[];duplicate={};freeze=[]
 for meta,days,block,axes,pack,path,X,q,v,curr in process(save):
  issue0,parts=issue(path,q)
  if save:
   print('block',meta,flush=True)
   for n in (1,len(days)):
    pred,split=issue(path[:n].copy(),q)
    np.testing.assert_array_equal(pred,issue0[:n])
    np.testing.assert_array_equal(split,parts[:,:n])
   moments.extend(dict(**meta,**row) for row in q['params'])
  F={}
  for j,h in enumerate(H):
   sl=slice(17*j,17*(j+1));key=dict(**meta,h=h);F[h]=issue0[:,sl]
   feat.append(dict(**key,days=len(days),sha256=sha(X[:,sl])))
   if features:yield X[:,sl]
   for i,r in enumerate(RULES):
    f=F[h][:,:,i];digest=sha(f)
    assert duplicate.setdefault((meta['block'],h,r),digest)==digest
    if r=='F0':assert digest==old[meta['branch'],meta['block'],h,'R']
    freeze.append(dict(**key,rule=r,days=len(days),sha256=digest))
    if save and r in M:
     b=F[h][:,:,1];diff=abs(f-b)>1.e-14+1.e-10*abs(b)
     for a,name in enumerate(NAMES):counts.append(dict(**key,rule=r,ticker=name,different=diff[:,a].sum()))
  if not features:yield meta,days,block,axes,(pack,parts),F
 assert len(freeze)==1296 and len(feat)==54
 if save:
  for tag,val in [('freeze',freeze),('features',feat),('counts',counts),('moments',moments)]:
   write(tag,val);print(tag,len(val))
  print('PASS 1296 SHA, 270 reused outputs and 36 physical cuts')
if __name__=='__main__':list(generate(True))
