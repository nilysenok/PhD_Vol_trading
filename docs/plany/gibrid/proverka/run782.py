from run780 import D,P,repo,seal,load,pd,subprocess,hashlib,stream
from pre728 import source
from core782 import *
card='docs/plany/gibrid/kartochki/K785_krug782.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','9e22112ad:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}782.csv'
 t=pd.DataFrame(rec)
 if "block" in t and tag!="clock":
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def inputs():
 seal('SYNTH782B.txt');seal('FREEZE780.txt');seal('FREEZE781.txt')
 assert (D/'TEST782_1.txt').read_text().endswith('OK\n')
 ref=load('clock780.csv').set_index(['branch','block','h'])
 sums=pd.read_csv('main781.csv',dtype=str).set_index(['branch','block','h','channel'])
 bank=[]
 for tag,rec,mat,t,c in stream():
  br,b,h=tag.values()
  assert ref.at[(br,b,h),'sha256']==rec['sha256'] and len(t)==ref.at[(br,b,h),'B']
  d=t-h-1;a=mat[d,:,1].astype(object);z=mat[t,:,1].astype(object)
  K=len(t)*(a.T@z)-np.outer(a.sum(0),z.sum(0))
  D0=sum(K.diagonal())
  for k,y in zip('XI',[K.sum()-D0,17*D0-K.sum()]):assert int(sums.at[(br,b,str(h),k),'C'])==y
  bank.append((tag,mat,t,d,a,z))
 data={}
 for tag,mat,t,d,a,z in bank:
  br,b,h=tag.values()
  if br not in data:
   ax,seq,_=source(2016 if br=='full' else 2018,br)
   days=np.concatenate([s for block,s,f in seq])
   Y=np.full((len(days),17),np.nan)
   for i,(ds,y) in enumerate(ax):
    q=ds>=days[0]
    Y[days.searchsorted(ds[q]),i]=y[q]
   data[br]=(Y,{g:np.concatenate([f[g][:,:,1] for block,s,f in seq]) for g in [1,5,22]})
  Y,xp=data[br];x=xp[h];u=mat[d,:,0]-1
  assert (u>=0).all() and (u<d[:,None]).all() and (mat[t,:,0]==d[:,None]+2).all()
  e=np.empty((len(t),5,17),object)
  for j,v in enumerate(t):
   e[j]=response(x[u[j],np.arange(17)],x[d[j]+1],Y[v],z[j])
  yield tag,a,e,d,t,sums
def run():
 rows=[];names=[];gate=[]
 for tag,a,e,d,t,sums in inputs():
  r,q=analyze(a,e,d,t)
  for x in r[:2]:assert x['all']==int(sums.at[(tag['branch'],tag['block'],str(tag['h']),x['channel']),'C'])
  rows.extend(dict(**tag,**v) for v in r)
  names.extend(dict(**tag,**v) for v in q)
 for (br,h,k,p),g in pd.DataFrame(rows).groupby(['branch','h','channel','part']):
  z=dict(branch=br,h=h,channel=k,part=p)
  for key in ['all','apart','Z']:z[key+'_outer'],z[key+'_count'],z[key]=judge(g[key].tolist())
  gate.append(z)
 assert (len(rows),len(names),len(gate))==(540,4590,60)
 output('main',rows);output('names',names);output('gate',gate);print('PASS')
if __name__=='__main__':run()
