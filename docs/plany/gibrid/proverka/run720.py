from core720 import *
from run592 import D,repo,P,INPUT,read,sha,axis,pd,subprocess
from pre713 import periods,load
card='docs/plany/gibrid/kartochki/K723_krug720.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','fdca962c9:'+card],cwd=D)
FL='enabled sign sign0 peer peer0 capped ready ready0'.split()
COL='I II III J U O II0 III0 largest effective'.split()
def replay(ax,days,start,pars):
 q,v=pars
 st=np.zeros((5,17));st[2]=1/22;st[4]=v
 raw=[];idx=[]
 for i,(ds,y) in enumerate(ax):
  ix=np.flatnonzero(y[ds<start]>0)[:22]
  assert len(ix)==22
  st[0,i]=log(fsum(y[ix])/22)-1/44
  j=ix[-1]+1;stop=ds.searchsorted(days)
  raw.append(y[j:stop[-1]]);idx.append(stop-j)
 z=np.full((max(map(len,raw)),17),np.nan)
 for j,u in enumerate(raw):z[:len(u),j]=u
 states=[st]
 for obs in z:states.append(step(states[-1],q,v,obs))
 allst=np.stack(states)
 result=[]
 for i,k in enumerate(idx):
  local=allst[k,:,i].T
  val=np.stack([forecast(local,v[i],h) for h in H],1)
  a,b,p,l,u=local
  for j,h in enumerate(H):
   x=PHI**(h+1)
   pred=a+p*.5+(b+l)*x+.5*(u-v[i])*x*x
   np.testing.assert_allclose(np.log(val[:,j]),pred,atol=1e-12,rtol=0.)
  result.append(val)
 return np.stack(result,axis=1)
def pack(ax,y,br,par,shaold,log):
 u=np.unique(np.concatenate([t for t,r in ax]))
 data=[]
 for period in periods(y):
  b=str(period);c=np.datetime64(period.start_time,'D')
  days=u[(u>=c)&(u<=np.datetime64(period.end_time,'D'))]
  pars=par.loc[br,b].loc[list(NAMES),['qP','vP']].to_numpy().T
  F=replay(ax,days,c,pars)
  for j,h in enumerate(H):
   sig=sha(F[:,:,j]);assert sig==shaold[br,b,h,'XP'],(br,b,h,sig)
   log.append(dict(branch=br,block=b,h=h,days=len(days),sha256=sig))
  data.append((b,days,F))
 return data
def pre():
 for name,fn in [('592','params592.csv'),('618','freeze618.csv')]:
  assert sha_file(fn)+'  '+fn in (D/f'SHA{name}.txt').read_text()
 par=load(D/'params592.csv').set_index(['branch','block','ticker']).sort_index()
 shaold=load(D/'freeze618.csv').set_index(['branch','block','h','rule']).sha256
 blocks={};log=[]
 for br,y in [('full',2016),('T2019',2018)]:
  ax=axis(read(y));blocks[br]=(ax,pack(ax,y,br,par,shaold,log))
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(D/'source636.csv'),check_exact=True)
 assert len(log)==54
 return blocks,pd.DataFrame(log)
def sha_file(fn):return hashlib.sha256((D/fn).read_bytes()).hexdigest()
def rowdata(ax,data,br):
 summaries=[];stats=[];panels=[];gate=[];past=np.empty((0,17,3),bool);prev=empty()
 for b,days,F in data:
  B=centres(ax,days)
  flags,V,nextprev=calc(F,B,prev)
  for j in [0,len(days)-1]:
   u=days[j];sub=[(t[t<u],y[t<u]) for t,y in ax]
   old=days[:j+1]
   cut=centres(sub,old)
   np.testing.assert_equal(cut,B[:j+1])
   short=calc(F[:j+1],cut,prev)
   np.testing.assert_equal(short[0],flags[:j+1]);np.testing.assert_equal(short[1],V[:j+1])
  prev=nextprev;hdr=dict(branch=br,block=b)
  d=pd.DataFrame(dict(**hdr,date=days.astype(str).repeat(17),ticker=np.tile(NAMES,len(days))))
  d[FL]=flags.reshape(-1,8);d[COL]=V.reshape(-1,len(COL));panels.append(d)
  live=np.abs(V)>1e-10
  for j,ticker in enumerate(NAMES):
   a,f,z=live[:,j],flags[:,j],V[:,j]
   met=dict(**hdr,ticker=ticker,requests=len(days),flag_sha=digest(f,'i1'),input_sha=sha(F[:,j]))
   for k,key in enumerate(FL):met[key]=int((f[:,k]!=0).sum())
   for k in (0,1,2,6,7):met[COL[k]]=int(a[:,k].sum())
   for k in range(3):
    met[COL[k]+'_mean']=np.abs(z[:,k]).mean();met[COL[k]+'_max']=np.abs(z[:,k]).max()
   personal=((f[:,1]!=0)&(f[:,2]!=0)&(np.abs(z[:,1]-z[:,6])>1.e-10)).sum()
   donor=((f[:,3]!=0)&(f[:,4]!=0)&(np.abs(z[:,2]-z[:,7])>1.e-10)).sum()
   on=f[:,3]>0
   summaries.append(dict(**met,pos=(a[:,1]&(f[:,1]>0)).sum(),neg=(a[:,1]&(f[:,1]<0)).sum(),personal=personal,donor=donor,saturation=f[on,5].mean() if on.any() else np.nan,effective=z[on,9].mean() if on.any() else np.nan))
  for k,key in enumerate(COL[:3]):
   counts=dict(origins=past[:,:,k].any(1).sum(),minimum=past[:,:,k].sum(0).min(),today=live[:,:,k].any(1).sum(),live=live[:,:,k].sum(0).min())
   enabled=int(counts['origins']>=22 and counts['minimum']>=2 and counts['live']>=1)
   gram={nm:(V[:,:,k]*V[:,:,j]).mean() for j,nm in enumerate(COL[:8])}
   stats.append(dict(**hdr,signal=key,**counts,active=enabled,share=live[:,:,k].mean(),**gram))
  past=np.concatenate((past,live[:,:,:3]))
 for k in COL[:3]:
  series=[t['active'] for t in stats if t['signal']==k]
  n=len(series)-1;w=sum(series[:-1]);o=series[-1]
  gate.append(dict(branch=br,signal=k,n=n,wins=w,outer=o,passed=int(o and 4*w>=3*n)))
 return dict(summary=pd.DataFrame(summaries),stats=pd.DataFrame(stats),gate=pd.DataFrame(gate),panel=pd.concat(panels,ignore_index=True))
def write(blocks,label):
 out=[rowdata(*a,k) for k,a in blocks.items()]
 for name in out[0]:
  table=pd.concat([x[name] for x in out],ignore_index=True)
  print(name,len(table))
  if name=='gate':print(table.to_string(index=False))
  table.to_csv(D/(name+label+'720.csv'+('.gz' if name=='panel' else '')),mode='x',index=False)
if __name__=='__main__':
 assert '\nOK\n' in (D/'TEST720_0.txt').read_text()
 subprocess.run(['shasum','-a','256','-c','SYNTH720.txt'],cwd=D,check=True)
 blocks,log=pre()
 log.to_csv(D/'archive720.csv',mode='x',index=False)
 print('54 SHA XP PASS',flush=True)
 write(blocks,'')
 print('PASS')
