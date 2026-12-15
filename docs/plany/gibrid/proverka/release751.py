from pre751b import *
from core592 import base
def generate(token):
 seal('PREFREEZE751.txt')
 assert (D/'AUDIT751_0.txt').read_text().endswith('PASS\n')
 assert load(D/'gate751.csv').passed.all()
 pr=probabilities(token)
 for meta,s,F,cfg,axes,raw in stream():
  br,b,h=meta.values()
  if h==1:t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
  pars=[];acts=[]
  for code,(old,d,m,tags) in cfg.items():
   p=pr[br,b,h,code,'U']
   assert p.shape==(len(s),17)
   arr=[];refused=0
   for i,rec in enumerate(old):
    k,nerr=price_coeff(rec,d[:,i],m,p[:,i],tags[:,i])
    arr.append(k);refused+=nerr
   K=np.stack(arr,1)
   ok=K[:,:,0]>0
   active=int(ok.sum());unsupported=p.size-active-refused
   avg={l:fsum(K[:,:,j][ok])/active if active else 0. for j,l in enumerate(laws) if j}
   pars.append(dict(**meta,base=code,requests=p.size,unsupported=unsupported,share=unsupported/p.size,refused=refused,active=active,**avg))
   for key in models:
    delta=pr[br,b,h,code,key]-p
    acts.append(delta[:,:,None]*K)
  u=np.concatenate(acts,axis=2)
  f=np.concatenate([F,F[:,:,1,None]*(1+u)],axis=2)
  assert f.shape==(len(s),17,53) and np.isfinite(f).all() and (f>0).all()
  y,v,_=label(raw,s,h)
  yield meta,s,f,pars,u,t,y,v
def decide(L,G):
 z=load(D/'support751.csv').groupby(['branch','block','h']).active.min()
 res=[]
 gr=pd.DataFrame(G)
 for (br,h),q in pd.DataFrame(L).groupby(['branch','h']):
  tab=gr[(gr.branch==br)&(gr.h==h)&(gr.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
  for k in models:
   for c in laws[1:]:
    flags=[];names=set(NAMES)
    for b,x in q.groupby('block',sort=False):
     a=x.set_index('rule')
     good=bool(z.at[(br,b,h)])
     for u in 'RO':
      name=u+k+c;ctl=u+k+'C'
      good&=min(a.loss.XP,a.loss[ctl])-a.loss[name]>1.e-12 and a.rmse[name]<=a.rmse.XP and a.mae[name]<=a.mae.XP
      if 'Q' not in b:names&=set(tab[(tab[['XP',ctl]].min(1)-tab[name])>1.e-12].index)
     flags.append(good)
    wins=sum(flags[:-1])
    res.append(dict(branch=br,h=h,signal=k,law=c,wins=wins,outer=int(flags[-1]),names=len(names),passed=int(flags[-1] and 4*wins>=3*(len(flags)-1) and len(names)>=9)))
 return res
def accounting(b,ok,r,v,w):
 x,c,u,a=parts(r,b[ok])
 assert a.min()>=-1.e-15
 diff=w*(u-a)
 gain=fsum(diff)
 assert abs(fsum(w*(x-c))-gain)<1.e-12
 _,idx=np.unique(v[ok],return_inverse=True)
 p=np.bincount(idx,weights=diff)
 flips=int(((gain*(gain-p)<0)&(abs(gain)>1.e-12)&(abs(gain-p)>1.e-12)).sum())
 return dict(changed=np.count_nonzero(b),used=np.count_nonzero(b[ok]),linear=fsum(w*u),cost=fsum(w*a),gain=gain,level=fsum(w*x),fee=fsum(w*c),dates=len(p),win=int((p>1.e-12).sum()),flips=flips)
def run():
 L=[];G=[];A0=[];E=[];sha=hashlib.sha256();n=0
 for meta,s,f,params,u,t,y,v in generate(sys.argv[1]):
  A0+=params
  eval0=y>0;count=eval0.sum(0)
  assert min(count)>0
  wt=1/(count*17)
  w=np.broadcast_to(wt,y.shape)[eval0]
  mask=np.where(eval0[:,:,None],y[:,:,None]/f,1.)
  q=mask-1-np.log(mask)
  for j,rule in enumerate(rules):
   a=f[:,:,j];buf=a.astype('<f8',copy=False).tobytes();sha.update(buf);n+=len(buf)
   err=np.where(eval0,a-y,0.)
   tag=dict(**meta,rule=rule)
   loss=fsum((q[:,:,j]*wt).flat)
   L.append(dict(**tag,loss=loss,mae=fsum((abs(err)*wt).flat),rmse=np.sqrt((err**2).sum(0)/count).mean(),days=len(s),zeros=(y==0).sum(),n=eval0.sum(),sha256=digest(a)))
   if j>=5:
    e=accounting(u[:,:,j-5],eval0,mask[:,:,1][eval0],v,w)
    assert abs(e['gain']+loss-(q[:,:,1]*wt).sum())<1.e-11
    E.append(dict(**tag,**e))
   if 'Q' in meta['block']:continue
   dq=(q[:,:,j]-q[:,:,0])*wt
   for name,groups in [('ticker',np.asarray(NAMES)),('month',s.astype('datetime64[M]').astype(str)[:,None]),('t',t)]:
    groups=np.broadcast_to(groups,t.shape)
    for k in np.unique(groups):
     sel=(groups==k)&eval0
     if sel.any():G.append(dict(**tag,axis=name,key=str(k),n=sel.sum(),dq=fsum(dq[sel])))
 assert len(L)==2862 and len(A0)==108 and len(E)==2592
 for tag,rec in [('ledger',L),('effects',E),('prices',A0),('groups',G),('decision',decide(L,G))]:output(tag,rec)
 print('PASS',n,sha.hexdigest())
if __name__=='__main__':run()
