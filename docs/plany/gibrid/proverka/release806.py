from pre806 import *
assert len(set(rules))==53
def digest(a):return hashlib.sha256(a.astype('<f8',copy=False).tobytes()).hexdigest()
def generate():
 seal('READY806.txt');seal('PREFREEZE806.txt')
 assert (D/'AUDIT806_0.txt').read_text().endswith('PASS\n')
 assert load(D/'gate806.csv').passed.all()
 ref=load(D/'support806.csv').fillna('').set_index(['branch','block','h'])
 for row,p,net,(meta,s,F,axes,y,v,vals) in prep():
  assert ref.loc[tuple(meta.values())].to_dict()=={k:r for k,r in row.items() if k not in meta}
  active=row['active'];m=fit(net,vals,active)
  A=[];pars=[]
  for i,ticker in enumerate(NAMES):
   a,q=shifts(F[:,i,0],F[:,i,1],m[i],active)
   A.append(a)
   assert not (a[:,:,0]*(m[i]-1)>0).any()
   for k,sig in enumerate(signals):
    pars.append(dict(signal=sig,ticker=ticker,enabled=active,m=m[i,k],**dict(zip(['below','inside','above','restricted'],q[k]))))
  d=np.stack(A,axis=1).reshape(len(s),17,24)
  b=F[:,:,:2][:,:,None,:]
  f=(b/(1+d[...,None]*b)).reshape(len(s),17,48)
  t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
  yield meta,s,np.concatenate([F,f],2),d,pars,t,y,v
def decide(L,G):
 active=load(D/'support806.csv').set_index(['branch','block','h']).active
 res=[]
 for (br,h),q in pd.DataFrame(L).groupby(['branch','h']):
  tab=pd.DataFrame(G);tab=tab[(tab.branch==br)&(tab.h==h)&(tab.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
  for name in 'AUC':
   req=[(name+'R_X',k) for k in ['XP',name+'F_X',name+'D_X']+[u+'R_X' for u in dict(A='ILW',U='IVW',C='IWAUT')[name]]]+[(name+'R_B','B')]
   flags=[]
   for blk,x in q.groupby('block',sort=False):
    a=x.set_index('rule')
    good=active.at[(br,blk,h)] and all(a.loss[j]-a.loss[i]>1.e-12 for i,j in req)
    flags.append(bool(good and a.rmse[name+'R_X']<=a.rmse['XP'] and a.mae[name+'R_X']<=a.mae['XP']))
   count=int(np.logical_and.reduce([tab[j]-tab[i]>1.e-12 for i,j in req]).sum())
   wins=sum(flags[:-1])
   res.append(dict(branch=br,h=h,rule=name,wins=wins,outer=int(flags[-1]),names=count,passed=int(flags[-1] and 4*wins>=3*(len(flags)-1) and count>=9)))
 return res
def accounting(i,q,y,wt,f,bet):
 k=5+i*2;ev=y>0;w=np.broadcast_to(wt,y.shape)[ev];d=bet[:,:,i][ev]
 B=f[:,:,0][ev];X=f[:,:,1][ev];u=y[ev]
 L=np.log1p(X*d);b=np.log1p(B*d)
 low=np.minimum(L,b)-u*d
 M=np.maximum(B,X);l=np.minimum(B,X)
 r=np.clip(np.where(u<l,(l-u)/(u*l),np.minimum(0.,(M-u)/(u*M))),-.5/M,.5/M)
 ceiling=np.minimum(np.log1p(M*r),np.log1p(l*r))-u*r
 assert (low<=ceiling+1.e-11*np.maximum(1,abs(ceiling))).all()
 for j,S in enumerate([b,L]):
  assert abs(fsum(w*(q[:,:,j][ev]-q[:,:,k+j][ev]-S+u*d)))<1e-11
 return dict(rule=rules[k][:-2],log=fsum(w*L),linear=fsum(w*u*d),bridge=fsum(w*(L-b)),secure=fsum(w*low))
def run():
 L=[];A=[];G=[];E=[];sha=hashlib.sha256();n=0;S=[];days=[]
 for meta,s,f,bet,pars,t,y,v in generate():
  A.extend([dict(**meta,**r) for r in pars])
  eval0=y>0;count=eval0.sum(0)
  assert min(count)>0
  wt=1/(count*17)
  mask=np.where(eval0[:,:,None],y[:,:,None]/f,1.)
  q=mask-1-np.log(mask)
  assert (f>0).all() and np.isfinite(f).all()
  for j,rule in enumerate(rules):
   a=f[:,:,j];buf=a.astype('<f8',copy=False).tobytes();sha.update(buf);n+=len(buf)
   err=np.where(eval0,a-y,0.)
   tag=dict(**meta,rule=rule)
   loss=fsum((q[:,:,j]*wt).flat)
   L.append(dict(**tag,loss=loss,mae=(abs(err)*wt).sum(),rmse=np.sqrt((err**2).sum(0)/count).mean(),days=len(s),zeros=(y==0).sum(),n=eval0.sum(),sha256=digest(a)))
   if j<24:E.append(dict(**meta,**accounting(j,q,y,wt,f,bet)))
   if 'Q' in meta['block']:continue
   if rule in ['AR_X','UR_X','CR_X']:
    cost=(q[:,:,j]*wt).sum(1)
    xp=(q[:,:,1]*wt).sum(1)-cost
    own=(q[:,:,rules.index('IR_X')]*wt).sum(1)-cost
    assert abs(fsum(xp)-fsum(((q[:,:,1]-q[:,:,j])*wt).flat))<1e-11
    days.extend(dict(**meta,rule=rule[:2],date=str(d0),xp=a0,own=b0) for d0,a0,b0 in zip(s,xp,own))
   dq=(q[:,:,j]-q[:,:,0])*wt
   for name,groups in [('ticker',np.asarray(NAMES)),('month',s.astype('datetime64[M]').astype(str)[:,None]),('t',t)]:
    groups=np.broadcast_to(groups,t.shape)
    for k in ([-1,0,1] if name=='t' else np.unique(groups)):
     sel=(groups==k)&eval0
     if sel.any():G.append(dict(**tag,axis=name,key=str(k),n=sel.sum(),dq=fsum(dq[sel])))

 assert len(L)==2862 and len(E)==1296 and len(A)==54*17*8
 tab=pd.DataFrame(L).set_index(['branch','block','h','rule'])
 for (br,b,h,r),frame in pd.DataFrame(days).groupby(['branch','block','h','rule']):
  for col,ref in [('xp','XP'),('own','IR_X')]:
   assert abs(tab.at[(br,b,h,ref),'loss']-tab.at[(br,b,h,r+'_X'),'loss']-fsum(frame[col]))<1e-11
 for tag,rec in [('days',days),('ledger',L),('effects',E),('params',A),('groups',G),('decision',decide(L,G))]:output(tag,rec)
 print('PASS',n,sha.hexdigest())
if __name__=='__main__':run()
