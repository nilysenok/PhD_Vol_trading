from pre770 import *
from core592 import axis,base
from pre728 import source
def digest(a):return hashlib.sha256(a.astype('<f8',copy=False).tobytes()).hexdigest()
def generate():
 seal('READY770.txt');seal('PREFREEZE770.txt');seal('FREEZE769.txt')
 assert (D/'AUDIT770_0.txt').read_text().endswith('PASS\n')
 assert load(D/'gate770.csv').passed.all() and len(set(rules))==18
 old=load(D/'personal769.csv').set_index(['branch','block','h','ticker'])
 for br,year in [('full',2016),('T2019',2018)]:
  grids=markets(year)
  a,rec=inputs(year)
  axes,seq,raw=source(year,br)
  pd.testing.assert_frame_equal(raw,a,check_exact=True)
  cal=[{d:row for d,(_,row) in zip(ds,prices(ds,s,x))} for ds,s,x,y,nm in rec]
  days=np.unique(a.date.to_numpy(dtype='datetime64[D]'))
  hs=aligned(cal,external(grids),days)
  assert hashlib.sha256(np.concatenate([v for d,v in hs]).astype('<i8').tobytes()).hexdigest()==load(D/'files768.csv').set_index('branch').at[br,'sha256']
  hist={h:[[] for i in NAMES] for h in H}
  for block,s,F0 in seq:
   cut=np.datetime64(pd.Period(block).start_time,'D')
   x=features(query(hs,s));dig=hashlib.sha256(x.tobytes()).hexdigest()
   t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
   for h in H:
    meta=dict(branch=br,block=block,h=h)
    F=F0[h]
    f,act,limited=predict(hist[h],cut,x,F[:,:,1])
    for i,name in enumerate(NAMES):
     ref=old.loc[br,block,h,name]
     assert dig==ref.sha256 and ref.n==len(hist[h][i]) and act[:,i].sum()==ref.actions
    y,v,m=label(raw,s,h)
    yield meta,s,np.concatenate([F,f],2),act,limited,t,y,v
    if 'Q' in block:
     for i,item in contributions(s,v,m,y,F[:,:,1],x):hist[h][i].append(item)
def decide(L,G):
 z=load(D/'support770.csv').set_index(['branch','block','h'])
 res=[]
 for (br,h),q in pd.DataFrame(L).groupby(['branch','h']):
  tab=pd.DataFrame(G);tab=tab[(tab.branch==br)&(tab.h==h)&(tab.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
  for k in 'LHR':
   flags=[];name=k+'_F'
   controls=['XP']+[k+'_'+r for r in ('UPMW' if k=='H' else 'UPM')]
   for blk,x in q.groupby('block',sort=False):
    a=x.set_index('rule')
    good=z.at[(br,blk,h),'active'] and min(a.loss.loc[controls])-a.loss[name]>1.e-12
    flags.append(bool(good and a.rmse[name]<=a.rmse['XP'] and a.mae[name]<=a.mae['XP']))
   count=int((tab[controls].min(1)-tab[name]>1.e-12).sum())
   wins=sum(flags[:-1])
   res.append(dict(branch=br,h=h,signal=k,wins=wins,outer=int(flags[-1]),names=count,passed=int(flags[-1] and 4*wins>=3*(len(flags)-1) and count>=9)))
 return res
def accounting(k,j,f,q,y,v,act,lim,wt):
 ev=y>0
 wp=np.broadcast_to(wt,y.shape)[ev]
 F=f[:,:,j][ev];P=f[:,:,j-1][ev]
 u=P/F-1
 a=wp*(1-y[ev]/P)*u;cost=wp*(u-np.log1p(u));d=a-cost
 r=fsum(d);age=np.bincount(np.unique(v[ev],return_inverse=True)[1],weights=d)
 gap=lambda i,l:fsum(wp*(q[:,:,i][ev]-q[:,:,l][ev]))
 xu=gap(1,j-2);up=gap(j-2,j-1)
 pw=gap(j-1,j+2) if k=='H' else 0.
 wf=gap(j+2,j) if k=='H' else 0.
 assert abs(xu+up+r-gap(1,j))<1e-11 and abs(r-gap(j-1,j))<1e-11
 if k=='H':assert abs(pw+wf-r)<1e-11
 return dict(actions=act.sum(),assessed=(ev&act).sum(),limited=lim[:,2].sum() if k=='R' else 0,dates=len(age),wins=(age>1e-12).sum(),top=age.max(),bottom=age.min(),remain_min=r-age.max(),remain_max=r-age.min(),shift=fsum(wp*abs(F/P-1)),negative=fsum(d[d<0]),linear=fsum(a),price=fsum(cost),gain=r,xu=xu,up=up,pw=pw,wf=wf)
def run():
 L=[];G=[];E=[];sha=hashlib.sha256();n=0
 for meta,s,f,act,limited,t,y,v in generate():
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
   if rule.endswith("_F"):E.append(dict(**meta,signal=rule[0],**accounting(rule[0],j,f,q,y,v,act,limited,wt)))
   if 'Q' in meta['block']:continue
   dq=(q[:,:,j]-q[:,:,0])*wt
   for name,groups in [('ticker',np.asarray(NAMES)),('month',s.astype('datetime64[M]').astype(str)[:,None]),('t',t)]:
    groups=np.broadcast_to(groups,t.shape)
    for k in ([-1,0,1] if name=='t' else np.unique(groups)):
     sel=(groups==k)&eval0
     if sel.any():G.append(dict(**tag,axis=name,key=str(k),n=sel.sum(),dq=fsum(dq[sel])))
 assert len(L)==972 and len(E)==162
 for tag,rec in [('ledger',L),('effects',E),('groups',G),('decision',decide(L,G))]:output(tag,rec)
 print('PASS',n,sha.hexdigest())
if __name__=='__main__':run()
