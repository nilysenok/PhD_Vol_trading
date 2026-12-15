from pre791 import *
from core592 import base
from math import fsum
def digest(a):return hashlib.sha256(a.astype('<f8',copy=False).tobytes()).hexdigest()
def generate():
 seal('READY791.txt');seal('PREFREEZE791.txt')
 assert (D/'AUDIT791_0.txt').read_text().endswith('PASS\n')
 assert load(D/'gate791.csv').passed.all() and len(set(rules))==16
 ref=load(D/'support791.csv').set_index(['branch','block','h'])
 ref['last']=ref['last'].fillna('')
 for row,meta,axes,s,x,F,y,v,live,past,weights in prepare():
  assert ref.loc[tuple(meta.values())].to_dict()=={k:r for k,r in row.items() if k not in meta}
  bet=np.zeros((*live.shape,11));pars=[]
  for i,(ds,rv) in enumerate(axes):
   sel=past[1]==i if past is not None else np.zeros(0,bool)
   n=sel.sum();w=weights[i]
   if n>=22 and row['varied']==2:
    z,tt,ix,ys,xp=[a[sel] for a in past[2:]]
    m,r=solve(z,ys/xp,ds,ix,tt,w)
    z=center(x[:,i],live[:,i],m)
    for j,k in enumerate(rules[5:]):bet[:,i,j]=dot(z,r[k][1])
    if w['D']==0:np.testing.assert_equal(bet[:,i,4],bet[:,i,0])
    if w['M']==w['V']:np.testing.assert_equal(bet[:,i,5],bet[:,i,3])
   else:r=dict.fromkeys(rules[5:],(0,[0.,0.],0.,0.,0.))
   for k,(cnt,t,q,minimum,budget) in r.items():
    pars.append(dict(ticker=NAMES[i],rule=k,n=n,masks=cnt,t1=t[0],t2=t[1],Q=q,minimum=minimum,budget=budget))
  assert np.max(abs(bet))<=.5+1e-12
  f=F[:,:,1,None]/(1.+bet)
  t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
  yield meta,s,np.concatenate([F,f],2),bet,pars,t,y,v
def decide(L,G):
 z=load(D/'support791.csv').set_index(['branch','block','h'])
 res=[]
 for (br,h),q in pd.DataFrame(L).groupby(['branch','h']):
  tab=pd.DataFrame(G);tab=tab[(tab.branch==br)&(tab.h==h)&(tab.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
  for name in 'VDMU':
   flags=[];controls=['XP','Z','H','C',name+'F']+list(dict(V='',D='V',M='',U='VDM')[name])
   for blk,x in q.groupby('block',sort=False):
    a=x.set_index('rule')
    good=z.at[(br,blk,h),'active'] and min(a.loss.loc[controls])-a.loss[name]>1.e-12
    flags.append(bool(good and a.rmse[name]<=a.rmse['XP'] and a.mae[name]<=a.mae['XP']))
   count=int((tab[controls].min(1)-tab[name]>1.e-12).sum())
   wins=sum(flags[:-1])
   res.append(dict(branch=br,h=h,rule=name,wins=wins,outer=int(flags[-1]),names=count,passed=int(flags[-1] and 4*wins>=3*(len(flags)-1) and count>=9)))
 return res
def accounting(j,q,y,v,wt,f,bet):
 ev=y>0
 wp=np.broadcast_to(wt,y.shape)[ev]
 k=1
 b=bet[:,:,j-5][ev]
 linear=wp*b*(1-y[ev]/f[:,:,k][ev]);price=wp*(b-np.log1p(b));gain=linear-price
 assert price.min()>=-1e-18
 age=np.bincount(np.unique(v[ev],return_inverse=True)[1],weights=gain)
 assert abs(fsum(gain)-fsum(wp*(q[:,:,k][ev]-q[:,:,j][ev])))<1e-11
 return dict(linear=fsum(linear),price=fsum(price),gain=fsum(gain),negative=fsum(gain[gain<0]),dates=len(age),wins=(age>1e-12).sum(),top=age.max(),bottom=age.min(),changed=(abs(b)>1e-12).sum())
def run():
 L=[];A=[];G=[];E=[];sha=hashlib.sha256();n=0;S=[]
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
   if j>=5:E.append(dict(**meta,rule=rule,**accounting(j,q,y,v,wt,f,bet)))
   if 'Q' in meta['block']:continue
   dq=(q[:,:,j]-q[:,:,0])*wt
   for name,groups in [('ticker',np.asarray(NAMES)),('month',s.astype('datetime64[M]').astype(str)[:,None]),('t',t)]:
    groups=np.broadcast_to(groups,t.shape)
    for k in ([-1,0,1] if name=='t' else np.unique(groups)):
     sel=(groups==k)&eval0
     if sel.any():G.append(dict(**tag,axis=name,key=str(k),n=sel.sum(),dq=fsum(dq[sel])))
  for name in 'VDMU':
   j=rules.index(name);k=rules.index(name+'F')
   a=abs(bet[:,:,j-5])>1e-12;b=abs(bet[:,:,k-5])>1e-12
   diff=(q[:,:,k]-q[:,:,j])*wt
   parts=[fsum(diff[m]) for m in (a&b,a&~b,b&~a,~(a|b))]
   assert abs(sum(parts)-L[-16+k]['loss']+L[-16+j]['loss'])<1e-11
   S.append(dict(**meta,rule=name,**dict(zip(['both','only','free','neither'],parts))))
 assert len(L)==864 and len(E)==594 and len(A)==54*17*11
 for tag,rec in [('ledger',L),('effects',E),('params',A),('activity',S),('groups',G),('decision',decide(L,G))]:output(tag,rec)
 print('PASS',n,sha.hexdigest())
if __name__=='__main__':run()
