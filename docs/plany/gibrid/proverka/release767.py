from pre767 import *
from core592 import base,BAD
from math import fsum
from collections import defaultdict
def digest(a):return hashlib.sha256(a.astype('<f8',copy=False).tobytes()).hexdigest()
def generate():
 seal('READY767.txt');seal('PREFREEZE767.txt')
 assert (D/'PRE767_0.txt').read_bytes()==(D/'PREPLAY767_0.txt').read_bytes()
 assert (D/'AUDIT767_0.txt').read_text().endswith('PASS\n')
 support=load(D/'support767.csv').set_index(['branch','block','h','signal'])
 assert load(D/'gate767.csv').passed.all()
 for tag,axes,s,F,X,summ,fits,y,v,j in stream():
  t=np.array([[base(np.where((nm=='IRAO')&(ds[:ix]==BAD),np.nan,rv[:ix]))[1] for ix in ds.searchsorted(s)] for nm,(ds,rv) in zip(NAMES,axes)]).T
  prices=[F];info=[];params=[]
  for k,(model,rows,ready),meta in zip('lsw',fits,summ):
   assert support.loc[(*tag.values(),k)].to_dict()=={q:r for q,r in meta.items() if q not in ['branch','block','h','signal']}
   ts=slopes(model,rows) if ready else [DQ(0)]*5
   if k!='l':ts[4]=DQ(0)
   f,b,x,cap,pr=apply(X,k,F[:,:,1],model,ts,ready)
   if k=='l':prob=pr
   prices.append(f);use=usable(X,k)&ready
   info.append((use,model,b[:,:,2],x))
   T=ts[3];V=ts['wls'.index(k)]
   params.append(dict(**tag,signal=k,**dict(zip('tU tN tM tT tp tV'.split(),map(float,ts+[V]))),sign=int((T>0)-(T<0)!=(V>0)-(V<0)),cap=cap[:,:,1].sum(),active=use.sum()))
  yield tag,s,np.concatenate(prices,2),prob,params,t,y,v,j,info
def decide(L,G,Q):
 z=load(D/'support767.csv').set_index(['branch','block','h','signal'])
 res=[]
 for (br,h),q in pd.DataFrame(L).groupby(['branch','h']):
  tab=pd.DataFrame(G);tab=tab[(tab.branch==br)&(tab.h==h)&(tab.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
  for k in 'LSW':
   flags=[];name=k+'_V'
   controls=['XP']+[k+'_'+r for r in ['F0','T','O']]
   for blk,x in q.groupby('block',sort=False):
    a=x.set_index('rule')
    good=z.at[(br,blk,h,k.lower()),'active'] and min(a.loss.loc[controls])-a.loss[name]>1.e-12
    if k=='L':good=good and Q[br,blk,h,'B0']-Q[br,blk,h,'B1']>1.e-12
    flags.append(bool(good and a.rmse[name]<=a.rmse['XP'] and a.mae[name]<=a.mae['XP']))
   count=int((tab[controls].min(1)-tab[name]>1.e-12).sum())
   wins=sum(flags[:-1])
   res.append(dict(branch=br,h=h,signal=k.lower(),wins=wins,outer=int(flags[-1]),names=count,passed=int(flags[-1] and 4*wins>=3*(len(flags)-1) and count>=9)))
 return res
def accounting(F,f,y,j,v,info):
 use,model,b,x=info
 ev=y>0;wt=ev.sum(0)*17
 c,p,a,m=(model[k] for k in 'cpam')
 means=[DQ(0)]*5
 result={'false':[0,0,DQ(0),DQ(0),DQ(0)],'miss':[0,0,DQ(0),DQ(0),DQ(0)]}
 ages={d:DQ(0) for d in np.unique(v[ev])}
 for t,i in zip(*np.where(ev&use)):
  C,I,D=calibrated(y[t,i],j[t,i],F[t,i])
  q=DQ(1)/int(wt[i])
  z=dec(b[t,i]);r=dec(y[t,i])/dec(f[t,i])
  lin=z*(1-r);cost=z-(1+z).ln();gain=lin-cost
  w=DQ(x[t,i])/U/m
  for k,val in enumerate([w*(C-c),w*a*(I-p),w*(D-a*I),lin,cost]):means[k]+=q*val
  ages[v[t,i]]+=gain*q
  if (z<0)!=bool(I):
   ss=result['miss' if I else 'false']
   ss[0]+=1;ss[1]+=int(gain<0);ss[2]+=q;ss[3]+=q*gain;ss[4]+=q*min(0,gain)
 gain=means[3]-means[4]
 assert abs(gain-sum(ages.values()))<DQ('1e-40')
 eps=DQ('1e-12')
 d=dict(zip('U N M linear cost gain'.split(),map(float,means+[gain])))
 d.update(dates=len(ages),win=sum(z>eps for z in ages.values()),flips=sum(abs(gain)>eps and abs(gain-z)>eps and gain*(gain-z)<0 for z in ages.values()))
 for key,vals in result.items():
  for k,value in zip('n bad mass gain negative'.split(),vals):d[key+'_'+k]=float(value) if type(value)==DQ else value
 return d
def run():
 L=[];G=[];A=[];E=[];Q=[];briers={};sha=hashlib.sha256();n=0;later=[]
 for meta,s,f,prob,params,t,y,v,J,info in generate():
  A.extend(params)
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
   if rule.endswith('_V'):
    e=accounting(f[:,:,1],f[:,:,j-2],y,J,v,info[(j-5)//4])
    assert abs(e['gain']+loss-(q[:,:,j-2]*wt).sum())<1.e-11
    E.append(dict(**meta,signal=rule[0].lower(),**e))
   if 'Q' in meta['block']:continue
   dq=(q[:,:,j]-q[:,:,0])*wt
   for name,groups in [('ticker',np.asarray(NAMES)),('month',s.astype('datetime64[M]').astype(str)[:,None]),('t',t)]:
    groups=np.broadcast_to(groups,t.shape)
    for k in ([-1,0,1] if name=='t' else np.unique(groups)):
     sel=(groups==k)&eval0
     if sel.any():G.append(dict(**tag,axis=name,key=str(k),n=sel.sum(),dq=fsum(dq[sel])))
  for r in [0,1]:
   rule='B'+str(r);p=prob[:,:,r]
   later.append(p.astype('<f8',copy=False).tobytes())
   I=J>0
   avg=lambda x:fsum((x*wt*eval0).flat)
   brier=avg((p-I)**2)
   Q.append(dict(**meta,rule=rule,brier=brier,mean=avg(p),freq=avg(I),false=avg((p>.5)&~I),miss=avg((p<=.5)&I),days=len(s),sha256=digest(p)))
   briers[(*meta.values(),rule)]=brier
 print('variance',n,sha.hexdigest())
 for buf in later:sha.update(buf);n+=len(buf)
 assert len(L)==918 and len(Q)==108 and len(E)==162
 for tag,rec in [('ledger',L),('effects',E),('params',A),('groups',G),('prob',Q),('decision',decide(L,G,briers))]:output(tag,rec)
 print('PASS',n,sha.hexdigest())
if __name__=='__main__':run()
