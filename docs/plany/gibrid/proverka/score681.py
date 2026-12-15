from run681 import *
from math import fsum
fields='mu tau F P U m0 linear cost gain level'.split()
def row(key,t):
 stat=dict(zip(fields,t))
 assert abs(stat['gain']-stat['linear']+stat['cost'])<1e-10
 assert abs(stat['gain']-stat['F']+stat['tau'])<1e-10
 assert abs(stat['level']-stat['m0']+stat['mu'])<1e-10
 return dict(**key,**stat)
def split(meta,ds,v,m,y,groups):
 ok=np.isfinite(m)
 assert np.all(v[ok]>=0)
 i,j=np.nonzero(ok)
 idx=v[i,j]
 date,labels,num=np.unique(idx,return_inverse=True,return_counts=True)
 labels=labels.ravel()
 assert (date>=0).all() and (num<=17).all()
 u=m[ok];z=np.maximum(u-1,0.)
 fc=y[ok]
 err=fc-np.stack([u,z,z,z,z,u],axis=-1)
 change=fc[:,1]-fc[:,2]
 cross=2*(z-fc[:,2])*change
 sq=change*change
 L=err**2
 data=np.column_stack([L,cross,sq,L[:,2]-L[:,1],L[:,5]-L[:,0]])
 np.testing.assert_allclose(data[:,8],cross-sq,atol=1.e-10,rtol=1.e-10)
 day=np.zeros((len(date),10))
 np.add.at(day,labels,data)
 day/=num[:,None]
 total=day.mean(0)
 np.testing.assert_allclose(total,((data/num[labels,None]).sum(0))/len(day),atol=1.e-10)
 dt=ds[date]
 mo=dt.astype('datetime64[M]')
 for d,q,w in zip(dt,num,day):
  groups.append(row(dict(**meta,axis='date',key=str(d),n=q,days=1),w))
 nm=0
 for month in np.unique(mo):
  ss=mo==month;w=day[ss].mean(0)
  nm+=int(w[8]>0)
  groups.append(row(dict(**meta,axis='month',key=str(month),n=num[ss].sum(),days=ss.sum()),w))
 win=0
 for h,name in enumerate(NAMES):
  ss=j==h
  assert ss.any() and len(np.unique(idx[ss]))==ss.sum()
  w=data[ss].mean(0)
  win+=int(w[8]>1.e-10)
  groups.append(row(dict(**meta,axis='ticker',key=name,n=ss.sum(),days=ss.sum()),w))
 passed=bool(min(total[8],total[3]-total[1],total[4]-total[1],total[9])>1.e-10)
 return row(dict(**meta,days=len(day),n=len(i),missing=m.size-len(i),absent=len(ds)-len(day),winners=win,months=nm,month_total=len(np.unique(mo)),peak=day[:,8].max()/len(day),passed=passed),total)
def evaluate():
 assert 'PASS' in (D/'AUDIT681_0.txt').read_text() and gate(load('status'))
 led=load('ledger')
 geo=load('geo')
 groups=[];errors=[];decisions=[];prior_branch=None
 for key,sub,F,v,m in solve(False):
  br,block,h=key.values()
  c=geo[(geo.branch==br)&(geo.block==block)&(geo.h==h)]
  for i,t in enumerate(c.itertuples()):assert NAMES[i]==t.ticker and t.labelsha==sha(v[:,i]) and t.shaM==sha(m[:,i])
  assert len(c)==17
  if br!=prior_branch:
   whole=panel(read(2016 if br=='full' else 2018))[0]
   prior_branch=br
  lower=whole.searchsorted(sub[0])
  np.testing.assert_equal(sub,whole[lower:lower+len(sub)])
  assert np.all(v[v>=0]>=lower+h) and (v[v>=0]<lower+len(sub)).all()
  for j,signal in enumerate('SVA'):
   old=led.iloc[len(errors)]
   assert (*key.values(),signal)==(old.branch,old.block,old.h,old.signal) and sha(F[j])==old.sha256
   errors.append(split(dict(**key,signal=signal),sub,np.where(v<0,-1,v-lower),m,F[j],groups))
 for (branch,h,signal),g in pd.DataFrame(errors).groupby(['branch','h','signal']):
  internal=g.block.str.contains('Q')
  out=g[~internal].iloc[0]
  n=int(g.loc[internal,'passed'].sum())
  decisions.append(dict(branch=branch,h=h,signal=signal,wins=n,outer=out.passed,names=out.winners,passed=n*4>=internal.sum()*3 and out.passed and out.winners>=9))
 for tag,x in [('groups',groups),('errors',errors),('decision',decisions)]:write(tag,x)
 print(len(errors),len(groups),len(decisions))
 print(pd.DataFrame(decisions).to_string(index=False))
 print('PASS')
if __name__=='__main__':evaluate()
