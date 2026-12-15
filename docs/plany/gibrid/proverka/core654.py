"""K657. Compare today's shape to dated lower/upper neighbours."""
from core650 import *
def bracket(levels,Y,samples,at):
 # sort the chronological queue newest first, then argmin takes newest tie
 v=np.arange(17)
 log=levels[samples[::-1]]
 diff=log-levels[at]
 dl=np.where(diff< -1.e-12,-diff,np.inf)
 du=np.where(diff>1.e-12,diff,np.inf)
 il=dl.argmin(0);iu=du.argmin(0)
 good=np.isfinite(dl[il,v])&np.isfinite(du[iu,v])
 a=samples[::-1][il];b=samples[::-1][iu]
 z=np.where(good,(levels[at]-levels[a,v])/np.where(good,levels[b,v]-levels[a,v],1.),0.)
 assert np.all((z[good]>0)&(z[good]<1))
 valid=((1-z)*levels[a,v]+z*levels[b,v]-levels[at])[good]
 assert np.all(abs(valid)<=1.e-11)
 def blend(shift):
  j=samples[(21-il+shift)%22]
  k=samples[(21-iu+shift)%22]
  return (1-z[:,None])*Y[j,v]+z[:,None]*Y[k,v]
 xx=Y[at];estimate=blend(0)
 F=np.zeros((17,19));F[:,18]=good
 V=[xx-estimate,xx-blend(1),xx,xx-Y[samples].mean(0),estimate,np.broadcast_to((levels[at]-levels[samples].mean(0))[:,None],(17,3))]
 F[:,:18]=np.stack(V,axis=2).reshape(17,18);F[~good]=0.
 return F,good,a,b,z,np.where(good,dl[il,v],0.),np.where(good,du[iu,v],0.)
def query(days,jump):
 dates=np.unique(np.concatenate([t for t,_,_ in jump]))
 n=len(dates)
 rv=np.full((n,17),np.nan);J=rv.copy()
 for i,(ds,z,j) in enumerate(jump):
  it=dates.searchsorted(ds);rv[it,i]=z;J[it,i]=j
 rv[dates==BAD,NAMES.index('IRAO')]=np.nan
 ok=(np.isfinite(rv)&np.isfinite(J)&(rv>0)&(J>=0)&(J<=rv)).all(1)
 inpair=ok&np.r_[False,ok[:-1]]
 levels=np.zeros_like(rv);levels[ok]=np.log(rv[ok])
 H0=np.zeros_like(rv);H0[ok]=J[ok]/rv[ok]
 P=(H0.sum(1,keepdims=True)-H0)/16
 Y=np.stack([H0,P*H0,H0*np.roll(H0,1,axis=0)],axis=2)
 row=dates.searchsorted(days)-1
 assert (row>0).all() and (dates[row]<days).all()
 queue=np.flatnonzero(inpair)
 length=np.minimum(22,queue.searchsorted(row-1))
 X=np.zeros((len(row),17,19));sides=np.full((len(row),17,2),np.datetime64('NaT'),dtype='datetime64[D]')
 diag=np.zeros((len(row),17,3))
 for t in np.flatnonzero((length==22)&inpair[row]):
  d=row[t];sample=queue[queue<=d-2][-22:]
  assert len(sample)==22 and sample[-1]<d-1 and inpair[sample].all()
  val,valid,lo,hi,w,l,u=bracket(levels,Y,sample,d)
  sides[t,valid,0]=dates[lo[valid]];sides[t,valid,1]=dates[hi[valid]]
  X[t]=val;diag[t]=np.stack([w,l,u],axis=1)
 assert np.isfinite(X).all()
 return X,dates[row],length,inpair[row],sides,diag
def check(days,jump):
 K=query(days,jump)
 for n in (1,len(days)):
  cut=[(ds[ds<days[n-1]],y[ds<days[n-1]],j[ds<days[n-1]]) for ds,y,j in jump]
  Q=query(days[:n],cut)
  for a,b in zip(K,Q):np.testing.assert_array_equal(a[:n],b)
 return K
