from core642 import *
def calibrate(key,days,y,h,data,prob,fit):
 ok=y>0
 label=np.zeros((*ok.shape,6),int)
 for i,(ds,n,e,st) in enumerate(data):
  pos=ds.searchsorted(days[ok[:,i]])
  assert (ds[pos]==days[ok[:,i]]).all() and (pos+h<len(ds)).all()
  label[ok[:,i],i]=e[pos+h]
 out=[]
 def avg(val):return fsum((np.where(ok,val,0.).sum(0)/ok.sum(0)))/17
 for name in RULES[5:]:
  j,pi,*_=fit[name]
  p=prob[name]
  event=label[:,:,j]==1
  miss=label[:,:,j]==2
  high=(p[:,:,1]>pi[:,1]+1.e-10)&ok
  out.append(dict(**key,h=h,rule=name,brier=avg((event-p[:,:,1])**2),static=avg((event-pi[:,1])**2),
    brier_u=avg((miss-p[:,:,2])**2),static_u=avg((miss-pi[:,2])**2),raised=int(high.sum()),wrong=int((high&~event).sum()),
    actual=avg(event),expected=avg(p[:,:,1])))
 return out
