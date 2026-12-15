from core796 import *
z0=list(range(5));mi=z0+[10,11,12,13]
sets=dict(Z=z0,I=z0+[10,11],F=z0+[12,13],M=mi,G=mi+[14,15],R=mi+[18,19],V=mi+[14,15,16,17],E=mi+[20,21,22,23])
rules='B XP T P OR'.split()+[k+'_'+v for k in sets for v in modes]
def strength(ds,u,s):
 ix=ds.searchsorted(s);ok=ix>=23
 out=np.zeros((len(s),17,8));avail=np.zeros(out.shape[:2],bool)
 if not ok.any():return out,avail
 rows=u[ix[ok,None]-np.arange(1,24)].transpose(0,2,1)
 live=(rows>=0).all(2)
 rows[~live]=0
 a=rows[:,:,0,None];b=rows[:,:,1:];den=a+b
 t=np.divide(a-b,den,where=den>0,out=np.zeros_like(b,dtype=float))
 vals=np.stack([np.maximum(t,0.),np.maximum(-t,0.)],axis=3)
 m=minus(live.astype(int));avail[ok]=live&(m>=9)
 k=minus((vals>0).astype(int));S=minus(vals);Q=minus(vals**2)
 den=np.maximum(m,1)[:,:,None,None]
 P=S*S/(np.maximum(1,k)*den);P[k==0]=0
 V=Q/den-P
 assert V.min()>=-1.e-13 and np.all(V<=.25*k/den+1.e-13)
 action=np.concatenate([vals,S/den,P,np.maximum(V,0.)],axis=3).mean(2)
 action[:,:,2:][m<9]=0.
 out[ok]=action
 return out,avail
def build(z,new):
 x,ok=features(z)
 r=new[:,:,4:6]+new[:,:,6:8]
 h=new[:,:,4:6]-new[:,:,6:8]
 result=np.concatenate([x,new,r,r/sqrt(2),h/sqrt(2)],axis=2)
 result[~ok]=0.
 return result,ok
