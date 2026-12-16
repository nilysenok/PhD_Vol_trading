from math762 import BAD,NAMES,np,filters
cats='M F E X W DD DU DN UD UU UN ND NU NN'.split()
lat='D0 D1 D2 D3 U0 U1 U2 U3'.split()
def encode(x):
 ok=(np.isfinite(x)&(x>0)).all(axis=-1)
 o,h,l,c,v=np.moveaxis(x,-1,0)
 ok&=(l<=np.minimum(o,c))&(h>=np.maximum(o,c))
 mask=ok[...,:-2]&ok[...,1:-1]&ok[...,2:]
 a=l[...,:-2];b=h[...,:-2]
 def outside(z):return (z<a)|(z>b)
 def side(k):
  dn=l[...,k:k+49]<a;up=h[...,k:k+49]>b
  return np.select([dn&up,dn,up],[3,0,1],2)
 one,two=side(1),side(2)
 E=outside(o[...,1:-1])
 u=c[...,1:-1];w=c[...,2:]
 Y=outside(u);Z=outside(w)
 status=np.select([~mask,a==b,E,Y|Z|outside(o[...,2:]),(one==3)|(two==3)],[0,1,2,3,4],5+3*one+two)
 sign=np.where((status>=3)&(one<2)&~Y,2*one-1,0)
 t=np.select([~Y,~Z,(u<a)==(w<a)],[0,1,2],3)
 lag=np.where((status>=3)&(one<2),1+4*one+t,0)
 return np.stack((status,sign,lag),axis=-1)
def bank(d,t,x):
 td=t.astype('datetime64[D]');m=(t-td)/np.timedelta64(1,'m')
 j=(m>=600)&(m<=1100)&(m%10==0)&(td!=BAD)
 i=d.searchsorted(td[j]);np.testing.assert_equal(d[i],td[j])
 grid=np.zeros((len(d),51,5));grid[i,((m[j]-600)/10).astype(int)]=x[j]
 return d,encode(grid)
def panel(s,book):
 z=np.zeros((len(s),len(book),49,4),dtype='<i8')
 z[...,0]=-1
 for i,(d,f) in enumerate(book):
  rows=d.searchsorted(s)-1;k=rows>=0
  z[k,i,:,0]=d[rows[k],None].astype('i8')
  z[k,i,:,1:]=f[rows[k]]
 return z
def synchrony(z):
 r=z[...,2];good=z[...,1]>=3
 good=good&np.roll(good,-1,axis=-1)
 n=len(r[0]);same=z[:,:,0,0][:,:,None]==z[:,:,0,0][:,None,:]
 same&=~np.eye(n,dtype=bool)
 pair=same[...,None]&good[:,:,None,:]&good[:,None,:,:]
 peers=pair.sum(2);use=peers>=9
 def effect(a):
  delta=a-np.roll(a,-1,axis=-1)
  return (a*np.einsum('tijk,tjk->tik',pair,delta)*use).sum(2)
 return use.sum(2),(use*peers).sum(2),effect(r),effect(abs(r))
def stats(z):
 O=z[...,1];T=z[...,3]
 c={key:(O==k).sum(2) for k,key in enumerate(cats)}
 c.update({key:(T==k).sum(2) for k,key in enumerate(lat,1)})
 n=(O>=5).sum(2)
 A=np.minimum.reduce([c[k] for k in ('DU','UN','ND')])
 B=np.minimum.reduce([c[k] for k in ('UD','NU','DN')])
 u,p,S,L=synchrony(z)
 c.update(A=A,B=B,slots=u,peers=p,signed=S,unsigned=L)
 a=c['D0']+c['D1'];b=c['D1']+c['U1'];m=a+c['U0']+c['U1']
 test=m*c['D1']-a*b
 tw=np.minimum(a,b)>np.maximum(0,a+b-m)
 c.update(on=n>0,ow=(A+B)>0,op=A>B,om=A<B,sn=u>0,sp=S>0,sm=S<0,sd=(u>0)&(S!=L),tn=m>0,tw=tw,tp=test>0,tm=test<0)
 return {k:v.sum(0) for k,v in c.items()}
def flags(q):
 return np.stack([np.logical_and.reduce([q[k]>=n for k,n in zip(lims,nums)]) for lims,nums in [
 (['on','ow','op','om'],[22,2,1,1]),(['sn','sp','sm','sd'],[22,1,1,1]),(['tn','tw','tp','tm'],[22,2,1,1])]],axis=-1)
