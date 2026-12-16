from core804 import np,fsum,NAMES,mass
from core803 import shifts
signals='HLUIVO'
rules=['B','XP','T','P','OR']+[z+k+'_'+f for z in signals for k in 'RFD' for f in 'BX']
def vector(z):
 n=len(z)
 if not n:return dict(n=0,ok=0,H=0.,minus=0.,plus=0.)
 H=n/fsum(1/(1+z))-1
 x=(z-H)**2/(1+z)
 if z.min()==z.max():x.fill(0.)
 left=x[z<H];right=x[z>H]
 L=fsum(left)/n;U=fsum(right)/n
 mu=fsum(z)/n
 assert abs(H+L+U-mu)<1.e-11*max(1,mu)
 ok=n>=22 and min(*mass(left)[1:],*mass(right)[1:])>=2-1.e-12
 return dict(n=n,ok=int(ok),H=H,minus=L,plus=U)
def donors(a):return np.array([np.delete(a,i,axis=0).mean(0) for i in range(len(a))])
def fit(vectors,vals,enabled):
 if not enabled:return np.ones((17,6))
 a=np.array([[r[k] for k in ('H','minus','plus')] for r in vectors])
 n=np.isfinite(vals).sum(0)
 f=22/(22+n)
 d=donors(a);o=a.sum(1)
 I=o+f*(1-o);V=o+f*(d.sum(1)-o);parts=o[:,None]+f[:,None]*(d-a)
 mu=np.nanmean(vals,axis=0)
 np.testing.assert_allclose(np.stack([o,I,V,V]),np.stack([mu,(22+np.nansum(vals,axis=0))/(22+n),(n*mu+22*donors(mu))/(n+22),parts.sum(1)-2*o]),rtol=1.e-12,atol=1.e-12)
 m=np.column_stack([parts,I,V,o]);assert (m>0).all()
 return m
