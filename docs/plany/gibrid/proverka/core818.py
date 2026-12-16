import numpy as np
from math import fsum

def calc(i,d,y,x,t,a,active):
 assert all(np.isfinite(q).all() and (q>0).all() for q in (x,t,y))
 assert np.isfinite(a).all() and len(set(zip(i,d)))==len(d)
 f=np.minimum(x,t);g=np.maximum(x,t)
 w=(g-f)*2/f
 z=y<=2*f; u=y>2*g; b=~(z|u)
 e1=np.where(b,(y-2*f)/f,0.)
 e2=np.where(u,(y-2*f)/f,0.)
 v=np.where(u,(y-2*g)/f,0.)
 base=np.minimum(2,y/f)
 np.testing.assert_allclose(base+e1+v+w*u,y/f,atol=0,rtol=1.e-12)
 np.testing.assert_allclose(v+w*u,e2,atol=1.e-12,rtol=1.e-12)
 masks={'0':z,'1':b,'2':u,'2w':u&(g>f),'12':~z}
 days=np.unique(d,return_inverse=True)[1]
 sync=np.bincount(days,weights=u)[days]>=9
 def varies(q):return int(len(q)>1 and np.ptp(q)>1.e-12)
 def profile(take):
  masses=np.bincount(days[take],weights=v[take])
  s=fsum(masses)
  out=dict(n=int(sum(take)),zero=int(sum(take&(f==g))),excess1=fsum(e1[take]),excess2=fsum(e2[take]),severity=s,base=fsum(base[take]),mass=fsum((y/f)[take]),exposure=fsum((w/(2+w))[take&~z]),sync=fsum(v[take&sync]),eff=s*s/fsum(masses**2) if s else 0.,share=max(masses)/s if s else 0.)
  for name,k in masks.items():
   r=take&k
   if name!='12':out['k'+name]=int(sum(r))
   out['d'+name]=len(np.unique(days[r]))
   out['var'+name]=varies(a[r])
  out.update(eligibleQ=out['var0']*out['var12'],eligibleR=out['var1']*out['var2w'],eligibleS=int(out['var2'] and out['d2']>=3 and varies(v[take&u])))
  return out
 p=[profile(i==j) for j in range(17)]
 o=profile(i>=0)
 for k in o:
  if k.startswith(('var','eligible')):o[k]=sum(q[k] for q in p)
 for name,k in masks.items():o['names'+name]=len(np.unique(i[k]))
 o['noBand']=sum(q['n']==q['zero']>0 for q in p)
 o['noHit']=sum(q['n']>q['zero'] and not q['k1'] for q in p)
 ok=active and all(q['n'] for q in p) and sum(q['n']>=22 for q in p)>=9
 o.update(Q=int(ok and min(o['d0'],o['d12'])>=22 and o['eligibleQ']>=9),
          R=int(ok and min(o['d1'],o['d2w'])>=22 and o['eligibleR']>=9),
          S=int(ok and o['d2']>=23 and o['share']<.5 and o['eff']>=9 and o['eligibleS']>=9))
 return p,o
