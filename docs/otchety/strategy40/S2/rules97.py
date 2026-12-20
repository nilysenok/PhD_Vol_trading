"""One pre-specified switch, two frozen sources."""
import numpy as np
from k12dev import past
from book import Rule
from rules90 import estimate
GROUPS=[tuple('ABCDT')]
PAIRS=[('A','D',0.),('B','T',0.),('C','D',0.)]


def filters(d,t,m,u,v):
    recovery=(u<1)&(v>=1)
    return dict(A=d&recovery,B=t&recovery,C=np.where(m>=0,d,t)&recovery,D=d,T=t)


def rules(p):
    ref,c=p.open[:,:,1],p.close[:,:,2]
    full=p.present[:,:,1:3].all(2)&np.isfinite(p.market[:,1:3,0]).all(1)[:,None]
    x=np.where(full,np.log(c/ref),np.nan)
    m=np.log(p.market[:,2,3]/p.market[:,1,0])[:,None]
    r=x-m
    y=p.calendar.year.to_numpy()[:,None]
    training=((y>=2015)&(y<=2016))[:,0]
    a,b=estimate(x[training],250)
    g,h=estimate(r[training],250)
    u,v=[q/past(q,20,40) for q in (p.low[:,:,1:3]*p.volume[:,:,1:3]).transpose(2,0,1)]
    ok=(b>0)&(h>0)&(y>=2017)&np.isfinite(u+v)
    d=ok&(x<0)&(x<a-2*b)
    t=ok&(r<0)&(r<g-2*h)
    return {k:Rule(ref,r if k in 'BT' else x,np.broadcast_to(h if k in 'BT' else b,x.shape),
                   mask,mask,np.full_like(x,np.inf),c,3,9)
            for k,mask in filters(d,t,m,u,v).items()}
