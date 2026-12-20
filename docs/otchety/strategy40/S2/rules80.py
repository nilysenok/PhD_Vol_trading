"""One shared cash limit and competing signals."""
import numpy as np
from k12dev import past,cap
from book import Rule
GROUPS=[tuple('ABCDE')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def allocate(count,strength,turn,fall):
    names=count>0
    d=count/count.sum(1,keepdims=True).clip(min=1)
    b=names/names.sum(1,keepdims=True).clip(min=1)
    h=np.where(names,strength,-np.inf)
    best=np.floor(h)==np.floor(h.max(1,keepdims=True))
    a=np.zeros_like(d)
    c=np.zeros_like(d)
    days=np.where(names.any(1))[0]
    a[days,np.where(best,turn,-np.inf)[days].argmax(1)]=1
    c[days,h[days].argmax(1)]=1
    return dict(A=a,B=b,C=np.where(fall[:,None],c,d),D=d,E=names.astype(float))


def rules(p):
    ref,c=p.open[:,:,1],p.close[:,:,3]
    full=p.present[:,:,1:4].all(2)&np.isfinite(p.market[:,1:4,0]).all(1)[:,None]
    x=np.where(full,np.log(c/ref),np.nan)
    m=np.log(p.market[:,3,3]/p.market[:,1,0])
    y=x-m[:,None]
    s,t=(past(v,60,120,mad=True) for v in (x,y))
    l=cap(p,4)
    count=((x < -2*s).astype(int)+(y < -2*t))*((s>0)&(t>0)&(l>0))
    h=np.maximum(-x/np.where(s>0,s,np.nan),-y/np.where(t>0,t,np.nan))
    return {k:Rule(ref,x,s,count>0,w>0,np.full_like(x,np.inf),c,4,19,budget='pool',weight=w)
            for k,w in allocate(count,h,l,m<0).items()}
