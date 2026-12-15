"""K703. Conditional moment checks, no forecast release."""
import numpy as np
from .queue696 import H,EPS,sign
from .queue697 import quarters
from .queue687 import features


def events(xp,t):
    w=features(xp,t)
    pos=w[:,:,:,1]>EPS
    return dict(S=pos,V=w[:,:,:,2]>EPS,A=np.roll(pos,1,2)&np.roll(pos,-1,2))


def centers(n,sums,success):
    if n<0 or (sums<0).any() or (success<0).any() or (success>n).any():
        raise ValueError('prefix')
    return (22.+sums)/(22+n),(11.+success)/(22+n)


def extend(x):
    return np.append(x,x.mean())


def cohort(r,event,a,b):
    if (r.shape!=event.shape or r.shape[1:]!=(17,) or len(r)<2 or
            not np.isfinite(r).all() or (r<0).any() or not (a>0).all() or
            not ((b>0)&(b<1)).all() or event.dtype!=bool):
        raise ValueError('domain')
    m,p=r.mean(0),event.mean(0)
    d=event-b
    w=d*(r-a)
    W=w.mean(0)
    J=((event-p)*(r-m)).mean(0)
    D=(p-b)*(m-a)
    np.testing.assert_allclose(W,J+D,atol=EPS,rtol=0.)
    bound=np.sqrt(np.mean((p-b)**2)*np.mean((m-a)**2))
    if abs(D.mean())>bound+EPS:
        raise ArithmeticError('bound')
    f=event&(r<=a)
    q=dict(a=a,b=b,m=m,p=p,W=W,J=J,D=D,H=((a*d)**2).mean(0),
           U=((event-.5)*(r-1.)).mean(0),false_rate=f.mean(0),cost=-(f*w).mean(0),
           tail=np.maximum(r-2.,0.).mean(0))
    pro={k:extend(x) for k,x in q.items()}
    daily=np.column_stack([w,w.mean(1)])
    sub=(daily.sum(0)-daily)/(len(w)-1)
    pro.update(lo=sub.min(0),hi=sub.max(0))
    if not np.isfinite(list(pro.values())).all():
        raise ArithmeticError('moment')
    signs=np.stack([sign(pro[k]) for k in ('W','J','lo')])
    plus=signs>0
    stats=dict(zip(('W','J','lo'),plus[:,-1]))
    stats.update(zip(('nw','nj','nlo'),plus[:,:-1].sum(1)))
    stats.update(opposite=(signs[0,:-1]*signs[1,:-1]<0).sum(),bound=bound,
                 margin=abs(W.mean())-pro['tail'][-1])
    return pro,stats,plus.all(0)
