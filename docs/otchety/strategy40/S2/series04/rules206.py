"""Two consecutive sessions with common names and changes in participation."""
from dataclasses import replace
import numpy as np
from k12dev import NAMES
from .longbook import GROUPS,PAIRS,order,block
from .rules180 import scale,normalized
from .rules181 import week,lag

FILES=('rules180.py','rules181.py')
MATCH=False


def breadth(y):
    z=np.log(y/lag(y))
    w=lag(z)
    valid=np.isfinite(z+w)
    n=valid.sum(1,keepdims=True)
    def count(m):
        return (valid&m).sum(1,keepdims=True)
    def span(a):
        return np.where(valid,a,-np.inf).max(1,keepdims=True)-np.where(valid,a,np.inf).min(1,keepdims=True)
    use=valid&(n>=13)
    wide=count(w<0)*2>n
    return (use&(z<0)&(count(z<0)*2<n)&(count(z>0)>count(w>0)),
            use&wide&(count(z<0)*2>n)&(span(z)<span(w)),
            use&wide&(w>=0)&(z<0))


def rules(p):
    z,s,u=week(p)[0]
    e=block(p,u,5)
    d=order(p,z,s,e,278)
    return {k:replace(d,accept=e&a) for k,a in zip('ABCD',(*breadth(p.close[:,:,45]),e))}


def cuts(p,net):
    x=net.copy()
    top=np.argsort(-x.sum(1),kind='stable')[:3]
    x[top]=0
    j=x.sum(0).argmax()
    x[:,j]=0
    return dict(cut=[r.sum()/100 for r in np.split(x,[p.split])],removed=NAMES[j])


def detail(p,b,arr,cfg):
    extra={}
    for k in 'ABC':
        x,y=b[k],b['D']
        m=x['q']>0
        assert np.array_equal(x[m],y[m])
        extra[k]=dict(comparison=normalized(scale(p,x),scale(p,y)),**cuts(p,arr[k]['net']))
    return extra


def checks(k,s):
    return dict(scaled=min(s['base']['extra'][k]['comparison'])>0,
                cuts=all(min(s[h]['extra'][k]['cut'])>0 for h in ('base','joint')))
