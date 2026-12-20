"""Continuation of the first relative recovery after a sustained discount."""
import numpy as np
from .longbook import block,order,PAIRS,GROUPS
from series03.rules161 import recovery
FILES=('../series03/rules161.py','../series03/rules152.py','../series03/rules139.py')


def deadlines(v,z,e):
    a=np.full_like(v,5*54+8)
    b,c=a.copy(),a.copy()
    for i,j in zip(*np.where(e)):
        for t in range(1,5):
            w=v[i+t,j]
            if b[i,j]==a[i,j] and w>=v[i,j]-z[i,j]/2:
                b[i,j]=54*t+46
            if c[i,j]==a[i,j] and w<=v[i+t-1,j]:
                c[i,j]=54*t+46
    return dict(A=a,B=b,C=c,D=62)


def rules(p):
    u=recovery(p)
    e=block(p,u.signal,5)
    p.skipped=int(u.signal.sum()-e.sum())
    v=np.log(u.reference/p.market[:,45,3,None])
    return {k:order(p,u.shock,u.scale,e,due) for k,due in deadlines(v,u.shock,e).items()}


def detail(p,b,arr,cfg):
    extra={}
    for k in 'ABC':
        x,y,a=b[k],b['D'],b['A']
        for field in ('day','j','q','debit','buy','o'):
            assert np.array_equal(x[field],y[field])
        assert np.array_equal(x['net']-x['next_net'],y['net']-y['next_net'])
        extra[k]=dict(skipped=p.skipped,first=(x['future_net'][:,0]-y['future_net'][:,0]).sum()/100,
                      later=x['future_net'][:,1:].sum()/100,
                      early=[((x['sell']!=a['sell'])&m).sum() for m in (x['day']<p.split,x['day']>=p.split)],
                      delta=[v.sum()/100 for v in np.split(arr[k]['net']-arr['A']['net'],[p.split])])
    return extra


def checks(k,s):
    return dict(early=k=='A' or min(s['base']['extra'][k]['delta'])>0)


def power(k,s):
    return k=='A' or min(s['extra'][k]['early'])>=10
