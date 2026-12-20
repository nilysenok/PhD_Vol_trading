"""One uninterrupted correction after price strength."""
import numpy as np
from series03.rules159 import signal,FILES as HISTORY
from .longbook import block,order,PAIRS,GROUPS
FILES=(*HISTORY,'../series03/rules159.py')
FILES=tuple('../series03/'+v if '/' not in v else v for v in FILES)


def deadlines(p,e):
    y=p.close[:,:,45]
    a=np.full_like(y,278)
    b=a.copy()
    c=a.copy()
    d=np.full_like(y,62)
    for i,j in zip(*np.where(e)):
        if not p.close[i+1,j,1]<p.close[i+1,j,0]:
            b[i,j]=d[i,j]=56
        low=y[i,j]
        for t in range(1,5):
            if a[i,j]==278 and y[i+t,j]>=y[i-1,j]:
                a[i,j]=t*54+46
            if c[i,j]==278 and y[i+t,j]<low:
                c[i,j]=t*54+46
            low=min(low,y[i+t,j])
    return dict(A=a,B=b,C=c,D=d)


def rules(p):
    z,s,u=signal(p)
    e=block(p,u,5)
    p.skipped=int(u.sum()-e.sum())
    return {k:order(p,z,s,e,due) for k,due in deadlines(p,e).items()}


def detail(p,b,arr,cfg):
    extra={}
    for k in 'ABC':
        x,y=b[k],b['D']
        for field in ('day','j','q','debit','buy','o'):
            assert np.array_equal(x[field],y[field])
        assert np.array_equal(x['net']-x['next_net'],y['net']-y['next_net'])
        extra[k]=dict(skipped=p.skipped,first=(x['future_net'][:,0]-y['future_net'][:,0]).sum()/100,
                      later=x['future_net'][:,1:].sum()/100,early=((x['q']>0)&(x['sell']<278)).sum())
    return extra
