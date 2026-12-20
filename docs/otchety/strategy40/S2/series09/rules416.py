"""One position. An earlier mandate can prevent a later and more valuable purchase."""
import numpy as np
from series07.orders import source
from .join import VARIABLE,MATCH,coverage,create,describe,block
from .streams import build,FILES

KEYS='ABCTUVWMX'
GROUPS=[(k,) for k in KEYS]
PAIRS=list(zip('ABC','TUV',[0.]*3))
REFS=dict(A='TWM',B='UWX',C='VW')


def priority(p,m,h,x,clock,late,w):
    a=block(p,m|(h>0),4)*np.where(m,1,5)
    b=block(p,x|(h>0),4)*np.where(x&((h==0)|(clock<=h)),4,5)
    c=6*block(p,late,4)
    return dict(A=a,B=b,C=c,T=a,U=b,V=c,M=m.astype(int),X=4*x,W=7*block(p,w>0,4))


def exit_time(p,k,i,j,o,q,cost,cfg,limit):
    if k=='B' and p.origin[k][i,j]==5:
        first=int(p.entries[k][i,j])+cfg.delay
        for n in range(4):
            path=p.close[i+n,j,first if not n else 0:]
            if np.any(path>=p.basis[i,j]):
                return (n+1)*54+8
    if k=='C' and not p.close[i+1,j,1]<p.close[i+1,j,0]:
        return 62
    return limit


def rules(p):
    src,late=build(p)
    x,clock=source(p)
    src[4]=x,clock
    m,h=src[1][0],src[5][1]
    ix=priority(p,m.signal,h,x.signal,clock,late,src[7][1])
    due={k:np.full(h.shape,62 if k in 'TW' else 224) for k in KEYS}
    due['M']=m.anchor
    due['A']=np.where(ix['A']==1,m.anchor,62)
    p.execute,p.basis=exit_time,src[5][0].reference
    return create(p,src,ix,due)


def detail(p,b,arr,cfg):
    extra=describe(p,b,arr,cfg,PAIRS,REFS)
    for k,d,_ in PAIRS:
        x,y=b[k],b[d]
        for field in ('day','j','origin','known_at','release'):
            assert np.array_equal(x[field],y[field])
        changed=(x['q']>0)&(y['q']>0)&(x['sell']!=y['sell'])
        extra[k]['direct']=[(changed&m).sum() for m in (x['day']<p.split,x['day']>=p.split)]
    return extra


def checks(k,s):
    a=s['base']
    x,y=[a['arms'][v] for v in (k,REFS[k][0])]
    z=a['extra'][k]
    return dict(risk=x['drawdown_pct']<y['drawdown_pct'] and x['annual_pct']>=y['annual_pct'],
                scaled=all(min(*z[t]['cash'],*z[t]['scaled'])>0 for t in REFS[k]))


def power(k,s):
    t=s['extra'][k]
    return coverage(s,k+REFS[k]) and min(t['paired'])>=20 and min(t['direct'])>=10
