"""Early disposal or return conditional on the original morning group."""
import numpy as np
from k12dev import past
from series05.rules236 import rules as broad,FILES as P
from series05.rules238 import rules as high,FILES as Q
from .rules258 import source,timed,split,scale,normalized,decompose,MATCH,GROUPS,PAIRS,FILES as PRIOR

FILES=(*PRIOR,'rules258.py','../series05/rules236.py','../series05/rules238.py',
       *('../series05/'+v if '/' not in v else v for v in (*P,*Q)))


def paused(n,stop,again):
    due=np.where(n.signal,224,0)
    for i,j in zip(*np.where(n.signal&stop)):
        due[i,j]=62
        for r in (i+2,i+3):
            if again(i,j,r):
                due[r,j]=54*(i+4-r)+8
                break
    return timed(n,due)


def flipped(v,m,i,j,r):
    return np.isfinite(v[i,j]+m[i,j]+v[r,j]+m[r,j]) and (v[i,j]>m[i,j])!=(v[r,j]>m[r,j])


def rules(p):
    n,stop,down,_=source(p)
    s=p.group=broad(p)['A'].accept|high(p)['B'].accept
    assert not (s&~n.signal).any()
    v=p.low[:,:,1]*p.volume[:,:,1]
    v=np.where(v>0,v,np.nan)
    m=past(v,60,120)
    ordinary=lambda i,j,r:down[r,j]
    return dict(A=paused(n,stop&~s,ordinary),
                B=paused(n,stop,lambda i,j,r:s[i,j] and down[r,j]),
                C=paused(n,stop,lambda i,j,r:down[r,j] and flipped(v,m,i,j,r)),
                D=paused(n,stop,ordinary),T=n)


def difference(p,book):
    trades={}
    for v in book[book['q']>0]:
        i,j=int(v['day']),int(v['j'])
        start=i if p.initial[i+p.first,j] else i+int(v['sell'])//54-4
        assert p.initial[start+p.first,j]
        trades.setdefault((start,j),[]).append((i,int(v['buy']),int(v['sell']),int(v['q']),int(v['net'])))
    return trades


def detail(p,b,arr,cfg):
    extra={}
    reference=difference(p,b['D'])
    for k in 'ABCD':
        table=difference(p,b[k])
        changes=[0,0]
        cash=[0,0]
        increments=[0,0]
        for i,j in set(reference)|set(table):
            u,v=table.get((i,j),[]),reference.get((i,j),[])
            idx=int(p.group[i+p.first,j])
            cash[idx]+=sum(t[-1] for t in u)
            increments[idx]+=sum(t[-1] for t in u)-sum(t[-1] for t in v)
            changes[int(i>=p.split)]+=int(u!=v)
        assert sum(cash)==b[k]['net'].sum()
        assert sum(increments)==b[k]['net'].sum()-b['D']['net'].sum()
        t=extra[k]=decompose(p,b[k],b['T'],cfg)
        t.update(changes=changes,cohorts=np.array(cash)/100,delta=np.array(increments)/100,
                 comparison=normalized(scale(p,b[k]),scale(p,b['D'])),
                 full=split(p,arr[k]['net']-arr['T']['net']))
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,continuous=min(t['full'])>0)


def power(k,s):
    t=s['extra'][k]
    return min(t['changes'])>=10 and min(t['paired'])>=20
