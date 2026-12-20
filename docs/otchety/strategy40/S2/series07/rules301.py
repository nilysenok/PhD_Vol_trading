"""Only closed bars can trigger the single order within the next hour."""
import numpy as np
from .orders import source,install,parts,compare,coverage,FILES,VARIABLE
GROUPS=[tuple('ABCDTU')]
PAIRS=[(k,'U',0.) for k in 'ABC']


def choices(p,h):
    i,j=np.indices(h.shape)
    times=dict(D=h,T=h,U=h+6)
    allowed={}
    for k in 'ABC':
        allowed[k]=np.zeros_like(h,bool)
        times[k]=h+6
    for wait in range(6):
        t=h+wait
        o,c=p.open[i,j,t],p.close[i,j,t]
        a=c>p.high[i,j,t-1]
        b=(c>o)&(p.market[i,t,3]<p.market[i,t,0])
        y=p.low
        z=(y[i,j,t]>y[i,j,t-1])&(y[i,j,t-1]>y[i,j,t-2])
        for k,hit in zip('ABC',(a,b,z)):
            new=hit&~allowed[k]
            times[k][new]=t[new]+1
            allowed[k]|=hit
    return times,allowed


def rules(p):
    src,h=source(p)
    times,allowed=choices(p,h)
    return install(p,src,times,allowed)


def detail(p,b,arr,cfg):
    extra=parts(p,b,arr,cfg,PAIRS)
    for k in 'ABC':
        x,y=b[k],b['T']
        gap=x['buy']-y['buy']
        assert np.all((gap>0)&(gap<=6))
        extra[k].update(original=compare(p,x,y,cfg),
                        hours=[((gap==h)&(x['status']!='filter')).sum() for h in range(1,7)])
    return extra


def checks(k,s):
    t=s['base']
    z=t['extra'][k]
    return dict(immediate=min(np.subtract(t['arms'][k]['halves'],t['arms']['T']['halves']))>0,
                initial=min(z['original']['scaled'])>0,price=min(z['quote'])>0)


def power(k,s):
    return coverage(s,'DTU') and min(s['extra'][k]['shifted'])>=10
