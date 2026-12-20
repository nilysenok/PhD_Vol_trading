"""One gap surrounded by two observed sessions. Rights only enter post-trade diagnostics."""
import numpy as np
from k12dev import past
from .rules232 import cohort,lag,strongest,GROUPS,PAIRS,MATCH,scale,normalized,FILES as PRIOR

FILES=(*PRIOR,'rules232.py')


def split(y,o):
    h=np.log(y/o)
    return h+lag(h),np.log(o/lag(y)),np.log(y/lag(o))


def low(x):
    s=past(x,60,120,True)
    return (s>0)&(x<0)&(x<past(x,60,120)-1.5*s)


def rules(p):
    y,o=p.close[:,:,45],p.open[:,:,1]
    h,g,x=split(y,o)
    m,_,_=split(p.market[:,45,3,None],p.market[:,1,0,None])
    raw=low(x)&np.isfinite(h+m)
    assert np.allclose((h+g)[raw],x[raw],rtol=0,atol=1.e-12)
    masks=(h<x/2,low(h-m),(o>=lag(y))&(y<lag(y)))
    return cohort(p,raw,masks,lag(strongest(y),1)==1)


def dates(p,x):
    r=x[x['q']>0]
    day,j=r['day']+p.first,r['j']
    flags=np.array([[(int(i+h),int(k)) in p.rights for i,k in zip(day,j)] for h in range(-1,5)])
    ok=~flags.any(0)
    seen=ok&np.isfinite(p.market[day,r['buy'],0]+p.market[day+4,r['sell']%54,0])
    halves=[r['day']<p.split,r['day']>=p.split]
    return scale(p,r[ok]),dict(before=flags[:2].sum(1),holding=flags[2:].any(0).sum(),
                               events=[(~ok&m).sum() for m in halves],clear=[(seen&m).sum() for m in halves],
                               profit=[r['net'][ok&m].sum()/100 for m in halves])


def detail(p,b,arr,cfg):
    extra={}
    d=b['D']
    control,extra['D']=dates(p,d)
    for k in 'ABC':
        x=b[k]
        yes=x['q']>0
        assert np.array_equal(x[yes],d[yes])
        clear,t=dates(p,x)
        t.update(comparison=normalized(scale(p,x),scale(p,d)),without=normalized(clear,control),
                 omitted=d['net'][~yes].sum()/100)
        extra[k]=t
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    d=s['base']['extra']['D']
    return dict(scaled=min(t['comparison'])>0,clean=min(t['without'])>0 and min(t['profit'])>0,
                claims=t['claims']-t['omitted']>d['claims'])


def power(k,s):
    return min(s['extra'][k]['clear'])>=20
