"""Prior closing-price regimes versus the regular schedule and old X."""
import numpy as np
from series07.orders import source,FILES as PRIOR
from series03.rules153 import regimes
from .corridor import departure,choose,coverage
from .select import GROUPS as G,PAIRS,VARIABLE,MATCH,FILES as BASE,detail as describe,changes
from .select import checks as required,power as enough
from .rules398 import orders

GROUPS=[*G,('X',)]
FILES=(*BASE,*PRIOR,'rules398.py','rules385.py','rules384.py','verify_external.py','test_external.py')


def attach(p,r,k,src,h,days):
    r[k]=src
    p.entries[k]=h
    init,day=p.prepare,p.early
    def prepare(p,key,a,cfg,earlier):
        if key!=k:
            init(p,key,a,cfg,earlier)
            return
        d,j=int(a['day']),a['j']
        a['known_at']=54*d+h[p.first+d,j]
        a['release']=d+days
        a['initial'],a['hit']=0,-1
        a['floor']=a['center']=a['roof']=np.nan
        p.current=a
    p.early=lambda p,key,*args:key!=k and day(p,key,*args)
    p.prepare=prepare
    return r


def calendars(p):
    ok,levels=regimes(p.close[:,:,45])
    p.levels={k:ok&m for k,m in zip('ABC',levels)}
    t=choose(p,dict(T=departure))['T']
    return dict({k:np.where(m,t,0) for k,m in p.levels.items()},T=t)


def rules(p):
    src,h=source(p)
    return attach(p,orders(p,calendars(p)),'X',src,h,4)


def overlap(p,x,y):
    live=set()
    for r in y[y['q']>0]:
        base=54*int(r['day'])
        live.update((r['j'],base+h) for h in range(r['buy'],r['sell']))
    out=np.zeros((2,5),np.int64)
    for r in x[x['q']>0]:
        d,j=int(r['day']),r['j']
        slots=sum((j,54*d+h) in live for h in range(r['buy'],r['sell']))
        out[int(d>=p.split)]+=[r['sell']-r['buy'],slots,int(slots>0),
                               r['net'] if slots else 0,0 if slots else r['net']]
    return out/[1,1,1,100,100]


def detail(p,b,arr,cfg):
    extra=describe(p,b,arr,cfg)
    for k in 'ABCT':
        x,y=b[k],b['W']
        z=extra[k]
        z['overlap']=overlap(p,x,b['X'])
        if k=='T':
            continue
        w=y[(y['q']>0)&p.levels[k][p.first+y['day'],y['j']]]
        z['ordinary']=changes(p,x,w,cfg)
        i,j=p.first+w['day'],w['j']
        use=np.isfinite(p.market[i,w['buy'],0]+p.market[i+w['sell']//54,w['sell']%54,0])
        z['observed']=[(use&mask).sum() for mask in (w['day']<p.split,w['day']>=p.split)]
        z['n_regular']=len(w)
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(required(k,s),same_regime=min(t['ordinary']['scaled'])>0,apart=min(t['overlap'][:,4])>0)


def power(k,s):
    t=s['extra'][k]
    return (enough(k,s) and coverage(s,'X') and min(t['observed'])>=20
            and sum(t['observed'])>=.95*t['n_regular'])
