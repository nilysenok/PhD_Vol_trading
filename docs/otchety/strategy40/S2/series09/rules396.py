"""One fixed cyclic peer and a separately executable rotation."""
import numpy as np
from k12dev import NAMES
from rules81 import SECTORS
from .corridor import departure,install,preparation,regular,TIMES,window
from .select import early,checks as required
from .rules385 import GROUPS,PAIRS,VARIABLE,MATCH,FILES as BASE,detail as describe,power as covered
from .rules384 import timing

FILES=(*BASE,'rules384.py','rules385.py','verify_impulse.py','test_impulse.py','../rules81.py')
GROUP=[[NAMES.index(v) for v in x.split()] for x in SECTORS]
NEXT={j:g[(i+1)%len(g)] for g in GROUP for i,j in enumerate(g)}
PREV={v:k for k,v in NEXT.items()}


def calendar(p):
    z={k:np.zeros(p.present.shape[:2],int) for k in 'ABCTU'}
    for t in TIMES:
        h=departure(p,t,window(p,t))
        for g in GROUP:
            for j in g:
                a=NEXT[j]
                u=[x for x in g if x!=j]
                i=np.flatnonzero(h[:,j])
                o=p.open[i,:,t-3]
                c=p.close[i,:,t-1]
                band=p.close[i,j,t-9:t-3]/p.close[i,a,t-9:t-3]
                rel=o[:,j]/o[:,a]
                y=p.present[i,a,t-9:t].all(1)&(rel>=band.min(1))&(rel<=band.max(1))&(c[:,j]/c[:,a]<band.min(1))
                valid=p.present[i][:,u,t-3:t].all((1,2))
                r=c[:,u]/o[:,u]
                b=valid&(r.max(1)<1)&(c[:,j]/o[:,j]<r.min(1))
                calm=(c[:,u]>=p.close[i,:,t-2][:,u]).all(1)
                m=p.market[i,t-1,3]/p.market[i,t-3,0]
                for k,ok in zip('ABCT',[y,b,valid&calm&(r.mean(1)<m),h[i,j]]):
                    z[k][i[ok&(z[k][i,j]==0)],j]=t
    for j,k in NEXT.items():
        z['U'][:,k]=z['T'][:,j]
    return z


def rules(p):
    h=calendar(p)
    out=install(p,dict(h,W=regular(p)),early)
    p.extra_fields.extend([('initial','i2'),('peer','i2')])
    def prepare(p,k,a,cfg,earlier):
        preparation(p,k,a,cfg,earlier)
        j=a['j']
        a['peer']=-1 if k=='W' else (PREV if k=='U' else NEXT)[j]
        a['initial']=0 if k in 'WU' else h['T'][p.first+a['day'],j]
    p.prepare=prepare
    return out


def detail(p,b,arr,cfg):
    extra=describe(p,b,arr,cfg)
    for k in 'ABC':
        x=b[k][b[k]['q']>0]
        i,j=p.first+x['day'],x['peer']
        o=p.open[i,j,x['buy']]
        s=p.open[i+x['sell']//54,j,x['sell']%54]
        cash=x['net']-x['debit']*(s/o-1)
        masks=[np.isfinite(cash)&side for side in [x['day']<p.split,x['day']>=p.split]]
        extra[k].update(sector=[cash[m].sum()/100 for m in masks],tracked=[m.sum() for m in masks],
                        timing=timing(p,x,b['T'],cfg))
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(required(k,s),other=min(*t['U']['cash'],*t['U']['scaled'])>0,sector=min(t['sector'])>0)


def power(k,s):
    t=s['extra'][k]
    return covered(k,s) and min(t['tracked'])>=20 and sum(t['tracked'])>=.95*t['count']
