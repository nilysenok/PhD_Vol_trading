"""Sale time set at the instant an extension is approved."""
from dataclasses import replace
import numpy as np
from k12dev import past,cap
from .horizon import (FILES as OLD,VARIABLE,GROUPS,CONDITIONAL as PAIRS,trade,detail,
                      conditional,run,condition_power as power,condition_checks as common)

FILES=(*OLD,'verify_hours.py','test_hours.py')


def option(p,k,i,j,o,q,cost,cfg):
    t=i+4
    if k=='A':
        a=cap(p,2+cfg.delay,cfg.upper)[t,j]
        b=cap(p,8,cfg.upper)[t,j]
        return 434 if np.isfinite(a) and (not np.isfinite(b) or a>b) else 440
    u=p.vol[8][t,j]
    v=p.vol[46+cfg.delay][t,j]
    if u*cfg.participation<q*100:
        if k=='B' and v>u:
            return 478
        if k=='C' and v*cfg.participation<q*100:
            return 424
    return 440


def widen(r):
    for k in 'ABCTU':
        r[k]=replace(r[k],anchor=np.full_like(r[k].anchor,478))
    return r


def prepare(p):
    p.vol={h:past(np.where(p.present[:,:,-1],p.volume[:,:,h],np.nan),20,40) for h in (8,46,47)}


def rules(p):
    prepare(p)
    return widen(run(p,conditional(option)))


def checks(k,s):
    def better(sc):
        a,b=[s[sc]['arms'][h] for h in (k,'U')]
        return a['over_sell']<b['over_sell'] and a['annual_pct']>=b['annual_pct']
    return dict(**common(k,s),pressure=all(better(sc) for sc in ('base','m50','m100')))
