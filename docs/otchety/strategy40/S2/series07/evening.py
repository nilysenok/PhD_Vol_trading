"""One fixed evening decision, charged on the actual acquisition date."""
from dataclasses import replace
import numpy as np
from k12dev import past
from series02.daily import lag
from series04.longbook import order,block
from series04.rules180 import scale,normalized
from .orders import submit,FILES,VARIABLE,coverage

MATCH=False


def create(p,masks,slot=46,short=''):
    p.extra_fields=[('posted','i8'),('guard','f8')]
    p.market_only=True
    p.submit=submit
    p.entries={}
    y=p.close[:,:,slot-1]
    z=np.log(y/lag(y))
    s=past(z,60,120,True)
    result={}
    for k,m in masks.items():
        a=block(p,m,1 if k in short else 4)
        p.entries[k]=np.where(a,slot,2)
        rule=order(p,z,s,a,62 if k in short else 224,slot)
        result[k]=replace(rule,reference=y,accept=a if k=='D' else a&np.isfinite(y))
    return result


def detail_common(p,b,pairs):
    trades={k:set(zip(v['day'][v['q']>0],v['j'][v['q']>0])) for k,v in b.items()}
    money={k:scale(p,v) for k,v in b.items()}
    result={}
    for k,x in b.items():
        result[k]=dict(refused=(x['status']=='guard').sum(),no_open=(x['status']=='no_open').sum(),
                unposted=(x['status']=='filter').sum(),debit=x['debit'].sum()/100,
                common={r:len(t&trades[k]) for r,t in trades.items()})
    for k,r,_ in pairs:
        result[k].update(comparison=normalized(money[k],money[r]))
        if 'W' in b:
            result[k].update(ordinary=normalized(money[k],money['W']))
    return result


def common_checks(k,s):
    e=s['base']['extra'][k]
    return dict(relative=min(e['comparison'])>0,ordinary='ordinary' not in e or min(e['ordinary'])>0)
