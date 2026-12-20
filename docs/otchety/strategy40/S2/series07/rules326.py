"""One additional protected order after the original has expired, under its cash ceiling."""
from dataclasses import replace
from decimal import Decimal
import numpy as np
from book import FIELDS
from k12dev import M,cap
from series04.longbook import EXTRA,fill
from .late import fall,create,VARIABLE,FILES,coverage
from .across import ordered,compare,crosses

KEYS='ABCUTVW'
GROUPS=[tuple(KEYS)]
CONTROL=dict(zip('ABC','TVW'))
PAIRS=[(k,'U',0.) for k in 'ABC']
MATCH=False


def assign(p,events):
    r=create(p,dict.fromkeys(KEYS,events))
    p.extra_fields.extend([('trigger_day','i4'),('release','i4'),('frozen','i8'),
           ('first_guard','f8'),('first_posted','i8'),('primary','i2'),('expired','i2'),
           ('reason','U12'),('decision','i2'),('retry','i2')])
    return r


def rules(p):
    return assign(p,fall(p,43,46))


def second(p,key,i,j,k):
    c=p.close[i,j]
    if key in 'AT':
        return k+1 if np.isfinite(c[k]) else 0
    if key in 'BV':
        level=Decimal(str(c[45]))*Decimal('1.005')
        return next((t+1 for t in range(k+1,51) if np.isfinite(c[t]) and Decimal(str(c[t]))<level),0)
    assert key in 'CW'
    return 56 if p.close[i+1,j,1]<p.close[i+1,j,0] else 0


def trade(p,rules,cfg,groups):
    p.scenario=cfg
    assert groups==GROUPS
    src=rules['U']
    weights=np.ones_like(src.reference)
    accept=np.ones_like(src.signal)
    empty=np.zeros(1,dtype=FIELDS+EXTRA+p.extra_fields)
    anchor=np.full_like(src.anchor,170)
    ids=np.column_stack(np.where(src.signal[p.first:]))
    b={k:np.zeros(len(ids),dtype=empty.dtype) for k in KEYS}
    wallets={k:[cfg.reserve]*M for k in KEYS}
    lost=[-1]*M
    first=46+cfg.delay
    orig=cap(p,first,cfg.upper)
    for n,(d,j) in enumerate(ids.tolist()):
        assert d>lost[j]
        lost[j]=d+4
        i=d+p.first
        cash=min(cfg.reserve,*(a[j] for a in wallets.values()))
        u=b['U'][n]
        u['day'],u['j']=d,j
        fill(p,u,src,cfg,cash,orig,weights,'U')
        if u['q']:
            u['route']='market'
        u['primary'],u['expired']=first,first+1 if u['posted'] else 0
        u['reason'],u['first_posted'],u['first_guard']=u['status'],u['posted'],u['guard']
        u['trigger_day'],u['release'],u['frozen']=d,d+4,u['limit']
        for key in 'ABCTVW':
            alternative=key in 'TVW'
            if not alternative and (u['reason'] not in ('no_open','guard') or not u['posted']):
                b[key][n]=u
                continue
            e=second(p,key,i,j,first)
            if not e and not alternative:
                b[key][n]=u
                continue
            row=b[key][n]
            row['trigger_day'],row['release'],row['frozen']=d,d+4,u['limit']
            if alternative:
                row['reason']='skipped'
            else:
                assert not u['q'] and e>=u['expired']>first
                for field in ('primary','expired','first_guard','first_posted','reason'):
                    row[field]=u[field]
            if not e:
                row['day'],row['j'],row['buy'],row['sell'],row['status']=d,j,first,-1,'filter'
                continue
            gap,slot=divmod(e,54)
            assert gap in (0,1) and 1<=slot<=51
            row['day'],row['j']=d+gap,j
            row['decision'],row['retry']=e-1,e+cfg.delay
            t=i+gap
            turn=cap(p,slot+cfg.delay,cfg.upper)
            p.ceiling=lambda p,key,t,j,cfg,v:np.minimum(v,orig[i,j])
            old=p.entries[key][t,j]
            p.entries[key][t,j]=slot
            rule=replace(rules[key],entry=slot,accept=accept,anchor=anchor if gap else src.anchor)
            fill(p,row,rule,cfg,cash,turn,weights,key)
            p.entries[key][t,j]=old
            del p.ceiling
            assert row['limit']<=row['frozen']
            if row['q']:
                row['route']='market'
        for key in KEYS:
            wallets[key][j]+=int(b[key][n]['net'])
    return {k:x[np.lexsort((x['j'],x['day']))] for k,x in b.items()}


def detail(p,b,arr,cfg):
    data={k:ordered(x) for k,x in b.items()}
    u=data['U']
    extra={}
    for key,x in data.items():
        retry=x['retry']>0
        ok=retry&(x['q']>0)
        clean=ok&~(x['over_in']|x['over_out'])
        half=(x['trigger_day']<p.split,x['trigger_day']>=p.split)
        z=extra[key]=dict(attempts=(retry&(x['posted']>0)).sum(),scheduled=retry.sum(),
                 first={v:(x['reason']==v).sum() for v in np.unique(x['reason'])},
                 recovery=[(ok&m).sum() for m in half],
                 available=[x['net'][clean&m].sum()/100 for m in half],**crosses(p,x,u))
        if key in CONTROL:
            z.update(compare(p,x,u,cfg),later=compare(p,x,data[CONTROL[key]],cfg))
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(relative=min(t['scaled'])>0,alternative=min(t['later']['scaled'])>0,
                clean=min(t['available'])>0)


def power(k,s):
    v=s['extra'][k]
    return (coverage(s,'U'+CONTROL[k]) and min(v['paired'])>=20
            and min(v['later']['paired'])>=20 and min(v['recovery'])>=10)
