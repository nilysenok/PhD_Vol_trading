import numpy as np
from daily3 import take

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    k = d['hour_k'][i-1]
    before = np.vstack((d['hour_k'][i-2,8],k[:-1]))
    up = (k&~before).any(0)&k[-1]
    down = (~k&before).any(0)
    sold = (fills[-9:]<0).any(0)
    live = old&h&k[-1]
    score = np.where(p.valid,p.x,-np.inf)
    order = np.argsort(-score,kind='stable')
    kind = 'ABC'['ABCDEFGIJ'.index(key)%3]
    records = s.setdefault('requests',{})
    blocked,keep = np.zeros(17,bool),np.zeros(17,bool)
    price = d['c'][i-1].round(12)
    fall = d['fresh'][i-2:i].all(0)&(price<d['c'][i-2].round(12))
    for j in list(records):
        rec = records[j]
        names = rec['pair']
        if not rec['wait']:
            if sold[j]:
                if key in 'DEF' or (kind=='A' and sold.sum()!=1):
                    del records[j]
                    continue
                rec['wait'] = True
            elif p.base[j]:
                del records[j]
                continue
        if rec['wait']:
            free = ((up[j] and not sold[j]) if kind=='A' else
                     down[names[0]] if kind=='B' else up[names].sum()==1)
            if free:
                del records[j]
                trace[j] = 5
            else:
                blocked[j] = True
                trace[j] = 4
        elif live[j]:
            end = (kind=='B' and up[names[0]] and not up[j]) or (
                kind=='C' and (not h[names].all() or sold[names].any() or fall[names].all()))
            if not end:
                keep[j] = True
                trace[j] = 2
            else:
                trace[j] = 6
    for j in np.flatnonzero(live&p.prev&~p.base):
        names = np.empty(0,int)
        protect = True
        if kind=='A':
            t = np.flatnonzero(fills[:,j]>0)[-1]
            protect = d['fresh'][i-1,j] and price[j]>d['hour_o'][t//9,t%9,j].round(12)
        elif kind=='B':
            names = order[(p.base&~p.prev)[order]][:1]
            if not len(names):
                continue
        else:
            names = np.flatnonzero(live&(np.arange(17)!=j))
            if len(names)!=2:
                continue
        records[j] = dict(pair=names,wait=False)
        keep[j] = protect and key not in 'GIJ'
        trace[j] = 3 if keep[j] else 1
    team = keep|(live&p.base)
    allow = p.base&~team&~blocked
    pool = order[allow[order]]
    team[pool[:3-team.sum()]] = True
    return team if p.meeting or np.any(team!=old) else None
