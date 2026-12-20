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
    change = price-d['c'][i-2].round(12)
    valid = d['fresh'][i-2:i].all(0)
    fall = valid&(change<0)
    for j in list(records):
        rec = records[j]
        y = rec['replacement']
        neighbours = rec['peers']
        if kind=='C':
            for side in fills[-9:,y]:
                if side==1:
                    rec['bought'] = True
                if side<0 and rec['bought']:
                    rec['done'] = True
        if not rec['end']:
            if sold[j]:
                if key in 'DEF':
                    del records[j]
                    continue
                rec['end'] = i-1
            elif p.base[j]:
                del records[j]
                continue
        if rec['end']:
            if p.prev[j] and not p.base[j] and rec['end']<i-1:
                del records[j]
                continue
            if kind=='A':
                dates = np.arange(rec['end'],i-1)
                recent = d['c'][dates[d['fresh'][dates,j]],j].round(12)
                done = len(recent) and d['fresh'][i-1,j] and price[j]>max(recent) and fall[y]
            elif kind=='B':
                done = not sold[j] and up[j] and not up[neighbours].any()
            else:
                done = rec['done']
            if done:
                del records[j]
                trace[j] = 5
            else:
                blocked[j] = True
                trace[j] = 4
        elif live[j]:
            end = (kind=='A' and fall[j]) or (kind=='B' and up[neighbours[1]] and not up[neighbours[0]])
            if end:
                trace[j] = 6
            else:
                trace[j] = 2
                keep[j] = True
    new = order[(p.base&~p.prev)[order]]
    if len(new):
        for j in np.flatnonzero(live&p.prev&~p.base):
            peers = order[live[order]&(order!=j)]
            if kind in 'BC' and len(peers)!=2:
                continue
            if kind=='C' and (not p.base[peers].all() or len(new)!=1):
                continue
            records[j] = dict(replacement=new[0],peers=peers,end=0,bought=False,done=False)
            keep[j] = key not in 'GIJ' and (kind!='A' or (valid[j] and change[j]>0))
            trace[j] = 3 if keep[j] else 1
    team = keep|(live&p.base)
    allow = p.base&~team&~blocked
    pool = order[allow[order]]
    team[pool[:3-team.sum()]] = True
    return team if p.meeting or np.any(team!=old) else None
