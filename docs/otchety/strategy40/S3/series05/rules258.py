import numpy as np
from daily3 import take

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if p.meeting:
        s.clear()
        if p.base.sum()==3:
            group = p.first[(~p.base&p.passed)[p.first]][:3]
            trace[group] = 1
            team = p.first[p.base[p.first]]
            s.update(group=group,team=team,orig=p.x.copy(),start=i)
            if key=='J':
                s['watch'] = team
        return p.base
    if not s:
        return
    team = s['team']
    if key in 'BFI' and 'lost' not in s:
        leaving = old&~np.isin(np.arange(len(old)),p.first[:3])
        if leaving.sum()>=2 and p.valid[old].all():
            s['lost'] = p.first[leaving[p.first]][-1]
            trace[leaving] = 2
            s['start'] = i
        return
    if key=='C' and 'watch' not in s:
        for a,b in zip(team,team[1:]):
            if s['orig'][a]>s['orig'][b] and p.valid[a] and p.valid[b] and p.x[a]<p.x[b]:
                s['watch'] = np.array([a,b])
                trace[[a,b]] = 2
                break
        return
    if key in 'CJ':
        sales = np.argwhere((fills[-9:]<0)&np.isin(np.arange(len(old)),s['watch']))
        if not len(sales):
            return
        loser = sales[0,1]
    elif key in 'BFI':
        loser = s['lost']
    else:
        order = np.argsort(-np.where(p.valid,p.x,-np.inf),kind='stable')
        loser = order[old[order]][-1]
    k = d['hour_k'][s['start']-1:i].reshape(-1,len(old))[8:]
    active = p.active&p.valid&p.passed&~old&~k.all(0)
    if key not in 'EFG':
        active &= np.isin(np.arange(len(old)),s['group'])
    age = np.argmax(~k[::-1],axis=0)
    if key=='B':
        for j in np.flatnonzero(active):
            t = len(k)-age[j]
            if (k[t,team]&~k[t-1,team]).any():
                active[j] = False
    pool = np.flatnonzero(active)
    if len(pool)<(2 if key in 'ADG' else 1):
        if key in 'CJ':
            trace[loser] = 5
            s.clear()
        return
    winner = pool[np.argmax(p.x[pool] if key=='D' else age[pool])]
    v = old.copy()
    v[loser],v[winner] = False,True
    trace[loser],trace[winner] = 4,3
    s.clear()
    return v
