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
    bought = (fills[-9:]>0).any(0)
    price = d['c'][i-1].round(12)
    def result(team):
        return team if p.meeting or np.any(team!=old) else None
    if key in 'CFJ':
        if 'waiting' not in s:
            for a,j in np.argwhere(fills[-9:]<0):
                if old[j] and not before[a,j]:
                    s['waiting'] = j
                    trace[j] = 4
                    break
        elif 'new' in s or bought.any():
            if 'new' not in s:
                j = order[bought[order]][0]
                t = np.flatnonzero(fills[:,j]>0)[-1]
                s['new'] = j,d['hour_o'][t//9,t%9,j].round(12)
            j,v = s['new']
            if key=='F' or not h[j] or (d['fresh'][i-1,j] and price[j]>v):
                s.clear()
                trace[j] = 5
            else:
                trace[j] = 2
                return result(p.base&h)
        if 'waiting' in s:
            team = p.base&h
            possible = p.base&~h
            if key!='J':
                possible &= up&(np.arange(17)!=s['waiting'])&((up&p.base).sum()==1)
            if possible.any():
                j = order[possible[order]][0]
                team[j] = True
                trace[j] = 3
            return result(team)
        return result(p.base)
    first = key in 'ADG'
    if not s:
        candidates = np.flatnonzero(live&~p.base&p.prev)
        if not len(candidates) or (not first and (h.sum()<3 or not (p.base&~p.prev).any())):
            return result(p.base)
        j = candidates[0]
        t = np.flatnonzero(fills[:,j]>0)[-1]
        paid = d['hour_o'][t//9,t%9,j].round(12)
        s.update(j=j,paid=paid,wait=False,line={},high=-np.inf,day=i)
        trace[j] = 1
    j = s['j']
    if not s['wait']:
        if sold[j]:
            if key in 'DE':
                s.clear()
                return result(p.base)
            s['wait'] = True
        elif p.base[j]:
            s.clear()
            return result(p.base)
    elif first and bought.any():
        trace[bought] = 5
        s.clear()
        return result(p.base)
    if not first:
        q = s['line']
        for y in list(q):
            if not p.base[y] or not k[8,y] or h[y] or bought[y] or down[y]:
                del q[y]
        for y in np.flatnonzero(up&p.base&~old&~h&~bought):
            hour = np.flatnonzero(k[:,y]&~before[:,y])[0]
            q[y] = (i,hour,y)
            trace[y] = 6
        high = d['fresh'][i-1,j] and price[j]>s['high']
        if high:
            s['high'] = price[j]
    if s['wait']:
        if first:
            team = p.base&(h|up)
            trace[team&~h] = 3
            trace[j] = 4 if not team[j] else trace[j]
            return result(team)
        team = p.base.copy()
        if q:
            team[list(q)] = False
            trace[list(q)] = 4
            if high:
                y = min(q,key=q.get)
                team[y] = True
                trace[y] = 5
            else:
                return result(team)
        s.clear()
        return result(team)
    if key in 'GI' or not live[j]:
        return result(p.base)
    if first and (not d['fresh'][i-1,j] or price[j]<s['paid'] or
                  (s['day']==i and price[j]==s['paid'])):
        return result(p.base)
    team = p.base&live
    team[j] = True
    trace[j] = 2
    others = order[(p.base&~team)[order]]
    team[others[:3-team.sum()]] = True
    return result(team)
