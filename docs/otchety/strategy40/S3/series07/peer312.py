import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    i=p.day
    had = s.get('history',set())|set(np.where(fills[-9:]>0)[1])
    s['history']=p.base&p.prev&had
    team = set(p.base)
    def date(t):
        return d['fx'][t,1] if d['fx'][t,0] else None
    for j in p.base:
        if bool(held[-1,j])!=(key in 'BEI'):
            continue
        def night(t):
            o = np.round(d['hour_o'][t-1,0,j],12)
            if not (d['fresh'][t-1,j] and d['fresh'][t-2,j] and np.isfinite(o) and o>0):
                return None
            return np.round(d['c'][t-2,j],12),o,np.round(d['c'][t-1,j],12)
        yesterday = night(i)
        if yesterday is None:
            continue
        x,y,z = yesterday
        if key in 'ADG':
            price = y>x>=z
            news = date(i)==1
            deny = {'A':price and news,'D':price,'G':news}[key]
        elif key in 'BEI':
            if y>=x:
                continue
            if key=='E':
                deny = z<x
            else:
                deny = date(i) is not None and not (date(i)==-1 and (key=='I' or z>=x))
        else:
            before=night(i-1)
            if before is None or j not in s['history']:
                continue
            price = all(o>prev and o>=last for prev,o,last in (yesterday,before))
            news = date(i)==date(i-1)==1
            deny = {'C':price and news,'F':price,'J':news}[key]
        if deny:
            trace[j]=1
            team.remove(j)
    return team
