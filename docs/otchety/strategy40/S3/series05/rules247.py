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
        return p.base
    if key=='D':
        return take(p)
    team = old.copy()
    if s:
        if 'pending' not in s:
            return
        x,y = s['pending']
        if key in 'AG':
            path = d['hour_k'][i-2:i,:,x].reshape(-1)[-10:]
            if not path[-1] or key=='A' and path.all():
                return
            team[y] = False
            j = x
        else:
            j = None
            for z in p.first:
                if z not in (x,y) or not p.passed[z]:
                    continue
                o,c = d['hour_o'][i-1,:,z],d['hour_c'][i-1,:,z]
                valid = np.isfinite(o)&np.isfinite(c)
                if not valid.any():
                    continue
                level = d['c'][s['at'],z]
                price = np.minimum(o[valid],c[valid]).min() if key=='B' else d['c'][i-1,z]
                if price>level:
                    j = z
                    break
            if j is None:
                return
        del s['pending']
        team[j],trace[j] = True,4
        return team
    u = take(p)
    leaving = p.base&~u&~h
    if key=='C':
        from daily3 import frame
        leaving &= take(frame(d,i-1))
    a = p.first[leaving[p.first]]
    b = p.first[(u&~p.base&~h)[p.first]]
    if not len(a) or not len(b):
        return
    x,y = a[-1],b[0]
    team[x],trace[x] = False,1
    s['at'] = i-1
    if key in 'AGBI':
        s['pending'] = (x,y)
    if key in 'AEG':
        trace[y],team[y] = 2,True
    if key in 'CJ':
        third = p.first[(~u&~p.base&p.passed&~h)[p.first]][:1]
        trace[third],team[third] = 3,True
    return team
