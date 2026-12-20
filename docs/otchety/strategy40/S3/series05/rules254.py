import numpy as np
from daily3 import take
from daily3 import frame

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if p.meeting:
        s.clear()
        rows = p.first[(p.base&~old&~h)[p.first]]
        if len(rows) and key!='D':
            top = rows[0]
            s.update(top=top,begin=i)
            trace[top] = 1
            if key in 'AG':
                q = frame(d,i-1)
                rivals = ~p.base&p.valid&p.passed&p.active&q.valid
                possible = q.first[(rivals&(q.x>q.x[top])&(p.x<p.x[top]))[q.first]]
                if q.valid[top] and len(possible):
                    s['rival'] = possible[0]
        return p.base
    if 'top' not in s:
        return
    a,t = s['top'],s['begin']
    if (fills[-9:,a]>0).any():
        trace[a] = 4
        s.clear()
        return
    if key in 'BI' and 'lost' not in s and 'price' not in s:
        q = frame(d,i-1)
        c = d['hour_c'][i-1]
        matches = d['hour_k'][i-1]&np.isfinite(c)&q.valid&q.passed&~old
        if matches.any():
            w,b = np.argwhere(matches)[0]
            s.update(price=c[w,b],at=9*(i-1)+w,rival=b)
            trace[b] = 5
    if 'lost' not in s:
        if take(p)[a]:
            return
        trace[a] = 2
        s['lost'] = i
        if key=='F':
            return
    ok = p.valid&p.passed&p.active&~old
    if key in 'AGBI':
        if 'rival' not in s:
            s.clear()
            return
        b = s['rival']
        if key=='A' and not d['hour_k'][t:i,:,b].all():
            ok[b] = False
        if key=='B':
            seq = d['hour_c'][:i,:,b].ravel()[s['at']:]
            high = seq[np.isfinite(seq)]>s['price']
            if not (high[:-1]&~high[1:]).any():
                return
        ok &= np.arange(len(old))==b
    elif key in 'CJ':
        vals = d['hh'][t-1:i].round(12)
        fresh = d['fresh'][t-1:i]
        if key=='J':
            vals,fresh = vals[[0,-1]],fresh[[0,-1]]
        ok &= (np.isfinite(vals)&(vals>0)&fresh).all(0)&(np.diff(vals,axis=0)>0).all(0)
    s.clear()
    if ok.any():
        b = p.first[ok[p.first]][0]
        v = old.copy()
        v[a],v[b] = False,True
        trace[b] = 3
        return v
