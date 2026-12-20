import numpy as np
from daily3 import take

LIVE = 'ACD'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if key=='F':
        return p.base if p.meeting else None
    if p.meeting:
        s['run'] = True
        s['first'] = True
    if not s.get('run'):
        return None
    new = p.base&~old
    if key in 'AD':
        out = old&p.base
        if h.sum()<3 and new.any():
            pool = np.flatnonzero(new&~h)
            if key=='A' and not s['first']:
                pool = p.first[(new&~h&take(p)&(p.y>1))[p.first]]
            elif s['first']:
                pool = p.first[(new&~h)[p.first]]
            if len(pool):
                trace[pool[0]] = 1 if s['first'] else 2
                s['first'] = False
                out[pool[0]] = True
    elif key in 'BE':
        join = np.flatnonzero(new)
        if not len(join):
            out = p.base
        else:
            out = old.copy()
            incoming = join[0]
            if old.sum()==3:
                leave = np.flatnonzero(old&~p.base)
                x,y = leave[0],incoming
                if key=='B':
                    o = d['hour_o'][i-1]
                    g = np.log(o[2]/o[0])
                    z = np.abs(g[leave,None]-g[join]).round(12)
                    ix = np.unravel_index(np.argmin(np.where(np.isfinite(z),z,np.inf)),z.shape)
                    x,y = leave[ix[0]],join[ix[1]]
                if x!=leave[0] or y!=incoming:
                    trace[x] = 3
                out[x] = False
                incoming = y
            out[incoming] = True
    else:
        bad = h&(~p.base|(old&~(d['fresh'][i-1]&p.active)))
        if bad.any():
            trace[bad] = 4
            return None
        out = p.base
    s['run'] = not np.array_equal(out,p.base)
    return out if p.meeting or not np.array_equal(out,old) else None
