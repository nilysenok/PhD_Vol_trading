import numpy as np
from roles3 import drive


def process(f,s):
    if f.init:
        s.update(u=np.zeros_like(f.target),v=np.zeros_like(f.target),high=np.full(len(f.x),-np.inf))
    out = {}
    if f.meeting:
        u,v,w = s['u'],s['v'],f.target
        pair = dict(zip(np.flatnonzero(u&~v),np.flatnonzero(v&~u)))
        same = np.array_equal(u,w)
        j = u&w&~v
        a = j&same&(w.sum()==3)
        b = j&same
        c = j&~np.bool_(same)&np.isin(np.arange(len(j)),list(pair))
        s.update(u=v,v=w,sub=pair,base=f.lead,level=s['high'].copy(),
                 high=np.full(len(j),-np.inf),A=a,B=b,C=c)
        out = dict(D=w&~a,E=w&~b,F=w&~c)
    price = np.where(f.fresh,f.close,-np.inf)
    s['high'] = np.maximum(s['high'],price)
    s['A'] &= ~(np.isfinite(s['level'])&(price>s['level']))
    s['level'] = np.maximum(s['level'],price)
    if len(f.price):
        if f.price[0]!=s['base']:
            s['B'][:] = False
        for j in np.flatnonzero(s['C']):
            z = s['sub'][j]
            if f.full[z] and z not in (f.price[0],f.pace[0]):
                s['C'][j] = False
    for k in 'ABC':
        value = s['v']&~s[k]
        if f.meeting or np.any(value!=f.previous[k]):
            out[k] = value
    return out


def schedule(d):
    return drive(d,'ABCDEF',process)
