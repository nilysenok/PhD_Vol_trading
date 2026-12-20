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
        return p.base
    if 'done' in s or old.sum()!=3:
        return
    u = take(p)
    def add(a,b):
        v = old.copy()
        v[a],v[b] = True,False
        trace[a] = 3
        s['done'] = True
        return v
    if 'pair' in s:
        a,b = s['pair']
        if u[a] and p.valid[b] and p.x[a]>p.x[b]:
            path = d['hour_k'][i-2:i,:,a].ravel()[-10:]
            if path[-1] and not path.all():
                return add(a,b)
            return
        trace[a] = 4
        s.clear()
    cal = d['calendar']
    t = i-2 if key in 'GIJ' else i-1
    if key not in 'DEF' and cal[t]-cal[t-1]<3:
        return
    pool = p.first[(u&~old)[p.first]]
    if not len(pool) or not p.valid[old].all():
        return
    a,b = pool[0],p.first[old[p.first]][-1]
    f = frame(d,i-1)
    o,c = d['hour_o'],d['hour_c']
    if not (p.x[a]>p.x[b] and f.valid[[a,b]].all() and
            np.isfinite(o[i-2:i,:,[a,b]]+c[i-2:i,:,[a,b]]).all()):
        return
    trace[a] = 1
    if key in 'CFJ':
        if f.x[a]<f.x[b]:
            trace[a] = 2
            s['pair'] = (a,b)
        return
    if not p.active[a]:
        return
    last,start = c[i-2,-1],o[i-1,0]
    if key in 'ADG':
        if take(f)[a] and take(frame(d,i-2))[a] and start[a]<last[a]<=c[i-1,-1,a]:
            return add(a,b)
    else:
        score = np.round(p.x[[a,b]]*last[[a,b]]/start[[a,b]],12)
        if f.x[a]<=f.x[b] and score[0]>score[1]:
            return add(a,b)
