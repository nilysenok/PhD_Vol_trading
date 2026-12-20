import numpy as np
from daily3 import take
from daily3 import frame

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    q = frame(d,i-1)
    if not s:
        s.update(m=old.copy(),ban=np.zeros_like(h),start=np.where(old,i-1,0),
                 paid=np.zeros_like(h),level=np.where(old&q.valid,q.x,np.inf),
                 lock=np.where(old,i-1,0),mc=np.zeros_like(h),hc=np.zeros_like(h))
    month = d['month'][i]!=d['month'][i-1]
    m = take(p) if month else s['m']
    active = p.base
    extra = active&~m
    ban = s['ban']
    ban &= extra
    s['paid'] |= (fills[-9:]>0).any(0)
    if key in 'ADGCJ':
        if month:
            ban[:] = extra
            if key in 'AG':
                ban[h] = False
            if key in 'CJ':
                allow = extra&old&~h&~s['paid']&p.passed&p.valid
                if key=='C':
                    allow &= p.x>=s['level']
                ban[allow] = False
                trace[allow] = 5
            trace[ban] = 1
        elif key in 'AG':
            for j in np.flatnonzero(ban&p.valid):
                over = m&p.valid&(p.x[j]>p.x)
                if key=='A':
                    over &= q.valid&q.valid[j]&(q.x[j]<q.x)
                if over.any():
                    ban[j] = False
                    trace[j] = 2
    pool = (m|active)&~ban if key!='F' else m&active
    age = np.full(len(old),len(d['row'])+1)
    if key in 'BI':
        lock,mc,hc = s['lock'],s['mc'],s['hc']
        mc |= (m!=s['m']).any()
        hc |= (p.base!=p.prev).any()
        agree = m&active
        expired = (mc&hc) if key=='B' else (mc|hc)
        lock[expired&~agree] = 0
        lock[agree&(lock==0)] = i
        mc[agree] = hc[agree] = False
        trace[lock>0] = 4
        trace[agree] = 3
        age[lock>0] = lock[lock>0]
        pool |= lock>0
    order = np.lexsort((np.arange(len(old)),-np.where(p.valid,p.x,-np.inf),age))
    v = np.isin(np.arange(len(old)),order[pool[order]][:3])
    s['m'] = m.copy()
    s['paid'][~v|~old] = False
    s['level'][v&~old] = np.where(p.valid,p.x,np.inf)[v&~old]
    if not np.array_equal(old,v):
        return v
