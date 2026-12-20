import numpy as np
from daily3 import take

LIVE = 'ABCDEF'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    active = h&old&p.base&d['hour_k'][i-1,8]
    records = s.setdefault('trades',{})
    for bar,j in np.argwhere(fills[-9:]!=0):
        if fills[bar-9,j]<0:
            records.pop(j,None)
        else:
            adjacent = p.prev&(np.arange(17)!=j)
            records[j] = dict(t=(i-1)*9+bar,left=adjacent if adjacent.sum()==2 else None,
                              stage=0,threshold=0)
    if key in 'AD':
        block = s.setdefault('block',np.zeros(17,bool))
        if p.meeting:
            block[:] = False
        for j in np.flatnonzero(active):
            z = records[j]
            prev = z['left']
            if prev is None:
                continue
            z['left'] = prev&p.base
            if not z['left'].any():
                block[j] = True
            elif (prev&~p.base).any() and (p.base&~p.prev).any() and z['stage']==0:
                z['stage'] = 1
                if key=='D':
                    block[j] = True
                else:
                    trace[j] = 1
        trace[block] = 4
        team = p.base&~block
        return team if p.meeting or np.any(team!=old) else None
    mark = np.zeros(17,bool)
    price = d['c'][i-1].round(12)
    if key in 'BE':
        if p.prev.sum()==p.base.sum()==3 and (p.prev&~p.base).sum()==1:
            pool = p.first[active[p.first]]
            if len(pool):
                mark[pool[-1]] = True
    else:
        a = np.flatnonzero(p.prev&d['fresh'][i-2]&np.isfinite(d['hh'][i-2])&(d['hh'][i-2]>0))
        now = p.first[p.base[p.first]]
        if len(a) and len(now):
            j = a[np.argmax(d['hh'][i-2,a].round(12))]
            if j!=now[0] and p.valid[j]:
                mark[j] = True
    for j in np.flatnonzero(active):
        rec = records[j]
        if rec['stage']==0 and mark[j]:
            t = rec['t']
            level = d['hour_o'][t//9,t%9,j].round(12)
            if key in 'BE' and price[j]>=level:
                continue
            if key in 'CF':
                px = d['c'][t//9:i,j][d['fresh'][t//9:i,j]].round(12)
                level = max(level,max(px,default=level))
            rec.update(stage=1,threshold=level,cut=i)
            trace[j] = 1
        elif rec['stage']==1 and key in 'BC':
            if not np.isfinite(d['hour_o'][rec['cut'],d['lag'][1]-1,j]):
                rec['stage'] = 2
            elif d['fresh'][i-1,j] and price[j]>=rec['threshold']:
                trace[j] = 2
                rec['stage'] = 2
    return p.base if p.meeting else None


def size(g,x,key,lag):
    from firstSize4 import schedule
    return schedule(g,x,key,lag,np.zeros_like(x['held']))
